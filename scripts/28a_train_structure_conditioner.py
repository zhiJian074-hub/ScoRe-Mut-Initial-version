#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
28a_train_structure_conditioner.py

Stage 28A — Add ProteoCast structural context to the frozen
BioPhys + Local Evolution model with only THREE new trainable parameters.

Fixed development setting
-------------------------
protocol       = mutation_grouped
split_seed     = 42
model_seed     = 45
strength       = 0.2

Frozen baseline
---------------
r_bio = r_phys + r_evo

z_prev = z_d2deep + 0.2 * tanh(r_bio)

New structural context
----------------------
x_struct = [
    standardized burial_weight,
    standardized plddt,
]

r_struct = availability_struct * (w_struct^T x_struct + b_struct)

z_new = z_d2deep + 0.2 * tanh(r_phys + r_evo + r_struct)

Properties
----------
1) Original D2Deep is frozen.
2) Stable PhysChem is frozen.
3) Local Evolution conditioner is frozen.
4) Only 2 structure weights + 1 bias are trained.
5) Structure weights/bias start at zero, so epoch 0 is EXACTLY the
   frozen BioPhys + Local Evolution model.
6) Missing structure rows are hard-masked to zero structural residual.
7) Total correction remains bounded by |delta logit| <= 0.2.
8) Structure scaling statistics are fit on training rows only.

Run
---
python scripts/28a_train_structure_conditioner.py

Outputs
-------
outputs/final/seed45/proteocast_structure/
    mutation_grouped_split42_model45/
        metrics.json
        comparison.csv
        validation_predictions.csv
        structure_coefficients.csv
        structure_preprocessing.json
        history.csv
        best_structure_conditioner.pt
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


# ============================================================================
# Constants
# ============================================================================

D2DEEP_DIM = 2200
H1 = 4096
H2 = 2048
DROPOUT = 0.3

PROPERTIES = [
    "steric_parameter",
    "polarizability",
    "volume",
    "hydrophobicity",
    "isoelectric_pt",
]
PHYS_COLS = []
for p in PROPERTIES:
    PHYS_COLS += [f"WT_{p}", f"MUT_{p}", f"DELTA_{p}"]

EVOL_CONT_COLS = ["gemme_variant_score", "gemme_mean"]
CONF_COL = "local_confidence"
EVOL_FEATURE_NAMES = [
    "gemme_variant_score_z",
    "gemme_mean_z",
    "local_confidence",
]

STRUCT_COLS = ["burial_weight", "plddt"]
STRUCT_FEATURE_NAMES = ["burial_weight_z", "plddt_z"]

DEFAULT_PROTOCOL = "mutation_grouped"
DEFAULT_SPLIT_SEED = 42
DEFAULT_MODEL_SEED = 45
DEFAULT_STRENGTH = 0.2
DEFAULT_EPOCHS = 500
DEFAULT_LR = 0.01
DEFAULT_PATIENCE = 80
THRESHOLD = 0.5


# ============================================================================
# Frozen models
# ============================================================================

class OriginalD2Deep(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(D2DEEP_DIM, H1)
        self.bn1 = nn.BatchNorm1d(H1)
        self.fc2 = nn.Linear(H1, H2)
        self.bn2 = nn.BatchNorm1d(H2)
        self.out = nn.Linear(H2, 1)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.drop(x)
        x = self.relu(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.drop(x)

        return self.out(x)


class EvolutionConditioner(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 1)

    def forward(self, x_evo, availability):
        return availability * self.linear(x_evo)


class StructureConditioner(nn.Module):
    """
    r_struct = availability * (w^T x_struct + b)

    Zero initialization guarantees epoch-0 equality with the frozen
    BioPhys + Local Evolution baseline.
    """
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x_struct, availability):
        return availability * self.linear(x_struct)


# ============================================================================
# Utilities
# ============================================================================

def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_indices(split_npz, protocol):
    prefix = {
        "row_stratified": "row",
        "mutation_grouped": "mutation",
        "canonical_grouped": "canonical",
    }[protocol]
    return (
        split_npz[f"{prefix}_train_idx"].astype(np.int64),
        split_npz[f"{prefix}_val_idx"].astype(np.int64),
    )


def sigmoid_np(x):
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-x))


def bool_to_float(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(np.float32).to_numpy()

    num = pd.to_numeric(series, errors="coerce")
    if num.notna().sum() == series.notna().sum():
        return (num.fillna(0).to_numpy(np.float32) > 0).astype(np.float32)

    true_set = {"true", "t", "yes", "y", "1"}
    false_set = {"false", "f", "no", "n", "0", "", "nan", "none", "<na>"}
    out = []
    for v in series:
        if pd.isna(v):
            out.append(0.0)
            continue
        s = str(v).strip().lower()
        if s in true_set:
            out.append(1.0)
        elif s in false_set:
            out.append(0.0)
        else:
            raise ValueError(f"Unrecognized boolean value in {series.name}: {v!r}")
    return np.asarray(out, dtype=np.float32)


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    return {
        "accuracy": float(accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "mcc": float(matthews_corrcoef(y, pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def bce_from_logits_numpy(y, z):
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    return float(
        np.mean(
            np.maximum(z, 0)
            - z * y
            + np.log1p(np.exp(-np.abs(z)))
        )
    )


def infer_d2deep_logits(model, X, device, batch_size=256):
    model.eval()
    outs = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[start:start + batch_size]).to(device)
            z = model(xb).squeeze(1).detach().cpu().numpy()
            outs.append(z)
    return np.concatenate(outs).astype(np.float64)


def extract_physchem_linear_state(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt)

    candidates = []
    for k, v in state.items():
        if torch.is_tensor(v) and tuple(v.shape) == (1, 15):
            candidates.append((k, v.detach().cpu().numpy().reshape(15)))

    if len(candidates) != 1:
        raise RuntimeError(
            "Could not uniquely identify the PhysChem 15->1 linear weight. "
            f"Candidates={[(k, w.shape) for k, w in candidates]}"
        )

    weight_key, w = candidates[0]
    prefix = weight_key.rsplit(".", 1)[0]
    bias_key = prefix + ".bias"

    if bias_key not in state:
        raise RuntimeError(f"Missing matching PhysChem bias: {bias_key}")

    b = float(state[bias_key].detach().cpu().reshape(-1)[0].item())
    return w.astype(np.float64), b


def build_evolution_features_from_saved_preprocessing(
    pool: pd.DataFrame,
    prep_path: Path,
):
    prep = json.loads(prep_path.read_text(encoding="utf-8"))

    raw = (
        pool[EVOL_CONT_COLS]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(np.float64)
    )
    available = np.isfinite(raw).all(axis=1).astype(np.float32)
    x = raw.copy()

    for j, col in enumerate(EVOL_CONT_COLS):
        info = prep["fields"][col]
        median = float(info["median_for_missing"])
        mean = float(info["mean"])
        std = float(info["std"])
        if std < 1e-12:
            std = 1.0

        miss = ~np.isfinite(x[:, j])
        x[miss, j] = median
        x[:, j] = (x[:, j] - mean) / std

    conf = bool_to_float(pool[CONF_COL])
    X = np.column_stack([x, conf]).astype(np.float32)
    return X, available, raw, conf


# ============================================================================
# Main
# ============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    ap.add_argument(
        "--protocol",
        choices=["row_stratified", "mutation_grouped", "canonical_grouped"],
        default=DEFAULT_PROTOCOL,
    )
    ap.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    ap.add_argument("--model-seed", type=int, default=DEFAULT_MODEL_SEED)
    ap.add_argument("--strength", type=float, default=DEFAULT_STRENGTH)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    args = ap.parse_args()

    root = args.project_root.resolve()
    seed_all(args.model_seed)

    tag = f"{args.protocol}_split{args.split_seed}_model{args.model_seed}"

    pool_path = (
        root / "data" / "processed" / "training"
        / "d2deep_training_pool_2200.csv"
    )
    feature_path = (
        root / "data" / "features" / "d2deep"
        / "d2deep_official_2200.npz"
    )
    split_path = (
        root / "data" / "processed" / "splits"
        / f"d2deep_split_indices_seed{args.split_seed}.npz"
    )

    d2deep_dir = (
        root / "outputs" / "training_v2" / "original_d2deep" / tag
    )
    phys_dir = (
        root / "outputs" / "training_v3"
        / "physchem_linear_residual" / tag
    )
    evol_dir = (
        root / "outputs" / "final" / f"seed{args.model_seed}"
        / "proteocast_local_evolution" / tag
    )

    d2deep_ckpt = d2deep_dir / "best_model.pt"
    d2deep_val_csv = d2deep_dir / "validation_predictions.csv"

    phys_ckpt = phys_dir / "best_model.pt"
    phys_val_csv = phys_dir / "validation_predictions.csv"

    evol_ckpt = evol_dir / "best_evolution_conditioner.pt"
    evol_prep = evol_dir / "evolution_preprocessing.json"
    evol_val_csv = evol_dir / "validation_predictions.csv"

    required_paths = [
        pool_path,
        feature_path,
        split_path,
        d2deep_ckpt,
        phys_ckpt,
        evol_ckpt,
        evol_prep,
        evol_val_csv,
    ]
    for p in required_paths:
        if not p.exists():
            raise FileNotFoundError(p)

    out_dir = (
        root
        / "outputs"
        / "final"
        / f"seed{args.model_seed}"
        / "proteocast_structure"
        / tag
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------------
    # Load aligned data.
    # ------------------------------------------------------------------------
    pool = pd.read_csv(pool_path).reset_index(drop=True)
    d = np.load(feature_path)

    X_d2deep = d["X"].astype(np.float32)
    y = d["y"].astype(np.int64)
    row_ids = d["row_ids"].astype(np.int64)

    if X_d2deep.shape != (6608, 2200) or len(pool) != 6608:
        raise ValueError("Expected exact 6608 x 2200 D2Deep training data.")

    pool_ids = pd.to_numeric(
        pool["d2deep_row_id"], errors="raise"
    ).to_numpy(np.int64)
    pool_y = pd.to_numeric(
        pool["label"], errors="raise"
    ).to_numpy(np.int64)

    if not np.array_equal(pool_ids, row_ids):
        raise AssertionError("d2deep_row_id alignment mismatch.")
    if not np.array_equal(pool_y, y):
        raise AssertionError("label alignment mismatch.")

    required_cols = (
        PHYS_COLS
        + EVOL_CONT_COLS
        + [CONF_COL]
        + STRUCT_COLS
    )
    missing_cols = [c for c in required_cols if c not in pool.columns]
    if missing_cols:
        raise ValueError(f"Training pool missing columns: {missing_cols}")

    splits = np.load(split_path)
    train_idx, val_idx = get_indices(splits, args.protocol)

    # ------------------------------------------------------------------------
    # Frozen D2Deep.
    # ------------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d2deep_model = OriginalD2Deep().to(device)
    d2_ckpt = torch.load(d2deep_ckpt, map_location=device)
    d2deep_model.load_state_dict(d2_ckpt["model_state_dict"])

    z_d2deep = infer_d2deep_logits(d2deep_model, X_d2deep, device)
    p_d2deep = sigmoid_np(z_d2deep)

    d2deep_reconstruction_max_error = None
    if d2deep_val_csv.exists():
        dv = pd.read_csv(d2deep_val_csv)
        idx = pd.to_numeric(
            dv["training_row_index"], errors="raise"
        ).to_numpy(np.int64)
        stored = pd.to_numeric(
            dv["probability"], errors="raise"
        ).to_numpy(float)
        d2deep_reconstruction_max_error = float(
            np.max(np.abs(p_d2deep[idx] - stored))
        )
        if d2deep_reconstruction_max_error > 2e-5:
            raise AssertionError(
                "Frozen D2Deep reconstruction mismatch: "
                f"{d2deep_reconstruction_max_error:.8g}"
            )

    # ------------------------------------------------------------------------
    # Frozen Stable PhysChem.
    # ------------------------------------------------------------------------
    X_phys_raw = (
        pool[PHYS_COLS]
        .apply(pd.to_numeric, errors="raise")
        .to_numpy(np.float64)
    )
    phys_scaler = StandardScaler().fit(X_phys_raw[train_idx])
    X_phys = phys_scaler.transform(X_phys_raw).astype(np.float64)

    w_phys, b_phys = extract_physchem_linear_state(phys_ckpt)
    r_phys = X_phys @ w_phys + b_phys

    phys_reconstruction_max_error = None
    if phys_val_csv.exists():
        pv = pd.read_csv(phys_val_csv)
        idx = pd.to_numeric(
            pv["training_row_index"], errors="raise"
        ).to_numpy(np.int64)
        stored_raw = pd.to_numeric(
            pv["raw_delta"], errors="raise"
        ).to_numpy(float)
        phys_reconstruction_max_error = float(
            np.max(np.abs(r_phys[idx] - stored_raw))
        )
        if phys_reconstruction_max_error > 2e-5:
            raise AssertionError(
                "Frozen PhysChem reconstruction mismatch: "
                f"{phys_reconstruction_max_error:.8g}"
            )

    z_biophys = z_d2deep + args.strength * np.tanh(r_phys)
    p_biophys = sigmoid_np(z_biophys)

    # ------------------------------------------------------------------------
    # Frozen Local Evolution conditioner.
    # ------------------------------------------------------------------------
    X_evo, evo_available, evo_raw, local_conf = (
        build_evolution_features_from_saved_preprocessing(
            pool, evol_prep
        )
    )

    evol_model = EvolutionConditioner().to(device)
    evol_ckpt_obj = torch.load(evol_ckpt, map_location=device)
    evol_model.load_state_dict(evol_ckpt_obj["model_state_dict"])
    evol_model.eval()

    with torch.no_grad():
        xe = torch.from_numpy(X_evo).to(device)
        ae = torch.from_numpy(
            evo_available.reshape(-1, 1).astype(np.float32)
        ).to(device)
        r_evo = (
            evol_model(xe, ae)
            .squeeze(1)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    z_prev = (
        z_d2deep
        + args.strength * np.tanh(r_phys + r_evo)
    )
    p_prev = sigmoid_np(z_prev)

    # Exact sanity check against Stage 27B predictions.
    ev = pd.read_csv(evol_val_csv)
    idx = pd.to_numeric(
        ev["training_row_index"], errors="raise"
    ).to_numpy(np.int64)
    stored_prev = pd.to_numeric(
        ev["BioPhys_LocalEvolution_probability"],
        errors="raise",
    ).to_numpy(float)

    evolution_reconstruction_max_error = float(
        np.max(np.abs(p_prev[idx] - stored_prev))
    )
    if evolution_reconstruction_max_error > 2e-5:
        raise AssertionError(
            "Frozen Local Evolution reconstruction mismatch: "
            f"{evolution_reconstruction_max_error:.8g}"
        )

    # ------------------------------------------------------------------------
    # Structural context preprocessing.
    # ------------------------------------------------------------------------
    struct_raw = (
        pool[STRUCT_COLS]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(np.float64)
    )

    struct_available = np.isfinite(struct_raw).all(axis=1).astype(np.float32)
    X_struct = struct_raw.copy()

    prep = {
        "columns": STRUCT_COLS,
        "feature_order": STRUCT_FEATURE_NAMES,
        "fit_protocol": args.protocol,
        "split_seed": int(args.split_seed),
        "train_rows": int(len(train_idx)),
        "val_rows": int(len(val_idx)),
        "available_total": int(struct_available.sum()),
        "available_train": int(struct_available[train_idx].sum()),
        "available_val": int(struct_available[val_idx].sum()),
        "fields": {},
        "missing_policy": (
            "training-only median imputation for numerical stability; "
            "structural residual is hard-masked to zero unless BOTH "
            "burial_weight and plddt are observed"
        ),
    }

    for j, col in enumerate(STRUCT_COLS):
        observed = struct_raw[train_idx, j]
        observed = observed[np.isfinite(observed)]
        if len(observed) == 0:
            raise ValueError(f"No observed training values for {col}.")

        median = float(np.median(observed))
        mean = float(np.mean(observed))
        std = float(np.std(observed))
        if not np.isfinite(std) or std < 1e-12:
            std = 1.0

        miss = ~np.isfinite(X_struct[:, j])
        X_struct[miss, j] = median
        X_struct[:, j] = (X_struct[:, j] - mean) / std

        prep["fields"][col] = {
            "training_observed_n": int(len(observed)),
            "median_for_missing": median,
            "mean": mean,
            "std": std,
            "raw_min_training": float(np.min(observed)),
            "raw_max_training": float(np.max(observed)),
        }

    X_struct = X_struct.astype(np.float32)

    (out_dir / "structure_preprocessing.json").write_text(
        json.dumps(prep, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------------
    # Train ONLY 3 structure parameters.
    # ------------------------------------------------------------------------
    model = StructureConditioner().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.0,
    )
    criterion = nn.BCEWithLogitsLoss()

    xtr = torch.from_numpy(X_struct[train_idx]).to(device)
    atr = torch.from_numpy(
        struct_available[train_idx].reshape(-1, 1).astype(np.float32)
    ).to(device)
    ytr = torch.from_numpy(
        y[train_idx].reshape(-1, 1).astype(np.float32)
    ).to(device)

    xva = torch.from_numpy(X_struct[val_idx]).to(device)
    ava = torch.from_numpy(
        struct_available[val_idx].reshape(-1, 1).astype(np.float32)
    ).to(device)
    yva = torch.from_numpy(
        y[val_idx].reshape(-1, 1).astype(np.float32)
    ).to(device)

    z_d2_tr = torch.from_numpy(
        z_d2deep[train_idx].reshape(-1, 1).astype(np.float32)
    ).to(device)
    r_bio_tr = torch.from_numpy(
        (r_phys[train_idx] + r_evo[train_idx])
        .reshape(-1, 1)
        .astype(np.float32)
    ).to(device)

    z_d2_va = torch.from_numpy(
        z_d2deep[val_idx].reshape(-1, 1).astype(np.float32)
    ).to(device)
    r_bio_va = torch.from_numpy(
        (r_phys[val_idx] + r_evo[val_idx])
        .reshape(-1, 1)
        .astype(np.float32)
    ).to(device)

    baseline_val_loss = bce_from_logits_numpy(
        y[val_idx], z_prev[val_idx]
    )

    best_val_loss = baseline_val_loss
    best_epoch = 0
    epochs_without_improvement = 0
    best_state = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
    }

    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        r_struct_tr = model(xtr, atr)
        z_final_tr = (
            z_d2_tr
            + args.strength
            * torch.tanh(r_bio_tr + r_struct_tr)
        )
        train_loss = criterion(z_final_tr, ytr)
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            r_struct_va = model(xva, ava)
            z_final_va = (
                z_d2_va
                + args.strength
                * torch.tanh(r_bio_va + r_struct_va)
            )
            val_loss = float(
                criterion(z_final_va, yva).detach().cpu().item()
            )
            pva = (
                torch.sigmoid(z_final_va)
                .squeeze(1)
                .detach()
                .cpu()
                .numpy()
            )

        vm = metrics(y[val_idx], pva)

        history.append({
            "epoch": epoch,
            "train_loss": float(train_loss.detach().cpu().item()),
            "val_loss": val_loss,
            "val_roc_auc": vm["roc_auc"],
            "val_pr_auc": vm["pr_auc"],
            "val_f1": vm["f1"],
            "val_mcc": vm["mcc"],
            "weight_norm": float(
                model.linear.weight.detach().norm().cpu().item()
            ),
            "bias": float(
                model.linear.bias.detach().cpu().item()
            ),
        })

        if val_loss < best_val_loss - 1e-8:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if (
            epoch == 1
            or epoch % 25 == 0
            or epochs_without_improvement >= args.patience
        ):
            print(
                f"Epoch {epoch:03d} | "
                f"train loss {float(train_loss):.6f} | "
                f"val loss {val_loss:.6f} | "
                f"AUC {vm['roc_auc']:.4f} | "
                f"AUPRC {vm['pr_auc']:.4f} | "
                f"F1 {vm['f1']:.4f} | "
                f"MCC {vm['mcc']:.4f}"
            )

        if epochs_without_improvement >= args.patience:
            break

    pd.DataFrame(history).to_csv(
        out_dir / "history.csv",
        index=False,
    )

    model.load_state_dict(best_state)
    torch.save(
        {
            "epoch": int(best_epoch),
            "model_state_dict": best_state,
            "protocol": args.protocol,
            "split_seed": int(args.split_seed),
            "model_seed": int(args.model_seed),
            "strength": float(args.strength),
            "feature_order": STRUCT_FEATURE_NAMES,
            "baseline": "Frozen BioPhys + Local Evolution",
        },
        out_dir / "best_structure_conditioner.pt",
    )

    # ------------------------------------------------------------------------
    # Final inference.
    # ------------------------------------------------------------------------
    model.eval()
    with torch.no_grad():
        xs = torch.from_numpy(X_struct).to(device)
        avs = torch.from_numpy(
            struct_available.reshape(-1, 1).astype(np.float32)
        ).to(device)

        r_struct = (
            model(xs, avs)
            .squeeze(1)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    z_new = (
        z_d2deep
        + args.strength
        * np.tanh(r_phys + r_evo + r_struct)
    )
    p_new = sigmoid_np(z_new)

    m_d2d = metrics(y[val_idx], p_d2deep[val_idx])
    m_phys = metrics(y[val_idx], p_biophys[val_idx])
    m_evo = metrics(y[val_idx], p_prev[val_idx])
    m_new = metrics(y[val_idx], p_new[val_idx])

    metric_order = [
        "roc_auc",
        "pr_auc",
        "f1",
        "mcc",
        "accuracy",
        "precision",
        "recall",
        "specificity",
    ]

    rows = []
    for metric in metric_order:
        rows.append({
            "metric": metric,
            "D2Deep": m_d2d[metric],
            "BioPhys-D2Deep": m_phys[metric],
            "BioPhys+LocalEvolution": m_evo[metric],
            "BioPhys+LocalEvolution+Structure": m_new[metric],
            "delta_vs_Evolution": m_new[metric] - m_evo[metric],
            "delta_vs_D2Deep": m_new[metric] - m_d2d[metric],
        })

    comparison = pd.DataFrame(rows)
    comparison.to_csv(
        out_dir / "comparison.csv",
        index=False,
    )

    w = model.linear.weight.detach().cpu().numpy().reshape(-1)
    b = float(model.linear.bias.detach().cpu().numpy().reshape(-1)[0])

    coef = pd.DataFrame({
        "feature": STRUCT_FEATURE_NAMES,
        "coefficient": w,
        "abs_coefficient": np.abs(w),
    })
    coef.to_csv(
        out_dir / "structure_coefficients.csv",
        index=False,
    )

    vp = pd.DataFrame({
        "training_row_index": val_idx,
        "d2deep_row_id": row_ids[val_idx],
        "label": y[val_idx],
        "structure_available": struct_available[val_idx].astype(int),
        "burial_weight": struct_raw[val_idx, 0],
        "plddt": struct_raw[val_idx, 1],
        "D2Deep_probability": p_d2deep[val_idx],
        "BioPhys_probability": p_biophys[val_idx],
        "BioPhys_LocalEvolution_probability": p_prev[val_idx],
        "BioPhys_LocalEvolution_Structure_probability": p_new[val_idx],
        "physchem_raw_direction": r_phys[val_idx],
        "evolution_raw_direction": r_evo[val_idx],
        "structure_raw_direction": r_struct[val_idx],
        "delta_probability_vs_Evolution": (
            p_new[val_idx] - p_prev[val_idx]
        ),
    })
    vp.to_csv(
        out_dir / "validation_predictions.csv",
        index=False,
    )

    result = {
        "experiment": (
            "Frozen BioPhys + Local Evolution "
            "+ ProteoCast Structure Conditioner"
        ),
        "protocol": args.protocol,
        "split_seed": int(args.split_seed),
        "model_seed": int(args.model_seed),
        "strength": float(args.strength),
        "new_trainable_parameters": 3,
        "best_epoch": int(best_epoch),
        "baseline_epoch0_val_loss": float(baseline_val_loss),
        "best_val_loss": float(best_val_loss),
        "structure_available_total": int(struct_available.sum()),
        "structure_available_train": int(
            struct_available[train_idx].sum()
        ),
        "structure_available_val": int(
            struct_available[val_idx].sum()
        ),
        "sanity_checks": {
            "d2deep_reconstruction_max_error":
                d2deep_reconstruction_max_error,
            "physchem_reconstruction_max_error":
                phys_reconstruction_max_error,
            "evolution_reconstruction_max_error":
                evolution_reconstruction_max_error,
        },
        "D2Deep": m_d2d,
        "BioPhys-D2Deep": m_phys,
        "BioPhys+LocalEvolution": m_evo,
        "BioPhys+LocalEvolution+Structure": m_new,
        "structure_bias": b,
    }

    (out_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print()
    print("=" * 128)
    print("STAGE 28A — STRUCTURE CONDITIONING RESULT")
    print("=" * 128)
    print(f"Protocol:                         {args.protocol}")
    print(f"Split seed / model seed:          {args.split_seed} / {args.model_seed}")
    print(f"Frozen correction strength:       {args.strength}")
    print(f"Structure available train:        {int(struct_available[train_idx].sum())}/{len(train_idx)}")
    print(f"Structure available val:          {int(struct_available[val_idx].sum())}/{len(val_idx)}")
    print("New trainable parameters:         3")
    print(f"Best epoch:                       {best_epoch}")
    print(f"Epoch-0 previous-model val loss:  {baseline_val_loss:.6f}")
    print(f"Best val loss:                    {best_val_loss:.6f}")
    print()

    print("PERFORMANCE")
    print("-" * 128)
    print(comparison.to_string(index=False))
    print()

    print("LEARNED STRUCTURE COEFFICIENTS")
    print("-" * 128)
    print(coef.to_string(index=False))
    print(f"bias: {b:+.6f}")
    print()

    print("SANITY CHECKS")
    print("-" * 128)
    print(f"D2Deep reconstruction max error : {d2deep_reconstruction_max_error}")
    print(f"PhysChem reconstruction max error: {phys_reconstruction_max_error}")
    print(f"Evolution reconstruction max error: {evolution_reconstruction_max_error}")
    print()

    print("Outputs:")
    for p in sorted(out_dir.iterdir()):
        print(" ", p)
    print("=" * 128)


if __name__ == "__main__":
    main()
