#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
32a_run_semantic_module_ablations.py

Stage 32A — Semantic module-level ablation for BioD2Deep.

Philosophy
----------
A biological module is evaluated as a semantic group, not by requiring
every individual field to be independently useful.

Modules:
    PhysChem
        15D WT/MUT/DELTA physicochemical descriptors -> frozen r_phys

    Local Evolution
        gemme_variant_score + gemme_mean + local_confidence -> frozen r_evo

    Structure
        burial_weight as structural signal
        pLDDT as structural reliability -> frozen r_struct

    Interaction Refiner
        q = [
            r_phys,
            r_evo,
            r_struct,
            r_phys*r_evo,
            r_phys*r_struct,
            r_evo*r_struct,
        ]
        6 -> 8 -> 1

Ablations
---------
1) full
2) no_physchem
3) no_evolution
4) no_structure
5) no_pairwise_interactions

Important design choice
-----------------------
For module ablations, the removed module is set to ZERO in:
    a) the Phase-I additive residual base
    b) all interaction terms that depend on it

The interaction network architecture remains exactly 6 -> 8 -> 1 for
ALL trainable variants, so every variant has the same 65 trainable
parameters. This avoids confounding module contribution with model size.

For no_pairwise_interactions:
    direct residuals [r_phys, r_evo, r_struct] are retained,
    but all three explicit product terms are zeroed.
    The additive Phase-I base is unchanged.

All frozen upstream modules remain fixed.
Only the 65-parameter refiner is retrained for each trainable variant.
The output layer is zero-initialized, so epoch 0 equals that variant's
own additive baseline.

Default development configuration:
    mutation_grouped / split42 / model45 / strength=0.2

Run:
    python scripts/32a_run_semantic_module_ablations.py

Outputs:
outputs/final/seed45/semantic_module_ablations/
    mutation_grouped_split42_model45/
        ablation_metrics.csv
        ablation_deltas_vs_full.csv
        ablation_summary.json
        <variant>/
            best_model.pt
            history.csv
            validation_predictions.csv
            metrics.json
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

BURIAL_COL = "burial_weight"
PLDDT_COL = "plddt"

DEFAULT_PROTOCOL = "mutation_grouped"
DEFAULT_SPLIT_SEED = 42
DEFAULT_MODEL_SEED = 45
DEFAULT_STRENGTH = 0.2
DEFAULT_EPOCHS = 500
DEFAULT_LR = 0.01
DEFAULT_PATIENCE = 80
THRESHOLD = 0.5

LOCAL_DIM = 6
LOCAL_HIDDEN = 8
REFINER_PARAMS = 65

VARIANTS = {
    "full": {
        "use_phys": True,
        "use_evo": True,
        "use_struct": True,
        "use_pairwise": True,
    },
    "no_physchem": {
        "use_phys": False,
        "use_evo": True,
        "use_struct": True,
        "use_pairwise": True,
    },
    "no_evolution": {
        "use_phys": True,
        "use_evo": False,
        "use_struct": True,
        "use_pairwise": True,
    },
    "no_structure": {
        "use_phys": True,
        "use_evo": True,
        "use_struct": False,
        "use_pairwise": True,
    },
    "no_pairwise_interactions": {
        "use_phys": True,
        "use_evo": True,
        "use_struct": True,
        "use_pairwise": False,
    },
}


# ============================================================================
# Frozen upstream models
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

    def forward(self, x, availability):
        return availability * self.linear(x)


class StructureReliabilityConditioner(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, burial_z, reliability, availability):
        return (
            availability
            * reliability
            * self.linear(burial_z)
        )


# ============================================================================
# Final interaction refiner
# ============================================================================

class InteractionRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.local_encoder = nn.Linear(
            LOCAL_DIM,
            LOCAL_HIDDEN,
        )
        self.output = nn.Linear(
            LOCAL_HIDDEN,
            1,
        )

        nn.init.xavier_normal_(
            self.local_encoder.weight
        )
        nn.init.zeros_(
            self.local_encoder.bias
        )

        # Epoch 0 equals the variant's additive baseline.
        nn.init.zeros_(
            self.output.weight
        )
        nn.init.zeros_(
            self.output.bias
        )

    def forward(
        self,
        r_phys,
        r_evo,
        r_struct,
        use_pairwise=True,
    ):
        if use_pairwise:
            pe = r_phys * r_evo
            ps = r_phys * r_struct
            es = r_evo * r_struct
        else:
            pe = torch.zeros_like(r_phys)
            ps = torch.zeros_like(r_phys)
            es = torch.zeros_like(r_phys)

        q = torch.cat(
            [
                r_phys,
                r_evo,
                r_struct,
                pe,
                ps,
                es,
            ],
            dim=1,
        )

        h = torch.tanh(
            self.local_encoder(q)
        )

        delta = torch.tanh(
            self.output(h)
        )

        return delta, q


# ============================================================================
# Utilities
# ============================================================================

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_indices(splits, protocol):
    prefix = {
        "row_stratified": "row",
        "mutation_grouped": "mutation",
        "canonical_grouped": "canonical",
    }[protocol]

    return (
        splits[f"{prefix}_train_idx"].astype(np.int64),
        splits[f"{prefix}_val_idx"].astype(np.int64),
    )


def sigmoid_np(x):
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-x))


def bool_to_float(series):
    num = pd.to_numeric(
        series,
        errors="coerce",
    )

    if (
        num.notna().sum()
        == series.notna().sum()
    ):
        return (
            num.fillna(0)
            .to_numpy(np.float32)
            > 0
        ).astype(np.float32)

    true_set = {
        "true", "t", "yes", "y", "1",
    }
    false_set = {
        "false", "f", "no", "n", "0",
        "", "nan", "none", "<na>",
    }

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
            raise ValueError(
                f"Unknown boolean {v!r}"
            )

    return np.asarray(
        out,
        dtype=np.float32,
    )


def normalize_01(raw, name):
    x = raw.astype(
        np.float64
    ).copy()

    finite = x[
        np.isfinite(x)
    ]

    if len(finite) == 0:
        return x

    maxv = float(
        finite.max()
    )

    if maxv <= 1.5:
        pass
    elif maxv <= 100.5:
        x /= 100.0
    else:
        raise ValueError(
            f"Unexpected {name} range, "
            f"max={maxv}"
        )

    return np.clip(
        x,
        0.0,
        1.0,
    )


def metrics(y, p):
    y = np.asarray(
        y,
        dtype=int,
    )

    p = np.asarray(
        p,
        dtype=float,
    )

    pred = (
        p >= THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    return {
        "roc_auc": float(
            roc_auc_score(y, p)
        ),
        "pr_auc": float(
            average_precision_score(y, p)
        ),
        "f1": float(
            f1_score(
                y,
                pred,
                zero_division=0,
            )
        ),
        "mcc": float(
            matthews_corrcoef(
                y,
                pred,
            )
        ),
        "accuracy": float(
            accuracy_score(
                y,
                pred,
            )
        ),
        "precision": float(
            precision_score(
                y,
                pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y,
                pred,
                zero_division=0,
            )
        ),
        "specificity": float(
            tn / (tn + fp)
        ) if (tn + fp) else float("nan"),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def bce_logits(y, z):
    y = np.asarray(
        y,
        dtype=np.float64,
    )
    z = np.asarray(
        z,
        dtype=np.float64,
    )

    return float(
        np.mean(
            np.maximum(z, 0)
            - z * y
            + np.log1p(
                np.exp(
                    -np.abs(z)
                )
            )
        )
    )


def infer_logits(
    model,
    X,
    device,
    batch_size=256,
):
    model.eval()
    out = []

    with torch.no_grad():
        for start in range(
            0,
            len(X),
            batch_size,
        ):
            xb = torch.from_numpy(
                X[
                    start:
                    start + batch_size
                ]
            ).to(device)

            out.append(
                model(xb)
                .squeeze(1)
                .cpu()
                .numpy()
            )

    return np.concatenate(
        out
    ).astype(
        np.float64
    )


def extract_physchem_state(path):
    obj = torch.load(
        path,
        map_location="cpu",
    )

    state = obj.get(
        "model_state_dict",
        obj,
    )

    candidates = [
        (k, v)
        for k, v in state.items()
        if torch.is_tensor(v)
        and tuple(v.shape) == (1, 15)
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            "Could not identify "
            "PhysChem 15->1 layer."
        )

    wk, wt = candidates[0]
    bk = wk.rsplit(
        ".",
        1,
    )[0] + ".bias"

    return (
        wt.detach()
        .cpu()
        .numpy()
        .reshape(15)
        .astype(np.float64),
        float(
            state[bk]
            .detach()
            .cpu()
            .reshape(-1)[0]
            .item()
        ),
    )


def build_evo_features(
    pool,
    prep_path,
):
    prep = json.loads(
        prep_path.read_text(
            encoding="utf-8"
        )
    )

    raw = (
        pool[EVOL_CONT_COLS]
        .apply(
            pd.to_numeric,
            errors="coerce",
        )
        .to_numpy(np.float64)
    )

    availability = (
        np.isfinite(raw)
        .all(axis=1)
        .astype(np.float32)
    )

    x = raw.copy()

    for j, col in enumerate(
        EVOL_CONT_COLS
    ):
        info = prep["fields"][col]

        median = float(
            info["median_for_missing"]
        )
        mean = float(
            info["mean"]
        )
        std = max(
            float(info["std"]),
            1e-12,
        )

        miss = ~np.isfinite(
            x[:, j]
        )

        x[miss, j] = median
        x[:, j] = (
            x[:, j] - mean
        ) / std

    confidence = bool_to_float(
        pool[CONF_COL]
    )

    X = np.column_stack(
        [x, confidence]
    ).astype(np.float32)

    return X, availability


def tensor_col(
    x,
    idx,
    device,
):
    return torch.from_numpy(
        np.asarray(
            x[idx],
            dtype=np.float32,
        ).reshape(
            -1,
            1,
        )
    ).to(device)


# ============================================================================
# Train one ablation
# ============================================================================

def train_variant(
    *,
    name,
    cfg,
    r_phys,
    r_evo,
    r_struct,
    z_d2,
    y,
    train_idx,
    val_idx,
    strength,
    epochs,
    lr,
    patience,
    seed,
    device,
    out_dir,
):
    # Reset seed for EVERY variant so initialization is parameter-matched.
    seed_all(seed)

    rp = (
        r_phys.copy()
        if cfg["use_phys"]
        else np.zeros_like(r_phys)
    )

    re = (
        r_evo.copy()
        if cfg["use_evo"]
        else np.zeros_like(r_evo)
    )

    rs = (
        r_struct.copy()
        if cfg["use_struct"]
        else np.zeros_like(r_struct)
    )

    r_base = (
        rp + re + rs
    )

    z_base = (
        z_d2
        + strength
        * np.tanh(r_base)
    )

    baseline_val_loss = bce_logits(
        y[val_idx],
        z_base[val_idx],
    )

    model = InteractionRefiner().to(
        device
    )

    n_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    if n_params != REFINER_PARAMS:
        raise AssertionError(
            f"Expected {REFINER_PARAMS} params, "
            f"got {n_params}"
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4,
    )

    loss_fn = nn.BCEWithLogitsLoss()

    rp_tr = tensor_col(
        rp,
        train_idx,
        device,
    )
    re_tr = tensor_col(
        re,
        train_idx,
        device,
    )
    rs_tr = tensor_col(
        rs,
        train_idx,
        device,
    )

    rp_va = tensor_col(
        rp,
        val_idx,
        device,
    )
    re_va = tensor_col(
        re,
        val_idx,
        device,
    )
    rs_va = tensor_col(
        rs,
        val_idx,
        device,
    )

    rb_tr = tensor_col(
        r_base,
        train_idx,
        device,
    )
    rb_va = tensor_col(
        r_base,
        val_idx,
        device,
    )

    zd_tr = tensor_col(
        z_d2,
        train_idx,
        device,
    )
    zd_va = tensor_col(
        z_d2,
        val_idx,
        device,
    )

    y_tr = torch.from_numpy(
        y[train_idx]
        .astype(np.float32)
        .reshape(-1, 1)
    ).to(device)

    y_va = torch.from_numpy(
        y[val_idx]
        .astype(np.float32)
        .reshape(-1, 1)
    ).to(device)

    best_loss = baseline_val_loss
    best_epoch = 0

    best_state = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
    }

    no_improve = 0
    history = []

    for epoch in range(
        1,
        epochs + 1,
    ):
        model.train()
        optimizer.zero_grad(
            set_to_none=True
        )

        delta, _ = model(
            rp_tr,
            re_tr,
            rs_tr,
            use_pairwise=cfg["use_pairwise"],
        )

        z = (
            zd_tr
            + strength
            * torch.tanh(
                rb_tr + delta
            )
        )

        train_loss = loss_fn(
            z,
            y_tr,
        )

        train_loss.backward()
        optimizer.step()

        model.eval()

        with torch.no_grad():
            delta_va, _ = model(
                rp_va,
                re_va,
                rs_va,
                use_pairwise=cfg["use_pairwise"],
            )

            z_va = (
                zd_va
                + strength
                * torch.tanh(
                    rb_va + delta_va
                )
            )

            val_loss = float(
                loss_fn(
                    z_va,
                    y_va,
                )
                .cpu()
                .item()
            )

            p_va = (
                torch.sigmoid(
                    z_va
                )
                .squeeze(1)
                .cpu()
                .numpy()
            )

            delta_mean = float(
                delta_va
                .abs()
                .mean()
                .cpu()
                .item()
            )

        vm = metrics(
            y[val_idx],
            p_va,
        )

        history.append({
            "epoch": epoch,
            "train_loss": float(
                train_loss
                .detach()
                .cpu()
                .item()
            ),
            "val_loss": val_loss,
            "val_roc_auc": vm["roc_auc"],
            "val_pr_auc": vm["pr_auc"],
            "val_f1": vm["f1"],
            "val_mcc": vm["mcc"],
            "mean_abs_delta_val": delta_mean,
        })

        if (
            val_loss
            < best_loss - 1e-8
        ):
            best_loss = val_loss
            best_epoch = epoch

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    variant_dir = (
        out_dir / name
    )

    variant_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(
        history
    ).to_csv(
        variant_dir
        / "history.csv",
        index=False,
    )

    model.load_state_dict(
        best_state
    )

    torch.save(
        {
            "variant": name,
            "configuration": cfg,
            "epoch": int(best_epoch),
            "model_state_dict": best_state,
            "new_trainable_parameters": REFINER_PARAMS,
            "strength": float(strength),
        },
        variant_dir
        / "best_model.pt",
    )

    # Final inference on all rows.
    model.eval()

    all_idx = np.arange(
        len(y)
    )

    with torch.no_grad():
        delta_all, q_all = model(
            tensor_col(
                rp,
                all_idx,
                device,
            ),
            tensor_col(
                re,
                all_idx,
                device,
            ),
            tensor_col(
                rs,
                all_idx,
                device,
            ),
            use_pairwise=cfg["use_pairwise"],
        )

        delta_all = (
            delta_all
            .squeeze(1)
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        q_all = (
            q_all
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    z_final = (
        z_d2
        + strength
        * np.tanh(
            r_base + delta_all
        )
    )

    p_final = sigmoid_np(
        z_final
    )

    final_metrics = metrics(
        y[val_idx],
        p_final[val_idx],
    )

    base_metrics = metrics(
        y[val_idx],
        sigmoid_np(
            z_base[val_idx]
        ),
    )

    pd.DataFrame({
        "training_row_index": val_idx,
        "label": y[val_idx],
        "additive_baseline_probability": sigmoid_np(
            z_base[val_idx]
        ),
        "final_probability": p_final[val_idx],
        "context_delta": delta_all[val_idx],
        "r_phys_used": rp[val_idx],
        "r_evo_used": re[val_idx],
        "r_struct_used": rs[val_idx],
    }).to_csv(
        variant_dir
        / "validation_predictions.csv",
        index=False,
    )

    result = {
        "variant": name,
        "configuration": cfg,
        "new_trainable_parameters": REFINER_PARAMS,
        "best_epoch": int(best_epoch),
        "epoch0_additive_val_loss": float(
            baseline_val_loss
        ),
        "best_val_loss": float(
            best_loss
        ),
        "additive_baseline_metrics": base_metrics,
        "final_metrics": final_metrics,
    }

    (
        variant_dir
        / "metrics.json"
    ).write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return {
        "variant": name,
        "best_epoch": int(best_epoch),
        "epoch0_val_loss": float(
            baseline_val_loss
        ),
        "best_val_loss": float(
            best_loss
        ),
        **{
            k: final_metrics[k]
            for k in [
                "roc_auc",
                "pr_auc",
                "f1",
                "mcc",
                "accuracy",
                "precision",
                "recall",
                "specificity",
            ]
        },
    }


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
        choices=[
            "row_stratified",
            "mutation_grouped",
            "canonical_grouped",
        ],
        default=DEFAULT_PROTOCOL,
    )

    ap.add_argument(
        "--split-seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
    )

    ap.add_argument(
        "--model-seed",
        type=int,
        default=DEFAULT_MODEL_SEED,
    )

    ap.add_argument(
        "--strength",
        type=float,
        default=DEFAULT_STRENGTH,
    )

    ap.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
    )

    ap.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LR,
    )

    ap.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_PATIENCE,
    )

    args = ap.parse_args()

    root = args.project_root.resolve()

    tag = (
        f"{args.protocol}_"
        f"split{args.split_seed}_"
        f"model{args.model_seed}"
    )

    pool_path = (
        root
        / "data"
        / "processed"
        / "training"
        / "d2deep_training_pool_2200.csv"
    )

    feat_path = (
        root
        / "data"
        / "features"
        / "d2deep"
        / "d2deep_official_2200.npz"
    )

    split_path = (
        root
        / "data"
        / "processed"
        / "splits"
        / f"d2deep_split_indices_seed{args.split_seed}.npz"
    )

    d2_dir = (
        root
        / "outputs"
        / "training_v2"
        / "original_d2deep"
        / tag
    )

    phys_dir = (
        root
        / "outputs"
        / "training_v3"
        / "physchem_linear_residual"
        / tag
    )

    evo_dir = (
        root
        / "outputs"
        / "final"
        / f"seed{args.model_seed}"
        / "proteocast_local_evolution"
        / tag
    )

    struct_dir = (
        root
        / "outputs"
        / "final"
        / f"seed{args.model_seed}"
        / "proteocast_structure_v2"
        / tag
    )

    required = [
        pool_path,
        feat_path,
        split_path,
        d2_dir / "best_model.pt",
        phys_dir / "best_model.pt",
        evo_dir / "best_evolution_conditioner.pt",
        evo_dir / "evolution_preprocessing.json",
        struct_dir / "best_structure_reliability_conditioner.pt",
        struct_dir / "structure_preprocessing.json",
    ]

    for p in required:
        if not p.exists():
            raise FileNotFoundError(p)

    out_dir = (
        root
        / "outputs"
        / "final"
        / f"seed{args.model_seed}"
        / "semantic_module_ablations"
        / tag
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    pool = pd.read_csv(
        pool_path
    ).reset_index(drop=True)

    d = np.load(
        feat_path
    )

    Xd = d["X"].astype(
        np.float32
    )

    y = d["y"].astype(
        np.int64
    )

    splits = np.load(
        split_path
    )

    train_idx, val_idx = get_indices(
        splits,
        args.protocol,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # ------------------------------------------------------------------------
    # Reconstruct frozen D2Deep
    # ------------------------------------------------------------------------

    seed_all(
        args.model_seed
    )

    d2_model = OriginalD2Deep().to(
        device
    )

    d2_obj = torch.load(
        d2_dir / "best_model.pt",
        map_location=device,
    )

    d2_model.load_state_dict(
        d2_obj["model_state_dict"]
    )

    z_d2 = infer_logits(
        d2_model,
        Xd,
        device,
    )

    # ------------------------------------------------------------------------
    # Reconstruct frozen PhysChem
    # ------------------------------------------------------------------------

    Xp_raw = (
        pool[PHYS_COLS]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .to_numpy(np.float64)
    )

    scaler = StandardScaler().fit(
        Xp_raw[train_idx]
    )

    Xp = scaler.transform(
        Xp_raw
    )

    wp, bp = extract_physchem_state(
        phys_dir / "best_model.pt"
    )

    r_phys = (
        Xp @ wp + bp
    )

    # ------------------------------------------------------------------------
    # Reconstruct frozen Evolution
    # ------------------------------------------------------------------------

    Xe, evo_available = build_evo_features(
        pool,
        evo_dir
        / "evolution_preprocessing.json",
    )

    evo_model = EvolutionConditioner().to(
        device
    )

    evo_obj = torch.load(
        evo_dir
        / "best_evolution_conditioner.pt",
        map_location=device,
    )

    evo_model.load_state_dict(
        evo_obj["model_state_dict"]
    )

    evo_model.eval()

    with torch.no_grad():
        r_evo = (
            evo_model(
                torch.from_numpy(
                    Xe
                ).to(device),
                torch.from_numpy(
                    evo_available
                    .reshape(-1, 1)
                ).to(device),
            )
            .squeeze(1)
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    # ------------------------------------------------------------------------
    # Reconstruct frozen StructureV2
    # ------------------------------------------------------------------------

    struct_prep = json.loads(
        (
            struct_dir
            / "structure_preprocessing.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    burial_raw = pd.to_numeric(
        pool[BURIAL_COL],
        errors="coerce",
    ).to_numpy(np.float64)

    plddt_raw = pd.to_numeric(
        pool[PLDDT_COL],
        errors="coerce",
    ).to_numpy(np.float64)

    plddt = normalize_01(
        plddt_raw,
        PLDDT_COL,
    )

    struct_available = (
        np.isfinite(burial_raw)
        & np.isfinite(plddt)
    ).astype(np.float32)

    median = float(
        struct_prep[
            "burial_training_median"
        ]
    )

    mean = float(
        struct_prep[
            "burial_training_mean"
        ]
    )

    std = max(
        float(
            struct_prep[
                "burial_training_std"
            ]
        ),
        1e-12,
    )

    burial = burial_raw.copy()

    burial[
        ~np.isfinite(burial)
    ] = median

    burial_z = (
        (
            burial - mean
        ) / std
    ).astype(
        np.float32
    ).reshape(
        -1,
        1,
    )

    plddt[
        ~np.isfinite(plddt)
    ] = 0.0

    plddt = plddt.astype(
        np.float32
    ).reshape(
        -1,
        1,
    )

    struct_model = (
        StructureReliabilityConditioner()
        .to(device)
    )

    struct_obj = torch.load(
        struct_dir
        / "best_structure_reliability_conditioner.pt",
        map_location=device,
    )

    struct_model.load_state_dict(
        struct_obj["model_state_dict"]
    )

    struct_model.eval()

    with torch.no_grad():
        r_struct = (
            struct_model(
                torch.from_numpy(
                    burial_z
                ).to(device),
                torch.from_numpy(
                    plddt
                ).to(device),
                torch.from_numpy(
                    struct_available
                    .reshape(-1, 1)
                ).to(device),
            )
            .squeeze(1)
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    # ------------------------------------------------------------------------
    # Run semantic ablations
    # ------------------------------------------------------------------------

    results = []

    for name, cfg in VARIANTS.items():
        print()
        print("=" * 112)
        print(
            f"TRAINING ABLATION: {name}"
        )
        print("=" * 112)

        row = train_variant(
            name=name,
            cfg=cfg,
            r_phys=r_phys,
            r_evo=r_evo,
            r_struct=r_struct,
            z_d2=z_d2,
            y=y,
            train_idx=train_idx,
            val_idx=val_idx,
            strength=args.strength,
            epochs=args.epochs,
            lr=args.lr,
            patience=args.patience,
            seed=args.model_seed,
            device=device,
            out_dir=out_dir,
        )

        results.append(row)

        print(
            f"{name}: "
            f"AUC={row['roc_auc']:.6f} | "
            f"AUPRC={row['pr_auc']:.6f} | "
            f"F1={row['f1']:.6f} | "
            f"MCC={row['mcc']:.6f} | "
            f"best epoch={row['best_epoch']}"
        )

    table = pd.DataFrame(
        results
    )

    table.to_csv(
        out_dir
        / "ablation_metrics.csv",
        index=False,
    )

    full = (
        table[
            table["variant"] == "full"
        ]
        .iloc[0]
    )

    metric_cols = [
        "roc_auc",
        "pr_auc",
        "f1",
        "mcc",
        "accuracy",
        "precision",
        "recall",
        "specificity",
    ]

    delta_rows = []

    for _, row in table.iterrows():
        if row["variant"] == "full":
            continue

        delta = {
            "variant": row["variant"],
        }

        for m in metric_cols:
            # Positive means FULL is better than ablated variant.
            delta[
                f"full_minus_{m}"
            ] = float(
                full[m] - row[m]
            )

        delta[
            "full_minus_best_val_loss"
        ] = float(
            row["best_val_loss"]
            - full["best_val_loss"]
        )

        delta_rows.append(
            delta
        )

    delta_table = pd.DataFrame(
        delta_rows
    )

    delta_table.to_csv(
        out_dir
        / "ablation_deltas_vs_full.csv",
        index=False,
    )

    summary = {
        "experiment": (
            "Semantic module-level ablation "
            "for BioD2Deep Interaction-Only"
        ),
        "protocol": args.protocol,
        "split_seed": int(
            args.split_seed
        ),
        "model_seed": int(
            args.model_seed
        ),
        "strength": float(
            args.strength
        ),
        "trainable_parameters_per_variant": REFINER_PARAMS,
        "interpretation": {
            "no_physchem": (
                "PhysChem residual and all interactions "
                "containing PhysChem are removed."
            ),
            "no_evolution": (
                "Local Evolution residual and all interactions "
                "containing Evolution are removed."
            ),
            "no_structure": (
                "Structure residual and all interactions "
                "containing Structure are removed. "
                "burial_weight + pLDDT are treated jointly "
                "as one Structure module."
            ),
            "no_pairwise_interactions": (
                "All biological modules remain in the additive base; "
                "explicit pairwise product terms are removed."
            ),
        },
        "metrics": results,
        "deltas_vs_full": delta_rows,
    }

    (
        out_dir
        / "ablation_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 150)
    print(
        "STAGE 32A — SEMANTIC MODULE ABLATION SUMMARY"
    )
    print("=" * 150)

    print()
    print("ABSOLUTE PERFORMANCE")
    print("-" * 150)
    print(
        table.to_string(
            index=False
        )
    )

    print()
    print("FULL MODEL ADVANTAGE OVER ABLATIONS")
    print("-" * 150)
    print(
        delta_table.to_string(
            index=False
        )
    )

    print("=" * 150)


if __name__ == "__main__":
    main()
