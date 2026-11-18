#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
33a_compare_pairwise_fusion_multiseed.py

Stage 33A — Fusion Architecture Freeze Experiment

Question
--------
Does explicitly adding pairwise product terms improve the final
BioD2Deep nonlinear context refiner?

Compare, under the SAME frozen Phase-I biological baseline:

A) Pairwise refiner
   q = [
       r_phys,
       r_evo,
       r_struct,
       r_phys*r_evo,
       r_phys*r_struct,
       r_evo*r_struct,
   ]

B) No-pairwise nonlinear refiner
   q = [
       r_phys,
       r_evo,
       r_struct,
       0,
       0,
       0,
   ]

Both use the SAME network:
    6 -> 8 -> 1
and therefore the SAME 65 trainable parameters.

Scientific purpose
------------------
The frozen upstream biological signals remain fixed at the validated
development configuration:
    backbone model seed = 45
    split seed          = 42
    protocol            = mutation_grouped
    strength            = 0.2

Only the fusion/refiner initialization seed is varied.
This isolates fusion-architecture sensitivity from upstream-module
variation.

Default refiner seeds:
    42, 43, 44, 45, 46

Outputs
-------
outputs/final/seed45/fusion_architecture_multiseed/
    mutation_grouped_split42/
        per_seed_metrics.csv
        aggregate_metrics.csv
        paired_deltas.csv
        win_counts.csv
        architecture_summary.json
        pairwise/refiner_seedXX/...
        no_pairwise/refiner_seedXX/...

Run
---
python scripts/33a_compare_pairwise_fusion_multiseed.py

Optional custom seeds:
python scripts/33a_compare_pairwise_fusion_multiseed.py \
    --refiner-seeds 42 43 44 45 46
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
DEFAULT_UPSTREAM_MODEL_SEED = 45
DEFAULT_REFINER_SEEDS = [42, 43, 44, 45, 46]
DEFAULT_STRENGTH = 0.2
DEFAULT_EPOCHS = 500
DEFAULT_LR = 0.01
DEFAULT_PATIENCE = 80
THRESHOLD = 0.5

LOCAL_DIM = 6
LOCAL_HIDDEN = 8
REFINER_PARAMS = 65

ARCHS = {
    "pairwise": True,
    "no_pairwise": False,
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
        return availability * reliability * self.linear(burial_z)


# ============================================================================
# Fusion refiner
# ============================================================================

class ContextRefiner(nn.Module):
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

        # Exact additive Phase-I baseline at epoch 0.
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
        use_pairwise,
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

        return delta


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

    if num.notna().sum() == series.notna().sum():
        return (
            num.fillna(0)
            .to_numpy(np.float32)
            > 0
        ).astype(np.float32)

    true_set = {"true", "t", "yes", "y", "1"}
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
                f"Unknown boolean value: {v!r}"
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

    mx = float(
        finite.max()
    )

    if mx <= 1.5:
        pass
    elif mx <= 100.5:
        x /= 100.0
    else:
        raise ValueError(
            f"Unexpected {name} range, max={mx}"
        )

    return np.clip(
        x,
        0.0,
        1.0,
    )


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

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
    out = []
    model.eval()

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
    ).astype(np.float64)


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
            "Could not identify PhysChem 15->1 layer."
        )

    wk, wt = candidates[0]
    bk = wk.rsplit(".", 1)[0] + ".bias"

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


def build_evolution_features(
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
        ).reshape(-1, 1)
    ).to(device)


# ============================================================================
# Train one refiner seed
# ============================================================================

def train_one(
    *,
    architecture,
    use_pairwise,
    refiner_seed,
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
    device,
    out_dir,
):
    seed_all(refiner_seed)

    r_base = (
        r_phys
        + r_evo
        + r_struct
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

    model = ContextRefiner().to(
        device
    )

    n_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    if n_params != REFINER_PARAMS:
        raise AssertionError(
            f"Expected {REFINER_PARAMS} params, got {n_params}"
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4,
    )

    loss_fn = nn.BCEWithLogitsLoss()

    rp_tr = tensor_col(
        r_phys,
        train_idx,
        device,
    )
    re_tr = tensor_col(
        r_evo,
        train_idx,
        device,
    )
    rs_tr = tensor_col(
        r_struct,
        train_idx,
        device,
    )

    rp_va = tensor_col(
        r_phys,
        val_idx,
        device,
    )
    re_va = tensor_col(
        r_evo,
        val_idx,
        device,
    )
    rs_va = tensor_col(
        r_struct,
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

        delta = model(
            rp_tr,
            re_tr,
            rs_tr,
            use_pairwise=use_pairwise,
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
            delta_va = model(
                rp_va,
                re_va,
                rs_va,
                use_pairwise=use_pairwise,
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
            "roc_auc": vm["roc_auc"],
            "pr_auc": vm["pr_auc"],
            "f1": vm["f1"],
            "mcc": vm["mcc"],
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

    run_dir = (
        out_dir
        / architecture
        / f"refiner_seed{refiner_seed}"
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(
        history
    ).to_csv(
        run_dir / "history.csv",
        index=False,
    )

    model.load_state_dict(
        best_state
    )

    torch.save(
        {
            "architecture": architecture,
            "use_pairwise": bool(use_pairwise),
            "refiner_seed": int(refiner_seed),
            "best_epoch": int(best_epoch),
            "model_state_dict": best_state,
            "strength": float(strength),
            "new_trainable_parameters": REFINER_PARAMS,
        },
        run_dir / "best_model.pt",
    )

    # final validation inference
    model.eval()

    with torch.no_grad():
        delta_va = model(
            rp_va,
            re_va,
            rs_va,
            use_pairwise=use_pairwise,
        )

        z_va = (
            zd_va
            + strength
            * torch.tanh(
                rb_va + delta_va
            )
        )

        p_va = (
            torch.sigmoid(
                z_va
            )
            .squeeze(1)
            .cpu()
            .numpy()
        )

    vm = metrics(
        y[val_idx],
        p_va,
    )

    pd.DataFrame({
        "training_row_index": val_idx,
        "label": y[val_idx],
        "probability": p_va,
    }).to_csv(
        run_dir
        / "validation_predictions.csv",
        index=False,
    )

    result = {
        "architecture": architecture,
        "refiner_seed": int(refiner_seed),
        "best_epoch": int(best_epoch),
        "epoch0_phaseI_val_loss": float(
            baseline_val_loss
        ),
        "best_val_loss": float(
            best_loss
        ),
        **vm,
    }

    (
        run_dir
        / "metrics.json"
    ).write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return result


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
        "--upstream-model-seed",
        type=int,
        default=DEFAULT_UPSTREAM_MODEL_SEED,
    )

    ap.add_argument(
        "--refiner-seeds",
        type=int,
        nargs="+",
        default=DEFAULT_REFINER_SEEDS,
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

    upstream_tag = (
        f"{args.protocol}_"
        f"split{args.split_seed}_"
        f"model{args.upstream_model_seed}"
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
        / upstream_tag
    )

    phys_dir = (
        root
        / "outputs"
        / "training_v3"
        / "physchem_linear_residual"
        / upstream_tag
    )

    evo_dir = (
        root
        / "outputs"
        / "final"
        / f"seed{args.upstream_model_seed}"
        / "proteocast_local_evolution"
        / upstream_tag
    )

    struct_dir = (
        root
        / "outputs"
        / "final"
        / f"seed{args.upstream_model_seed}"
        / "proteocast_structure_v2"
        / upstream_tag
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
        / f"seed{args.upstream_model_seed}"
        / "fusion_architecture_multiseed"
        / f"{args.protocol}_split{args.split_seed}"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------------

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
    # Frozen D2Deep
    # ------------------------------------------------------------------------

    seed_all(
        args.upstream_model_seed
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
    # Frozen PhysChem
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
    # Frozen Evolution
    # ------------------------------------------------------------------------

    Xe, evo_available = build_evolution_features(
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
    # Frozen StructureV2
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

    # Phase-I baseline for reference.
    r_base = (
        r_phys
        + r_evo
        + r_struct
    )

    p_base = sigmoid_np(
        z_d2
        + args.strength
        * np.tanh(r_base)
    )

    base_metrics = metrics(
        y[val_idx],
        p_base[val_idx],
    )

    # ------------------------------------------------------------------------
    # Run both architectures across matched refiner seeds
    # ------------------------------------------------------------------------

    results = []

    for refiner_seed in args.refiner_seeds:
        for arch, use_pairwise in ARCHS.items():
            print()
            print("=" * 110)
            print(
                f"{arch.upper()} | "
                f"refiner seed = {refiner_seed}"
            )
            print("=" * 110)

            row = train_one(
                architecture=arch,
                use_pairwise=use_pairwise,
                refiner_seed=refiner_seed,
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
                device=device,
                out_dir=out_dir,
            )

            results.append(row)

            print(
                f"AUC={row['roc_auc']:.6f} | "
                f"AUPRC={row['pr_auc']:.6f} | "
                f"F1={row['f1']:.6f} | "
                f"MCC={row['mcc']:.6f} | "
                f"loss={row['best_val_loss']:.6f} | "
                f"epoch={row['best_epoch']}"
            )

    per_seed = pd.DataFrame(
        results
    )

    per_seed.to_csv(
        out_dir / "per_seed_metrics.csv",
        index=False,
    )

    # ------------------------------------------------------------------------
    # Aggregate mean ± SD
    # ------------------------------------------------------------------------

    metric_cols = [
        "best_val_loss",
        "roc_auc",
        "pr_auc",
        "f1",
        "mcc",
        "accuracy",
        "precision",
        "recall",
        "specificity",
    ]

    agg_rows = []

    for arch in ARCHS:
        sub = per_seed[
            per_seed["architecture"] == arch
        ]

        row = {
            "architecture": arch,
            "n_seeds": int(len(sub)),
        }

        for m in metric_cols:
            row[f"{m}_mean"] = float(
                sub[m].mean()
            )
            row[f"{m}_sd"] = float(
                sub[m].std(ddof=1)
            )

        agg_rows.append(row)

    aggregate = pd.DataFrame(
        agg_rows
    )

    aggregate.to_csv(
        out_dir / "aggregate_metrics.csv",
        index=False,
    )

    # ------------------------------------------------------------------------
    # Paired per-seed deltas: no_pairwise - pairwise
    # Positive is better for metrics, negative is better for loss.
    # ------------------------------------------------------------------------

    pair = (
        per_seed[
            per_seed["architecture"] == "pairwise"
        ]
        .set_index("refiner_seed")
    )

    nopair = (
        per_seed[
            per_seed["architecture"] == "no_pairwise"
        ]
        .set_index("refiner_seed")
    )

    common = sorted(
        set(pair.index)
        & set(nopair.index)
    )

    paired_rows = []

    for seed in common:
        row = {
            "refiner_seed": int(seed),
        }

        for m in metric_cols:
            row[
                f"no_pairwise_minus_pairwise_{m}"
            ] = float(
                nopair.loc[seed, m]
                - pair.loc[seed, m]
            )

        paired_rows.append(row)

    paired = pd.DataFrame(
        paired_rows
    )

    paired.to_csv(
        out_dir / "paired_deltas.csv",
        index=False,
    )

    # ------------------------------------------------------------------------
    # Win counts
    # ------------------------------------------------------------------------

    win_rows = []

    for m in metric_cols:
        pair_wins = 0
        nopair_wins = 0
        ties = 0

        for seed in common:
            a = float(
                pair.loc[seed, m]
            )
            b = float(
                nopair.loc[seed, m]
            )

            if m == "best_val_loss":
                # lower is better
                if a < b - 1e-12:
                    pair_wins += 1
                elif b < a - 1e-12:
                    nopair_wins += 1
                else:
                    ties += 1
            else:
                # higher is better
                if a > b + 1e-12:
                    pair_wins += 1
                elif b > a + 1e-12:
                    nopair_wins += 1
                else:
                    ties += 1

        win_rows.append({
            "metric": m,
            "pairwise_wins": int(
                pair_wins
            ),
            "no_pairwise_wins": int(
                nopair_wins
            ),
            "ties": int(
                ties
            ),
        })

    wins = pd.DataFrame(
        win_rows
    )

    wins.to_csv(
        out_dir / "win_counts.csv",
        index=False,
    )

    summary = {
        "experiment": (
            "Fusion architecture freeze: "
            "pairwise vs no-pairwise nonlinear refiner"
        ),
        "protocol": args.protocol,
        "split_seed": int(
            args.split_seed
        ),
        "upstream_model_seed": int(
            args.upstream_model_seed
        ),
        "refiner_seeds": [
            int(x)
            for x in args.refiner_seeds
        ],
        "strength": float(
            args.strength
        ),
        "phaseI_baseline_metrics": base_metrics,
        "important_note": (
            "Upstream D2Deep, PhysChem, Evolution, and StructureV2 "
            "are fixed at model seed 45. Only refiner initialization "
            "seed varies. This experiment isolates fusion architecture "
            "robustness; it is not yet the final end-to-end multi-seed "
            "robustness evaluation."
        ),
        "aggregate": agg_rows,
        "win_counts": win_rows,
    }

    (
        out_dir
        / "architecture_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 160)
    print("STAGE 33A — FUSION ARCHITECTURE MULTI-SEED SUMMARY")
    print("=" * 160)

    print()
    print("PHASE-I BASELINE")
    print("-" * 160)
    print(
        pd.DataFrame(
            [base_metrics]
        ).to_string(
            index=False
        )
    )

    print()
    print("AGGREGATE MEAN ± SD")
    print("-" * 160)
    print(
        aggregate.to_string(
            index=False
        )
    )

    print()
    print("PAIRED DELTAS: NO-PAIRWISE - PAIRWISE")
    print("-" * 160)
    print(
        paired.to_string(
            index=False
        )
    )

    print()
    print("WIN COUNTS")
    print("-" * 160)
    print(
        wins.to_string(
            index=False
        )
    )

    print("=" * 160)


if __name__ == "__main__":
    main()
