#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
30a_train_hierarchical_context_refiner.py

Phase II / Stage 30A
Hierarchical Biological Context Refiner (HBCR)

Goal
----
Move beyond simple additive biological residuals while preserving the
best validated Phase-I model:

    BioPhys + Local Evolution + StructureV2

The regional context is NOT added as another independent residual.
Instead, it acts as a higher-level context that modulates interactions
among physicochemical, evolutionary, and structural signals.

Frozen Phase-I baseline
-----------------------
r_base = r_phys + r_evo + r_struct

z_base = z_d2deep + strength * tanh(r_base)

Hierarchical interaction design
-------------------------------
Local explicit interaction vector:

    q_local = [
        r_phys,
        r_evo,
        r_struct,
        r_phys * r_evo,
        r_phys * r_struct,
        r_evo * r_struct,
    ]

Regional effective context:

    c_region =
        availability_region
        * plddt_segment_mean
        * standardized(gemme_segment_mean)

Local encoder:
    h_local = tanh(W_local q_local + b_local)

Regional gate:
    g_region = sigmoid(w_gate * c_region + b_gate)

Context correction:
    delta_ctx =
        g_region
        * tanh(
            W_out [h_local ; c_region] + b_out
          )

Final bounded residual:
    r_final = r_base + delta_ctx

    z_final =
        z_d2deep
        + strength * tanh(r_final)

Important
---------
- D2Deep is frozen.
- PhysChem is frozen.
- Local Evolution is frozen.
- StructureV2 is frozen.
- Region is NOT an additive predictor.
- Only the new HBCR module is trained.
- Output layer is zero-initialized, so epoch 0 is EXACTLY the
  Phase-I StructureV2 baseline.
- Total D2Deep logit correction remains bounded by +/- strength.
- Default development setting: mutation_grouped, split42, model45,
  strength=0.2.

New trainable parameters
------------------------
local encoder: 6 -> 8      = 56
regional gate: 1 -> 1      = 2
output:        9 -> 1      = 10
total                        68

Run
---
python scripts/30a_train_hierarchical_context_refiner.py

Outputs
-------
outputs/final/seed45/hierarchical_context_refiner/
    mutation_grouped_split42_model45/
        best_hbcr.pt
        history.csv
        metrics.json
        comparison.csv
        validation_predictions.csv
        context_preprocessing.json
        learned_parameters_summary.json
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

REGION_SIGNAL = "gemme_segment_mean"
REGION_RELIABILITY = "plddt_segment_mean"

DEFAULT_PROTOCOL = "mutation_grouped"
DEFAULT_SPLIT_SEED = 42
DEFAULT_MODEL_SEED = 45
DEFAULT_STRENGTH = 0.2
DEFAULT_EPOCHS = 500
DEFAULT_LR = 0.01
DEFAULT_PATIENCE = 80
THRESHOLD = 0.5

LOCAL_INTERACTION_DIM = 6
LOCAL_HIDDEN = 8
NEW_TRAINABLE_PARAMS = 68


# ============================================================================
# Frozen models from previous stages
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


class StructureReliabilityConditioner(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, burial_z, plddt_reliability, availability):
        return (
            availability
            * plddt_reliability
            * self.linear(burial_z)
        )


# ============================================================================
# New Phase-II hierarchical refiner
# ============================================================================

class HierarchicalBiologicalContextRefiner(nn.Module):
    """
    Local signals interact explicitly.
    Region acts as a higher-level modulator rather than an additive predictor.

    Zero-initialized output guarantees:
        delta_ctx = 0 at epoch 0
        final model == frozen StructureV2 baseline.
    """

    def __init__(self):
        super().__init__()

        self.local_encoder = nn.Linear(
            LOCAL_INTERACTION_DIM,
            LOCAL_HIDDEN,
        )

        self.region_gate = nn.Linear(1, 1)

        self.output = nn.Linear(
            LOCAL_HIDDEN + 1,
            1,
        )

        # Ordinary representation initialization.
        nn.init.xavier_normal_(self.local_encoder.weight)
        nn.init.zeros_(self.local_encoder.bias)

        # Start regional gate at 0.5.
        nn.init.zeros_(self.region_gate.weight)
        nn.init.zeros_(self.region_gate.bias)

        # Critical: exact baseline at epoch 0.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(
        self,
        r_phys,
        r_evo,
        r_struct,
        c_region,
        return_context=False,
    ):
        q_local = torch.cat(
            [
                r_phys,
                r_evo,
                r_struct,
                r_phys * r_evo,
                r_phys * r_struct,
                r_evo * r_struct,
            ],
            dim=1,
        )

        h_local = torch.tanh(
            self.local_encoder(q_local)
        )

        g_region = torch.sigmoid(
            self.region_gate(c_region)
        )

        h_ctx = torch.cat(
            [h_local, c_region],
            dim=1,
        )

        raw_ctx = self.output(h_ctx)

        # Interaction correction is itself bounded.
        delta_ctx = g_region * torch.tanh(raw_ctx)

        if return_context:
            return delta_ctx, g_region, q_local

        return delta_ctx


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


def bool_to_float(series):
    if pd.api.types.is_bool_dtype(series):
        return (
            series.fillna(False)
            .astype(np.float32)
            .to_numpy()
        )

    num = pd.to_numeric(series, errors="coerce")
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
                f"Unrecognized boolean value: {v!r}"
            )

    return np.asarray(out, dtype=np.float32)


def normalize_01(raw, name):
    x = raw.astype(np.float64).copy()
    finite = x[np.isfinite(x)]

    if len(finite) == 0:
        return x, "unknown"

    maxv = float(np.max(finite))

    if maxv <= 1.5:
        mode = "already_0_1"
    elif maxv <= 100.5:
        x = x / 100.0
        mode = "divided_by_100"
    else:
        raise ValueError(
            f"Unexpected range for {name}; max={maxv}"
        )

    return np.clip(x, 0.0, 1.0), mode


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    pred = (p >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "roc_auc": float(
            roc_auc_score(y, p)
        ),
        "pr_auc": float(
            average_precision_score(y, p)
        ),
        "f1": float(
            f1_score(y, pred, zero_division=0)
        ),
        "precision": float(
            precision_score(y, pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y, pred, zero_division=0)
        ),
        "specificity": float(
            tn / (tn + fp)
        ) if (tn + fp) else float("nan"),
        "mcc": float(
            matthews_corrcoef(y, pred)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def bce_logits(y, z):
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)

    return float(
        np.mean(
            np.maximum(z, 0)
            - z * y
            + np.log1p(
                np.exp(-np.abs(z))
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
        for s in range(0, len(X), batch_size):
            xb = torch.from_numpy(
                X[s:s + batch_size]
            ).to(device)

            out.append(
                model(xb)
                .squeeze(1)
                .detach()
                .cpu()
                .numpy()
            )

    return np.concatenate(out).astype(
        np.float64
    )


def extract_physchem_linear_state(path):
    ckpt = torch.load(
        path,
        map_location="cpu",
    )

    state = ckpt.get(
        "model_state_dict",
        ckpt,
    )

    candidates = [
        (k, v)
        for k, v in state.items()
        if torch.is_tensor(v)
        and tuple(v.shape) == (1, 15)
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            "Could not uniquely identify "
            "PhysChem 15->1 weight. "
            f"Candidates={[k for k, _ in candidates]}"
        )

    wk, wt = candidates[0]
    bk = wk.rsplit(".", 1)[0] + ".bias"

    if bk not in state:
        raise RuntimeError(
            f"Missing PhysChem bias: {bk}"
        )

    w = (
        wt.detach()
        .cpu()
        .numpy()
        .reshape(15)
        .astype(np.float64)
    )

    b = float(
        state[bk]
        .detach()
        .cpu()
        .reshape(-1)[0]
        .item()
    )

    return w, b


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

    avail = (
        np.isfinite(raw)
        .all(axis=1)
        .astype(np.float32)
    )

    x = raw.copy()

    for j, col in enumerate(
        EVOL_CONT_COLS
    ):
        info = prep["fields"][col]

        med = float(
            info["median_for_missing"]
        )
        mean = float(
            info["mean"]
        )
        std = float(
            info["std"]
        )

        if std < 1e-12:
            std = 1.0

        miss = ~np.isfinite(x[:, j])
        x[miss, j] = med
        x[:, j] = (
            x[:, j] - mean
        ) / std

    conf = bool_to_float(
        pool[CONF_COL]
    )

    X = np.column_stack(
        [x, conf]
    ).astype(np.float32)

    return X, avail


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
    seed_all(args.model_seed)

    tag = (
        f"{args.protocol}_"
        f"split{args.split_seed}_"
        f"model{args.model_seed}"
    )

    # ------------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------------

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

    d2_ckpt = (
        d2_dir / "best_model.pt"
    )

    d2_val = (
        d2_dir
        / "validation_predictions.csv"
    )

    phys_ckpt = (
        phys_dir / "best_model.pt"
    )

    phys_val = (
        phys_dir
        / "validation_predictions.csv"
    )

    evo_ckpt = (
        evo_dir
        / "best_evolution_conditioner.pt"
    )

    evo_prep = (
        evo_dir
        / "evolution_preprocessing.json"
    )

    evo_val = (
        evo_dir
        / "validation_predictions.csv"
    )

    struct_ckpt = (
        struct_dir
        / "best_structure_reliability_conditioner.pt"
    )

    struct_prep = (
        struct_dir
        / "structure_preprocessing.json"
    )

    struct_val = (
        struct_dir
        / "validation_predictions.csv"
    )

    for p in [
        pool_path,
        feat_path,
        split_path,
        d2_ckpt,
        d2_val,
        phys_ckpt,
        phys_val,
        evo_ckpt,
        evo_prep,
        evo_val,
        struct_ckpt,
        struct_prep,
        struct_val,
    ]:
        if not p.exists():
            raise FileNotFoundError(p)

    out = (
        root
        / "outputs"
        / "final"
        / f"seed{args.model_seed}"
        / "hierarchical_context_refiner"
        / tag
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------------------
    # Load aligned pool
    # ------------------------------------------------------------------------

    pool = pd.read_csv(
        pool_path
    ).reset_index(drop=True)

    d = np.load(feat_path)

    Xd = d["X"].astype(
        np.float32
    )

    y = d["y"].astype(
        np.int64
    )

    row_ids = d["row_ids"].astype(
        np.int64
    )

    if (
        Xd.shape != (6608, 2200)
        or len(pool) != 6608
    ):
        raise ValueError(
            "Expected exact 6608 x 2200 data."
        )

    pool_ids = pd.to_numeric(
        pool["d2deep_row_id"],
        errors="raise",
    ).to_numpy(np.int64)

    pool_y = pd.to_numeric(
        pool["label"],
        errors="raise",
    ).to_numpy(np.int64)

    if not np.array_equal(
        pool_ids,
        row_ids,
    ):
        raise AssertionError(
            "row id mismatch"
        )

    if not np.array_equal(
        pool_y,
        y,
    ):
        raise AssertionError(
            "label mismatch"
        )

    required_cols = (
        PHYS_COLS
        + EVOL_CONT_COLS
        + [
            CONF_COL,
            BURIAL_COL,
            PLDDT_COL,
            REGION_SIGNAL,
            REGION_RELIABILITY,
        ]
    )

    missing = [
        c
        for c in required_cols
        if c not in pool.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    splits = np.load(split_path)

    tr, va = get_indices(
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

    d2_model = OriginalD2Deep().to(
        device
    )

    d2_obj = torch.load(
        d2_ckpt,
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

    p_d2 = sigmoid_np(
        z_d2
    )

    dv = pd.read_csv(d2_val)

    idx = pd.to_numeric(
        dv["training_row_index"],
        errors="raise",
    ).to_numpy(np.int64)

    stored = pd.to_numeric(
        dv["probability"],
        errors="raise",
    ).to_numpy(float)

    d2_err = float(
        np.max(
            np.abs(
                p_d2[idx] - stored
            )
        )
    )

    if d2_err > 2e-5:
        raise AssertionError(
            f"D2Deep reconstruction error={d2_err}"
        )

    # ------------------------------------------------------------------------
    # Frozen Stable PhysChem
    # ------------------------------------------------------------------------

    Xp_raw = (
        pool[PHYS_COLS]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .to_numpy(np.float64)
    )

    phys_scaler = StandardScaler().fit(
        Xp_raw[tr]
    )

    Xp = phys_scaler.transform(
        Xp_raw
    )

    wp, bp = extract_physchem_linear_state(
        phys_ckpt
    )

    r_phys = (
        Xp @ wp + bp
    )

    z_phys = (
        z_d2
        + args.strength
        * np.tanh(r_phys)
    )

    p_phys = sigmoid_np(
        z_phys
    )

    pv = pd.read_csv(
        phys_val
    )

    idxp = pd.to_numeric(
        pv["training_row_index"],
        errors="raise",
    ).to_numpy(np.int64)

    raw_stored = pd.to_numeric(
        pv["raw_delta"],
        errors="raise",
    ).to_numpy(float)

    phys_err = float(
        np.max(
            np.abs(
                r_phys[idxp]
                - raw_stored
            )
        )
    )

    if phys_err > 2e-5:
        raise AssertionError(
            f"PhysChem reconstruction error={phys_err}"
        )

    # ------------------------------------------------------------------------
    # Frozen Local Evolution
    # ------------------------------------------------------------------------

    Xe, evo_avail = (
        build_evolution_features(
            pool,
            evo_prep,
        )
    )

    evo_model = (
        EvolutionConditioner()
        .to(device)
    )

    evo_obj = torch.load(
        evo_ckpt,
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
                    evo_avail.reshape(-1, 1)
                ).to(device),
            )
            .squeeze(1)
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    z_evo = (
        z_d2
        + args.strength
        * np.tanh(
            r_phys + r_evo
        )
    )

    p_evo = sigmoid_np(
        z_evo
    )

    ev = pd.read_csv(
        evo_val
    )

    idxe = pd.to_numeric(
        ev["training_row_index"],
        errors="raise",
    ).to_numpy(np.int64)

    stored_e = pd.to_numeric(
        ev[
            "BioPhys_LocalEvolution_probability"
        ],
        errors="raise",
    ).to_numpy(float)

    evo_err = float(
        np.max(
            np.abs(
                p_evo[idxe]
                - stored_e
            )
        )
    )

    if evo_err > 2e-5:
        raise AssertionError(
            f"Evolution reconstruction error={evo_err}"
        )

    # ------------------------------------------------------------------------
    # Frozen StructureV2
    # ------------------------------------------------------------------------

    sprep = json.loads(
        struct_prep.read_text(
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

    plddt01, plddt_mode = (
        normalize_01(
            plddt_raw,
            PLDDT_COL,
        )
    )

    struct_avail = (
        np.isfinite(burial_raw)
        & np.isfinite(plddt01)
    ).astype(np.float32)

    bmed = float(
        sprep[
            "burial_training_median"
        ]
    )

    bmean = float(
        sprep[
            "burial_training_mean"
        ]
    )

    bstd = float(
        sprep[
            "burial_training_std"
        ]
    )

    if bstd < 1e-12:
        bstd = 1.0

    burial_fill = burial_raw.copy()

    burial_fill[
        ~np.isfinite(burial_fill)
    ] = bmed

    burial_z = (
        (
            burial_fill - bmean
        ) / bstd
    ).astype(
        np.float32
    ).reshape(
        -1, 1
    )

    plddt01[
        ~np.isfinite(plddt01)
    ] = 0.0

    struct_rel = (
        plddt01
        .astype(np.float32)
        .reshape(-1, 1)
    )

    struct_model = (
        StructureReliabilityConditioner()
        .to(device)
    )

    sobj = torch.load(
        struct_ckpt,
        map_location=device,
    )

    struct_model.load_state_dict(
        sobj["model_state_dict"]
    )

    struct_model.eval()

    with torch.no_grad():
        r_struct = (
            struct_model(
                torch.from_numpy(
                    burial_z
                ).to(device),
                torch.from_numpy(
                    struct_rel
                ).to(device),
                torch.from_numpy(
                    struct_avail.reshape(-1, 1)
                ).to(device),
            )
            .squeeze(1)
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    r_base = (
        r_phys
        + r_evo
        + r_struct
    )

    z_base = (
        z_d2
        + args.strength
        * np.tanh(r_base)
    )

    p_base = sigmoid_np(
        z_base
    )

    sv = pd.read_csv(
        struct_val
    )

    idxs = pd.to_numeric(
        sv["training_row_index"],
        errors="raise",
    ).to_numpy(np.int64)

    stored_s = pd.to_numeric(
        sv[
            "BioPhys_Evolution_StructureV2_probability"
        ],
        errors="raise",
    ).to_numpy(float)

    struct_err = float(
        np.max(
            np.abs(
                p_base[idxs]
                - stored_s
            )
        )
    )

    if struct_err > 2e-5:
        raise AssertionError(
            f"StructureV2 reconstruction error={struct_err}"
        )

    # ------------------------------------------------------------------------
    # Region as HIGH-LEVEL CONTEXT, not additive residual
    # ------------------------------------------------------------------------

    region_raw = pd.to_numeric(
        pool[REGION_SIGNAL],
        errors="coerce",
    ).to_numpy(np.float64)

    region_rel_raw = pd.to_numeric(
        pool[REGION_RELIABILITY],
        errors="coerce",
    ).to_numpy(np.float64)

    region_rel01, region_rel_mode = (
        normalize_01(
            region_rel_raw,
            REGION_RELIABILITY,
        )
    )

    region_avail = (
        np.isfinite(region_raw)
        & np.isfinite(region_rel01)
    ).astype(np.float32)

    observed = region_raw[tr]

    observed = observed[
        np.isfinite(observed)
    ]

    if len(observed) == 0:
        raise ValueError(
            "No observed training regional signal."
        )

    rmed = float(
        np.median(observed)
    )

    rmean = float(
        np.mean(observed)
    )

    rstd = float(
        np.std(observed)
    )

    if rstd < 1e-12:
        rstd = 1.0

    region_fill = region_raw.copy()

    region_fill[
        ~np.isfinite(region_fill)
    ] = rmed

    region_z = (
        (
            region_fill - rmean
        ) / rstd
    )

    region_rel01[
        ~np.isfinite(region_rel01)
    ] = 0.0

    # Effective regional context:
    # signed biological region signal × structural reliability × availability.
    c_region = (
        region_z
        * region_rel01
        * region_avail
    ).astype(
        np.float32
    ).reshape(
        -1, 1
    )

    context_info = {
        "phase": "Phase II - Hierarchical Biological Context Refiner",
        "protocol": args.protocol,
        "split_seed": int(args.split_seed),
        "model_seed": int(args.model_seed),
        "strength": float(args.strength),
        "local_interaction_features": [
            "r_phys",
            "r_evo",
            "r_struct",
            "r_phys*r_evo",
            "r_phys*r_struct",
            "r_evo*r_struct",
        ],
        "regional_context": {
            "signal": REGION_SIGNAL,
            "reliability": REGION_RELIABILITY,
            "reliability_scale_mode": region_rel_mode,
            "training_median": rmed,
            "training_mean": rmean,
            "training_std": rstd,
            "available_total": int(
                region_avail.sum()
            ),
            "available_train": int(
                region_avail[tr].sum()
            ),
            "available_val": int(
                region_avail[va].sum()
            ),
            "effective_context_formula": (
                "availability * plddt_segment_mean * "
                "standardized(gemme_segment_mean)"
            ),
        },
        "architecture": {
            "local_encoder": "6 -> 8, tanh",
            "regional_gate": "1 -> 1, sigmoid",
            "context_output": "9 -> 1, tanh",
            "new_trainable_parameters": NEW_TRAINABLE_PARAMS,
            "initialization": (
                "output layer zero-initialized; "
                "epoch0 exactly equals frozen StructureV2 baseline"
            ),
        },
    }

    (
        out
        / "context_preprocessing.json"
    ).write_text(
        json.dumps(
            context_info,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------------
    # Train HBCR only
    # ------------------------------------------------------------------------

    model = (
        HierarchicalBiologicalContextRefiner()
        .to(device)
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    if trainable_params != NEW_TRAINABLE_PARAMS:
        raise AssertionError(
            f"Expected {NEW_TRAINABLE_PARAMS} new params, "
            f"found {trainable_params}"
        )

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    loss_fn = nn.BCEWithLogitsLoss()

    def tensor_col(x, idx):
        return torch.from_numpy(
            x[idx]
            .astype(np.float32)
            .reshape(-1, 1)
        ).to(device)

    rp_tr = tensor_col(
        r_phys,
        tr,
    )

    re_tr = tensor_col(
        r_evo,
        tr,
    )

    rs_tr = tensor_col(
        r_struct,
        tr,
    )

    cr_tr = torch.from_numpy(
        c_region[tr]
    ).to(device)

    zd_tr = tensor_col(
        z_d2,
        tr,
    )

    rb_tr = tensor_col(
        r_base,
        tr,
    )

    y_tr = torch.from_numpy(
        y[tr]
        .astype(np.float32)
        .reshape(-1, 1)
    ).to(device)

    rp_va = tensor_col(
        r_phys,
        va,
    )

    re_va = tensor_col(
        r_evo,
        va,
    )

    rs_va = tensor_col(
        r_struct,
        va,
    )

    cr_va = torch.from_numpy(
        c_region[va]
    ).to(device)

    zd_va = tensor_col(
        z_d2,
        va,
    )

    rb_va = tensor_col(
        r_base,
        va,
    )

    y_va = torch.from_numpy(
        y[va]
        .astype(np.float32)
        .reshape(-1, 1)
    ).to(device)

    baseline_val_loss = bce_logits(
        y[va],
        z_base[va],
    )

    best_val_loss = baseline_val_loss
    best_epoch = 0

    best_state = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
    }

    noimp = 0
    history = []

    for epoch in range(
        1,
        args.epochs + 1,
    ):
        model.train()
        opt.zero_grad(
            set_to_none=True
        )

        delta_ctx = model(
            rp_tr,
            re_tr,
            rs_tr,
            cr_tr,
        )

        z_final = (
            zd_tr
            + args.strength
            * torch.tanh(
                rb_tr + delta_ctx
            )
        )

        loss = loss_fn(
            z_final,
            y_tr,
        )

        loss.backward()
        opt.step()

        model.eval()

        with torch.no_grad():
            (
                delta_va,
                gate_va,
                _,
            ) = model(
                rp_va,
                re_va,
                rs_va,
                cr_va,
                return_context=True,
            )

            z_val = (
                zd_va
                + args.strength
                * torch.tanh(
                    rb_va + delta_va
                )
            )

            val_loss = float(
                loss_fn(
                    z_val,
                    y_va,
                )
                .detach()
                .cpu()
                .item()
            )

            p_val = (
                torch.sigmoid(
                    z_val
                )
                .squeeze(1)
                .detach()
                .cpu()
                .numpy()
            )

            delta_abs_mean = float(
                delta_va
                .abs()
                .mean()
                .cpu()
                .item()
            )

            gate_mean = float(
                gate_va
                .mean()
                .cpu()
                .item()
            )

    # metrics outside no_grad is fine
        vm = metrics(
            y[va],
            p_val,
        )

        history.append({
            "epoch": epoch,
            "train_loss": float(
                loss.detach().cpu().item()
            ),
            "val_loss": val_loss,
            "val_roc_auc": vm["roc_auc"],
            "val_pr_auc": vm["pr_auc"],
            "val_f1": vm["f1"],
            "val_mcc": vm["mcc"],
            "mean_abs_context_delta_val": delta_abs_mean,
            "mean_region_gate_val": gate_mean,
        })

        if (
            val_loss
            < best_val_loss - 1e-8
        ):
            best_val_loss = val_loss
            best_epoch = epoch

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            noimp = 0
        else:
            noimp += 1

        if (
            epoch == 1
            or epoch % 25 == 0
            or noimp >= args.patience
        ):
            print(
                f"Epoch {epoch:03d} | "
                f"train loss {float(loss):.6f} | "
                f"val loss {val_loss:.6f} | "
                f"AUC {vm['roc_auc']:.4f} | "
                f"AUPRC {vm['pr_auc']:.4f} | "
                f"F1 {vm['f1']:.4f} | "
                f"MCC {vm['mcc']:.4f} | "
                f"|delta_ctx| {delta_abs_mean:.4f} | "
                f"gate {gate_mean:.4f}"
            )

        if noimp >= args.patience:
            break

    pd.DataFrame(
        history
    ).to_csv(
        out / "history.csv",
        index=False,
    )

    model.load_state_dict(
        best_state
    )

    torch.save(
        {
            "epoch": int(best_epoch),
            "model_state_dict": best_state,
            "protocol": args.protocol,
            "split_seed": int(args.split_seed),
            "model_seed": int(args.model_seed),
            "strength": float(args.strength),
            "new_trainable_parameters": int(
                trainable_params
            ),
            "baseline": (
                "Frozen BioPhys + Local Evolution + StructureV2"
            ),
            "architecture": (
                "Hierarchical Biological Context Refiner"
            ),
        },
        out / "best_hbcr.pt",
    )

    # ------------------------------------------------------------------------
    # Final inference
    # ------------------------------------------------------------------------

    model.eval()

    with torch.no_grad():
        rp_all = tensor_col(
            r_phys,
            np.arange(len(y)),
        )

        re_all = tensor_col(
            r_evo,
            np.arange(len(y)),
        )

        rs_all = tensor_col(
            r_struct,
            np.arange(len(y)),
        )

        cr_all = torch.from_numpy(
            c_region
        ).to(device)

        (
            delta_all,
            gate_all,
            q_all,
        ) = model(
            rp_all,
            re_all,
            rs_all,
            cr_all,
            return_context=True,
        )

        delta_all = (
            delta_all
            .squeeze(1)
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        gate_all = (
            gate_all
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

    r_final = (
        r_base + delta_all
    )

    z_final = (
        z_d2
        + args.strength
        * np.tanh(r_final)
    )

    p_final = sigmoid_np(
        z_final
    )

    m_d2 = metrics(
        y[va],
        p_d2[va],
    )

    m_phys = metrics(
        y[va],
        p_phys[va],
    )

    m_evo = metrics(
        y[va],
        p_evo[va],
    )

    m_base = metrics(
        y[va],
        p_base[va],
    )

    m_final = metrics(
        y[va],
        p_final[va],
    )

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

    comparison = pd.DataFrame([
        {
            "metric": m,
            "D2Deep": m_d2[m],
            "BioPhys-D2Deep": m_phys[m],
            "BioPhys+Evolution": m_evo[m],
            "PhaseI_StructureV2": m_base[m],
            "HBCR_FinalCandidate": m_final[m],
            "delta_vs_PhaseI": (
                m_final[m] - m_base[m]
            ),
            "delta_vs_D2Deep": (
                m_final[m] - m_d2[m]
            ),
        }
        for m in metric_order
    ])

    comparison.to_csv(
        out / "comparison.csv",
        index=False,
    )

    q_names = [
        "r_phys",
        "r_evo",
        "r_struct",
        "r_phys_x_r_evo",
        "r_phys_x_r_struct",
        "r_evo_x_r_struct",
    ]

    vp = pd.DataFrame({
        "training_row_index": va,
        "d2deep_row_id": row_ids[va],
        "label": y[va],
        "D2Deep_probability": p_d2[va],
        "BioPhys_probability": p_phys[va],
        "BioPhys_Evolution_probability": p_evo[va],
        "PhaseI_StructureV2_probability": p_base[va],
        "HBCR_probability": p_final[va],
        "r_phys": r_phys[va],
        "r_evo": r_evo[va],
        "r_struct": r_struct[va],
        "region_context_effective": c_region[
            va
        ].reshape(-1),
        "region_gate": gate_all[va],
        "context_delta": delta_all[va],
        "delta_probability_vs_PhaseI": (
            p_final[va] - p_base[va]
        ),
    })

    for j, name in enumerate(
        q_names
    ):
        vp[
            f"interaction_{name}"
        ] = q_all[va, j]

    vp.to_csv(
        out
        / "validation_predictions.csv",
        index=False,
    )

    # ------------------------------------------------------------------------
    # Parameter summary
    # ------------------------------------------------------------------------

    param_summary = {
        "best_epoch": int(
            best_epoch
        ),
        "new_trainable_parameters": int(
            trainable_params
        ),
        "local_encoder_weight_norm": float(
            model.local_encoder.weight
            .detach()
            .norm()
            .cpu()
            .item()
        ),
        "region_gate_weight": float(
            model.region_gate.weight
            .detach()
            .cpu()
            .reshape(-1)[0]
            .item()
        ),
        "region_gate_bias": float(
            model.region_gate.bias
            .detach()
            .cpu()
            .reshape(-1)[0]
            .item()
        ),
        "output_weight_norm": float(
            model.output.weight
            .detach()
            .norm()
            .cpu()
            .item()
        ),
        "output_bias": float(
            model.output.bias
            .detach()
            .cpu()
            .reshape(-1)[0]
            .item()
        ),
        "mean_region_gate_validation": float(
            np.mean(
                gate_all[va]
            )
        ),
        "mean_abs_context_delta_validation": float(
            np.mean(
                np.abs(
                    delta_all[va]
                )
            )
        ),
    }

    (
        out
        / "learned_parameters_summary.json"
    ).write_text(
        json.dumps(
            param_summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    result = {
        "experiment": (
            "Phase II - Hierarchical Biological Context Refiner"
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
        "new_trainable_parameters": int(
            trainable_params
        ),
        "best_epoch": int(
            best_epoch
        ),
        "epoch0_phaseI_val_loss": float(
            baseline_val_loss
        ),
        "best_val_loss": float(
            best_val_loss
        ),
        "sanity_checks": {
            "d2deep_reconstruction_max_error": d2_err,
            "physchem_reconstruction_max_error": phys_err,
            "evolution_reconstruction_max_error": evo_err,
            "structure_v2_reconstruction_max_error": struct_err,
        },
        "D2Deep": m_d2,
        "BioPhys-D2Deep": m_phys,
        "BioPhys+Evolution": m_evo,
        "PhaseI_StructureV2": m_base,
        "HBCR_FinalCandidate": m_final,
        "parameter_summary": param_summary,
    }

    (
        out / "metrics.json"
    ).write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------------
    # Console
    # ------------------------------------------------------------------------

    print()
    print("=" * 140)
    print(
        "STAGE 30A — HIERARCHICAL BIOLOGICAL CONTEXT REFINER RESULT"
    )
    print("=" * 140)

    print(
        f"Protocol:                         {args.protocol}"
    )
    print(
        f"Split seed / model seed:          "
        f"{args.split_seed} / {args.model_seed}"
    )
    print(
        f"Frozen correction strength:       {args.strength}"
    )
    print(
        f"New trainable parameters:         {trainable_params}"
    )
    print(
        f"Region available train:           "
        f"{int(region_avail[tr].sum())}/{len(tr)}"
    )
    print(
        f"Region available val:             "
        f"{int(region_avail[va].sum())}/{len(va)}"
    )
    print(
        f"Best epoch:                       {best_epoch}"
    )
    print(
        f"Epoch-0 Phase-I val loss:         "
        f"{baseline_val_loss:.6f}"
    )
    print(
        f"Best val loss:                    "
        f"{best_val_loss:.6f}"
    )

    print()
    print("PERFORMANCE")
    print("-" * 140)
    print(
        comparison.to_string(
            index=False
        )
    )

    print()
    print("CONTEXT REFINER SUMMARY")
    print("-" * 140)
    print(
        f"Mean validation region gate:      "
        f"{param_summary['mean_region_gate_validation']:.6f}"
    )
    print(
        f"Mean |context delta| validation:  "
        f"{param_summary['mean_abs_context_delta_validation']:.6f}"
    )
    print(
        f"Region gate weight:               "
        f"{param_summary['region_gate_weight']:+.6f}"
    )
    print(
        f"Region gate bias:                 "
        f"{param_summary['region_gate_bias']:+.6f}"
    )
    print(
        f"Output weight norm:               "
        f"{param_summary['output_weight_norm']:.6f}"
    )

    print()
    print("SANITY CHECKS")
    print("-" * 140)
    print(
        f"D2Deep reconstruction error :     {d2_err}"
    )
    print(
        f"PhysChem reconstruction error:    {phys_err}"
    )
    print(
        f"Evolution reconstruction error:   {evo_err}"
    )
    print(
        f"StructureV2 reconstruction error: {struct_err}"
    )

    print("=" * 140)


if __name__ == "__main__":
    main()
