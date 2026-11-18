#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
34a_train_full_semantic_context_enrichment.py

Stage 34A — Full Semantic Context Enrichment (FSCE)

Purpose
-------
After freezing the simpler no-pairwise nonlinear BioD2Deep refiner,
use the remaining biologically meaningful ProteoCast fields in a
SECOND, zero-initialized enrichment branch.

The goal is NOT to force every field to be independently predictive.
Instead, all meaningful fields are assigned a biological role and are
jointly evaluated as semantic context.

Frozen core
-----------
1) D2Deep global epistatic backbone
2) PhysChem residual
3) Local Evolution residual
4) StructureV2 residual
5) No-pairwise nonlinear context refiner (Stage 33A, refiner seed 45)

Core final residual:
    r_core =
        r_phys + r_evo + r_struct + delta_core

Expanded semantic context
-------------------------
Continuous / reliability context:
    gemme_variant_score
    gemme_mean
    local_confidence
    rsa_raw
    burial_weight
    plddt
    aligned
    rsa_x_gemme
    structure_weight_from_output
    gemme_segment_mean
    plddt_segment_mean

Categorical context:
    variant_class
    residue_class
    gemme_segment_state
    plddt_segment_state

The categorical fields are one-hot encoded using TRAINING categories only.
Continuous fields are processed using TRAINING statistics only.
pLDDT-like confidence values are normalized to [0, 1].
Missing continuous values are training-median imputed and accompanied by
missingness indicators.

Traceability / mapping fields are intentionally NOT predictors:
    proteocast_uniprot
    mapping_source
    proteocast_position
    proteocast_mutation_key
    pdb_pos

They remain important for mapping/QC, but using identifiers/absolute mapping
coordinates as predictors would risk shortcut learning rather than biology.

Expanded refiner
----------------
Input:
    [r_phys, r_evo, r_struct, delta_core] + full semantic context

Network:
    D -> 16 -> 1
    tanh hidden
    tanh residual output

The output layer is ZERO initialized, so epoch 0 is EXACTLY the frozen
Stage-33A no-pairwise BioD2Deep candidate.

Final:
    z_final =
        z_d2deep
        + strength * tanh(r_core + delta_extra)

Only the new enrichment branch is trained.

Default:
    protocol            = mutation_grouped
    split seed          = 42
    upstream model seed = 45
    core refiner seed   = 45
    strength            = 0.2

Run
---
python scripts/34a_train_full_semantic_context_enrichment.py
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

EXTRA_STANDARDIZED = [
    "gemme_variant_score",
    "gemme_mean",
    "rsa_raw",
    "burial_weight",
    "rsa_x_gemme",
    "structure_weight_from_output",
    "gemme_segment_mean",
]

EXTRA_UNIT_INTERVAL = [
    "plddt",
    "plddt_segment_mean",
]

EXTRA_BINARY = [
    "local_confidence",
    "aligned",
]

EXTRA_CATEGORICAL = [
    "variant_class",
    "residue_class",
    "gemme_segment_state",
    "plddt_segment_state",
]

TRACEABILITY_ONLY = [
    "proteocast_uniprot",
    "mapping_source",
    "proteocast_position",
    "proteocast_mutation_key",
    "pdb_pos",
]

DEFAULT_PROTOCOL = "mutation_grouped"
DEFAULT_SPLIT_SEED = 42
DEFAULT_UPSTREAM_MODEL_SEED = 45
DEFAULT_CORE_REFINER_SEED = 45
DEFAULT_STRENGTH = 0.2
DEFAULT_EPOCHS = 500
DEFAULT_LR = 0.005
DEFAULT_PATIENCE = 80
THRESHOLD = 0.5

CORE_REFINER_INPUT = 6
CORE_REFINER_HIDDEN = 8
EXTRA_HIDDEN = 16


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


class NoPairwiseCoreRefiner(nn.Module):
    """
    Same 6->8->1 network used in Stage 33A.
    Pairwise input slots are hard-zeroed.
    """
    def __init__(self):
        super().__init__()
        self.local_encoder = nn.Linear(
            CORE_REFINER_INPUT,
            CORE_REFINER_HIDDEN,
        )
        self.output = nn.Linear(
            CORE_REFINER_HIDDEN,
            1,
        )

    def forward(self, r_phys, r_evo, r_struct):
        zeros = torch.zeros_like(r_phys)

        q = torch.cat(
            [
                r_phys,
                r_evo,
                r_struct,
                zeros,
                zeros,
                zeros,
            ],
            dim=1,
        )

        h = torch.tanh(
            self.local_encoder(q)
        )

        return torch.tanh(
            self.output(h)
        )


# ============================================================================
# New enrichment module
# ============================================================================

class FullSemanticContextEnrichment(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.encoder = nn.Linear(
            input_dim,
            EXTRA_HIDDEN,
        )

        self.output = nn.Linear(
            EXTRA_HIDDEN,
            1,
        )

        nn.init.xavier_normal_(
            self.encoder.weight
        )
        nn.init.zeros_(
            self.encoder.bias
        )

        # Exact frozen core at epoch 0.
        nn.init.zeros_(
            self.output.weight
        )
        nn.init.zeros_(
            self.output.bias
        )

    def forward(self, x):
        h = torch.tanh(
            self.encoder(x)
        )

        return torch.tanh(
            self.output(h)
        )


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

    return np.asarray(out, dtype=np.float32)


def normalize_01(raw, name):
    x = raw.astype(np.float64).copy()
    finite = x[np.isfinite(x)]

    if len(finite) == 0:
        return x, "unknown"

    mx = float(finite.max())

    if mx <= 1.5:
        mode = "already_0_1"
    elif mx <= 100.5:
        x /= 100.0
        mode = "divided_by_100"
    else:
        raise ValueError(
            f"Unexpected {name} range, max={mx}"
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
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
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


def infer_logits(model, X, device, batch_size=256):
    model.eval()
    out = []

    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(
                X[start:start + batch_size]
            ).to(device)

            out.append(
                model(xb)
                .squeeze(1)
                .cpu()
                .numpy()
            )

    return np.concatenate(out).astype(np.float64)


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


def build_evolution_features(pool, prep_path):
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

    for j, col in enumerate(EVOL_CONT_COLS):
        info = prep["fields"][col]

        median = float(
            info["median_for_missing"]
        )
        mean = float(info["mean"])
        std = max(
            float(info["std"]),
            1e-12,
        )

        miss = ~np.isfinite(x[:, j])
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


def build_full_semantic_matrix(
    pool,
    train_idx,
    r_phys,
    r_evo,
    r_struct,
    delta_core,
):
    """
    Build all biologically meaningful context features using train-only
    preprocessing. Returns:
        X_context, feature_names, preprocessing_info
    """

    parts = []
    names = []

    # ------------------------------------------------------------------------
    # Core semantic anchors
    # ------------------------------------------------------------------------
    core = np.column_stack(
        [
            r_phys,
            r_evo,
            r_struct,
            delta_core,
        ]
    ).astype(np.float32)

    parts.append(core)
    names += [
        "core_r_phys",
        "core_r_evo",
        "core_r_struct",
        "core_delta_nonlinear",
    ]

    prep = {
        "standardized": {},
        "unit_interval": {},
        "binary": list(EXTRA_BINARY),
        "categorical": {},
        "traceability_only_not_predictive": TRACEABILITY_ONLY,
    }

    # ------------------------------------------------------------------------
    # Standardized continuous fields + missingness indicators
    # ------------------------------------------------------------------------
    for col in EXTRA_STANDARDIZED:
        raw = pd.to_numeric(
            pool[col],
            errors="coerce",
        ).to_numpy(np.float64)

        train_obs = raw[train_idx]
        train_obs = train_obs[
            np.isfinite(train_obs)
        ]

        if len(train_obs) == 0:
            raise ValueError(
                f"No finite training values for {col}"
            )

        median = float(
            np.median(train_obs)
        )
        mean = float(
            np.mean(train_obs)
        )
        std = float(
            np.std(train_obs)
        )

        if std < 1e-12:
            std = 1.0

        missing = (
            ~np.isfinite(raw)
        ).astype(np.float32)

        filled = raw.copy()
        filled[
            ~np.isfinite(filled)
        ] = median

        z = (
            (filled - mean) / std
        ).astype(np.float32)

        parts.append(
            z.reshape(-1, 1)
        )
        parts.append(
            missing.reshape(-1, 1)
        )

        names += [
            f"{col}_z",
            f"{col}_missing",
        ]

        prep["standardized"][col] = {
            "median": median,
            "mean": mean,
            "std": std,
        }

    # ------------------------------------------------------------------------
    # Confidence values normalized to [0,1] + missingness
    # ------------------------------------------------------------------------
    for col in EXTRA_UNIT_INTERVAL:
        raw = pd.to_numeric(
            pool[col],
            errors="coerce",
        ).to_numpy(np.float64)

        x01, mode = normalize_01(
            raw,
            col,
        )

        missing = (
            ~np.isfinite(x01)
        ).astype(np.float32)

        x01[
            ~np.isfinite(x01)
        ] = 0.0

        parts.append(
            x01.astype(np.float32).reshape(-1, 1)
        )
        parts.append(
            missing.reshape(-1, 1)
        )

        names += [
            f"{col}_01",
            f"{col}_missing",
        ]

        prep["unit_interval"][col] = {
            "scale_mode": mode,
        }

    # ------------------------------------------------------------------------
    # Binary reliability/context fields
    # ------------------------------------------------------------------------
    for col in EXTRA_BINARY:
        x = bool_to_float(
            pool[col]
        )

        parts.append(
            x.reshape(-1, 1)
        )

        names.append(col)

    # ------------------------------------------------------------------------
    # Train-only categorical one-hot
    # ------------------------------------------------------------------------
    for col in EXTRA_CATEGORICAL:
        raw = (
            pool[col]
            .astype("string")
            .fillna("__MISSING__")
            .astype(str)
            .to_numpy()
        )

        train_values = raw[train_idx]

        categories = sorted(
            set(train_values.tolist())
        )

        # Always provide safe special categories.
        if "__MISSING__" not in categories:
            categories.append("__MISSING__")

        categories.append("__UNK__")

        cat_to_idx = {
            c: i
            for i, c in enumerate(categories)
        }

        onehot = np.zeros(
            (len(pool), len(categories)),
            dtype=np.float32,
        )

        for i, v in enumerate(raw):
            key = (
                v
                if v in cat_to_idx
                else "__UNK__"
            )
            onehot[
                i,
                cat_to_idx[key],
            ] = 1.0

        parts.append(onehot)

        names += [
            f"{col}={c}"
            for c in categories
        ]

        prep["categorical"][col] = {
            "categories": categories,
        }

    X = np.concatenate(
        parts,
        axis=1,
    ).astype(np.float32)

    if X.shape[1] != len(names):
        raise AssertionError(
            "Feature name count mismatch."
        )

    prep["final_input_dim"] = int(
        X.shape[1]
    )
    prep["feature_names"] = names

    return X, names, prep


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
        "--core-refiner-seed",
        type=int,
        default=DEFAULT_CORE_REFINER_SEED,
    )

    ap.add_argument(
        "--model-seed",
        type=int,
        default=45,
        help="Initialization seed for the new enrichment branch.",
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

    core_dir = (
        root
        / "outputs"
        / "final"
        / f"seed{args.upstream_model_seed}"
        / "fusion_architecture_multiseed"
        / f"{args.protocol}_split{args.split_seed}"
        / "no_pairwise"
        / f"refiner_seed{args.core_refiner_seed}"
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
        core_dir / "best_model.pt",
        core_dir / "validation_predictions.csv",
    ]

    for p in required:
        if not p.exists():
            raise FileNotFoundError(p)

    out_dir = (
        root
        / "outputs"
        / "final"
        / f"seed{args.upstream_model_seed}"
        / "full_semantic_context_enrichment"
        / upstream_tag
        / f"enrichment_seed{args.model_seed}"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    pool = pd.read_csv(
        pool_path
    ).reset_index(drop=True)

    needed_context = (
        EXTRA_STANDARDIZED
        + EXTRA_UNIT_INTERVAL
        + EXTRA_BINARY
        + EXTRA_CATEGORICAL
    )

    missing = [
        c
        for c in needed_context
        if c not in pool.columns
    ]

    if missing:
        raise ValueError(
            f"Missing context columns: {missing}"
        )

    d = np.load(
        feat_path
    )

    Xd = d["X"].astype(
        np.float32
    )

    y = d["y"].astype(
        np.int64
    )

    row_ids = d["row_ids"].astype(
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
    # D2Deep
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
    # PhysChem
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
        Xp_raw[train_idx]
    )

    Xp = phys_scaler.transform(
        Xp_raw
    )

    wp, bp = extract_physchem_state(
        phys_dir / "best_model.pt"
    )

    r_phys = (
        Xp @ wp + bp
    )

    # ------------------------------------------------------------------------
    # Evolution
    # ------------------------------------------------------------------------

    Xe, evo_available = build_evolution_features(
        pool,
        evo_dir / "evolution_preprocessing.json",
    )

    evo_model = EvolutionConditioner().to(
        device
    )

    evo_obj = torch.load(
        evo_dir / "best_evolution_conditioner.pt",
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
    # StructureV2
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

    plddt01, _ = normalize_01(
        plddt_raw,
        PLDDT_COL,
    )

    struct_available = (
        np.isfinite(burial_raw)
        & np.isfinite(plddt01)
    ).astype(np.float32)

    bmed = float(
        struct_prep["burial_training_median"]
    )
    bmean = float(
        struct_prep["burial_training_mean"]
    )
    bstd = max(
        float(
            struct_prep["burial_training_std"]
        ),
        1e-12,
    )

    burial = burial_raw.copy()
    burial[
        ~np.isfinite(burial)
    ] = bmed

    burial_z = (
        (burial - bmean) / bstd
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

    struct_model = StructureReliabilityConditioner().to(
        device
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
                    struct_rel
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
    # Frozen Stage-33A no-pairwise refiner
    # ------------------------------------------------------------------------

    core_model = NoPairwiseCoreRefiner().to(
        device
    )

    core_obj = torch.load(
        core_dir / "best_model.pt",
        map_location=device,
    )

    core_model.load_state_dict(
        core_obj["model_state_dict"]
    )

    core_model.eval()

    def col(x):
        return torch.from_numpy(
            np.asarray(
                x,
                dtype=np.float32,
            ).reshape(-1, 1)
        ).to(device)

    with torch.no_grad():
        delta_core = (
            core_model(
                col(r_phys),
                col(r_evo),
                col(r_struct),
            )
            .squeeze(1)
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    r_core = (
        r_phys
        + r_evo
        + r_struct
        + delta_core
    )

    z_core = (
        z_d2
        + args.strength
        * np.tanh(r_core)
    )

    p_core = sigmoid_np(
        z_core
    )

    # Sanity check exact saved core predictions.
    saved_core = pd.read_csv(
        core_dir / "validation_predictions.csv"
    )

    saved_idx = pd.to_numeric(
        saved_core["training_row_index"],
        errors="raise",
    ).to_numpy(np.int64)

    saved_prob = pd.to_numeric(
        saved_core["probability"],
        errors="raise",
    ).to_numpy(float)

    core_err = float(
        np.max(
            np.abs(
                p_core[saved_idx]
                - saved_prob
            )
        )
    )

    if core_err > 2e-5:
        raise AssertionError(
            f"Frozen core reconstruction error={core_err}"
        )

    # ------------------------------------------------------------------------
    # Build full semantic context
    # ------------------------------------------------------------------------

    Xctx, feature_names, prep = build_full_semantic_matrix(
        pool=pool,
        train_idx=train_idx,
        r_phys=r_phys,
        r_evo=r_evo,
        r_struct=r_struct,
        delta_core=delta_core,
    )

    prep["core_refiner_seed"] = int(
        args.core_refiner_seed
    )
    prep["upstream_model_seed"] = int(
        args.upstream_model_seed
    )
    prep["split_seed"] = int(
        args.split_seed
    )
    prep["protocol"] = args.protocol

    (
        out_dir
        / "semantic_context_preprocessing.json"
    ).write_text(
        json.dumps(
            prep,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------------
    # Train only extra enrichment branch
    # ------------------------------------------------------------------------

    seed_all(
        args.model_seed
    )

    model = FullSemanticContextEnrichment(
        input_dim=Xctx.shape[1]
    ).to(device)

    n_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    loss_fn = nn.BCEWithLogitsLoss()

    xtr = torch.from_numpy(
        Xctx[train_idx]
    ).to(device)

    xva = torch.from_numpy(
        Xctx[val_idx]
    ).to(device)

    zdtr = col(
        z_d2[train_idx]
    )
    zdva = col(
        z_d2[val_idx]
    )

    rctr = col(
        r_core[train_idx]
    )
    rcva = col(
        r_core[val_idx]
    )

    ytr = torch.from_numpy(
        y[train_idx]
        .astype(np.float32)
        .reshape(-1, 1)
    ).to(device)

    yva = torch.from_numpy(
        y[val_idx]
        .astype(np.float32)
        .reshape(-1, 1)
    ).to(device)

    baseline_loss = bce_logits(
        y[val_idx],
        z_core[val_idx],
    )

    best_loss = baseline_loss
    best_epoch = 0

    best_state = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
    }

    no_improve = 0
    history = []

    for epoch in range(
        1,
        args.epochs + 1,
    ):
        model.train()
        optimizer.zero_grad(
            set_to_none=True
        )

        delta_extra = model(
            xtr
        )

        z = (
            zdtr
            + args.strength
            * torch.tanh(
                rctr + delta_extra
            )
        )

        train_loss = loss_fn(
            z,
            ytr,
        )

        train_loss.backward()
        optimizer.step()

        model.eval()

        with torch.no_grad():
            delta_va = model(
                xva
            )

            zva = (
                zdva
                + args.strength
                * torch.tanh(
                    rcva + delta_va
                )
            )

            val_loss = float(
                loss_fn(
                    zva,
                    yva,
                )
                .cpu()
                .item()
            )

            pva = (
                torch.sigmoid(
                    zva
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
            pva,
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
            "mean_abs_extra_delta": delta_mean,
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

        if (
            epoch == 1
            or epoch % 25 == 0
            or no_improve >= args.patience
        ):
            print(
                f"Epoch {epoch:03d} | "
                f"train {float(train_loss):.6f} | "
                f"val {val_loss:.6f} | "
                f"AUC {vm['roc_auc']:.4f} | "
                f"AUPRC {vm['pr_auc']:.4f} | "
                f"F1 {vm['f1']:.4f} | "
                f"MCC {vm['mcc']:.4f} | "
                f"|extra| {delta_mean:.4f}"
            )

        if no_improve >= args.patience:
            break

    pd.DataFrame(
        history
    ).to_csv(
        out_dir / "history.csv",
        index=False,
    )

    model.load_state_dict(
        best_state
    )

    torch.save(
        {
            "best_epoch": int(best_epoch),
            "model_state_dict": best_state,
            "input_dim": int(Xctx.shape[1]),
            "hidden_dim": EXTRA_HIDDEN,
            "new_trainable_parameters": int(n_params),
            "strength": float(args.strength),
            "core_refiner_seed": int(args.core_refiner_seed),
        },
        out_dir / "best_semantic_enrichment.pt",
    )

    # ------------------------------------------------------------------------
    # Final inference
    # ------------------------------------------------------------------------

    model.eval()

    with torch.no_grad():
        delta_all = (
            model(
                torch.from_numpy(
                    Xctx
                ).to(device)
            )
            .squeeze(1)
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    z_final = (
        z_d2
        + args.strength
        * np.tanh(
            r_core + delta_all
        )
    )

    p_final = sigmoid_np(
        z_final
    )

    core_metrics = metrics(
        y[val_idx],
        p_core[val_idx],
    )

    final_metrics = metrics(
        y[val_idx],
        p_final[val_idx],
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
            "Frozen_NoPairwise_Core": core_metrics[m],
            "Full_Semantic_Enrichment": final_metrics[m],
            "delta": (
                final_metrics[m]
                - core_metrics[m]
            ),
        }
        for m in metric_order
    ])

    comparison.to_csv(
        out_dir / "comparison.csv",
        index=False,
    )

    pd.DataFrame({
        "training_row_index": val_idx,
        "d2deep_row_id": row_ids[val_idx],
        "label": y[val_idx],
        "core_probability": p_core[val_idx],
        "semantic_enrichment_probability": p_final[val_idx],
        "extra_context_delta": delta_all[val_idx],
        "delta_probability": (
            p_final[val_idx]
            - p_core[val_idx]
        ),
    }).to_csv(
        out_dir / "validation_predictions.csv",
        index=False,
    )

    result = {
        "experiment": (
            "Stage 34A - Full Semantic Context Enrichment"
        ),
        "protocol": args.protocol,
        "split_seed": int(args.split_seed),
        "upstream_model_seed": int(args.upstream_model_seed),
        "core_refiner_seed": int(args.core_refiner_seed),
        "enrichment_model_seed": int(args.model_seed),
        "strength": float(args.strength),
        "semantic_input_dim": int(Xctx.shape[1]),
        "new_trainable_parameters": int(n_params),
        "best_epoch": int(best_epoch),
        "epoch0_core_val_loss": float(baseline_loss),
        "best_val_loss": float(best_loss),
        "core_reconstruction_max_error": core_err,
        "core_metrics": core_metrics,
        "full_semantic_enrichment_metrics": final_metrics,
        "feature_groups": {
            "standardized": EXTRA_STANDARDIZED,
            "unit_interval": EXTRA_UNIT_INTERVAL,
            "binary": EXTRA_BINARY,
            "categorical": EXTRA_CATEGORICAL,
            "traceability_only": TRACEABILITY_ONLY,
        },
    }

    (
        out_dir / "metrics.json"
    ).write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 150)
    print("STAGE 34A — FULL SEMANTIC CONTEXT ENRICHMENT RESULT")
    print("=" * 150)

    print(
        f"Semantic input dimension:         {Xctx.shape[1]}"
    )
    print(
        f"New trainable parameters:         {n_params}"
    )
    print(
        f"Best epoch:                       {best_epoch}"
    )
    print(
        f"Epoch-0 frozen-core val loss:     {baseline_loss:.6f}"
    )
    print(
        f"Best val loss:                    {best_loss:.6f}"
    )

    print()
    print("PERFORMANCE")
    print("-" * 150)
    print(
        comparison.to_string(
            index=False
        )
    )

    print()
    print("FEATURE GROUPS USED")
    print("-" * 150)
    print("Standardized continuous:")
    for x in EXTRA_STANDARDIZED:
        print("  -", x)

    print("Confidence / unit interval:")
    for x in EXTRA_UNIT_INTERVAL:
        print("  -", x)

    print("Binary:")
    for x in EXTRA_BINARY:
        print("  -", x)

    print("Categorical:")
    for x in EXTRA_CATEGORICAL:
        print("  -", x)

    print()
    print("TRACEABILITY / QC ONLY (NOT PREDICTORS)")
    for x in TRACEABILITY_ONLY:
        print("  -", x)

    print()
    print(f"Frozen core reconstruction error: {core_err}")
    print("=" * 150)


if __name__ == "__main__":
    main()
