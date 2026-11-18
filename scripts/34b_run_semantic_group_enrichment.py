#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
34b_run_semantic_group_enrichment.py

Stage 34B — Semantic Group Enrichment

Goal
----
Stage 34A showed that the remaining ProteoCast semantic fields contain
some signal, but naively mixing all fields together is suboptimal.

This experiment reorganizes the remaining fields into BIOLOGICALLY
MEANINGFUL GROUPS and evaluates them as modules.

Frozen core
-----------
D2Deep
+ PhysChem
+ Local Evolution
+ StructureV2
+ No-pairwise nonlinear context refiner

The frozen core is reconstructed exactly from Stage 33A.

Semantic groups
---------------
1) Evolution Semantics
   - variant_class
   - residue_class

2) Extended Structure
   - rsa_raw
   - aligned
   - rsa_x_gemme
   - structure_weight_from_output

   NOTE:
   burial_weight and pLDDT are already used in the frozen StructureV2 core,
   so they are not duplicated here.

3) Regional Context
   - gemme_segment_mean
   - gemme_segment_state
   - plddt_segment_mean
   - plddt_segment_state

Variants
--------
capacity_control
    only core anchors; all new semantic-group inputs are zero
    -> controls for extra MLP capacity

evolution_semantics
extended_structure
regional_context
evo_plus_structure
evo_plus_region
structure_plus_region
all_groups

Important fairness rule
-----------------------
EVERY variant uses the EXACT SAME input dimension and EXACT SAME network:

    D -> 16 -> 1

Unused group features are zero-masked.

Therefore all variants have the same trainable parameter count.
This isolates biological information rather than model size.

Core anchors always available to the enrichment network:
    r_phys
    r_evo
    r_struct
    delta_core

Thus each semantic group is evaluated as a CONTEXTUAL MODULATOR of the
already validated biological core rather than as an independent predictor.

Zero-initialized output guarantees:
    epoch 0 == frozen no-pairwise core

Default development configuration
---------------------------------
protocol            = mutation_grouped
split seed          = 42
upstream model seed = 45
core refiner seed   = 45
enrichment seed     = 45
strength            = 0.2

Run
---
python scripts/34b_run_semantic_group_enrichment.py

Outputs
-------
outputs/final/seed45/semantic_group_enrichment/
    mutation_grouped_split42_model45/
        feature_manifest.csv
        semantic_group_results.csv
        deltas_vs_frozen_core.csv
        deltas_vs_capacity_control.csv
        semantic_group_summary.json
        <variant>/
            history.csv
            metrics.json
            validation_predictions.csv
            best_model.pt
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

GROUP_FIELDS = {
    "evolution_semantics": {
        "standardized": [],
        "unit_interval": [],
        "binary": [],
        "categorical": [
            "variant_class",
            "residue_class",
        ],
    },
    "extended_structure": {
        "standardized": [
            "rsa_raw",
            "rsa_x_gemme",
            "structure_weight_from_output",
        ],
        "unit_interval": [],
        "binary": [
            "aligned",
        ],
        "categorical": [],
    },
    "regional_context": {
        "standardized": [
            "gemme_segment_mean",
        ],
        "unit_interval": [
            "plddt_segment_mean",
        ],
        "binary": [],
        "categorical": [
            "gemme_segment_state",
            "plddt_segment_state",
        ],
    },
}

TRACEABILITY_ONLY = [
    "proteocast_uniprot",
    "mapping_source",
    "proteocast_position",
    "proteocast_mutation_key",
    "pdb_pos",
]

VARIANTS = {
    "capacity_control": [],
    "evolution_semantics": [
        "evolution_semantics",
    ],
    "extended_structure": [
        "extended_structure",
    ],
    "regional_context": [
        "regional_context",
    ],
    "evo_plus_structure": [
        "evolution_semantics",
        "extended_structure",
    ],
    "evo_plus_region": [
        "evolution_semantics",
        "regional_context",
    ],
    "structure_plus_region": [
        "extended_structure",
        "regional_context",
    ],
    "all_groups": [
        "evolution_semantics",
        "extended_structure",
        "regional_context",
    ],
}

DEFAULT_PROTOCOL = "mutation_grouped"
DEFAULT_SPLIT_SEED = 42
DEFAULT_UPSTREAM_MODEL_SEED = 45
DEFAULT_CORE_REFINER_SEED = 45
DEFAULT_ENRICHMENT_SEED = 45
DEFAULT_STRENGTH = 0.2
DEFAULT_EPOCHS = 500
DEFAULT_LR = 0.005
DEFAULT_PATIENCE = 80
THRESHOLD = 0.5

CORE_REFINER_INPUT = 6
CORE_REFINER_HIDDEN = 8
ENRICH_HIDDEN = 16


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


class NoPairwiseCoreRefiner(nn.Module):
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

    def forward(
        self,
        r_phys,
        r_evo,
        r_struct,
    ):
        zeros = torch.zeros_like(
            r_phys
        )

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
# Enrichment model
# ============================================================================

class SemanticGroupEnricher(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.encoder = nn.Linear(
            input_dim,
            ENRICH_HIDDEN,
        )

        self.output = nn.Linear(
            ENRICH_HIDDEN,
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
    x = np.asarray(
        x,
        dtype=np.float64,
    )

    return 1.0 / (
        1.0 + np.exp(-x)
    )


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
        return x, "unknown"

    mx = float(
        finite.max()
    )

    if mx <= 1.5:
        mode = "already_0_1"
    elif mx <= 100.5:
        x /= 100.0
        mode = "divided_by_100"
    else:
        raise ValueError(
            f"Unexpected {name} range, max={mx}"
        )

    return (
        np.clip(
            x,
            0.0,
            1.0,
        ),
        mode,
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
        [
            x,
            confidence,
        ]
    ).astype(
        np.float32
    )

    return (
        X,
        availability,
    )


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
# Build semantic group matrix
# ============================================================================

def build_semantic_group_matrix(
    pool,
    train_idx,
    r_phys,
    r_evo,
    r_struct,
    delta_core,
):
    """
    Build one fixed full input matrix:
        [4 core anchors] + [all semantic-group encoded features]

    Also return per-column group labels so each variant can zero-mask groups.
    """

    parts = []
    names = []
    groups = []
    manifest = []
    prep = {
        "groups": {},
        "traceability_only_not_predictive": TRACEABILITY_ONLY,
    }

    # ------------------------------------------------------------------------
    # Core anchors — always available
    # ------------------------------------------------------------------------

    core = np.column_stack(
        [
            r_phys,
            r_evo,
            r_struct,
            delta_core,
        ]
    ).astype(
        np.float32
    )

    core_names = [
        "core_r_phys",
        "core_r_evo",
        "core_r_struct",
        "core_delta_nonlinear",
    ]

    parts.append(core)

    for name in core_names:
        names.append(name)
        groups.append("core_anchor")
        manifest.append({
            "encoded_feature": name,
            "semantic_group": "core_anchor",
            "source_field": name,
            "role": "frozen core conditioning anchor",
        })

    # ------------------------------------------------------------------------
    # Semantic groups
    # ------------------------------------------------------------------------

    for group_name, spec in GROUP_FIELDS.items():
        prep["groups"][group_name] = {
            "standardized": {},
            "unit_interval": {},
            "binary": [],
            "categorical": {},
        }

        # Standardized continuous + missing indicator
        for col in spec["standardized"]:
            raw = pd.to_numeric(
                pool[col],
                errors="coerce",
            ).to_numpy(
                np.float64
            )

            train_obs = raw[
                train_idx
            ]

            train_obs = train_obs[
                np.isfinite(
                    train_obs
                )
            ]

            if len(train_obs) == 0:
                raise ValueError(
                    f"No finite train values for {col}"
                )

            median = float(
                np.median(
                    train_obs
                )
            )

            mean = float(
                np.mean(
                    train_obs
                )
            )

            std = float(
                np.std(
                    train_obs
                )
            )

            if std < 1e-12:
                std = 1.0

            missing = (
                ~np.isfinite(raw)
            ).astype(
                np.float32
            )

            filled = raw.copy()

            filled[
                ~np.isfinite(
                    filled
                )
            ] = median

            z = (
                (filled - mean)
                / std
            ).astype(
                np.float32
            )

            block = np.column_stack(
                [
                    z,
                    missing,
                ]
            )

            parts.append(
                block
            )

            for encoded, role in [
                (
                    f"{col}_z",
                    "standardized continuous biological context",
                ),
                (
                    f"{col}_missing",
                    "missingness / availability indicator",
                ),
            ]:
                names.append(
                    encoded
                )
                groups.append(
                    group_name
                )
                manifest.append({
                    "encoded_feature": encoded,
                    "semantic_group": group_name,
                    "source_field": col,
                    "role": role,
                })

            prep["groups"][
                group_name
            ]["standardized"][
                col
            ] = {
                "median": median,
                "mean": mean,
                "std": std,
            }

        # Unit interval confidence + missingness
        for col in spec[
            "unit_interval"
        ]:
            raw = pd.to_numeric(
                pool[col],
                errors="coerce",
            ).to_numpy(
                np.float64
            )

            x01, mode = normalize_01(
                raw,
                col,
            )

            missing = (
                ~np.isfinite(x01)
            ).astype(
                np.float32
            )

            x01[
                ~np.isfinite(x01)
            ] = 0.0

            block = np.column_stack(
                [
                    x01.astype(
                        np.float32
                    ),
                    missing,
                ]
            )

            parts.append(
                block
            )

            for encoded, role in [
                (
                    f"{col}_01",
                    "confidence / reliability context",
                ),
                (
                    f"{col}_missing",
                    "missingness / availability indicator",
                ),
            ]:
                names.append(
                    encoded
                )
                groups.append(
                    group_name
                )
                manifest.append({
                    "encoded_feature": encoded,
                    "semantic_group": group_name,
                    "source_field": col,
                    "role": role,
                })

            prep["groups"][
                group_name
            ]["unit_interval"][
                col
            ] = {
                "scale_mode": mode,
            }

        # Binary
        for col in spec[
            "binary"
        ]:
            x = bool_to_float(
                pool[col]
            )

            parts.append(
                x.reshape(
                    -1,
                    1,
                )
            )

            names.append(
                col
            )
            groups.append(
                group_name
            )
            manifest.append({
                "encoded_feature": col,
                "semantic_group": group_name,
                "source_field": col,
                "role": "binary reliability / context indicator",
            })

            prep["groups"][
                group_name
            ]["binary"].append(
                col
            )

        # Train-only categorical one-hot
        for col in spec[
            "categorical"
        ]:
            raw = (
                pool[col]
                .astype("string")
                .fillna(
                    "__MISSING__"
                )
                .astype(str)
                .to_numpy()
            )

            train_values = raw[
                train_idx
            ]

            categories = sorted(
                set(
                    train_values.tolist()
                )
            )

            if (
                "__MISSING__"
                not in categories
            ):
                categories.append(
                    "__MISSING__"
                )

            if (
                "__UNK__"
                not in categories
            ):
                categories.append(
                    "__UNK__"
                )

            cat_to_idx = {
                c: i
                for i, c
                in enumerate(
                    categories
                )
            }

            onehot = np.zeros(
                (
                    len(pool),
                    len(categories),
                ),
                dtype=np.float32,
            )

            for i, v in enumerate(
                raw
            ):
                key = (
                    v
                    if v in cat_to_idx
                    else "__UNK__"
                )

                onehot[
                    i,
                    cat_to_idx[key],
                ] = 1.0

            parts.append(
                onehot
            )

            for c in categories:
                encoded = (
                    f"{col}={c}"
                )

                names.append(
                    encoded
                )
                groups.append(
                    group_name
                )
                manifest.append({
                    "encoded_feature": encoded,
                    "semantic_group": group_name,
                    "source_field": col,
                    "role": "train-only one-hot categorical semantics",
                })

            prep["groups"][
                group_name
            ]["categorical"][
                col
            ] = {
                "categories": categories,
            }

    X = np.concatenate(
        parts,
        axis=1,
    ).astype(
        np.float32
    )

    if (
        X.shape[1]
        != len(names)
        or len(names)
        != len(groups)
    ):
        raise AssertionError(
            "Feature metadata mismatch."
        )

    prep[
        "full_input_dim"
    ] = int(
        X.shape[1]
    )

    prep[
        "feature_names"
    ] = names

    prep[
        "feature_groups"
    ] = groups

    return (
        X,
        names,
        groups,
        pd.DataFrame(
            manifest
        ),
        prep,
    )


def build_variant_mask(
    groups,
    active_groups,
):
    mask = np.zeros(
        len(groups),
        dtype=np.float32,
    )

    active = set(
        active_groups
    )

    for j, group in enumerate(
        groups
    ):
        if (
            group == "core_anchor"
            or group in active
        ):
            mask[j] = 1.0

    return mask


# ============================================================================
# Train one variant
# ============================================================================

def train_variant(
    *,
    variant_name,
    active_groups,
    X_full,
    feature_groups,
    z_d2,
    r_core,
    y,
    train_idx,
    val_idx,
    strength,
    model_seed,
    epochs,
    lr,
    patience,
    device,
    out_dir,
):
    seed_all(
        model_seed
    )

    mask = build_variant_mask(
        feature_groups,
        active_groups,
    )

    X = (
        X_full
        * mask.reshape(
            1,
            -1,
        )
    ).astype(
        np.float32
    )

    model = SemanticGroupEnricher(
        input_dim=X.shape[1]
    ).to(
        device
    )

    n_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4,
    )

    loss_fn = nn.BCEWithLogitsLoss()

    xtr = torch.from_numpy(
        X[train_idx]
    ).to(
        device
    )

    xva = torch.from_numpy(
        X[val_idx]
    ).to(
        device
    )

    zdtr = tensor_col(
        z_d2,
        train_idx,
        device,
    )

    zdva = tensor_col(
        z_d2,
        val_idx,
        device,
    )

    rctr = tensor_col(
        r_core,
        train_idx,
        device,
    )

    rcva = tensor_col(
        r_core,
        val_idx,
        device,
    )

    ytr = torch.from_numpy(
        y[train_idx]
        .astype(np.float32)
        .reshape(-1, 1)
    ).to(
        device
    )

    yva = torch.from_numpy(
        y[val_idx]
        .astype(np.float32)
        .reshape(-1, 1)
    ).to(
        device
    )

    baseline_loss = bce_logits(
        y[val_idx],
        z_d2[val_idx]
        + strength
        * np.tanh(
            r_core[val_idx]
        ),
    )

    best_loss = baseline_loss
    best_epoch = 0

    best_state = {
        k: v.detach().cpu().clone()
        for k, v
        in model.state_dict().items()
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
            xtr
        )

        z = (
            zdtr
            + strength
            * torch.tanh(
                rctr + delta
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
                + strength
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
            "roc_auc": vm[
                "roc_auc"
            ],
            "pr_auc": vm[
                "pr_auc"
            ],
            "f1": vm[
                "f1"
            ],
            "mcc": vm[
                "mcc"
            ],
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
                for k, v
                in model.state_dict().items()
            }

            no_improve = 0
        else:
            no_improve += 1

        if (
            epoch == 1
            or epoch % 25 == 0
            or no_improve >= patience
        ):
            print(
                f"{variant_name:24s} | "
                f"epoch {epoch:03d} | "
                f"train {float(train_loss):.6f} | "
                f"val {val_loss:.6f} | "
                f"AUC {vm['roc_auc']:.4f} | "
                f"AUPRC {vm['pr_auc']:.4f} | "
                f"F1 {vm['f1']:.4f} | "
                f"MCC {vm['mcc']:.4f}"
            )

        if (
            no_improve >= patience
        ):
            break

    variant_dir = (
        out_dir
        / variant_name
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
            "variant": variant_name,
            "active_groups": active_groups,
            "best_epoch": int(
                best_epoch
            ),
            "model_state_dict": best_state,
            "input_dim": int(
                X.shape[1]
            ),
            "new_trainable_parameters": int(
                n_params
            ),
            "feature_mask": mask,
            "strength": float(
                strength
            ),
        },
        variant_dir
        / "best_model.pt",
    )

    model.eval()

    with torch.no_grad():
        delta_all = (
            model(
                torch.from_numpy(
                    X
                ).to(device)
            )
            .squeeze(1)
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    z_final = (
        z_d2
        + strength
        * np.tanh(
            r_core
            + delta_all
        )
    )

    p_final = sigmoid_np(
        z_final
    )

    final_metrics = metrics(
        y[val_idx],
        p_final[val_idx],
    )

    pd.DataFrame({
        "training_row_index": val_idx,
        "label": y[val_idx],
        "probability": p_final[
            val_idx
        ],
        "extra_context_delta": delta_all[
            val_idx
        ],
    }).to_csv(
        variant_dir
        / "validation_predictions.csv",
        index=False,
    )

    result = {
        "variant": variant_name,
        "active_groups": active_groups,
        "new_trainable_parameters": int(
            n_params
        ),
        "best_epoch": int(
            best_epoch
        ),
        "epoch0_core_val_loss": float(
            baseline_loss
        ),
        "best_val_loss": float(
            best_loss
        ),
        **final_metrics,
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
        "--core-refiner-seed",
        type=int,
        default=DEFAULT_CORE_REFINER_SEED,
    )

    ap.add_argument(
        "--enrichment-seed",
        type=int,
        default=DEFAULT_ENRICHMENT_SEED,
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

    root = (
        args.project_root
        .resolve()
    )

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
        d2_dir
        / "best_model.pt",
        phys_dir
        / "best_model.pt",
        evo_dir
        / "best_evolution_conditioner.pt",
        evo_dir
        / "evolution_preprocessing.json",
        struct_dir
        / "best_structure_reliability_conditioner.pt",
        struct_dir
        / "structure_preprocessing.json",
        core_dir
        / "best_model.pt",
        core_dir
        / "validation_predictions.csv",
    ]

    for p in required:
        if not p.exists():
            raise FileNotFoundError(
                p
            )

    out_dir = (
        root
        / "outputs"
        / "final"
        / f"seed{args.upstream_model_seed}"
        / "semantic_group_enrichment"
        / upstream_tag
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------------------
    # Load aligned data
    # ------------------------------------------------------------------------

    pool = pd.read_csv(
        pool_path
    ).reset_index(
        drop=True
    )

    all_required_fields = []

    for spec in GROUP_FIELDS.values():
        all_required_fields += (
            spec["standardized"]
            + spec["unit_interval"]
            + spec["binary"]
            + spec["categorical"]
        )

    missing = [
        c
        for c in all_required_fields
        if c not in pool.columns
    ]

    if missing:
        raise ValueError(
            f"Missing semantic fields: {missing}"
        )

    d = np.load(
        feat_path
    )

    Xd = d[
        "X"
    ].astype(
        np.float32
    )

    y = d[
        "y"
    ].astype(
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
    # Reconstruct D2Deep
    # ------------------------------------------------------------------------

    seed_all(
        args.upstream_model_seed
    )

    d2_model = OriginalD2Deep().to(
        device
    )

    d2_obj = torch.load(
        d2_dir
        / "best_model.pt",
        map_location=device,
    )

    d2_model.load_state_dict(
        d2_obj[
            "model_state_dict"
        ]
    )

    z_d2 = infer_logits(
        d2_model,
        Xd,
        device,
    )

    # ------------------------------------------------------------------------
    # Reconstruct PhysChem
    # ------------------------------------------------------------------------

    Xp_raw = (
        pool[
            PHYS_COLS
        ]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .to_numpy(
            np.float64
        )
    )

    scaler = StandardScaler().fit(
        Xp_raw[
            train_idx
        ]
    )

    Xp = scaler.transform(
        Xp_raw
    )

    wp, bp = extract_physchem_state(
        phys_dir
        / "best_model.pt"
    )

    r_phys = (
        Xp @ wp + bp
    )

    # ------------------------------------------------------------------------
    # Reconstruct Evolution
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
        evo_obj[
            "model_state_dict"
        ]
    )

    evo_model.eval()

    with torch.no_grad():
        r_evo = (
            evo_model(
                torch.from_numpy(
                    Xe
                ).to(
                    device
                ),
                torch.from_numpy(
                    evo_available
                    .reshape(
                        -1,
                        1,
                    )
                ).to(
                    device
                ),
            )
            .squeeze(1)
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

    # ------------------------------------------------------------------------
    # Reconstruct StructureV2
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
        pool[
            BURIAL_COL
        ],
        errors="coerce",
    ).to_numpy(
        np.float64
    )

    plddt_raw = pd.to_numeric(
        pool[
            PLDDT_COL
        ],
        errors="coerce",
    ).to_numpy(
        np.float64
    )

    plddt01, _ = normalize_01(
        plddt_raw,
        PLDDT_COL,
    )

    struct_available = (
        np.isfinite(
            burial_raw
        )
        & np.isfinite(
            plddt01
        )
    ).astype(
        np.float32
    )

    bmed = float(
        struct_prep[
            "burial_training_median"
        ]
    )

    bmean = float(
        struct_prep[
            "burial_training_mean"
        ]
    )

    bstd = max(
        float(
            struct_prep[
                "burial_training_std"
            ]
        ),
        1e-12,
    )

    burial = burial_raw.copy()

    burial[
        ~np.isfinite(
            burial
        )
    ] = bmed

    burial_z = (
        (
            burial - bmean
        )
        / bstd
    ).astype(
        np.float32
    ).reshape(
        -1,
        1,
    )

    plddt01[
        ~np.isfinite(
            plddt01
        )
    ] = 0.0

    struct_rel = (
        plddt01
        .astype(
            np.float32
        )
        .reshape(
            -1,
            1,
        )
    )

    struct_model = (
        StructureReliabilityConditioner()
        .to(
            device
        )
    )

    struct_obj = torch.load(
        struct_dir
        / "best_structure_reliability_conditioner.pt",
        map_location=device,
    )

    struct_model.load_state_dict(
        struct_obj[
            "model_state_dict"
        ]
    )

    struct_model.eval()

    with torch.no_grad():
        r_struct = (
            struct_model(
                torch.from_numpy(
                    burial_z
                ).to(
                    device
                ),
                torch.from_numpy(
                    struct_rel
                ).to(
                    device
                ),
                torch.from_numpy(
                    struct_available
                    .reshape(
                        -1,
                        1,
                    )
                ).to(
                    device
                ),
            )
            .squeeze(1)
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

    # ------------------------------------------------------------------------
    # Reconstruct frozen no-pairwise core refiner
    # ------------------------------------------------------------------------

    core_model = (
        NoPairwiseCoreRefiner()
        .to(
            device
        )
    )

    core_obj = torch.load(
        core_dir
        / "best_model.pt",
        map_location=device,
    )

    core_model.load_state_dict(
        core_obj[
            "model_state_dict"
        ]
    )

    core_model.eval()

    def all_col(x):
        return torch.from_numpy(
            np.asarray(
                x,
                dtype=np.float32,
            ).reshape(
                -1,
                1,
            )
        ).to(
            device
        )

    with torch.no_grad():
        delta_core = (
            core_model(
                all_col(
                    r_phys
                ),
                all_col(
                    r_evo
                ),
                all_col(
                    r_struct
                ),
            )
            .squeeze(1)
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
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
        * np.tanh(
            r_core
        )
    )

    p_core = sigmoid_np(
        z_core
    )

    # Exact sanity check against Stage 33A saved predictions.
    saved = pd.read_csv(
        core_dir
        / "validation_predictions.csv"
    )

    saved_idx = pd.to_numeric(
        saved[
            "training_row_index"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    saved_prob = pd.to_numeric(
        saved[
            "probability"
        ],
        errors="raise",
    ).to_numpy(
        float
    )

    core_err = float(
        np.max(
            np.abs(
                p_core[
                    saved_idx
                ]
                - saved_prob
            )
        )
    )

    if core_err > 2e-5:
        raise AssertionError(
            f"Core reconstruction error={core_err}"
        )

    core_metrics = metrics(
        y[
            val_idx
        ],
        p_core[
            val_idx
        ],
    )

    core_val_loss = bce_logits(
        y[
            val_idx
        ],
        z_core[
            val_idx
        ],
    )

    # ------------------------------------------------------------------------
    # Build fixed semantic matrix
    # ------------------------------------------------------------------------

    (
        X_full,
        feature_names,
        feature_groups,
        manifest,
        preprocessing,
    ) = build_semantic_group_matrix(
        pool=pool,
        train_idx=train_idx,
        r_phys=r_phys,
        r_evo=r_evo,
        r_struct=r_struct,
        delta_core=delta_core,
    )

    manifest.to_csv(
        out_dir
        / "feature_manifest.csv",
        index=False,
    )

    (
        out_dir
        / "semantic_preprocessing.json"
    ).write_text(
        json.dumps(
            preprocessing,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------------
    # Train variants
    # ------------------------------------------------------------------------

    results = []

    for (
        variant_name,
        active_groups,
    ) in VARIANTS.items():

        print()
        print(
            "=" * 128
        )
        print(
            "SEMANTIC GROUP VARIANT:",
            variant_name,
        )
        print(
            "Active groups:",
            active_groups
            if active_groups
            else "[capacity control only]",
        )
        print(
            "=" * 128
        )

        row = train_variant(
            variant_name=variant_name,
            active_groups=active_groups,
            X_full=X_full,
            feature_groups=feature_groups,
            z_d2=z_d2,
            r_core=r_core,
            y=y,
            train_idx=train_idx,
            val_idx=val_idx,
            strength=args.strength,
            model_seed=args.enrichment_seed,
            epochs=args.epochs,
            lr=args.lr,
            patience=args.patience,
            device=device,
            out_dir=out_dir,
        )

        results.append(
            row
        )

        print(
            f"{variant_name}: "
            f"AUC={row['roc_auc']:.6f} | "
            f"AUPRC={row['pr_auc']:.6f} | "
            f"F1={row['f1']:.6f} | "
            f"MCC={row['mcc']:.6f} | "
            f"loss={row['best_val_loss']:.6f} | "
            f"best_epoch={row['best_epoch']}"
        )

    result_table = pd.DataFrame(
        results
    )

    result_table.to_csv(
        out_dir
        / "semantic_group_results.csv",
        index=False,
    )

    # ------------------------------------------------------------------------
    # Delta vs frozen core
    # ------------------------------------------------------------------------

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

    delta_core_rows = []

    for _, row in result_table.iterrows():
        out_row = {
            "variant": row[
                "variant"
            ],
            "best_val_loss_change_vs_core": float(
                row[
                    "best_val_loss"
                ]
                - core_val_loss
            ),
        }

        for m in metric_cols:
            out_row[
                f"delta_{m}_vs_core"
            ] = float(
                row[m]
                - core_metrics[m]
            )

        delta_core_rows.append(
            out_row
        )

    delta_core_df = pd.DataFrame(
        delta_core_rows
    )

    delta_core_df.to_csv(
        out_dir
        / "deltas_vs_frozen_core.csv",
        index=False,
    )

    # ------------------------------------------------------------------------
    # Delta vs capacity control
    # ------------------------------------------------------------------------

    capacity = (
        result_table[
            result_table[
                "variant"
            ]
            == "capacity_control"
        ]
        .iloc[0]
    )

    delta_capacity_rows = []

    for _, row in result_table.iterrows():
        if (
            row["variant"]
            == "capacity_control"
        ):
            continue

        out_row = {
            "variant": row[
                "variant"
            ],
            "best_val_loss_change_vs_capacity": float(
                row[
                    "best_val_loss"
                ]
                - capacity[
                    "best_val_loss"
                ]
            ),
        }

        for m in metric_cols:
            out_row[
                f"delta_{m}_vs_capacity"
            ] = float(
                row[m]
                - capacity[m]
            )

        delta_capacity_rows.append(
            out_row
        )

    delta_capacity_df = pd.DataFrame(
        delta_capacity_rows
    )

    delta_capacity_df.to_csv(
        out_dir
        / "deltas_vs_capacity_control.csv",
        index=False,
    )

    # ------------------------------------------------------------------------
    # Summary JSON
    # ------------------------------------------------------------------------

    summary = {
        "experiment": (
            "Stage 34B - Semantic Group Enrichment"
        ),
        "protocol": args.protocol,
        "split_seed": int(
            args.split_seed
        ),
        "upstream_model_seed": int(
            args.upstream_model_seed
        ),
        "core_refiner_seed": int(
            args.core_refiner_seed
        ),
        "enrichment_seed": int(
            args.enrichment_seed
        ),
        "strength": float(
            args.strength
        ),
        "frozen_core_val_loss": float(
            core_val_loss
        ),
        "frozen_core_metrics": core_metrics,
        "core_reconstruction_max_error": core_err,
        "semantic_input_dim": int(
            X_full.shape[1]
        ),
        "group_definition": GROUP_FIELDS,
        "variants": VARIANTS,
        "traceability_only": TRACEABILITY_ONLY,
        "results": results,
        "deltas_vs_frozen_core": delta_core_rows,
        "deltas_vs_capacity_control": delta_capacity_rows,
    }

    (
        out_dir
        / "semantic_group_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------------
    # Console summary
    # ------------------------------------------------------------------------

    print()
    print(
        "=" * 170
    )
    print(
        "STAGE 34B — SEMANTIC GROUP ENRICHMENT SUMMARY"
    )
    print(
        "=" * 170
    )

    print()
    print(
        "FROZEN CORE"
    )
    print(
        "-" * 170
    )

    core_display = {
        "val_loss": core_val_loss,
        **{
            k: core_metrics[k]
            for k in metric_cols
        },
    }

    print(
        pd.DataFrame(
            [core_display]
        ).to_string(
            index=False
        )
    )

    print()
    print(
        "ABSOLUTE PERFORMANCE"
    )
    print(
        "-" * 170
    )

    display_cols = [
        "variant",
        "best_epoch",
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

    print(
        result_table[
            display_cols
        ].to_string(
            index=False
        )
    )

    print()
    print(
        "DELTAS VS FROZEN CORE"
    )
    print(
        "-" * 170
    )

    print(
        delta_core_df.to_string(
            index=False
        )
    )

    print()
    print(
        "DELTAS VS CAPACITY CONTROL"
    )
    print(
        "-" * 170
    )

    print(
        delta_capacity_df.to_string(
            index=False
        )
    )

    print()
    print(
        "SEMANTIC GROUPS"
    )
    print(
        "-" * 170
    )

    for group_name, spec in GROUP_FIELDS.items():
        fields = (
            spec["standardized"]
            + spec["unit_interval"]
            + spec["binary"]
            + spec["categorical"]
        )

        print(
            f"{group_name}: "
            + ", ".join(
                fields
            )
        )

    print()
    print(
        "TRACEABILITY / QC ONLY:"
    )

    for x in TRACEABILITY_ONLY:
        print(
            "  -",
            x,
        )

    print()
    print(
        f"Core reconstruction error: {core_err}"
    )

    print(
        "=" * 170
    )


if __name__ == "__main__":
    main()
