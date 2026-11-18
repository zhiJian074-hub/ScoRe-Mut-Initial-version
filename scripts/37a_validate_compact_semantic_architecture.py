#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
37a_validate_compact_semantic_architecture.py

Stage 37A — Compact Semantic Architecture Freeze Validation

Background
----------
Stage 36B showed that the remaining extended-structure fields
(rsa_raw, rsa_x_gemme, aligned, structure_weight_from_output)
do not improve the selected semantic model even after role reassignment.

Important nuance
----------------
Stage 36A's "no_extended_structure" variant still kept THREE trainable
experts. The Extended-Structure expert received zero semantic inputs but
still received frozen core anchors and therefore acted as a capacity-only
expert.

Before architecture freeze, we must determine whether this third
capacity-only expert is actually necessary.

This stage compares, across matched seeds:

1) full_three_expert_adaptive
   Evolution Semantics + Extended Structure + Region
   3 experts, adaptive 3-way gate

2) masked_three_expert_adaptive
   Evolution Semantics + Region
   Extended-Structure semantic inputs zero
   3 experts, adaptive 3-way gate
   = exact architecture concept used by Stage 36A "no_extended_structure"

3) compact_two_expert_adaptive
   Evolution Semantics + Region only
   TRUE 2-expert architecture
   adaptive 2-way gate

4) compact_two_expert_equal
   Same two semantic experts
   fixed 50/50 gate
   -> tests adaptive gating

5) compact_two_expert_capacity
   Same compact 2-expert architecture and parameter count,
   but BOTH semantic inputs are zero
   -> tests semantic information vs network capacity

All expert output layers are zero-initialized:
    epoch 0 == frozen BioD2Deep core

Default seeds
-------------
42, 43, 44, 45, 46

Run
---
python scripts/37a_validate_compact_semantic_architecture.py

Outputs
-------
outputs/final/seed45/compact_semantic_architecture/
    mutation_grouped_split42_model45/
        per_seed_metrics.csv
        aggregate_metrics.csv
        paired_comparisons.csv
        win_counts.csv
        gate_summary.csv
        architecture_freeze_summary.json
        <variant>/seedXX/...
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
    PHYS_COLS += [
        f"WT_{p}",
        f"MUT_{p}",
        f"DELTA_{p}",
    ]

EVOL_CONT_COLS = [
    "gemme_variant_score",
    "gemme_mean",
]
CONF_COL = "local_confidence"

BURIAL_COL = "burial_weight"
PLDDT_COL = "plddt"

GROUP_SPECS = {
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

DEFAULT_PROTOCOL = "mutation_grouped"
DEFAULT_SPLIT_SEED = 42
DEFAULT_UPSTREAM_MODEL_SEED = 45
DEFAULT_CORE_REFINER_SEED = 45
DEFAULT_SEEDS = [42, 43, 44, 45, 46]
DEFAULT_STRENGTH = 0.2
DEFAULT_EPOCHS = 500
DEFAULT_LR = 0.005
DEFAULT_PATIENCE = 80
THRESHOLD = 0.5

CORE_REFINER_INPUT = 6
CORE_REFINER_HIDDEN = 8
CORE_ANCHOR_DIM = 4
EXPERT_HIDDEN = 8

VARIANTS = {
    "full_three_expert_adaptive": {
        "experts": [
            "evolution_semantics",
            "extended_structure",
            "regional_context",
        ],
        "semantic_active": [
            "evolution_semantics",
            "extended_structure",
            "regional_context",
        ],
        "adaptive_gate": True,
    },
    "masked_three_expert_adaptive": {
        "experts": [
            "evolution_semantics",
            "extended_structure",
            "regional_context",
        ],
        "semantic_active": [
            "evolution_semantics",
            "regional_context",
        ],
        "adaptive_gate": True,
    },
    "compact_two_expert_adaptive": {
        "experts": [
            "evolution_semantics",
            "regional_context",
        ],
        "semantic_active": [
            "evolution_semantics",
            "regional_context",
        ],
        "adaptive_gate": True,
    },
    "compact_two_expert_equal": {
        "experts": [
            "evolution_semantics",
            "regional_context",
        ],
        "semantic_active": [
            "evolution_semantics",
            "regional_context",
        ],
        "adaptive_gate": False,
    },
    "compact_two_expert_capacity": {
        "experts": [
            "evolution_semantics",
            "regional_context",
        ],
        "semantic_active": [],
        "adaptive_gate": True,
    },
}


# ============================================================================
# Frozen upstream models
# ============================================================================

class OriginalD2Deep(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(
            D2DEEP_DIM,
            H1,
        )

        self.bn1 = nn.BatchNorm1d(
            H1
        )

        self.fc2 = nn.Linear(
            H1,
            H2,
        )

        self.bn2 = nn.BatchNorm1d(
            H2
        )

        self.out = nn.Linear(
            H2,
            1,
        )

        self.relu = nn.ReLU()

        self.drop = nn.Dropout(
            DROPOUT
        )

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

        self.linear = nn.Linear(
            3,
            1,
        )

    def forward(
        self,
        x,
        availability,
    ):
        return (
            availability
            * self.linear(x)
        )


class StructureReliabilityConditioner(nn.Module):
    def __init__(self):
        super().__init__()

        self.linear = nn.Linear(
            1,
            1,
        )

    def forward(
        self,
        burial_z,
        reliability,
        availability,
    ):
        return (
            availability
            * reliability
            * self.linear(
                burial_z
            )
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
        zero = torch.zeros_like(
            r_phys
        )

        q = torch.cat(
            [
                r_phys,
                r_evo,
                r_struct,
                zero,
                zero,
                zero,
            ],
            dim=1,
        )

        h = torch.tanh(
            self.local_encoder(
                q
            )
        )

        return torch.tanh(
            self.output(
                h
            )
        )


# ============================================================================
# Configurable expert architecture
# ============================================================================

class ScalarExpert(nn.Module):
    def __init__(
        self,
        input_dim,
    ):
        super().__init__()

        self.encoder = nn.Linear(
            input_dim,
            EXPERT_HIDDEN,
        )

        self.output = nn.Linear(
            EXPERT_HIDDEN,
            1,
        )

        nn.init.xavier_normal_(
            self.encoder.weight
        )

        nn.init.zeros_(
            self.encoder.bias
        )

        # exact frozen-core baseline
        nn.init.zeros_(
            self.output.weight
        )

        nn.init.zeros_(
            self.output.bias
        )

    def forward(
        self,
        x,
    ):
        h = torch.tanh(
            self.encoder(
                x
            )
        )

        return torch.tanh(
            self.output(
                h
            )
        )


class ConfigurableSemanticFusion(nn.Module):
    def __init__(
        self,
        group_dims,
        expert_names,
        adaptive_gate,
    ):
        super().__init__()

        self.expert_names = list(
            expert_names
        )

        self.adaptive_gate = bool(
            adaptive_gate
        )

        self.experts = nn.ModuleDict({
            g: ScalarExpert(
                CORE_ANCHOR_DIM
                + group_dims[g]
            )
            for g in self.expert_names
        })

        self.gate = nn.Linear(
            CORE_ANCHOR_DIM,
            len(
                self.expert_names
            ),
        )

        nn.init.zeros_(
            self.gate.weight
        )

        nn.init.zeros_(
            self.gate.bias
        )

    def forward(
        self,
        core_anchor,
        group_inputs,
        return_details=False,
    ):
        outs = []

        for g in self.expert_names:
            x = torch.cat(
                [
                    core_anchor,
                    group_inputs[g],
                ],
                dim=1,
            )

            outs.append(
                self.experts[g](
                    x
                )
            )

        outs = torch.cat(
            outs,
            dim=1,
        )

        if self.adaptive_gate:
            gates = torch.softmax(
                self.gate(
                    core_anchor
                ),
                dim=1,
            )
        else:
            gates = torch.full_like(
                outs,
                1.0 / len(
                    self.expert_names
                ),
            )

        delta = torch.sum(
            gates * outs,
            dim=1,
            keepdim=True,
        )

        if return_details:
            return (
                delta,
                gates,
                outs,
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


def get_indices(
    splits,
    protocol,
):
    prefix = {
        "row_stratified": "row",
        "mutation_grouped": "mutation",
        "canonical_grouped": "canonical",
    }[protocol]

    return (
        splits[
            f"{prefix}_train_idx"
        ].astype(np.int64),
        splits[
            f"{prefix}_val_idx"
        ].astype(np.int64),
    )


def sigmoid_np(x):
    x = np.asarray(
        x,
        dtype=np.float64,
    )

    return 1.0 / (
        1.0
        + np.exp(
            -x
        )
    )


def bool_to_float(
    series,
):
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
            .to_numpy(
                np.float32
            )
            > 0
        ).astype(
            np.float32
        )

    true_set = {
        "true",
        "t",
        "yes",
        "y",
        "1",
    }

    false_set = {
        "false",
        "f",
        "no",
        "n",
        "0",
        "",
        "nan",
        "none",
        "<na>",
    }

    out = []

    for v in series:
        if pd.isna(v):
            out.append(
                0.0
            )
            continue

        s = str(
            v
        ).strip().lower()

        if s in true_set:
            out.append(
                1.0
            )
        elif s in false_set:
            out.append(
                0.0
            )
        else:
            raise ValueError(
                f"Unknown boolean value: {v!r}"
            )

    return np.asarray(
        out,
        dtype=np.float32,
    )


def normalize_01(
    raw,
    name,
):
    x = raw.astype(
        np.float64
    ).copy()

    finite = x[
        np.isfinite(
            x
        )
    ]

    if len(
        finite
    ) == 0:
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
            f"Unexpected {name} range max={mx}"
        )

    return np.clip(
        x,
        0.0,
        1.0,
    )


def metrics(
    y,
    p,
):
    y = np.asarray(
        y,
        dtype=int,
    )

    p = np.asarray(
        p,
        dtype=float,
    )

    pred = (
        p
        >= THRESHOLD
    ).astype(
        int
    )

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[
            0,
            1,
        ],
    ).ravel()

    return {
        "roc_auc": float(
            roc_auc_score(
                y,
                p,
            )
        ),
        "pr_auc": float(
            average_precision_score(
                y,
                p,
            )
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
            tn / (
                tn + fp
            )
        ) if (
            tn + fp
        ) else float(
            "nan"
        ),
    }


def bce_logits(
    y,
    z,
):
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
            np.maximum(
                z,
                0,
            )
            - z * y
            + np.log1p(
                np.exp(
                    -np.abs(
                        z
                    )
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
                    start
                    + batch_size
                ]
            ).to(
                device
            )

            out.append(
                model(
                    xb
                )
                .squeeze(
                    1
                )
                .cpu()
                .numpy()
            )

    return np.concatenate(
        out
    ).astype(
        np.float64
    )


def extract_physchem_state(
    path,
):
    obj = torch.load(
        path,
        map_location="cpu",
    )

    state = obj.get(
        "model_state_dict",
        obj,
    )

    candidates = [
        (
            k,
            v,
        )
        for k, v
        in state.items()
        if torch.is_tensor(
            v
        )
        and tuple(
            v.shape
        ) == (
            1,
            15,
        )
    ]

    if len(
        candidates
    ) != 1:
        raise RuntimeError(
            "Could not identify PhysChem 15->1 layer."
        )

    wk, wt = candidates[
        0
    ]

    bk = (
        wk.rsplit(
            ".",
            1,
        )[0]
        + ".bias"
    )

    return (
        wt.detach()
        .cpu()
        .numpy()
        .reshape(
            15
        )
        .astype(
            np.float64
        ),
        float(
            state[
                bk
            ]
            .detach()
            .cpu()
            .reshape(
                -1
            )[0]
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
        pool[
            EVOL_CONT_COLS
        ]
        .apply(
            pd.to_numeric,
            errors="coerce",
        )
        .to_numpy(
            np.float64
        )
    )

    availability = (
        np.isfinite(
            raw
        )
        .all(
            axis=1
        )
        .astype(
            np.float32
        )
    )

    x = raw.copy()

    for j, col in enumerate(
        EVOL_CONT_COLS
    ):
        info = prep[
            "fields"
        ][col]

        median = float(
            info[
                "median_for_missing"
            ]
        )

        mean = float(
            info[
                "mean"
            ]
        )

        std = max(
            float(
                info[
                    "std"
                ]
            ),
            1e-12,
        )

        miss = ~np.isfinite(
            x[
                :,
                j,
            ]
        )

        x[
            miss,
            j,
        ] = median

        x[
            :,
            j,
        ] = (
            x[
                :,
                j,
            ]
            - mean
        ) / std

    confidence = bool_to_float(
        pool[
            CONF_COL
        ]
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
            x[
                idx
            ],
            dtype=np.float32,
        ).reshape(
            -1,
            1,
        )
    ).to(
        device
    )


def build_group_matrices(
    pool,
    train_idx,
):
    matrices = {}
    feature_names = {}

    for group_name, spec in GROUP_SPECS.items():
        parts = []
        names = []

        for col in spec[
            "standardized"
        ]:
            raw = pd.to_numeric(
                pool[
                    col
                ],
                errors="coerce",
            ).to_numpy(
                np.float64
            )

            obs = raw[
                train_idx
            ]

            obs = obs[
                np.isfinite(
                    obs
                )
            ]

            if len(
                obs
            ) == 0:
                raise ValueError(
                    f"No finite train values for {col}"
                )

            median = float(
                np.median(
                    obs
                )
            )

            mean = float(
                np.mean(
                    obs
                )
            )

            std = float(
                np.std(
                    obs
                )
            )

            if std < 1e-12:
                std = 1.0

            missing = (
                ~np.isfinite(
                    raw
                )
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
                (
                    filled
                    - mean
                )
                / std
            ).astype(
                np.float32
            )

            parts += [
                z.reshape(
                    -1,
                    1,
                ),
                missing.reshape(
                    -1,
                    1,
                ),
            ]

            names += [
                f"{col}_z",
                f"{col}_missing",
            ]

        for col in spec[
            "unit_interval"
        ]:
            raw = pd.to_numeric(
                pool[
                    col
                ],
                errors="coerce",
            ).to_numpy(
                np.float64
            )

            x01 = normalize_01(
                raw,
                col,
            )

            missing = (
                ~np.isfinite(
                    x01
                )
            ).astype(
                np.float32
            )

            x01[
                ~np.isfinite(
                    x01
                )
            ] = 0.0

            parts += [
                x01.astype(
                    np.float32
                ).reshape(
                    -1,
                    1,
                ),
                missing.reshape(
                    -1,
                    1,
                ),
            ]

            names += [
                f"{col}_01",
                f"{col}_missing",
            ]

        for col in spec[
            "binary"
        ]:
            x = bool_to_float(
                pool[
                    col
                ]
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

        for col in spec[
            "categorical"
        ]:
            raw = (
                pool[
                    col
                ]
                .astype(
                    "string"
                )
                .fillna(
                    "__MISSING__"
                )
                .astype(
                    str
                )
                .to_numpy()
            )

            categories = sorted(
                set(
                    raw[
                        train_idx
                    ].tolist()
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

            lookup = {
                c: i
                for i, c
                in enumerate(
                    categories
                )
            }

            onehot = np.zeros(
                (
                    len(
                        pool
                    ),
                    len(
                        categories
                    ),
                ),
                dtype=np.float32,
            )

            for i, value in enumerate(
                raw
            ):
                key = (
                    value
                    if value
                    in lookup
                    else "__UNK__"
                )

                onehot[
                    i,
                    lookup[
                        key
                    ],
                ] = 1.0

            parts.append(
                onehot
            )

            names += [
                f"{col}={c}"
                for c in categories
            ]

        matrices[
            group_name
        ] = np.concatenate(
            parts,
            axis=1,
        ).astype(
            np.float32
        )

        feature_names[
            group_name
        ] = names

    return (
        matrices,
        feature_names,
    )


# ============================================================================
# Train one variant
# ============================================================================

def train_one(
    *,
    variant_name,
    config,
    seed,
    core_anchor_np,
    group_mats,
    z_d2,
    r_core,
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
    seed_all(
        seed
    )

    group_dims = {
        g: int(
            x.shape[
                1
            ]
        )
        for g, x
        in group_mats.items()
    }

    model = ConfigurableSemanticFusion(
        group_dims=group_dims,
        expert_names=config[
            "experts"
        ],
        adaptive_gate=config[
            "adaptive_gate"
        ],
    ).to(
        device
    )

    n_params = sum(
        p.numel()
        for p
        in model.parameters()
        if p.requires_grad
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4,
    )

    loss_fn = nn.BCEWithLogitsLoss()

    core_tr = torch.from_numpy(
        core_anchor_np[
            train_idx
        ]
    ).to(
        device
    )

    core_va = torch.from_numpy(
        core_anchor_np[
            val_idx
        ]
    ).to(
        device
    )

    active = set(
        config[
            "semantic_active"
        ]
    )

    group_tr = {}
    group_va = {}

    for g in config[
        "experts"
    ]:
        x = group_mats[
            g
        ]

        if g in active:
            group_tr[
                g
            ] = torch.from_numpy(
                x[
                    train_idx
                ]
            ).to(
                device
            )

            group_va[
                g
            ] = torch.from_numpy(
                x[
                    val_idx
                ]
            ).to(
                device
            )

        else:
            group_tr[
                g
            ] = torch.zeros(
                (
                    len(
                        train_idx
                    ),
                    x.shape[
                        1
                    ],
                ),
                dtype=torch.float32,
                device=device,
            )

            group_va[
                g
            ] = torch.zeros(
                (
                    len(
                        val_idx
                    ),
                    x.shape[
                        1
                    ],
                ),
                dtype=torch.float32,
                device=device,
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

    rc_tr = tensor_col(
        r_core,
        train_idx,
        device,
    )

    rc_va = tensor_col(
        r_core,
        val_idx,
        device,
    )

    ytr = torch.from_numpy(
        y[
            train_idx
        ]
        .astype(
            np.float32
        )
        .reshape(
            -1,
            1,
        )
    ).to(
        device
    )

    yva = torch.from_numpy(
        y[
            val_idx
        ]
        .astype(
            np.float32
        )
        .reshape(
            -1,
            1,
        )
    ).to(
        device
    )

    baseline_loss = bce_logits(
        y[
            val_idx
        ],
        z_d2[
            val_idx
        ]
        + strength
        * np.tanh(
            r_core[
                val_idx
            ]
        ),
    )

    best_loss = baseline_loss
    best_epoch = 0

    best_state = {
        k: v.detach()
        .cpu()
        .clone()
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
            core_tr,
            group_tr,
        )

        z = (
            zd_tr
            + strength
            * torch.tanh(
                rc_tr
                + delta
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
            (
                delta_va,
                gates_va,
                experts_va,
            ) = model(
                core_va,
                group_va,
                return_details=True,
            )

            zva = (
                zd_va
                + strength
                * torch.tanh(
                    rc_va
                    + delta_va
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
                .squeeze(
                    1
                )
                .cpu()
                .numpy()
            )

        vm = metrics(
            y[
                val_idx
            ],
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
        })

        if (
            val_loss
            < best_loss
            - 1e-8
        ):
            best_loss = val_loss
            best_epoch = epoch

            best_state = {
                k: v.detach()
                .cpu()
                .clone()
                for k, v
                in model.state_dict().items()
            }

            no_improve = 0

        else:
            no_improve += 1

        if (
            no_improve
            >= patience
        ):
            break

    model.load_state_dict(
        best_state
    )

    model.eval()

    with torch.no_grad():
        (
            delta_va,
            gates_va,
            experts_va,
        ) = model(
            core_va,
            group_va,
            return_details=True,
        )

        zva = (
            zd_va
            + strength
            * torch.tanh(
                rc_va
                + delta_va
            )
        )

        pva = (
            torch.sigmoid(
                zva
            )
            .squeeze(
                1
            )
            .cpu()
            .numpy()
        )

        gates_np = (
            gates_va
            .cpu()
            .numpy()
        )

        experts_np = (
            experts_va
            .cpu()
            .numpy()
        )

    vm = metrics(
        y[
            val_idx
        ],
        pva,
    )

    run_dir = (
        out_dir
        / variant_name
        / f"seed{seed}"
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(
        history
    ).to_csv(
        run_dir
        / "history.csv",
        index=False,
    )

    torch.save(
        {
            "variant": variant_name,
            "seed": int(
                seed
            ),
            "configuration": config,
            "best_epoch": int(
                best_epoch
            ),
            "model_state_dict": best_state,
            "new_trainable_parameters": int(
                n_params
            ),
        },
        run_dir
        / "best_model.pt",
    )

    # Generic gate columns.
    pred_df = pd.DataFrame({
        "training_row_index": val_idx,
        "label": y[
            val_idx
        ],
        "probability": pva,
    })

    for j, g in enumerate(
        config[
            "experts"
        ]
    ):
        pred_df[
            f"gate_{g}"
        ] = gates_np[
            :,
            j,
        ]

        pred_df[
            f"expert_{g}"
        ] = experts_np[
            :,
            j,
        ]

    pred_df.to_csv(
        run_dir
        / "validation_predictions.csv",
        index=False,
    )

    result = {
        "variant": variant_name,
        "seed": int(
            seed
        ),
        "n_experts": int(
            len(
                config[
                    "experts"
                ]
            )
        ),
        "adaptive_gate": bool(
            config[
                "adaptive_gate"
            ]
        ),
        "new_trainable_parameters": int(
            n_params
        ),
        "best_epoch": int(
            best_epoch
        ),
        "best_val_loss": float(
            best_loss
        ),
        **vm,
    }

    for j, g in enumerate(
        config[
            "experts"
        ]
    ):
        result[
            f"mean_gate_{g}"
        ] = float(
            gates_np[
                :,
                j,
            ].mean()
        )

        result[
            f"sd_gate_{g}"
        ] = float(
            gates_np[
                :,
                j,
            ].std()
        )

        result[
            f"mean_abs_expert_{g}"
        ] = float(
            np.abs(
                experts_np[
                    :,
                    j,
                ]
            ).mean()
        )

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
        default=Path(
            __file__
        ).resolve().parents[
            1
        ],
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
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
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
        f"model{args.upstream_model_seed}"
    )

    pool_path = (
        root
        / "data/processed/training/d2deep_training_pool_2200.csv"
    )

    feat_path = (
        root
        / "data/features/d2deep/d2deep_official_2200.npz"
    )

    split_path = (
        root
        / "data/processed/splits"
        / f"d2deep_split_indices_seed{args.split_seed}.npz"
    )

    d2_dir = (
        root
        / "outputs/training_v2/original_d2deep"
        / tag
    )

    phys_dir = (
        root
        / "outputs/training_v3/physchem_linear_residual"
        / tag
    )

    evo_dir = (
        root
        / "outputs/final"
        / f"seed{args.upstream_model_seed}"
        / "proteocast_local_evolution"
        / tag
    )

    struct_dir = (
        root
        / "outputs/final"
        / f"seed{args.upstream_model_seed}"
        / "proteocast_structure_v2"
        / tag
    )

    core_dir = (
        root
        / "outputs/final"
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
    ]

    for p in required:
        if not p.exists():
            raise FileNotFoundError(
                p
            )

    out_dir = (
        root
        / "outputs/final"
        / f"seed{args.upstream_model_seed}"
        / "compact_semantic_architecture"
        / tag
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    pool = pd.read_csv(
        pool_path
    ).reset_index(
        drop=True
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
    # D2Deep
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
    # PhysChem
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
        Xp
        @ wp
        + bp
    )

    # ------------------------------------------------------------------------
    # Evolution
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
            .squeeze(
                1
            )
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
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

    plddt = normalize_01(
        plddt_raw,
        PLDDT_COL,
    )

    struct_available = (
        np.isfinite(
            burial_raw
        )
        & np.isfinite(
            plddt
        )
    ).astype(
        np.float32
    )

    med = float(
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
        ~np.isfinite(
            burial
        )
    ] = med

    burial_z = (
        (
            burial
            - mean
        )
        / std
    ).astype(
        np.float32
    ).reshape(
        -1,
        1,
    )

    plddt[
        ~np.isfinite(
            plddt
        )
    ] = 0.0

    plddt = plddt.astype(
        np.float32
    ).reshape(
        -1,
        1,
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
                    plddt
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
            .squeeze(
                1
            )
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

    # ------------------------------------------------------------------------
    # No-pairwise frozen core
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

    def col_all(x):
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
                col_all(
                    r_phys
                ),
                col_all(
                    r_evo
                ),
                col_all(
                    r_struct
                ),
            )
            .squeeze(
                1
            )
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

    core_metrics = metrics(
        y[
            val_idx
        ],
        p_core[
            val_idx
        ],
    )

    core_loss = bce_logits(
        y[
            val_idx
        ],
        z_core[
            val_idx
        ],
    )

    # ------------------------------------------------------------------------
    # Semantic groups
    # ------------------------------------------------------------------------

    group_mats, feature_names = build_group_matrices(
        pool,
        train_idx,
    )

    group_dims = {
        g: int(
            x.shape[
                1
            ]
        )
        for g, x
        in group_mats.items()
    }

    core_anchor_np = np.column_stack(
        [
            r_phys,
            r_evo,
            r_struct,
            delta_core,
        ]
    ).astype(
        np.float32
    )

    # ------------------------------------------------------------------------
    # Multi-seed training
    # ------------------------------------------------------------------------

    results = []

    for seed in args.seeds:
        for variant_name, config in VARIANTS.items():

            print()
            print(
                "=" * 126
            )

            print(
                f"{variant_name.upper()} | seed={seed}"
            )

            print(
                "=" * 126
            )

            row = train_one(
                variant_name=variant_name,
                config=config,
                seed=seed,
                core_anchor_np=core_anchor_np,
                group_mats=group_mats,
                z_d2=z_d2,
                r_core=r_core,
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

            results.append(
                row
            )

            print(
                f"AUC={row['roc_auc']:.6f} | "
                f"AUPRC={row['pr_auc']:.6f} | "
                f"F1={row['f1']:.6f} | "
                f"MCC={row['mcc']:.6f} | "
                f"loss={row['best_val_loss']:.6f} | "
                f"params={row['new_trainable_parameters']} | "
                f"epoch={row['best_epoch']}"
            )

    per_seed = pd.DataFrame(
        results
    )

    per_seed.to_csv(
        out_dir
        / "per_seed_metrics.csv",
        index=False,
    )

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

    # ------------------------------------------------------------------------
    # Aggregate
    # ------------------------------------------------------------------------

    aggregate_rows = []

    for variant_name in VARIANTS:
        sub = per_seed[
            per_seed[
                "variant"
            ]
            == variant_name
        ]

        row = {
            "variant": variant_name,
            "n_seeds": int(
                len(
                    sub
                )
            ),
            "n_experts": int(
                sub[
                    "n_experts"
                ].iloc[
                    0
                ]
            ),
            "new_trainable_parameters": int(
                sub[
                    "new_trainable_parameters"
                ].iloc[
                    0
                ]
            ),
        }

        for m in metric_cols:
            row[
                f"{m}_mean"
            ] = float(
                sub[
                    m
                ].mean()
            )

            row[
                f"{m}_sd"
            ] = float(
                sub[
                    m
                ].std(
                    ddof=1
                )
            )

        aggregate_rows.append(
            row
        )

    aggregate = pd.DataFrame(
        aggregate_rows
    )

    aggregate.to_csv(
        out_dir
        / "aggregate_metrics.csv",
        index=False,
    )

    # ------------------------------------------------------------------------
    # Important paired comparisons
    # ------------------------------------------------------------------------

    comparisons = [
        (
            "compact_vs_masked_three",
            "compact_two_expert_adaptive",
            "masked_three_expert_adaptive",
        ),
        (
            "masked_three_vs_full_three",
            "masked_three_expert_adaptive",
            "full_three_expert_adaptive",
        ),
        (
            "compact_adaptive_vs_equal",
            "compact_two_expert_adaptive",
            "compact_two_expert_equal",
        ),
        (
            "compact_semantic_vs_capacity",
            "compact_two_expert_adaptive",
            "compact_two_expert_capacity",
        ),
    ]

    paired_rows = []
    win_rows = []

    for (
        label,
        a_name,
        b_name,
    ) in comparisons:

        a = (
            per_seed[
                per_seed[
                    "variant"
                ]
                == a_name
            ]
            .set_index(
                "seed"
            )
        )

        b = (
            per_seed[
                per_seed[
                    "variant"
                ]
                == b_name
            ]
            .set_index(
                "seed"
            )
        )

        common = sorted(
            set(
                a.index
            )
            & set(
                b.index
            )
        )

        for seed in common:
            row = {
                "comparison": label,
                "model_a": a_name,
                "model_b": b_name,
                "seed": int(
                    seed
                ),
            }

            for m in metric_cols:
                row[
                    f"a_minus_b_{m}"
                ] = float(
                    a.loc[
                        seed,
                        m,
                    ]
                    - b.loc[
                        seed,
                        m,
                    ]
                )

            paired_rows.append(
                row
            )

        for m in metric_cols:
            aw = 0
            bw = 0
            ties = 0

            for seed in common:
                av = float(
                    a.loc[
                        seed,
                        m,
                    ]
                )

                bv = float(
                    b.loc[
                        seed,
                        m,
                    ]
                )

                if m == "best_val_loss":
                    if av < bv - 1e-12:
                        aw += 1
                    elif bv < av - 1e-12:
                        bw += 1
                    else:
                        ties += 1

                else:
                    if av > bv + 1e-12:
                        aw += 1
                    elif bv > av + 1e-12:
                        bw += 1
                    else:
                        ties += 1

            win_rows.append({
                "comparison": label,
                "metric": m,
                "model_a": a_name,
                "model_b": b_name,
                "model_a_wins": aw,
                "model_b_wins": bw,
                "ties": ties,
            })

    paired_df = pd.DataFrame(
        paired_rows
    )

    paired_df.to_csv(
        out_dir
        / "paired_comparisons.csv",
        index=False,
    )

    wins_df = pd.DataFrame(
        win_rows
    )

    wins_df.to_csv(
        out_dir
        / "win_counts.csv",
        index=False,
    )

    # ------------------------------------------------------------------------
    # Gate summary
    # ------------------------------------------------------------------------

    gate_records = []

    for _, row in per_seed.iterrows():
        rec = {
            "variant": row[
                "variant"
            ],
            "seed": int(
                row[
                    "seed"
                ]
            ),
        }

        for g in [
            "evolution_semantics",
            "extended_structure",
            "regional_context",
        ]:
            key = (
                f"mean_gate_{g}"
            )

            if key in row.index:
                rec[
                    f"mean_gate_{g}"
                ] = row[
                    key
                ]

            sd_key = (
                f"sd_gate_{g}"
            )

            if sd_key in row.index:
                rec[
                    f"sd_gate_{g}"
                ] = row[
                    sd_key
                ]

        gate_records.append(
            rec
        )

    gate_df = pd.DataFrame(
        gate_records
    )

    gate_df.to_csv(
        out_dir
        / "gate_summary.csv",
        index=False,
    )

    summary = {
        "experiment": (
            "Stage 37A - Compact Semantic Architecture Freeze Validation"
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
        "seeds": [
            int(
                x
            )
            for x
            in args.seeds
        ],
        "frozen_core_val_loss": float(
            core_loss
        ),
        "frozen_core_metrics": core_metrics,
        "group_dimensions": group_dims,
        "variants": VARIANTS,
        "aggregate": aggregate_rows,
        "paired_comparisons": paired_rows,
        "win_counts": win_rows,
    }

    (
        out_dir
        / "architecture_freeze_summary.json"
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
        "=" * 180
    )

    print(
        "STAGE 37A — COMPACT SEMANTIC ARCHITECTURE FREEZE SUMMARY"
    )

    print(
        "=" * 180
    )

    print()
    print(
        "FROZEN CORE"
    )

    print(
        "-" * 180
    )

    print(
        pd.DataFrame([
            {
                "val_loss": core_loss,
                **core_metrics,
            }
        ]).to_string(
            index=False
        )
    )

    print()
    print(
        "AGGREGATE MEAN ± SD"
    )

    print(
        "-" * 180
    )

    print(
        aggregate.to_string(
            index=False
        )
    )

    print()
    print(
        "PAIRED COMPARISONS"
    )

    print(
        "-" * 180
    )

    print(
        paired_df.to_string(
            index=False
        )
    )

    print()
    print(
        "WIN COUNTS"
    )

    print(
        "-" * 180
    )

    print(
        wins_df.to_string(
            index=False
        )
    )

    print()
    print(
        "GATE SUMMARY"
    )

    print(
        "-" * 180
    )

    print(
        gate_df.to_string(
            index=False
        )
    )

    print(
        "=" * 180
    )


if __name__ == "__main__":
    main()
