#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage12A — Regularized Multi-Component ProteoCast Expert

Patch 12A-r1:
    Preserve exact float64 Stage43D-9A identity during inference by
    adding the learned float32 residual to the original float64 parent
    logits in NumPy rather than round-tripping parent logits through
    torch.float32.

FIRST TRAINING STAGE AFTER THE 43D-11 AUDIT SERIES.

Scientific motivation
---------------------
Stage43D-11H concluded that hard D2Deep-state-specific ProteoCast rules do not
transfer robustly enough across domains. However, the four ProteoCast sources
clearly have different strength and behavior.

Therefore Stage12A:
    1) keeps frozen Stage43D-9A as the exact parent;
    2) separates ProteoCast into four specialized branches;
    3) uses a D2Deep mutation-state branch only as SOFT conditioning;
    4) learns four sample-specific soft fusion weights;
    5) regularizes weights toward uniform usage so Internal r_evo cannot simply
       dominate because it is strongest on the Internal training distribution;
    6) adds only a bounded residual on top of Stage43D-9A.

NO EXTERNAL LABEL is used for:
    training
    scaler fitting
    checkpoint selection
    hyperparameter tuning

Architecture
------------
Evolution branch:
    [r_evo,
     gemme_variant_score,
     gemme_segment_mean,
     local_confidence]
    4 -> 8 -> 4

Structure branch:
    [r_struct,
     plddt_01]
    2 -> 4 -> 4

Core branch:
    [delta_core]
    1 -> 4 -> 2

Semantic branch:
    [delta_semantic]
    1 -> 4 -> 2

D2Deep state branch:
    [z_d2,
     uncertainty = 4*p_d2*(1-p_d2)]
    2 -> 4 -> 4

Each biological branch has a signed scalar head:
    tanh(head_k) in [-1,1]

Soft fusion:
    attention(
        evo_repr,
        struct_repr,
        core_repr,
        semantic_repr,
        d2_state_repr
    ) -> softmax weights [w_evo,w_struct,w_core,w_semantic]

    delta_multi = sum_k w_k * branch_delta_k

Final:
    z_12A = z_9A + 0.2 * delta_multi

Exact identity initialization
-----------------------------
All four branch scalar heads are zero-initialized.
Attention final logits are zero-initialized -> uniform weights.
Therefore:
    delta_multi = 0
    z_12A = z_9A
at initialization.

Loss
----
Reuse ONLY frozen Stage43C lambdas:

seed42: lambda_rank=0.20, lambda_preserve=0.02
seed43: lambda_rank=0.05, lambda_preserve=0.05
seed44: lambda_rank=0.20, lambda_preserve=0.05
seed45: lambda_rank=0.05, lambda_preserve=0.05
seed46: lambda_rank=0.10, lambda_preserve=0.02

No new lambda grid.

    L =
        BCE(z_12A,y)
        + lambda_rank * pairwise_label_rank(z_12A,y)
        + lambda_preserve * (
              logit_preserve(z_12A,z_9A)
              + weight_balance(w, uniform)
          )

The weight-balance term reuses lambda_preserve; there is NO new coefficient.

Checkpoint selection
--------------------
INTERNAL canonical validation only.

A learned checkpoint is eligible only if, versus frozen Stage43D-9A:
    delta AUROC >= 0
    delta AUPRC >= 0
    delta F1 >= 0
    delta MCC >= 0

and mean four-core delta > 1e-5.

Otherwise:
    exact Stage43D-9A fallback.

Internal headline
-----------------
Full canonical validation 662 rows.
Rows without complete biological context fall back exactly to Stage43D-9A.

External evaluation
-------------------
Five-Gene unseen mutation 461
DRGN mutation-unseen 1662

External labels are evaluation only.

Final hard acceptance (5-seed fair mean-logit only)
----------------------------------------------------
DRGN vs D2Deep:
    delta AUROC >= 0
    delta AUPRC >= 0
    delta F1 > 0
    delta MCC > 0

Internal vs Stage43D-9A:
    all four deltas >= 0

Five-Gene vs Stage43D-9A:
    all four deltas >= 0

Recommended first run
---------------------
cd D:\\1\\D2Deep-PLUS\\pythonProject

python .\\scripts\\02\\12a_train_regularized_multicomponent_proteocast_expert.py `
  --model-seeds 42

Only if the smoke result is directionally acceptable:
python .\\scripts\\02\\12a_train_regularized_multicomponent_proteocast_expert.py `
  --model-seeds 42 43 44 45 46
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


PROTOCOL = "canonical_grouped"
DEFAULT_MODEL_SEEDS = [42]
FULL_MODEL_SEEDS = [42, 43, 44, 45, 46]

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_VAL_ROWS = 662
EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662

STRENGTH = 0.2
DEFAULT_EPOCHS = 80
DEFAULT_BATCH_SIZE = 256
DEFAULT_LR = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_DROPOUT = 0.10
MIN_COMPOSITE_IMPROVEMENT = 1e-5

FROZEN_LAMBDAS = {
    42: (0.20, 0.02),
    43: (0.05, 0.05),
    44: (0.20, 0.05),
    45: (0.05, 0.05),
    46: (0.10, 0.02),
}

CORE_METRICS = [
    "roc_auc",
    "pr_auc",
    "f1",
    "mcc",
]

EVO_FEATURES = [
    "r_evo",
    "gemme_variant_score",
    "gemme_segment_mean",
    "local_confidence",
]

STRUCT_FEATURES = [
    "r_struct",
    "plddt_01",
]

CORE_FEATURES = [
    "delta_core",
]

SEMANTIC_FEATURES = [
    "delta_semantic",
]

ALL_BIO_FEATURES = (
    EVO_FEATURES
    + STRUCT_FEATURES
    + CORE_FEATURES
    + SEMANTIC_FEATURES
)


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )

    ap.add_argument(
        "--model-seeds",
        nargs="+",
        type=int,
        default=DEFAULT_MODEL_SEEDS,
    )

    ap.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
    )

    ap.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )

    ap.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LR,
    )

    ap.add_argument(
        "--weight-decay",
        type=float,
        default=DEFAULT_WEIGHT_DECAY,
    )

    ap.add_argument(
        "--dropout",
        type=float,
        default=DEFAULT_DROPOUT,
    )

    ap.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    ap.add_argument(
        "--reconstruction-tolerance",
        type=float,
        default=3e-5,
    )

    return ap.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def import_module(name: str, path: Path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import {path}"
        )

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    return mod


def sigmoid_np(z):
    z = np.asarray(
        z,
        dtype=np.float64,
    )

    return (
        1.0
        / (
            1.0
            + np.exp(
                -np.clip(
                    z,
                    -60.0,
                    60.0,
                )
            )
        )
    )


def numeric_frame(
    df: pd.DataFrame,
    columns: list[str],
):
    missing = [
        c
        for c in columns
        if c not in df.columns
    ]

    if missing:
        raise RuntimeError(
            f"Missing required columns: {missing}. "
            f"Available={list(df.columns)}"
        )

    X = (
        df[
            columns
        ]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .to_numpy(
            np.float64
        )
    )

    if not np.all(
        np.isfinite(
            X
        )
    ):
        raise RuntimeError(
            f"Non-finite values in columns={columns}"
        )

    return X


def fit_standardizer(
    X: np.ndarray,
    train_mask: np.ndarray,
):
    X = np.asarray(
        X,
        dtype=np.float64,
    )

    train_mask = np.asarray(
        train_mask,
        dtype=bool,
    )

    Xt = X[
        train_mask
    ]

    mean = np.mean(
        Xt,
        axis=0,
    )

    std = np.std(
        Xt,
        axis=0,
        ddof=0,
    )

    std = np.where(
        std < 1e-8,
        1.0,
        std,
    )

    return {
        "mean": (
            mean.astype(
                np.float64
            )
        ),
        "std": (
            std.astype(
                np.float64
            )
        ),
    }


def transform_standardizer(
    X: np.ndarray,
    scaler: dict,
):
    X = np.asarray(
        X,
        dtype=np.float64,
    )

    return (
        (
            X
            - scaler[
                "mean"
            ]
        )
        / scaler[
            "std"
        ]
    ).astype(
        np.float32
    )


def make_state_features(
    z_d2: np.ndarray,
):
    z_d2 = np.asarray(
        z_d2,
        dtype=np.float64,
    )

    p = sigmoid_np(
        z_d2
    )

    uncertainty = (
        4.0
        * p
        * (
            1.0 - p
        )
    )

    return np.stack(
        [
            z_d2,
            uncertainty,
        ],
        axis=1,
    )


def fit_feature_preprocessing(
    raw_internal: pd.DataFrame,
    z_d2_internal: np.ndarray,
    train_mask: np.ndarray,
):
    raw_bio = numeric_frame(
        raw_internal,
        ALL_BIO_FEATURES,
    )

    state_raw = make_state_features(
        z_d2_internal
    )

    bio_scaler = fit_standardizer(
        raw_bio,
        train_mask,
    )

    state_scaler = fit_standardizer(
        state_raw,
        train_mask,
    )

    return {
        "bio_columns": (
            ALL_BIO_FEATURES
        ),
        "bio_mean": (
            bio_scaler[
                "mean"
            ]
        ),
        "bio_std": (
            bio_scaler[
                "std"
            ]
        ),
        "state_columns": [
            "z_d2",
            "d2_uncertainty",
        ],
        "state_mean": (
            state_scaler[
                "mean"
            ]
        ),
        "state_std": (
            state_scaler[
                "std"
            ]
        ),
    }


def transform_model_inputs(
    raw: pd.DataFrame,
    z_d2: np.ndarray,
    prep: dict,
):
    X_bio_raw = numeric_frame(
        raw,
        prep[
            "bio_columns"
        ],
    )

    X_bio = (
        (
            X_bio_raw
            - prep[
                "bio_mean"
            ]
        )
        / prep[
            "bio_std"
        ]
    ).astype(
        np.float32
    )

    index = {
        name: i
        for i, name
        in enumerate(
            prep[
                "bio_columns"
            ]
        )
    }

    def select(cols):
        return X_bio[
            :,
            [
                index[
                    c
                ]
                for c in cols
            ],
        ]

    state_raw = make_state_features(
        z_d2
    )

    state = (
        (
            state_raw
            - prep[
                "state_mean"
            ]
        )
        / prep[
            "state_std"
        ]
    ).astype(
        np.float32
    )

    return {
        "evo": (
            select(
                EVO_FEATURES
            )
        ),
        "struct": (
            select(
                STRUCT_FEATURES
            )
        ),
        "core": (
            select(
                CORE_FEATURES
            )
        ),
        "semantic": (
            select(
                SEMANTIC_FEATURES
            )
        ),
        "state": (
            state
        ),
    }


def prep_to_jsonable(
    prep: dict,
):
    return {
        "bio_columns": list(
            prep[
                "bio_columns"
            ]
        ),
        "bio_mean": (
            np.asarray(
                prep[
                    "bio_mean"
                ]
            )
            .astype(
                float
            )
            .tolist()
        ),
        "bio_std": (
            np.asarray(
                prep[
                    "bio_std"
                ]
            )
            .astype(
                float
            )
            .tolist()
        ),
        "state_columns": list(
            prep[
                "state_columns"
            ]
        ),
        "state_mean": (
            np.asarray(
                prep[
                    "state_mean"
                ]
            )
            .astype(
                float
            )
            .tolist()
        ),
        "state_std": (
            np.asarray(
                prep[
                    "state_std"
                ]
            )
            .astype(
                float
            )
            .tolist()
        ),
    }


class Branch(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(
                in_dim,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                hidden_dim,
                out_dim,
            ),
            nn.GELU(),
        )

    def forward(
        self,
        x,
    ):
        return self.net(
            x
        )


class RegularizedMultiComponentProteoCastExpert(
    nn.Module
):
    """
    Four specialized biological branches + D2Deep state-conditioned soft fusion.

    Exact Stage9A identity at initialization:
        all branch scalar heads = 0
        -> all branch deltas = 0
        -> multi residual = 0
        -> z_new = z_parent_9A
    """

    def __init__(
        self,
        dropout: float = DEFAULT_DROPOUT,
    ):
        super().__init__()

        self.evo_branch = Branch(
            4,
            8,
            4,
            dropout,
        )

        self.struct_branch = Branch(
            2,
            4,
            4,
            dropout,
        )

        self.core_branch = Branch(
            1,
            4,
            2,
            dropout,
        )

        self.semantic_branch = Branch(
            1,
            4,
            2,
            dropout,
        )

        self.state_branch = Branch(
            2,
            4,
            4,
            dropout,
        )

        self.evo_head = nn.Linear(
            4,
            1,
        )

        self.struct_head = nn.Linear(
            4,
            1,
        )

        self.core_head = nn.Linear(
            2,
            1,
        )

        self.semantic_head = nn.Linear(
            2,
            1,
        )

        fusion_dim = (
            4
            + 4
            + 2
            + 2
            + 4
        )

        self.attention = nn.Sequential(
            nn.Linear(
                fusion_dim,
                8,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                8,
                4,
            ),
        )

        self._init_identity()

    def _init_identity(
        self,
    ):
        for head in [
            self.evo_head,
            self.struct_head,
            self.core_head,
            self.semantic_head,
        ]:
            nn.init.zeros_(
                head.weight
            )
            nn.init.zeros_(
                head.bias
            )

        final = self.attention[
            -1
        ]

        nn.init.zeros_(
            final.weight
        )

        nn.init.zeros_(
            final.bias
        )

    def forward(
        self,
        x_evo,
        x_struct,
        x_core,
        x_semantic,
        x_state,
    ):
        h_evo = self.evo_branch(
            x_evo
        )

        h_struct = self.struct_branch(
            x_struct
        )

        h_core = self.core_branch(
            x_core
        )

        h_sem = self.semantic_branch(
            x_semantic
        )

        h_state = self.state_branch(
            x_state
        )

        d_evo = torch.tanh(
            self.evo_head(
                h_evo
            )
        )

        d_struct = torch.tanh(
            self.struct_head(
                h_struct
            )
        )

        d_core = torch.tanh(
            self.core_head(
                h_core
            )
        )

        d_sem = torch.tanh(
            self.semantic_head(
                h_sem
            )
        )

        branch_delta = torch.cat(
            [
                d_evo,
                d_struct,
                d_core,
                d_sem,
            ],
            dim=1,
        )

        fusion_input = torch.cat(
            [
                h_evo,
                h_struct,
                h_core,
                h_sem,
                h_state,
            ],
            dim=1,
        )

        weight_logits = self.attention(
            fusion_input
        )

        weights = torch.softmax(
            weight_logits,
            dim=1,
        )

        delta_multi = torch.sum(
            weights
            * branch_delta,
            dim=1,
        )

        return (
            delta_multi,
            weights,
            branch_delta,
        )


def pairwise_label_rank_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
):
    pos = logits[
        labels > 0.5
    ]

    neg = logits[
        labels <= 0.5
    ]

    if (
        pos.numel() == 0
        or neg.numel() == 0
    ):
        return logits.new_tensor(
            0.0
        )

    gaps = (
        pos[
            :,
            None
        ]
        - neg[
            None,
            :
        ]
    )

    return F.softplus(
        -gaps
    ).mean()


def weight_balance_loss(
    weights: torch.Tensor,
):
    uniform = torch.full_like(
        weights,
        0.25,
    )

    return torch.mean(
        torch.sum(
            (
                weights
                - uniform
            )
            ** 2,
            dim=1,
        )
    )


def compute_total_loss(
    *,
    z_new,
    z_parent,
    weights,
    labels,
    lambda_rank,
    lambda_preserve,
):
    bce = F.binary_cross_entropy_with_logits(
        z_new,
        labels,
    )

    rank = pairwise_label_rank_loss(
        z_new,
        labels,
    )

    preserve = torch.mean(
        (
            z_new
            - z_parent
        )
        ** 2
    )

    balance = weight_balance_loss(
        weights
    )

    total = (
        bce
        + lambda_rank
        * rank
        + lambda_preserve
        * (
            preserve
            + balance
        )
    )

    return {
        "total": total,
        "bce": bce,
        "rank": rank,
        "preserve": preserve,
        "balance": balance,
    }


def make_loader(
    inputs: dict,
    z_parent: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
    *,
    batch_size: int,
    seed: int,
    shuffle: bool,
    num_workers: int,
):
    idx = np.asarray(
        indices,
        dtype=np.int64,
    )

    ds = TensorDataset(
        torch.from_numpy(
            inputs[
                "evo"
            ][
                idx
            ]
        ),
        torch.from_numpy(
            inputs[
                "struct"
            ][
                idx
            ]
        ),
        torch.from_numpy(
            inputs[
                "core"
            ][
                idx
            ]
        ),
        torch.from_numpy(
            inputs[
                "semantic"
            ][
                idx
            ]
        ),
        torch.from_numpy(
            inputs[
                "state"
            ][
                idx
            ]
        ),
        torch.from_numpy(
            np.asarray(
                z_parent,
                dtype=np.float32,
            )[
                idx
            ]
        ),
        torch.from_numpy(
            np.asarray(
                y,
                dtype=np.float32,
            )[
                idx
            ]
        ),
    )

    generator = torch.Generator()
    generator.manual_seed(
        seed
    )

    return DataLoader(
        ds,
        batch_size=(
            batch_size
        ),
        shuffle=(
            shuffle
        ),
        generator=(
            generator
            if shuffle
            else None
        ),
        drop_last=False,
        num_workers=(
            num_workers
        ),
        pin_memory=(
            torch.cuda.is_available()
        ),
    )


@torch.no_grad()
def infer_model(
    model,
    inputs,
    z_parent,
    *,
    device,
    batch_size,
):
    model.eval()

    n = len(
        z_parent
    )

    outputs = []
    weight_outputs = []
    branch_outputs = []

    for start in range(
        0,
        n,
        batch_size,
    ):
        end = min(
            n,
            start
            + batch_size,
        )

        tensors = [
            torch.from_numpy(
                inputs[
                    key
                ][
                    start:end
                ]
            ).to(
                device,
                non_blocking=True,
            )
            for key in [
                "evo",
                "struct",
                "core",
                "semantic",
                "state",
            ]
        ]

        delta, weights, branch_delta = (
            model(
                *tensors
            )
        )

        # IMPORTANT:
        # Do not cast the frozen Stage43D-9A parent logits to float32 here.
        # At identity initialization delta == 0 exactly, but a float64 ->
        # float32 -> float64 round trip can introduce ~1e-7 numerical error
        # and falsely fail the exact-identity QC.
        #
        # Keep neural residual computation in float32 on GPU, then add the
        # residual back to the original float64 parent logits in NumPy.
        delta_np = (
            delta
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

        z_new_np = (
            np.asarray(
                z_parent[
                    start:end
                ],
                dtype=np.float64,
            )
            + STRENGTH
            * delta_np
        )

        outputs.append(
            z_new_np
        )

        weight_outputs.append(
            weights
            .detach()
            .cpu()
            .numpy()
        )

        branch_outputs.append(
            branch_delta
            .detach()
            .cpu()
            .numpy()
        )

    return (
        np.concatenate(
            outputs,
            axis=0,
        ).astype(
            np.float64
        ),
        np.concatenate(
            weight_outputs,
            axis=0,
        ).astype(
            np.float64
        ),
        np.concatenate(
            branch_outputs,
            axis=0,
        ).astype(
            np.float64
        ),
    )


def metrics_from_logits(
    audit,
    y,
    z,
):
    return audit.safe_metrics(
        np.asarray(
            y,
            dtype=np.int64,
        ),
        sigmoid_np(
            z
        ),
    )


def metric_deltas(
    left: dict,
    right: dict,
):
    return {
        metric: float(
            left[
                metric
            ]
            - right[
                metric
            ]
        )
        for metric in CORE_METRICS
    }


def eligible_internal_checkpoint(
    candidate_metrics,
    parent_metrics,
):
    delta = metric_deltas(
        candidate_metrics,
        parent_metrics,
    )

    all_preserved = all(
        delta[
            m
        ]
        >= -1e-12
        for m in CORE_METRICS
    )

    composite = float(
        np.mean(
            [
                delta[
                    m
                ]
                for m in CORE_METRICS
            ]
        )
    )

    eligible = bool(
        all_preserved
        and composite
        > MIN_COMPOSITE_IMPROVEMENT
    )

    return (
        eligible,
        composite,
        delta,
    )


def replace_context_complete_val(
    *,
    z_parent_val,
    z_candidate_complete,
    local_val_mask,
    internal_global_indices,
    val_global_indices,
):
    z_out = np.asarray(
        z_parent_val,
        dtype=np.float64,
    ).copy()

    val_position = {
        int(
            g
        ): i
        for i, g
        in enumerate(
            np.asarray(
                val_global_indices,
                dtype=np.int64,
            ).tolist()
        )
    }

    for local_pos in np.where(
        local_val_mask
    )[0]:
        global_idx = int(
            internal_global_indices[
                local_pos
            ]
        )

        if global_idx not in val_position:
            raise RuntimeError(
                f"Validation alignment missing global row {global_idx}."
            )

        z_out[
            val_position[
                global_idx
            ]
        ] = float(
            z_candidate_complete[
                local_pos
            ]
        )

    return z_out


def prepare_frozen_dataset(
    *,
    seed,
    benchmark,
    df,
    result,
    stage9a,
    audit,
    mod43b,
    parent_model,
    parent_fallback,
    pc_prep,
    device,
    tolerance,
):
    raw, _ = (
        mod43b.build_gate_raw_frame(
            df,
            result,
            plddt_mode=(
                pc_prep[
                    "plddt_mode"
                ]
            ),
        )
    )

    sources, qc = (
        audit.build_grouped_sources(
            seed=seed,
            benchmark=benchmark,
            result=result,
            raw_frame=raw,
            tolerance=tolerance,
        )
    )

    X_pc = (
        stage9a.transform_pc_features(
            stage9a.extract_pc_feature_frame(
                raw
            ),
            pc_prep,
        )
    )

    (
        delta_pc,
        _,
        z_parent,
        _,
    ) = stage9a.infer_expert(
        model=parent_model,
        identity_fallback=(
            parent_fallback
        ),
        X_pc=(
            X_pc
        ),
        z_d2=(
            result[
                "z_d2"
            ]
        ),
        r_phys=(
            sources[
                "r_phys"
            ]
        ),
        r_pc_base=(
            sources[
                "r_proteocast"
            ]
        ),
        device=device,
    )

    return {
        "raw": raw,
        "sources": sources,
        "X_pc_9a": X_pc,
        "delta_pc_9a": np.asarray(
            delta_pc,
            dtype=np.float64,
        ),
        "z_d2": np.asarray(
            result[
                "z_d2"
            ],
            dtype=np.float64,
        ),
        "z_current": np.asarray(
            result[
                "z_final"
            ],
            dtype=np.float64,
        ),
        "z_parent": np.asarray(
            z_parent,
            dtype=np.float64,
        ),
        "qc": qc,
    }


def save_seed_predictions(
    seed_dir,
    *,
    internal,
    five,
    drgn,
):
    np.savez_compressed(
        seed_dir
        / "selected_predictions.npz",
        internal_y=(
            internal[
                "y"
            ]
        ),
        internal_z_d2=(
            internal[
                "z_d2"
            ]
        ),
        internal_z_9a=(
            internal[
                "z_9a"
            ]
        ),
        internal_z_12a=(
            internal[
                "z_12a"
            ]
        ),
        five_y=(
            five[
                "y"
            ]
        ),
        five_z_d2=(
            five[
                "z_d2"
            ]
        ),
        five_z_9a=(
            five[
                "z_9a"
            ]
        ),
        five_z_12a=(
            five[
                "z_12a"
            ]
        ),
        drgn_y=(
            drgn[
                "y"
            ]
        ),
        drgn_z_d2=(
            drgn[
                "z_d2"
            ]
        ),
        drgn_z_9a=(
            drgn[
                "z_9a"
            ]
        ),
        drgn_z_12a=(
            drgn[
                "z_12a"
            ]
        ),
    )


def summarize_weights(
    weights: np.ndarray,
    branch_delta: np.ndarray,
):
    weights = np.asarray(
        weights,
        dtype=np.float64,
    )

    branch_delta = np.asarray(
        branch_delta,
        dtype=np.float64,
    )

    names = [
        "evolution",
        "structure",
        "core",
        "semantic",
    ]

    out = {}

    for i, name in enumerate(
        names
    ):
        out[
            f"{name}_weight_mean"
        ] = float(
            np.mean(
                weights[
                    :,
                    i
                ]
            )
        )

        out[
            f"{name}_weight_std"
        ] = float(
            np.std(
                weights[
                    :,
                    i
                ],
                ddof=0,
            )
        )

        out[
            f"{name}_branch_delta_abs_mean"
        ] = float(
            np.mean(
                np.abs(
                    branch_delta[
                        :,
                        i
                    ]
                )
            )
        )

    out[
        "weight_entropy_mean"
    ] = float(
        np.mean(
            -np.sum(
                weights
                * np.log(
                    np.clip(
                        weights,
                        1e-12,
                        1.0,
                    )
                ),
                axis=1,
            )
        )
    )

    return out


def main():
    args = parse_args()

    root = args.project_root.resolve()

    for seed in args.model_seeds:
        if seed not in FROZEN_LAMBDAS:
            raise ValueError(
                f"Unsupported model seed {seed}; frozen seeds are "
                f"{sorted(FROZEN_LAMBDAS)}."
            )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 190)
    print(
        "STAGE 12A — REGULARIZED MULTI-COMPONENT PROTEOCAST EXPERT"
    )
    print("=" * 190)
    print(f"Device:          {device}")
    print(f"Protocol:        {PROTOCOL}")
    print(f"Model seeds:     {args.model_seeds}")
    print("Parent:          frozen Stage43D-9A")
    print("Initialization:  exact Stage43D-9A identity")
    print("New lambda grid: NONE")
    print("Fusion:          4 specialized PC branches + soft D2-conditioned weights")
    print("Selection:       internal only + strict 9A four-core preservation")

    stage9a = import_module(
        "stage9a",
        root
        / "scripts/02/43d9a_train_grouped_proteocast_representation_expert.py",
    )

    audit = import_module(
        "stage8a",
        root
        / "scripts/02/43d8a_audit_grouped_source_complementarity.py",
    )

    stage7c = import_module(
        "stage7c",
        root
        / "scripts/02/43d7c_train_physchem_only_signed_gate.py",
    )

    mod43b, _ = stage7c.import_stage43b(
        root
    )

    (
        reference,
        helper,
        _,
        _,
    ) = mod43b.import_references(
        root
    )

    reference.PROTOCOL = (
        PROTOCOL
    )

    pool = pd.read_csv(
        root
        / "data/processed/training/d2deep_training_pool_2200.csv"
    ).reset_index(
        drop=True
    )

    if len(
        pool
    ) != EXPECTED_TRAINING_ROWS:
        raise RuntimeError(
            "Training row mismatch."
        )

    d = np.load(
        root
        / "data/features/d2deep/d2deep_official_2200.npz",
        allow_pickle=False,
    )

    X_training = d[
        "X"
    ].astype(
        np.float32
    )

    y_training = d[
        "y"
    ].astype(
        np.int64
    )

    splits = np.load(
        root
        / "data/processed/splits/d2deep_split_indices_seed42.npz",
        allow_pickle=False,
    )

    train_idx, val_idx = (
        mod43b.get_canonical_indices(
            splits
        )
    )

    if len(
        val_idx
    ) != EXPECTED_VAL_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_VAL_ROWS} val rows, got {len(val_idx)}."
        )

    complete_mask = (
        mod43b.complete_context_mask(
            pool
        )
    )

    complete_idx = np.where(
        complete_mask
    )[0].astype(
        np.int64
    )

    internal_df = (
        pool
        .iloc[
            complete_idx
        ]
        .copy()
        .reset_index()
        .rename(
            columns={
                "index":
                "training_row_index"
            }
        )
    )

    internal_global = (
        internal_df[
            "training_row_index"
        ]
        .to_numpy(
            np.int64
        )
    )

    local_train_mask = np.isin(
        internal_global,
        train_idx,
    )

    local_val_mask = np.isin(
        internal_global,
        val_idx,
    )

    local_train_idx = np.where(
        local_train_mask
    )[0].astype(
        np.int64
    )

    local_val_idx = np.where(
        local_val_mask
    )[0].astype(
        np.int64
    )

    y_internal_complete = (
        y_training[
            internal_global
        ]
    )

    (
        X_five,
        five_df,
        _,
        _,
    ) = reference.load_external_inputs(
        root
    )

    if len(
        five_df
    ) != EXPECTED_FIVE:
        raise RuntimeError(
            "Five-Gene row mismatch."
        )

    prosite = (
        reference.load_prositehunter_table(
            root
            / "data/raw/prositehunter/labeled_features_meiler2001new.csv"
        )
    )

    five_phys = (
        reference.build_physchem_raw(
            five_df,
            prosite,
        )
    )

    y_five = pd.to_numeric(
        five_df[
            "binary_label"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    five_unseen = (
        five_df[
            "generalization_membership"
        ]
        .astype(str)
        .str.strip()
        .eq(
            "seen_protein_unseen_mutation"
        )
        .to_numpy(
            bool
        )
    )

    if int(
        five_unseen.sum()
    ) != EXPECTED_FIVE_UNSEEN:
        raise RuntimeError(
            "Five-Gene unseen mismatch."
        )

    drgn = helper.load_drgn_inputs(
        root,
        reference,
    )

    X_drgn = (
        drgn[
            "X_external"
        ]
    )

    drgn_df = (
        drgn[
            "external_df"
        ]
    )

    drgn_phys = (
        drgn[
            "external_phys_raw"
        ]
    )

    y_drgn = pd.to_numeric(
        drgn_df[
            "binary_label"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    drgn_unseen = (
        helper.evaluation_scopes(
            drgn_df
        )[
            "mutation_unseen_1662"
        ]
    )

    if (
        len(
            drgn_df
        )
        != EXPECTED_DRGN_READY
        or int(
            drgn_unseen.sum()
        )
        != EXPECTED_DRGN_UNSEEN
    ):
        raise RuntimeError(
            "DRGN contract mismatch."
        )

    stage9a_root = (
        root
        / "outputs/final/stage43d9a_grouped_proteocast_representation_expert"
    )

    out_root = (
        root
        / "outputs/final/stage12a_regularized_multicomponent_proteocast"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    ensemble_store = {
        (
            "internal",
            "canonical_val_662",
        ): {
            "y": y_training[
                val_idx
            ].copy(),
            "d2": [],
            "9a": [],
            "12a": [],
        },
        (
            "five_gene",
            "unseen_mutation_461",
        ): {
            "y": y_five[
                five_unseen
            ].copy(),
            "d2": [],
            "9a": [],
            "12a": [],
        },
        (
            "drgn",
            "mutation_unseen_1662",
        ): {
            "y": y_drgn[
                drgn_unseen
            ].copy(),
            "d2": [],
            "9a": [],
            "12a": [],
        },
    }

    per_seed_summary = []

    print(
        "\n[1/6] INTERNAL-ONLY TRAINING"
    )

    for seed in [
        int(
            x
        )
        for x in args.model_seeds
    ]:
        set_seed(
            seed
        )

        lambda_rank, lambda_preserve = (
            FROZEN_LAMBDAS[
                seed
            ]
        )

        print(
            "\n"
            + "#" * 190
        )

        print(
            f"SEED {seed}"
        )

        print(
            "#" * 190
        )

        seed_dir = (
            out_root
            / f"seed{seed}"
        )

        seed_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        parent_dir = (
            stage9a_root
            / f"seed{seed}"
        )

        parent_cfg = json.loads(
            (
                parent_dir
                / "selected_config.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        pc_prep = json.loads(
            (
                parent_dir
                / "proteocast_preprocessing.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        parent_fallback = bool(
            parent_cfg[
                "identity_fallback"
            ]
        )

        parent_model = (
            stage9a.GroupedProteoCastResidualExpert(
                dropout=0.10
            )
            .to(
                device
            )
        )

        if not parent_fallback:
            parent_state = torch.load(
                parent_dir
                / "selected_model.pt",
                map_location=device,
            )

            parent_model.load_state_dict(
                parent_state
            )

        parent_model.eval()

        paths = reference.checkpoint_paths(
            root,
            seed,
        )

        internal_phys = (
            pool
            .iloc[
                complete_idx
            ][
                reference.PHYS_COLS
            ]
            .apply(
                pd.to_numeric,
                errors="raise",
            )
            .to_numpy(
                np.float64
            )
        )

        result_internal = (
            reference.compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=(
                    X_training[
                        complete_idx
                    ]
                ),
                external_df=(
                    internal_df
                ),
                external_phys_raw=(
                    internal_phys
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        frozen_internal = (
            prepare_frozen_dataset(
                seed=seed,
                benchmark="internal",
                df=internal_df,
                result=result_internal,
                stage9a=stage9a,
                audit=audit,
                mod43b=mod43b,
                parent_model=(
                    parent_model
                ),
                parent_fallback=(
                    parent_fallback
                ),
                pc_prep=(
                    pc_prep
                ),
                device=device,
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        prep = fit_feature_preprocessing(
            frozen_internal[
                "raw"
            ],
            frozen_internal[
                "z_d2"
            ],
            local_train_mask,
        )

        inputs_internal = (
            transform_model_inputs(
                frozen_internal[
                    "raw"
                ],
                frozen_internal[
                    "z_d2"
                ],
                prep,
            )
        )

        (
            z_d2_val_all,
            z_current_val_all,
            y_val_all,
        ) = (
            mod43b.load_stored_validation(
                paths,
                val_idx,
                y_training,
            )
        )

        (
            _,
            z_parent_val_all,
            _,
        ) = (
            stage9a.make_full_validation_logits(
                mod43b=mod43b,
                model=(
                    parent_model
                ),
                identity_fallback=(
                    parent_fallback
                ),
                X_pc=(
                    frozen_internal[
                        "X_pc_9a"
                    ]
                ),
                z_d2_complete=(
                    frozen_internal[
                        "z_d2"
                    ]
                ),
                r_phys_complete=(
                    frozen_internal[
                        "sources"
                    ][
                        "r_phys"
                    ]
                ),
                r_pc_base_complete=(
                    frozen_internal[
                        "sources"
                    ][
                        "r_proteocast"
                    ]
                ),
                val_local_mask=(
                    local_val_mask
                ),
                internal_global_indices=(
                    internal_global
                ),
                val_global_indices=(
                    val_idx
                ),
                z_current_val_all=(
                    z_current_val_all
                ),
                device=device,
            )
        )

        z_parent_val_all = np.asarray(
            z_parent_val_all,
            dtype=np.float64,
        )

        parent_metrics = metrics_from_logits(
            audit,
            y_val_all,
            z_parent_val_all,
        )

        model = (
            RegularizedMultiComponentProteoCastExpert(
                dropout=(
                    args.dropout
                )
            )
            .to(
                device
            )
        )

        # Exact identity QC before any optimization.
        z_identity_complete, w_identity, b_identity = infer_model(
            model,
            inputs_internal,
            frozen_internal[
                "z_parent"
            ],
            device=device,
            batch_size=(
                args.batch_size
            ),
        )

        identity_error = float(
            np.max(
                np.abs(
                    z_identity_complete
                    - frozen_internal[
                        "z_parent"
                    ]
                )
            )
        )

        if identity_error > 1e-7:
            raise RuntimeError(
                f"Identity initialization failed: {identity_error:.3e}"
            )

        train_loader = make_loader(
            inputs_internal,
            frozen_internal[
                "z_parent"
            ],
            y_internal_complete,
            local_train_idx,
            batch_size=(
                args.batch_size
            ),
            seed=seed,
            shuffle=True,
            num_workers=(
                args.num_workers
            ),
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=(
                args.lr
            ),
            weight_decay=(
                args.weight_decay
            ),
        )

        best = None
        history_rows = []

        for epoch in range(
            1,
            args.epochs
            + 1,
        ):
            model.train()

            loss_acc = {
                "total": 0.0,
                "bce": 0.0,
                "rank": 0.0,
                "preserve": 0.0,
                "balance": 0.0,
                "n": 0,
            }

            for batch in train_loader:
                (
                    x_evo,
                    x_struct,
                    x_core,
                    x_sem,
                    x_state,
                    z_parent_batch,
                    y_batch,
                ) = [
                    t.to(
                        device,
                        non_blocking=True,
                    )
                    for t in batch
                ]

                optimizer.zero_grad(
                    set_to_none=True
                )

                delta, weights, _ = model(
                    x_evo,
                    x_struct,
                    x_core,
                    x_sem,
                    x_state,
                )

                z_new = (
                    z_parent_batch
                    + STRENGTH
                    * delta
                )

                losses = compute_total_loss(
                    z_new=z_new,
                    z_parent=(
                        z_parent_batch
                    ),
                    weights=(
                        weights
                    ),
                    labels=(
                        y_batch
                    ),
                    lambda_rank=(
                        lambda_rank
                    ),
                    lambda_preserve=(
                        lambda_preserve
                    ),
                )

                losses[
                    "total"
                ].backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0,
                )

                optimizer.step()

                batch_n = int(
                    len(
                        y_batch
                    )
                )

                loss_acc[
                    "n"
                ] += batch_n

                for key in [
                    "total",
                    "bce",
                    "rank",
                    "preserve",
                    "balance",
                ]:
                    loss_acc[
                        key
                    ] += (
                        float(
                            losses[
                                key
                            ]
                            .detach()
                            .cpu()
                        )
                        * batch_n
                    )

            (
                z_candidate_complete,
                weights_complete,
                branch_complete,
            ) = infer_model(
                model,
                inputs_internal,
                frozen_internal[
                    "z_parent"
                ],
                device=device,
                batch_size=(
                    args.batch_size
                ),
            )

            z_candidate_val_all = (
                replace_context_complete_val(
                    z_parent_val=(
                        z_parent_val_all
                    ),
                    z_candidate_complete=(
                        z_candidate_complete
                    ),
                    local_val_mask=(
                        local_val_mask
                    ),
                    internal_global_indices=(
                        internal_global
                    ),
                    val_global_indices=(
                        val_idx
                    ),
                )
            )

            candidate_metrics = (
                metrics_from_logits(
                    audit,
                    y_val_all,
                    z_candidate_val_all,
                )
            )

            (
                eligible,
                composite,
                delta_metrics,
            ) = eligible_internal_checkpoint(
                candidate_metrics,
                parent_metrics,
            )

            row = {
                "epoch": epoch,
                "eligible": int(
                    eligible
                ),
                "composite_delta_vs_9a": (
                    composite
                ),
                **{
                    f"train_{k}": (
                        loss_acc[
                            k
                        ]
                        / max(
                            1,
                            loss_acc[
                                "n"
                            ],
                        )
                    )
                    for k in [
                        "total",
                        "bce",
                        "rank",
                        "preserve",
                        "balance",
                    ]
                },
                **{
                    f"val_{m}": (
                        candidate_metrics[
                            m
                        ]
                    )
                    for m in CORE_METRICS
                },
                **{
                    f"delta_{m}_vs_9a": (
                        delta_metrics[
                            m
                        ]
                    )
                    for m in CORE_METRICS
                },
            }

            history_rows.append(
                row
            )

            if eligible:
                if (
                    best is None
                    or composite
                    > best[
                        "composite"
                    ]
                ):
                    best = {
                        "epoch": (
                            epoch
                        ),
                        "composite": (
                            composite
                        ),
                        "metrics": (
                            candidate_metrics
                        ),
                        "deltas": (
                            delta_metrics
                        ),
                        "state_dict": deepcopy(
                            {
                                k: v.detach()
                                .cpu()
                                .clone()
                                for k, v
                                in model.state_dict().items()
                            }
                        ),
                    }

        history_df = pd.DataFrame(
            history_rows
        )

        history_df.to_csv(
            seed_dir
            / "training_history.csv",
            index=False,
        )

        learned = (
            best is not None
        )

        if learned:
            model.load_state_dict(
                best[
                    "state_dict"
                ]
            )

            model.to(
                device
            )

            model.eval()

            selected_epoch = int(
                best[
                    "epoch"
                ]
            )

            selected_source = (
                "learned_regularized_multicomponent_expert"
            )

            torch.save(
                model.state_dict(),
                seed_dir
                / "selected_model.pt",
            )
        else:
            # Exact frozen parent fallback.
            selected_epoch = 0

            selected_source = (
                "exact_stage43d9a_fallback"
            )

        (
            z_selected_internal_complete,
            weights_internal,
            branch_internal,
        ) = infer_model(
            model,
            inputs_internal,
            frozen_internal[
                "z_parent"
            ],
            device=device,
            batch_size=(
                args.batch_size
            ),
        )

        if not learned:
            z_selected_internal_complete = (
                frozen_internal[
                    "z_parent"
                ].copy()
            )

            weights_internal = np.full(
                (
                    len(
                        z_selected_internal_complete
                    ),
                    4,
                ),
                0.25,
                dtype=np.float64,
            )

            branch_internal = np.zeros(
                (
                    len(
                        z_selected_internal_complete
                    ),
                    4,
                ),
                dtype=np.float64,
            )

        z_selected_internal_val = (
            replace_context_complete_val(
                z_parent_val=(
                    z_parent_val_all
                ),
                z_candidate_complete=(
                    z_selected_internal_complete
                ),
                local_val_mask=(
                    local_val_mask
                ),
                internal_global_indices=(
                    internal_global
                ),
                val_global_indices=(
                    val_idx
                ),
            )
        )

        selected_internal_metrics = (
            metrics_from_logits(
                audit,
                y_val_all,
                z_selected_internal_val,
            )
        )

        selected_internal_delta = metric_deltas(
            selected_internal_metrics,
            parent_metrics,
        )

        # --------------------------------------------------------------
        # Five-Gene external evaluation
        # --------------------------------------------------------------
        result_five = (
            reference.compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=(
                    X_five
                ),
                external_df=(
                    five_df
                ),
                external_phys_raw=(
                    five_phys
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        frozen_five = (
            prepare_frozen_dataset(
                seed=seed,
                benchmark="five_gene",
                df=five_df,
                result=result_five,
                stage9a=stage9a,
                audit=audit,
                mod43b=mod43b,
                parent_model=(
                    parent_model
                ),
                parent_fallback=(
                    parent_fallback
                ),
                pc_prep=(
                    pc_prep
                ),
                device=device,
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        inputs_five = (
            transform_model_inputs(
                frozen_five[
                    "raw"
                ],
                frozen_five[
                    "z_d2"
                ],
                prep,
            )
        )

        if learned:
            (
                z_selected_five,
                weights_five,
                branch_five,
            ) = infer_model(
                model,
                inputs_five,
                frozen_five[
                    "z_parent"
                ],
                device=device,
                batch_size=(
                    args.batch_size
                ),
            )
        else:
            z_selected_five = (
                frozen_five[
                    "z_parent"
                ].copy()
            )

            weights_five = np.full(
                (
                    len(
                        z_selected_five
                    ),
                    4,
                ),
                0.25,
                dtype=np.float64,
            )

            branch_five = np.zeros(
                (
                    len(
                        z_selected_five
                    ),
                    4,
                ),
                dtype=np.float64,
            )

        # --------------------------------------------------------------
        # DRGN external evaluation
        # --------------------------------------------------------------
        result_drgn = (
            reference.compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=(
                    X_drgn
                ),
                external_df=(
                    drgn_df
                ),
                external_phys_raw=(
                    drgn_phys
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        frozen_drgn = (
            prepare_frozen_dataset(
                seed=seed,
                benchmark="drgn",
                df=drgn_df,
                result=result_drgn,
                stage9a=stage9a,
                audit=audit,
                mod43b=mod43b,
                parent_model=(
                    parent_model
                ),
                parent_fallback=(
                    parent_fallback
                ),
                pc_prep=(
                    pc_prep
                ),
                device=device,
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        inputs_drgn = (
            transform_model_inputs(
                frozen_drgn[
                    "raw"
                ],
                frozen_drgn[
                    "z_d2"
                ],
                prep,
            )
        )

        if learned:
            (
                z_selected_drgn,
                weights_drgn,
                branch_drgn,
            ) = infer_model(
                model,
                inputs_drgn,
                frozen_drgn[
                    "z_parent"
                ],
                device=device,
                batch_size=(
                    args.batch_size
                ),
            )
        else:
            z_selected_drgn = (
                frozen_drgn[
                    "z_parent"
                ].copy()
            )

            weights_drgn = np.full(
                (
                    len(
                        z_selected_drgn
                    ),
                    4,
                ),
                0.25,
                dtype=np.float64,
            )

            branch_drgn = np.zeros(
                (
                    len(
                        z_selected_drgn
                    ),
                    4,
                ),
                dtype=np.float64,
            )

        # Per-seed scoped metrics for readable smoke feedback.
        five_scope = five_unseen

        five_d2_metrics = metrics_from_logits(
            audit,
            y_five[
                five_scope
            ],
            frozen_five[
                "z_d2"
            ][
                five_scope
            ],
        )

        five_9a_metrics = metrics_from_logits(
            audit,
            y_five[
                five_scope
            ],
            frozen_five[
                "z_parent"
            ][
                five_scope
            ],
        )

        five_12a_metrics = metrics_from_logits(
            audit,
            y_five[
                five_scope
            ],
            z_selected_five[
                five_scope
            ],
        )

        drgn_scope = drgn_unseen

        drgn_d2_metrics = metrics_from_logits(
            audit,
            y_drgn[
                drgn_scope
            ],
            frozen_drgn[
                "z_d2"
            ][
                drgn_scope
            ],
        )

        drgn_9a_metrics = metrics_from_logits(
            audit,
            y_drgn[
                drgn_scope
            ],
            frozen_drgn[
                "z_parent"
            ][
                drgn_scope
            ],
        )

        drgn_12a_metrics = metrics_from_logits(
            audit,
            y_drgn[
                drgn_scope
            ],
            z_selected_drgn[
                drgn_scope
            ],
        )

        five_vs9a = metric_deltas(
            five_12a_metrics,
            five_9a_metrics,
        )

        drgn_vs_d2 = metric_deltas(
            drgn_12a_metrics,
            drgn_d2_metrics,
        )

        drgn_vs9a = metric_deltas(
            drgn_12a_metrics,
            drgn_9a_metrics,
        )

        # Save preprocessing.
        (
            seed_dir
            / "preprocessing.json"
        ).write_text(
            json.dumps(
                prep_to_jsonable(
                    prep
                ),
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        weight_summary = {
            "internal_context_complete": summarize_weights(
                weights_internal,
                branch_internal,
            ),
            "five_gene_all": summarize_weights(
                weights_five,
                branch_five,
            ),
            "drgn_context_ready": summarize_weights(
                weights_drgn,
                branch_drgn,
            ),
        }

        (
            seed_dir
            / "weight_summary.json"
        ).write_text(
            json.dumps(
                weight_summary,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        selected_config = {
            "stage": (
                "12A"
            ),
            "seed": (
                seed
            ),
            "source": (
                selected_source
            ),
            "identity_fallback": (
                not learned
            ),
            "selected_epoch": (
                selected_epoch
            ),
            "lambda_rank": (
                lambda_rank
            ),
            "lambda_preserve": (
                lambda_preserve
            ),
            "strength": (
                STRENGTH
            ),
            "dropout": (
                args.dropout
            ),
            "lr": (
                args.lr
            ),
            "weight_decay": (
                args.weight_decay
            ),
            "new_lambda_grid": False,
            "selection": (
                "internal canonical validation only; strict Stage43D-9A "
                "four-core preservation"
            ),
            "initialization": (
                "exact Stage43D-9A identity"
            ),
            "architecture": (
                "four ProteoCast branches + D2Deep state branch + regularized "
                "sample-specific softmax fusion"
            ),
            "external_labels_usage": (
                "evaluation only"
            ),
        }

        (
            seed_dir
            / "selected_config.json"
        ).write_text(
            json.dumps(
                selected_config,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        save_seed_predictions(
            seed_dir,
            internal={
                "y": y_val_all,
                "z_d2": (
                    z_d2_val_all
                ),
                "z_9a": (
                    z_parent_val_all
                ),
                "z_12a": (
                    z_selected_internal_val
                ),
            },
            five={
                "y": (
                    y_five[
                        five_scope
                    ]
                ),
                "z_d2": (
                    frozen_five[
                        "z_d2"
                    ][
                        five_scope
                    ]
                ),
                "z_9a": (
                    frozen_five[
                        "z_parent"
                    ][
                        five_scope
                    ]
                ),
                "z_12a": (
                    z_selected_five[
                        five_scope
                    ]
                ),
            },
            drgn={
                "y": (
                    y_drgn[
                        drgn_scope
                    ]
                ),
                "z_d2": (
                    frozen_drgn[
                        "z_d2"
                    ][
                        drgn_scope
                    ]
                ),
                "z_9a": (
                    frozen_drgn[
                        "z_parent"
                    ][
                        drgn_scope
                    ]
                ),
                "z_12a": (
                    z_selected_drgn[
                        drgn_scope
                    ]
                ),
            },
        )

        ensemble_store[
            (
                "internal",
                "canonical_val_662",
            )
        ][
            "d2"
        ].append(
            np.asarray(
                z_d2_val_all,
                dtype=np.float64,
            )
        )

        ensemble_store[
            (
                "internal",
                "canonical_val_662",
            )
        ][
            "9a"
        ].append(
            np.asarray(
                z_parent_val_all,
                dtype=np.float64,
            )
        )

        ensemble_store[
            (
                "internal",
                "canonical_val_662",
            )
        ][
            "12a"
        ].append(
            np.asarray(
                z_selected_internal_val,
                dtype=np.float64,
            )
        )

        ensemble_store[
            (
                "five_gene",
                "unseen_mutation_461",
            )
        ][
            "d2"
        ].append(
            frozen_five[
                "z_d2"
            ][
                five_scope
            ]
        )

        ensemble_store[
            (
                "five_gene",
                "unseen_mutation_461",
            )
        ][
            "9a"
        ].append(
            frozen_five[
                "z_parent"
            ][
                five_scope
            ]
        )

        ensemble_store[
            (
                "five_gene",
                "unseen_mutation_461",
            )
        ][
            "12a"
        ].append(
            z_selected_five[
                five_scope
            ]
        )

        ensemble_store[
            (
                "drgn",
                "mutation_unseen_1662",
            )
        ][
            "d2"
        ].append(
            frozen_drgn[
                "z_d2"
            ][
                drgn_scope
            ]
        )

        ensemble_store[
            (
                "drgn",
                "mutation_unseen_1662",
            )
        ][
            "9a"
        ].append(
            frozen_drgn[
                "z_parent"
            ][
                drgn_scope
            ]
        )

        ensemble_store[
            (
                "drgn",
                "mutation_unseen_1662",
            )
        ][
            "12a"
        ].append(
            z_selected_drgn[
                drgn_scope
            ]
        )

        print(
            "Reconstruction QC: "
            f"source="
            f"{frozen_internal['qc']['source_reconstruction_max_abs_error']:.3e} "
            f"| identity={identity_error:.3e}"
        )

        if learned:
            print(
                "SELECTED INTERNAL CHECKPOINT: "
                f"source={selected_source} "
                f"| epoch={selected_epoch} "
                f"| ΔComposite_vs_9A={best['composite']:+.6f} "
                f"| AUROC={selected_internal_metrics['roc_auc']:.6f} "
                f"| AUPRC={selected_internal_metrics['pr_auc']:.6f} "
                f"| F1={selected_internal_metrics['f1']:.6f} "
                f"| MCC={selected_internal_metrics['mcc']:.6f}"
            )
        else:
            print(
                "SELECTED INTERNAL CHECKPOINT: "
                "exact Stage43D-9A fallback"
            )

        print(
            "Five-Gene vs 9A: "
            f"AUROC Δ {five_vs9a['roc_auc']:+.6f} | "
            f"AUPRC Δ {five_vs9a['pr_auc']:+.6f} | "
            f"F1 Δ {five_vs9a['f1']:+.6f} | "
            f"MCC Δ {five_vs9a['mcc']:+.6f}"
        )

        print(
            "DRGN vs D2Deep: "
            f"AUROC Δ {drgn_vs_d2['roc_auc']:+.6f} | "
            f"AUPRC Δ {drgn_vs_d2['pr_auc']:+.6f} | "
            f"F1 Δ {drgn_vs_d2['f1']:+.6f} | "
            f"MCC Δ {drgn_vs_d2['mcc']:+.6f}"
        )

        print(
            "DRGN vs 9A: "
            f"AUROC Δ {drgn_vs9a['roc_auc']:+.6f} | "
            f"AUPRC Δ {drgn_vs9a['pr_auc']:+.6f} | "
            f"F1 Δ {drgn_vs9a['f1']:+.6f} | "
            f"MCC Δ {drgn_vs9a['mcc']:+.6f}"
        )

        per_seed_summary.append({
            "seed": seed,
            "learned_checkpoint": int(
                learned
            ),
            "selected_epoch": (
                selected_epoch
            ),
            "selected_source": (
                selected_source
            ),
            "identity_error": (
                identity_error
            ),
            **{
                f"internal_delta_{m}_vs_9a": (
                    selected_internal_delta[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"five_delta_{m}_vs_9a": (
                    five_vs9a[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"drgn_delta_{m}_vs_d2": (
                    drgn_vs_d2[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"drgn_delta_{m}_vs_9a": (
                    drgn_vs9a[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
        })

    print(
        "\n[2/6] SAVE PER-SEED OUTPUTS"
    )

    per_seed_df = pd.DataFrame(
        per_seed_summary
    )

    per_seed_df.to_csv(
        out_root
        / "per_seed_summary.csv",
        index=False,
    )

    print(
        "\n[3/6] FAIR MEAN-LOGIT ENSEMBLE"
    )

    ensemble_rows = []

    for (
        benchmark,
        scope,
    ), payload in ensemble_store.items():
        y = payload[
            "y"
        ]

        z_d2 = np.mean(
            np.stack(
                payload[
                    "d2"
                ],
                axis=0,
            ),
            axis=0,
        )

        z_9a = np.mean(
            np.stack(
                payload[
                    "9a"
                ],
                axis=0,
            ),
            axis=0,
        )

        z_12a = np.mean(
            np.stack(
                payload[
                    "12a"
                ],
                axis=0,
            ),
            axis=0,
        )

        m_d2 = metrics_from_logits(
            audit,
            y,
            z_d2,
        )

        m_9a = metrics_from_logits(
            audit,
            y,
            z_9a,
        )

        m_12a = metrics_from_logits(
            audit,
            y,
            z_12a,
        )

        d_vs_d2 = metric_deltas(
            m_12a,
            m_d2,
        )

        d_vs_9a = metric_deltas(
            m_12a,
            m_9a,
        )

        ensemble_rows.append({
            "benchmark": (
                benchmark
            ),
            "scope": (
                scope
            ),
            "seed_count": int(
                len(
                    args.model_seeds
                )
            ),
            **{
                f"stage12a_{m}": (
                    m_12a[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"delta_{m}_vs_d2deep": (
                    d_vs_d2[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"delta_{m}_vs_stage9a": (
                    d_vs_9a[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
        })

    ensemble_df = pd.DataFrame(
        ensemble_rows
    )

    ensemble_df.to_csv(
        out_root
        / "mean_logit_ensemble_summary.csv",
        index=False,
    )

    print(
        "\nMEAN-LOGIT ENSEMBLE · Stage12A vs D2Deep"
    )

    print(
        ensemble_df[
            [
                "benchmark",
                "scope",
                "delta_roc_auc_vs_d2deep",
                "delta_pr_auc_vs_d2deep",
                "delta_f1_vs_d2deep",
                "delta_mcc_vs_d2deep",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\nMEAN-LOGIT ENSEMBLE · Stage12A vs Stage43D-9A"
    )

    print(
        ensemble_df[
            [
                "benchmark",
                "scope",
                "delta_roc_auc_vs_stage9a",
                "delta_pr_auc_vs_stage9a",
                "delta_f1_vs_stage9a",
                "delta_mcc_vs_stage9a",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n[4/6] INTERNAL PRESERVATION AUDIT"
    )

    learned_count = int(
        per_seed_df[
            "learned_checkpoint"
        ].sum()
    )

    print(
        f"Learned checkpoints: "
        f"{learned_count}/{len(args.model_seeds)}"
    )

    print(
        "\n[5/6] HARD ACCEPTANCE"
    )

    full_five_seed = (
        sorted(
            args.model_seeds
        )
        == FULL_MODEL_SEEDS
    )

    lookup = {
        row[
            "benchmark"
        ]: row
        for _, row
        in ensemble_df.iterrows()
    }

    if full_five_seed:
        internal = lookup[
            "internal"
        ]

        five = lookup[
            "five_gene"
        ]

        drgn_row = lookup[
            "drgn"
        ]

        internal_preserve = all(
            float(
                internal[
                    f"delta_{m}_vs_stage9a"
                ]
            )
            >= 0.0
            for m in CORE_METRICS
        )

        five_preserve = all(
            float(
                five[
                    f"delta_{m}_vs_stage9a"
                ]
            )
            >= 0.0
            for m in CORE_METRICS
        )

        drgn_target = bool(
            float(
                drgn_row[
                    "delta_roc_auc_vs_d2deep"
                ]
            )
            >= 0.0
            and float(
                drgn_row[
                    "delta_pr_auc_vs_d2deep"
                ]
            )
            >= 0.0
            and float(
                drgn_row[
                    "delta_f1_vs_d2deep"
                ]
            )
            > 0.0
            and float(
                drgn_row[
                    "delta_mcc_vs_d2deep"
                ]
            )
            > 0.0
        )

        hard_pass = bool(
            internal_preserve
            and five_preserve
            and drgn_target
        )

        verdict = (
            "PASS"
            if hard_pass
            else "REJECT"
        )

        decision = (
            "FREEZE_STAGE12A"
            if hard_pass
            else "DO_NOT_FREEZE_STAGE12A"
        )

    else:
        verdict = (
            "SMOKE_ONLY"
        )

        decision = (
            "PENDING_FULL_5SEED"
        )

    print(
        f"Verdict:  {verdict}"
    )

    print(
        f"Decision: {decision}"
    )

    print(
        "\n[6/6] SAVE SUMMARY"
    )

    summary = {
        "stage": (
            "12A"
        ),
        "experiment": (
            "Regularized Multi-Component ProteoCast Expert"
        ),
        "parent": (
            "frozen Stage43D-9A"
        ),
        "initialization": (
            "exact Stage43D-9A identity"
        ),
        "training": True,
        "new_hyperparameter_grid": False,
        "architecture": (
            "Evolution/Structure/Core/Semantic specialized branches + "
            "D2Deep state-conditioned regularized softmax fusion"
        ),
        "loss": (
            "BCE + frozen lambda_rank*pairwise_label_rank + "
            "frozen lambda_preserve*(9A_logit_preserve + uniform_weight_balance)"
        ),
        "selection": (
            "internal canonical validation only; strict Stage43D-9A "
            "AUROC/AUPRC/F1/MCC preservation"
        ),
        "model_seeds": (
            [
                int(
                    x
                )
                for x in args.model_seeds
            ]
        ),
        "learned_checkpoints": (
            learned_count
        ),
        "ensemble_protocol": (
            "mean_logit"
        ),
        "verdict": (
            verdict
        ),
        "decision": (
            decision
        ),
        "hard_guardrails": {
            "drgn_vs_d2deep": {
                "delta_auroc": (
                    ">=0"
                ),
                "delta_auprc": (
                    ">=0"
                ),
                "delta_f1": (
                    ">0"
                ),
                "delta_mcc": (
                    ">0"
                ),
            },
            "internal_vs_stage9a": (
                "all four core deltas >=0"
            ),
            "five_gene_vs_stage9a": (
                "all four core deltas >=0"
            ),
        },
        "external_labels_usage": (
            "evaluation only; no fitting, checkpoint selection, "
            "loss tuning, architecture tuning, or hyperparameter tuning"
        ),
    }

    (
        out_root
        / "stage12a_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(
        "Output:",
        out_root,
    )


if __name__ == "__main__":
    main()
