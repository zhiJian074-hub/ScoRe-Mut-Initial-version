#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage12G — Decision-Preserving D2Deep-Anchored Rank Refiner

Scientific goal
---------------
The project-level success criterion is:

    BioD2Deep > D2Deep

on all four core metrics:
    AUROC / AUPRC / F1 / MCC

across:
    1) Internal canonical validation
    2) Five-Gene unseen mutation
    3) DRGN mutation-unseen

Stage12F showed that Internal and Five-Gene already have clear headroom over
D2Deep, while DRGN still exhibits the recurring pattern:
    classification rescue exists,
    but ranking remains slightly worse than D2Deep.

Stage12G therefore DECOUPLES:
    (A) decision rescue
    (B) ranking refinement

Core idea
---------
Frozen CurrentBio is treated as the conservative biological rescue path.

Frozen D2Deep is treated as the ranking anchor path.

A small ProteoCast-aware gate learns how much of the CurrentBio correction
should be selectively rolled back toward D2Deep:

    z_mix = z_current + g_eff * (z_d2 - z_current)

where:
    g_raw = sigmoid(MLP(context))
    g_eff = g_raw * g_cap

The crucial geometric constraint is g_cap.

If CurrentBio and D2Deep are on the same side of the decision boundary:
    g_cap = 1

If they are on opposite sides:
    g_cap is the largest interpolation factor that stays strictly on the
    CurrentBio side of zero.

Therefore:
    sign(z_mix) == sign(z_current)

for every context-complete sample, up to numerical tolerance.

This means threshold-0.5 class decisions are preserved per model seed while
the score geometry within each decision region can still change.

Interpretation:
    CurrentBio keeps the rescue / F1 / MCC behavior.
    D2Deep supplies a strong ranking anchor.
    ProteoCast context decides where selective rollback is appropriate.

No external fitting
-------------------
Training / preprocessing / checkpoint selection:
    INTERNAL canonical only.

Five-Gene and DRGN labels:
    EVALUATION ONLY.

No external threshold fitting.
No hyperparameter grid.

Frozen Stage43C coefficients are reused:
    seed42: lambda_rank=0.20, lambda_preserve=0.02
    seed43: lambda_rank=0.05, lambda_preserve=0.05
    seed44: lambda_rank=0.20, lambda_preserve=0.05
    seed45: lambda_rank=0.05, lambda_preserve=0.05
    seed46: lambda_rank=0.10, lambda_preserve=0.02

Loss
----
    L =
        BCE(z_mix, y)
        + lambda_rank * pairwise_label_rank(z_mix, y)
        + lambda_preserve * mean(g_eff^2)

The final term keeps rollback conservative and reuses the existing frozen
lambda_preserve. There is no new coefficient.

Checkpoint selection
--------------------
INTERNAL canonical validation only.

Eligibility:
    delta AUROC vs D2Deep >= 0
    delta AUPRC vs D2Deep >= 0
    delta F1 vs D2Deep >= 0
    delta MCC vs D2Deep >= 0

Selection:
    maximize the weakest of the four core deltas vs D2Deep,
    then maximize mean four-core delta.

Decision-preservation QC
------------------------
The script explicitly checks:
    decision_change_count(z_mix vs z_current) == 0

for Internal, Five-Gene, and DRGN.

Final five-seed hard acceptance
-------------------------------
BioD2Deep must beat D2Deep on:
    AUROC / AUPRC / F1 / MCC

for:
    Internal canonical
    Five-Gene unseen mutation
    DRGN mutation-unseen

Recommended first run
---------------------
cd D:\\1\\D2Deep-PLUS\\pythonProject

python .\\scripts\\02\\12g_train_decision_preserving_d2_anchor_refiner.py `
  --model-seeds 42
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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

DEFAULT_EPOCHS = 80
DEFAULT_BATCH_SIZE = 256
DEFAULT_LR = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_DROPOUT = 0.10

MIN_COMPOSITE_IMPROVEMENT = 1e-5
BOUNDARY_EPS = 1e-6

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

    if len(
        Xt
    ) == 0:
        raise RuntimeError(
            "No INTERNAL train rows available for preprocessing."
        )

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
        "mean": mean.astype(
            np.float64
        ),
        "std": std.astype(
            np.float64
        ),
    }


def d2_uncertainty(z_d2):
    p = sigmoid_np(
        z_d2
    )

    return (
        4.0
        * p
        * (
            1.0 - p
        )
    )


def make_state_features(
    z_d2: np.ndarray,
    z_current: np.ndarray,
):
    z_d2 = np.asarray(
        z_d2,
        dtype=np.float64,
    )

    z_current = np.asarray(
        z_current,
        dtype=np.float64,
    )

    correction = (
        z_current
        - z_d2
    )

    return np.stack(
        [
            z_d2,
            z_current,
            correction,
            d2_uncertainty(
                z_d2
            ),
            np.abs(
                z_current
            ),
        ],
        axis=1,
    )


def fit_preprocessing(
    raw_internal: pd.DataFrame,
    z_d2_internal: np.ndarray,
    z_current_internal: np.ndarray,
    train_mask: np.ndarray,
):
    bio_raw = numeric_frame(
        raw_internal,
        ALL_BIO_FEATURES,
    )

    state_raw = make_state_features(
        z_d2_internal,
        z_current_internal,
    )

    bio_scaler = fit_standardizer(
        bio_raw,
        train_mask,
    )

    state_scaler = fit_standardizer(
        state_raw,
        train_mask,
    )

    return {
        "bio_columns": list(
            ALL_BIO_FEATURES
        ),
        "bio_mean": bio_scaler[
            "mean"
        ],
        "bio_std": bio_scaler[
            "std"
        ],
        "state_columns": [
            "z_d2",
            "z_current",
            "bio_correction",
            "d2_uncertainty",
            "abs_z_current",
        ],
        "state_mean": state_scaler[
            "mean"
        ],
        "state_std": state_scaler[
            "std"
        ],
    }


def transform_inputs(
    raw: pd.DataFrame,
    z_d2: np.ndarray,
    z_current: np.ndarray,
    prep: dict,
):
    bio_raw = numeric_frame(
        raw,
        prep[
            "bio_columns"
        ],
    )

    bio = (
        (
            bio_raw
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
        return bio[
            :,
            [
                index[
                    c
                ]
                for c in cols
            ],
        ]

    state_raw = make_state_features(
        z_d2,
        z_current,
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
        "evo": select(
            EVO_FEATURES
        ),
        "struct": select(
            STRUCT_FEATURES
        ),
        "core": select(
            CORE_FEATURES
        ),
        "semantic": select(
            SEMANTIC_FEATURES
        ),
        "state": state,
    }


def prep_to_jsonable(prep):
    return {
        "bio_columns": list(
            prep[
                "bio_columns"
            ]
        ),
        "bio_mean": np.asarray(
            prep[
                "bio_mean"
            ]
        ).astype(
            float
        ).tolist(),
        "bio_std": np.asarray(
            prep[
                "bio_std"
            ]
        ).astype(
            float
        ).tolist(),
        "state_columns": list(
            prep[
                "state_columns"
            ]
        ),
        "state_mean": np.asarray(
            prep[
                "state_mean"
            ]
        ).astype(
            float
        ).tolist(),
        "state_std": np.asarray(
            prep[
                "state_std"
            ]
        ).astype(
            float
        ).tolist(),
    }


class Branch(nn.Module):
    def __init__(
        self,
        in_dim,
        hidden_dim,
        out_dim,
        dropout,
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

    def forward(self, x):
        return self.net(
            x
        )


class DecisionPreservingD2AnchorRefiner(
    nn.Module
):
    """
    ProteoCast-aware selective rollback gate.

    The model predicts how strongly CurrentBio should move toward D2Deep.
    The geometric cap is applied outside the network.
    """

    def __init__(
        self,
        dropout=DEFAULT_DROPOUT,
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
            2,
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
            5,
            8,
            4,
            dropout,
        )

        # 4 + 2 + 2 + 2 + 4 = 14
        self.gate_mlp = nn.Sequential(
            nn.Linear(
                14,
                8,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                8,
                1,
            ),
        )

        # Start close to CurrentBio, but keep a nonzero gradient.
        final = self.gate_mlp[
            -1
        ]

        nn.init.zeros_(
            final.weight
        )

        nn.init.constant_(
            final.bias,
            -4.0,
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

        h = torch.cat(
            [
                h_evo,
                h_struct,
                h_core,
                h_sem,
                h_state,
            ],
            dim=1,
        )

        raw = self.gate_mlp(
            h
        ).squeeze(
            1
        )

        gate = torch.sigmoid(
            raw
        )

        return gate


def safe_gate_cap_torch(
    z_current: torch.Tensor,
    z_d2: torch.Tensor,
):
    same_side = (
        z_current
        * z_d2
        >= 0.0
    )

    denom = (
        torch.abs(
            z_current
        )
        + torch.abs(
            z_d2
        )
        + 1e-12
    )

    cross = (
        torch.abs(
            z_current
        )
        / denom
    )

    opposite_cap = (
        cross
        * (
            1.0
            - BOUNDARY_EPS
        )
    )

    cap = torch.where(
        same_side,
        torch.ones_like(
            z_current
        ),
        opposite_cap,
    )

    cap = torch.where(
        torch.abs(
            z_current
        )
        < 1e-12,
        torch.zeros_like(
            cap
        ),
        cap,
    )

    return cap


def safe_gate_cap_np(
    z_current,
    z_d2,
):
    z_current = np.asarray(
        z_current,
        dtype=np.float64,
    )

    z_d2 = np.asarray(
        z_d2,
        dtype=np.float64,
    )

    same_side = (
        z_current
        * z_d2
        >= 0.0
    )

    denom = (
        np.abs(
            z_current
        )
        + np.abs(
            z_d2
        )
        + 1e-12
    )

    cross = (
        np.abs(
            z_current
        )
        / denom
    )

    cap = np.where(
        same_side,
        1.0,
        cross
        * (
            1.0
            - BOUNDARY_EPS
        ),
    )

    cap = np.where(
        np.abs(
            z_current
        )
        < 1e-12,
        0.0,
        cap,
    )

    return cap.astype(
        np.float64
    )


def pairwise_label_rank_loss(
    logits,
    labels,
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


def compute_loss(
    *,
    z_new,
    gate_eff,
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

    conservative = torch.mean(
        gate_eff
        ** 2
    )

    total = (
        bce
        + lambda_rank
        * rank
        + lambda_preserve
        * conservative
    )

    return {
        "total": total,
        "bce": bce,
        "rank": rank,
        "conservative": conservative,
    }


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
    left,
    right,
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
    d2deep_metrics,
):
    delta = metric_deltas(
        candidate_metrics,
        d2deep_metrics,
    )

    min_advantage = float(
        min(
            delta[
                m
            ]
            for m in CORE_METRICS
        )
    )

    mean_advantage = float(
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
        all(
            delta[
                m
            ]
            >= -1e-12
            for m in CORE_METRICS
        )
        and mean_advantage
        > MIN_COMPOSITE_IMPROVEMENT
    )

    return (
        eligible,
        min_advantage,
        mean_advantage,
        delta,
    )


def prepare_currentbio_dataset(
    *,
    seed,
    benchmark,
    df,
    result,
    plddt_mode,
    audit,
    mod43b,
    tolerance,
):
    raw, _ = (
        mod43b.build_gate_raw_frame(
            df,
            result,
            plddt_mode=(
                plddt_mode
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

    z_d2 = np.asarray(
        result[
            "z_d2"
        ],
        dtype=np.float64,
    )

    z_current = np.asarray(
        result[
            "z_final"
        ],
        dtype=np.float64,
    )

    r_phys = np.asarray(
        sources[
            "r_phys"
        ],
        dtype=np.float64,
    )

    r_pc = np.asarray(
        sources[
            "r_proteocast"
        ],
        dtype=np.float64,
    )

    z_recon = (
        z_d2
        + 0.2
        * np.tanh(
            r_phys
            + r_pc
        )
    )

    recon_error = float(
        np.max(
            np.abs(
                z_recon
                - z_current
            )
        )
    )

    if recon_error > tolerance:
        raise RuntimeError(
            f"{benchmark} CurrentBio reconstruction failed: "
            f"{recon_error:.3e}"
        )

    return {
        "raw": raw,
        "sources": sources,
        "z_d2": z_d2,
        "z_current": z_current,
        "r_phys": r_phys,
        "r_pc": r_pc,
        "qc": qc,
        "reconstruction_error": recon_error,
    }


def make_loader(
    *,
    inputs,
    z_d2,
    z_current,
    y,
    indices,
    batch_size,
    seed,
    shuffle,
    num_workers,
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
                z_d2,
                dtype=np.float32,
            )[
                idx
            ]
        ),
        torch.from_numpy(
            np.asarray(
                z_current,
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
def infer_refiner(
    model,
    *,
    inputs,
    z_d2,
    z_current,
    device,
    batch_size,
):
    model.eval()

    n = len(
        z_d2
    )

    z_out = []
    gate_out = []
    cap_out = []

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

        gate_raw = model(
            *tensors
        )

        gate_raw_np = (
            gate_raw
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

        zd = np.asarray(
            z_d2[
                start:end
            ],
            dtype=np.float64,
        )

        zc = np.asarray(
            z_current[
                start:end
            ],
            dtype=np.float64,
        )

        cap = safe_gate_cap_np(
            zc,
            zd,
        )

        gate_eff = (
            gate_raw_np
            * cap
        )

        z_new = (
            zc
            + gate_eff
            * (
                zd
                - zc
            )
        )

        z_out.append(
            z_new
        )

        gate_out.append(
            gate_eff
        )

        cap_out.append(
            cap
        )

    z_new = np.concatenate(
        z_out,
        axis=0,
    )

    gate_eff = np.concatenate(
        gate_out,
        axis=0,
    )

    cap = np.concatenate(
        cap_out,
        axis=0,
    )

    decision_change_count = int(
        np.sum(
            (
                z_new
                >= 0.0
            )
            != (
                np.asarray(
                    z_current,
                    dtype=np.float64,
                )
                >= 0.0
            )
        )
    )

    return (
        z_new,
        gate_eff,
        cap,
        decision_change_count,
    )


def replace_context_complete_val(
    *,
    z_current_val_all,
    z_candidate_complete,
    local_val_mask,
    internal_global_indices,
    val_global_indices,
):
    z_out = np.asarray(
        z_current_val_all,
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
                f"Validation alignment missing row {global_idx}"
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


def count_decision_changes(
    z_a,
    z_b,
):
    return int(
        np.sum(
            (
                np.asarray(
                    z_a
                )
                >= 0.0
            )
            != (
                np.asarray(
                    z_b
                )
                >= 0.0
            )
        )
    )


def summarize_gate(
    gate,
    cap,
):
    gate = np.asarray(
        gate,
        dtype=np.float64,
    )

    cap = np.asarray(
        cap,
        dtype=np.float64,
    )

    return {
        "gate_mean": float(
            np.mean(
                gate
            )
        ),
        "gate_std": float(
            np.std(
                gate,
                ddof=0,
            )
        ),
        "gate_p50": float(
            np.quantile(
                gate,
                0.50,
            )
        ),
        "gate_p90": float(
            np.quantile(
                gate,
                0.90,
            )
        ),
        "cap_mean": float(
            np.mean(
                cap
            )
        ),
        "fraction_capped_below_1": float(
            np.mean(
                cap
                < (
                    1.0
                    - 1e-12
                )
            )
        ),
    }


def main():
    args = parse_args()

    root = args.project_root.resolve()

    for seed in args.model_seeds:
        if seed not in FROZEN_LAMBDAS:
            raise ValueError(
                f"Unsupported seed {seed}; "
                f"expected {sorted(FROZEN_LAMBDAS)}"
            )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 194)
    print(
        "STAGE 12G — DECISION-PRESERVING D2DEEP-ANCHORED RANK REFINER"
    )
    print("=" * 194)
    print(f"Device:              {device}")
    print(f"Protocol:            {PROTOCOL}")
    print(f"Model seeds:         {args.model_seeds}")
    print("Rescue path:         frozen CurrentBio")
    print("Ranking anchor:      frozen D2Deep")
    print("Trainable module:    ProteoCast-aware selective rollback gate")
    print("Decision guarantee:  preserve CurrentBio threshold decisions per seed")
    print("Training/selection:  INTERNAL canonical only")
    print("External fitting:    NONE")
    print("Hyperparameter grid: NONE")

    stage7c = import_module(
        "stage7c",
        root
        / "scripts/02/43d7c_train_physchem_only_signed_gate.py",
    )

    audit = import_module(
        "stage8a",
        root
        / "scripts/02/43d8a_audit_grouped_source_complementarity.py",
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
            f"Expected {EXPECTED_VAL_ROWS} validation rows."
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
        / "outputs/final/stage12g_decision_preserving_d2_anchor_refiner"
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
            "current": [],
            "stage12g": [],
        },
        (
            "five_gene",
            "unseen_mutation_461",
        ): {
            "y": y_five[
                five_unseen
            ].copy(),
            "d2": [],
            "current": [],
            "stage12g": [],
        },
        (
            "drgn",
            "mutation_unseen_1662",
        ): {
            "y": y_drgn[
                drgn_unseen
            ].copy(),
            "d2": [],
            "current": [],
            "stage12g": [],
        },
    }

    per_seed_rows = []

    print(
        "\n[1/6] INTERNAL-ONLY DECISION-PRESERVING TRAINING"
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
            + "#" * 194
        )
        print(
            f"SEED {seed}"
        )
        print(
            "#" * 194
        )

        seed_dir = (
            out_root
            / f"seed{seed}"
        )

        seed_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Reuse Stage9A preprocessing metadata ONLY for pLDDT mode so the
        # frozen raw-context reconstruction follows the established pipeline.
        pc_prep = json.loads(
            (
                stage9a_root
                / f"seed{seed}"
                / "proteocast_preprocessing.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        plddt_mode = pc_prep[
            "plddt_mode"
        ]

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
            prepare_currentbio_dataset(
                seed=seed,
                benchmark="internal",
                df=internal_df,
                result=result_internal,
                plddt_mode=(
                    plddt_mode
                ),
                audit=audit,
                mod43b=mod43b,
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        prep = fit_preprocessing(
            frozen_internal[
                "raw"
            ],
            frozen_internal[
                "z_d2"
            ],
            frozen_internal[
                "z_current"
            ],
            local_train_mask,
        )

        inputs_internal = transform_inputs(
            frozen_internal[
                "raw"
            ],
            frozen_internal[
                "z_d2"
            ],
            frozen_internal[
                "z_current"
            ],
            prep,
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

        z_d2_val_all = np.asarray(
            z_d2_val_all,
            dtype=np.float64,
        )

        z_current_val_all = np.asarray(
            z_current_val_all,
            dtype=np.float64,
        )

        d2_val_metrics = metrics_from_logits(
            audit,
            y_val_all,
            z_d2_val_all,
        )

        current_val_metrics = metrics_from_logits(
            audit,
            y_val_all,
            z_current_val_all,
        )

        model = (
            DecisionPreservingD2AnchorRefiner(
                dropout=(
                    args.dropout
                )
            )
            .to(
                device
            )
        )

        train_loader = make_loader(
            inputs=(
                inputs_internal
            ),
            z_d2=(
                frozen_internal[
                    "z_d2"
                ]
            ),
            z_current=(
                frozen_internal[
                    "z_current"
                ]
            ),
            y=(
                y_internal_complete
            ),
            indices=(
                local_train_idx
            ),
            batch_size=(
                args.batch_size
            ),
            seed=(
                seed
            ),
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
        history = []

        for epoch in range(
            1,
            args.epochs
            + 1,
        ):
            model.train()

            acc = {
                "total": 0.0,
                "bce": 0.0,
                "rank": 0.0,
                "conservative": 0.0,
                "n": 0,
            }

            for batch in train_loader:
                (
                    x_evo,
                    x_struct,
                    x_core,
                    x_sem,
                    x_state,
                    z_d2_batch,
                    z_current_batch,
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

                gate_raw = model(
                    x_evo,
                    x_struct,
                    x_core,
                    x_sem,
                    x_state,
                )

                cap = safe_gate_cap_torch(
                    z_current_batch,
                    z_d2_batch,
                )

                gate_eff = (
                    gate_raw
                    * cap
                )

                z_new = (
                    z_current_batch
                    + gate_eff
                    * (
                        z_d2_batch
                        - z_current_batch
                    )
                )

                losses = compute_loss(
                    z_new=(
                        z_new
                    ),
                    gate_eff=(
                        gate_eff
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

                n_batch = int(
                    len(
                        y_batch
                    )
                )

                acc[
                    "n"
                ] += (
                    n_batch
                )

                for key in [
                    "total",
                    "bce",
                    "rank",
                    "conservative",
                ]:
                    acc[
                        key
                    ] += (
                        float(
                            losses[
                                key
                            ]
                            .detach()
                            .cpu()
                        )
                        * n_batch
                    )

            (
                z_candidate_complete,
                gate_complete,
                cap_complete,
                decision_changes_complete,
            ) = infer_refiner(
                model,
                inputs=(
                    inputs_internal
                ),
                z_d2=(
                    frozen_internal[
                        "z_d2"
                    ]
                ),
                z_current=(
                    frozen_internal[
                        "z_current"
                    ]
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
            )

            if decision_changes_complete != 0:
                raise RuntimeError(
                    f"Decision-preservation failed during epoch {epoch}: "
                    f"{decision_changes_complete} changes."
                )

            z_candidate_val_all = (
                replace_context_complete_val(
                    z_current_val_all=(
                        z_current_val_all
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

            val_decision_changes = count_decision_changes(
                z_candidate_val_all,
                z_current_val_all,
            )

            if val_decision_changes != 0:
                raise RuntimeError(
                    f"Full validation decision-preservation failed: "
                    f"{val_decision_changes}"
                )

            candidate_metrics = metrics_from_logits(
                audit,
                y_val_all,
                z_candidate_val_all,
            )

            (
                eligible,
                min_advantage,
                mean_advantage,
                delta_vs_d2,
            ) = eligible_internal_checkpoint(
                candidate_metrics,
                d2_val_metrics,
            )

            delta_vs_current = metric_deltas(
                candidate_metrics,
                current_val_metrics,
            )

            row = {
                "epoch": (
                    epoch
                ),
                "eligible": int(
                    eligible
                ),
                "min_core_advantage_vs_d2deep": (
                    min_advantage
                ),
                "mean_core_advantage_vs_d2deep": (
                    mean_advantage
                ),
                "decision_changes_vs_currentbio": (
                    val_decision_changes
                ),
                "gate_mean": float(
                    np.mean(
                        gate_complete
                    )
                ),
                "gate_p90": float(
                    np.quantile(
                        gate_complete,
                        0.90,
                    )
                ),
                **{
                    f"train_{k}": (
                        acc[
                            k
                        ]
                        / max(
                            1,
                            acc[
                                "n"
                            ],
                        )
                    )
                    for k in [
                        "total",
                        "bce",
                        "rank",
                        "conservative",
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
                    f"delta_{m}_vs_d2deep": (
                        delta_vs_d2[
                            m
                        ]
                    )
                    for m in CORE_METRICS
                },
                **{
                    f"delta_{m}_vs_currentbio": (
                        delta_vs_current[
                            m
                        ]
                    )
                    for m in CORE_METRICS
                },
            }

            history.append(
                row
            )

            if eligible:
                key = (
                    min_advantage,
                    mean_advantage,
                )

                if (
                    best is None
                    or key
                    > (
                        best[
                            "min_advantage"
                        ],
                        best[
                            "mean_advantage"
                        ],
                    )
                ):
                    best = {
                        "epoch": (
                            epoch
                        ),
                        "min_advantage": (
                            min_advantage
                        ),
                        "mean_advantage": (
                            mean_advantage
                        ),
                        "metrics": (
                            candidate_metrics
                        ),
                        "delta_vs_d2deep": (
                            delta_vs_d2
                        ),
                        "delta_vs_currentbio": (
                            delta_vs_current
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

            if (
                epoch == 1
                or epoch % 5 == 0
                or epoch == args.epochs
            ):
                print(
                    f"[Epoch {epoch:03d}/{args.epochs:03d}] "
                    f"Loss={acc['total']/max(1,acc['n']):.6f} | "
                    f"Rank={acc['rank']/max(1,acc['n']):.6f} | "
                    f"GateMean={np.mean(gate_complete):.4f} | "
                    f"MinCore_vsD2={min_advantage:+.6f} | "
                    f"ΔAUROC_vsD2={delta_vs_d2['roc_auc']:+.6f} | "
                    f"ΔAUPRC_vsD2={delta_vs_d2['pr_auc']:+.6f} | "
                    f"ΔF1_vsD2={delta_vs_d2['f1']:+.6f} | "
                    f"ΔMCC_vsD2={delta_vs_d2['mcc']:+.6f} | "
                    f"DecisionChanges=0 | "
                    f"ELIGIBLE={'YES' if eligible else 'NO'}"
                )

        pd.DataFrame(
            history
        ).to_csv(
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

            torch.save(
                model.state_dict(),
                seed_dir
                / "selected_model.pt",
            )

            selected_epoch = int(
                best[
                    "epoch"
                ]
            )

            selected_source = (
                "learned_decision_preserving_d2_anchor_refiner"
            )
        else:
            selected_epoch = 0

            selected_source = (
                "currentbio_fallback"
            )

        # ----------------------------------------------------------
        # Internal selected
        # ----------------------------------------------------------
        if learned:
            (
                z_internal_complete,
                gate_internal,
                cap_internal,
                decision_changes_internal_complete,
            ) = infer_refiner(
                model,
                inputs=(
                    inputs_internal
                ),
                z_d2=(
                    frozen_internal[
                        "z_d2"
                    ]
                ),
                z_current=(
                    frozen_internal[
                        "z_current"
                    ]
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
            )

            z_internal_selected = (
                replace_context_complete_val(
                    z_current_val_all=(
                        z_current_val_all
                    ),
                    z_candidate_complete=(
                        z_internal_complete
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
        else:
            z_internal_selected = (
                z_current_val_all.copy()
            )

            gate_internal = np.zeros(
                len(
                    frozen_internal[
                        "z_d2"
                    ]
                ),
                dtype=np.float64,
            )

            cap_internal = safe_gate_cap_np(
                frozen_internal[
                    "z_current"
                ],
                frozen_internal[
                    "z_d2"
                ],
            )

            decision_changes_internal_complete = (
                0
            )

        internal_decision_changes = count_decision_changes(
            z_internal_selected,
            z_current_val_all,
        )

        if internal_decision_changes != 0:
            raise RuntimeError(
                "Selected Internal model changed CurrentBio decisions."
            )

        internal_metrics = metrics_from_logits(
            audit,
            y_val_all,
            z_internal_selected,
        )

        internal_vs_d2 = metric_deltas(
            internal_metrics,
            d2_val_metrics,
        )

        internal_vs_current = metric_deltas(
            internal_metrics,
            current_val_metrics,
        )

        # ----------------------------------------------------------
        # Five-Gene
        # ----------------------------------------------------------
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
            prepare_currentbio_dataset(
                seed=seed,
                benchmark="five_gene",
                df=five_df,
                result=result_five,
                plddt_mode=(
                    plddt_mode
                ),
                audit=audit,
                mod43b=mod43b,
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        inputs_five = transform_inputs(
            frozen_five[
                "raw"
            ],
            frozen_five[
                "z_d2"
            ],
            frozen_five[
                "z_current"
            ],
            prep,
        )

        if learned:
            (
                z_five_selected,
                gate_five,
                cap_five,
                five_decision_changes,
            ) = infer_refiner(
                model,
                inputs=(
                    inputs_five
                ),
                z_d2=(
                    frozen_five[
                        "z_d2"
                    ]
                ),
                z_current=(
                    frozen_five[
                        "z_current"
                    ]
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
            )
        else:
            z_five_selected = (
                frozen_five[
                    "z_current"
                ].copy()
            )

            gate_five = np.zeros(
                len(
                    z_five_selected
                ),
                dtype=np.float64,
            )

            cap_five = safe_gate_cap_np(
                frozen_five[
                    "z_current"
                ],
                frozen_five[
                    "z_d2"
                ],
            )

            five_decision_changes = 0

        if five_decision_changes != 0:
            raise RuntimeError(
                "Five-Gene decision-preservation failed."
            )

        five_scope = (
            five_unseen
        )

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

        five_current_metrics = metrics_from_logits(
            audit,
            y_five[
                five_scope
            ],
            frozen_five[
                "z_current"
            ][
                five_scope
            ],
        )

        five_metrics = metrics_from_logits(
            audit,
            y_five[
                five_scope
            ],
            z_five_selected[
                five_scope
            ],
        )

        five_vs_d2 = metric_deltas(
            five_metrics,
            five_d2_metrics,
        )

        five_vs_current = metric_deltas(
            five_metrics,
            five_current_metrics,
        )

        # ----------------------------------------------------------
        # DRGN
        # ----------------------------------------------------------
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
            prepare_currentbio_dataset(
                seed=seed,
                benchmark="drgn",
                df=drgn_df,
                result=result_drgn,
                plddt_mode=(
                    plddt_mode
                ),
                audit=audit,
                mod43b=mod43b,
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        inputs_drgn = transform_inputs(
            frozen_drgn[
                "raw"
            ],
            frozen_drgn[
                "z_d2"
            ],
            frozen_drgn[
                "z_current"
            ],
            prep,
        )

        if learned:
            (
                z_drgn_selected,
                gate_drgn,
                cap_drgn,
                drgn_decision_changes,
            ) = infer_refiner(
                model,
                inputs=(
                    inputs_drgn
                ),
                z_d2=(
                    frozen_drgn[
                        "z_d2"
                    ]
                ),
                z_current=(
                    frozen_drgn[
                        "z_current"
                    ]
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
            )
        else:
            z_drgn_selected = (
                frozen_drgn[
                    "z_current"
                ].copy()
            )

            gate_drgn = np.zeros(
                len(
                    z_drgn_selected
                ),
                dtype=np.float64,
            )

            cap_drgn = safe_gate_cap_np(
                frozen_drgn[
                    "z_current"
                ],
                frozen_drgn[
                    "z_d2"
                ],
            )

            drgn_decision_changes = 0

        if drgn_decision_changes != 0:
            raise RuntimeError(
                "DRGN decision-preservation failed."
            )

        drgn_scope = (
            drgn_unseen
        )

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

        drgn_current_metrics = metrics_from_logits(
            audit,
            y_drgn[
                drgn_scope
            ],
            frozen_drgn[
                "z_current"
            ][
                drgn_scope
            ],
        )

        drgn_metrics = metrics_from_logits(
            audit,
            y_drgn[
                drgn_scope
            ],
            z_drgn_selected[
                drgn_scope
            ],
        )

        drgn_vs_d2 = metric_deltas(
            drgn_metrics,
            drgn_d2_metrics,
        )

        drgn_vs_current = metric_deltas(
            drgn_metrics,
            drgn_current_metrics,
        )

        # ----------------------------------------------------------
        # Save seed diagnostics.
        # ----------------------------------------------------------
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

        gate_summary = {
            "internal_context_complete": summarize_gate(
                gate_internal,
                cap_internal,
            ),
            "five_gene_all": summarize_gate(
                gate_five,
                cap_five,
            ),
            "drgn_context_ready": summarize_gate(
                gate_drgn,
                cap_drgn,
            ),
        }

        (
            seed_dir
            / "gate_summary.json"
        ).write_text(
            json.dumps(
                gate_summary,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        np.savez_compressed(
            seed_dir
            / "selected_predictions.npz",
            internal_y=(
                y_val_all
            ),
            internal_z_d2=(
                z_d2_val_all
            ),
            internal_z_current=(
                z_current_val_all
            ),
            internal_z_stage12g=(
                z_internal_selected
            ),
            five_y=(
                y_five[
                    five_scope
                ]
            ),
            five_z_d2=(
                frozen_five[
                    "z_d2"
                ][
                    five_scope
                ]
            ),
            five_z_current=(
                frozen_five[
                    "z_current"
                ][
                    five_scope
                ]
            ),
            five_z_stage12g=(
                z_five_selected[
                    five_scope
                ]
            ),
            drgn_y=(
                y_drgn[
                    drgn_scope
                ]
            ),
            drgn_z_d2=(
                frozen_drgn[
                    "z_d2"
                ][
                    drgn_scope
                ]
            ),
            drgn_z_current=(
                frozen_drgn[
                    "z_current"
                ][
                    drgn_scope
                ]
            ),
            drgn_z_stage12g=(
                z_drgn_selected[
                    drgn_scope
                ]
            ),
        )

        selected_config = {
            "stage": (
                "12G"
            ),
            "seed": (
                seed
            ),
            "selected_source": (
                selected_source
            ),
            "selected_epoch": (
                selected_epoch
            ),
            "genuine_learned_checkpoint": bool(
                learned
            ),
            "rescue_path": (
                "frozen CurrentBio"
            ),
            "ranking_anchor": (
                "frozen D2Deep"
            ),
            "decision_preserving_formula": (
                "z_new = z_current + g_eff*(z_d2-z_current); "
                "g_eff is capped before the CurrentBio decision boundary"
            ),
            "lambda_rank": (
                lambda_rank
            ),
            "lambda_preserve": (
                lambda_preserve
            ),
            "selection": (
                "Internal canonical only; all four core metrics >= D2Deep; "
                "maximin weakest D2Deep advantage"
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

        print(
            "Reconstruction QC: "
            f"source="
            f"{frozen_internal['qc']['source_reconstruction_max_abs_error']:.3e} "
            f"| CurrentBio="
            f"{frozen_internal['reconstruction_error']:.3e}"
        )

        print(
            f"SELECTED: {selected_source} "
            f"| epoch={selected_epoch}"
        )

        print(
            "Internal vs D2Deep: "
            f"AUROC Δ {internal_vs_d2['roc_auc']:+.6f} | "
            f"AUPRC Δ {internal_vs_d2['pr_auc']:+.6f} | "
            f"F1 Δ {internal_vs_d2['f1']:+.6f} | "
            f"MCC Δ {internal_vs_d2['mcc']:+.6f}"
        )

        print(
            "Five-Gene vs D2Deep: "
            f"AUROC Δ {five_vs_d2['roc_auc']:+.6f} | "
            f"AUPRC Δ {five_vs_d2['pr_auc']:+.6f} | "
            f"F1 Δ {five_vs_d2['f1']:+.6f} | "
            f"MCC Δ {five_vs_d2['mcc']:+.6f}"
        )

        print(
            "DRGN vs D2Deep: "
            f"AUROC Δ {drgn_vs_d2['roc_auc']:+.6f} | "
            f"AUPRC Δ {drgn_vs_d2['pr_auc']:+.6f} | "
            f"F1 Δ {drgn_vs_d2['f1']:+.6f} | "
            f"MCC Δ {drgn_vs_d2['mcc']:+.6f}"
        )

        print(
            "DRGN vs CurrentBio: "
            f"AUROC Δ {drgn_vs_current['roc_auc']:+.6f} | "
            f"AUPRC Δ {drgn_vs_current['pr_auc']:+.6f} | "
            f"F1 Δ {drgn_vs_current['f1']:+.6f} | "
            f"MCC Δ {drgn_vs_current['mcc']:+.6f}"
        )

        print(
            "Decision preservation: "
            f"Internal={internal_decision_changes} | "
            f"FiveGene={five_decision_changes} | "
            f"DRGN={drgn_decision_changes}"
        )

        ensemble_store[
            (
                "internal",
                "canonical_val_662",
            )
        ][
            "d2"
        ].append(
            z_d2_val_all
        )

        ensemble_store[
            (
                "internal",
                "canonical_val_662",
            )
        ][
            "current"
        ].append(
            z_current_val_all
        )

        ensemble_store[
            (
                "internal",
                "canonical_val_662",
            )
        ][
            "stage12g"
        ].append(
            z_internal_selected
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
            "current"
        ].append(
            frozen_five[
                "z_current"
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
            "stage12g"
        ].append(
            z_five_selected[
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
            "current"
        ].append(
            frozen_drgn[
                "z_current"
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
            "stage12g"
        ].append(
            z_drgn_selected[
                drgn_scope
            ]
        )

        per_seed_rows.append({
            "seed": (
                seed
            ),
            "learned_checkpoint": int(
                learned
            ),
            "selected_epoch": (
                selected_epoch
            ),
            "selected_source": (
                selected_source
            ),
            "internal_decision_changes": (
                internal_decision_changes
            ),
            "five_decision_changes": (
                five_decision_changes
            ),
            "drgn_decision_changes": (
                drgn_decision_changes
            ),
            **{
                f"internal_delta_{m}_vs_d2deep": (
                    internal_vs_d2[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"five_delta_{m}_vs_d2deep": (
                    five_vs_d2[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"drgn_delta_{m}_vs_d2deep": (
                    drgn_vs_d2[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"drgn_delta_{m}_vs_currentbio": (
                    drgn_vs_current[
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
        per_seed_rows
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

        z_current = np.mean(
            np.stack(
                payload[
                    "current"
                ],
                axis=0,
            ),
            axis=0,
        )

        z_12g = np.mean(
            np.stack(
                payload[
                    "stage12g"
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

        m_current = metrics_from_logits(
            audit,
            y,
            z_current,
        )

        m_12g = metrics_from_logits(
            audit,
            y,
            z_12g,
        )

        d_vs_d2 = metric_deltas(
            m_12g,
            m_d2,
        )

        d_vs_current = metric_deltas(
            m_12g,
            m_current,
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
                f"stage12g_{m}": (
                    m_12g[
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
                f"delta_{m}_vs_currentbio": (
                    d_vs_current[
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
        "\nMEAN-LOGIT · Stage12G vs D2Deep"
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
        "\nMEAN-LOGIT · Stage12G vs CurrentBio"
    )

    print(
        ensemble_df[
            [
                "benchmark",
                "scope",
                "delta_roc_auc_vs_currentbio",
                "delta_pr_auc_vs_currentbio",
                "delta_f1_vs_currentbio",
                "delta_mcc_vs_currentbio",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n[4/6] DECISION-PRESERVATION AUDIT"
    )

    print(
        per_seed_df[
            [
                "seed",
                "internal_decision_changes",
                "five_decision_changes",
                "drgn_decision_changes",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n[5/6] HARD ACCEPTANCE"
    )

    full_five_seed = (
        sorted(
            [
                int(
                    x
                )
                for x in args.model_seeds
            ]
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
        def all_four_positive(row):
            return bool(
                float(
                    row[
                        "delta_roc_auc_vs_d2deep"
                    ]
                )
                > 0.0
                and float(
                    row[
                        "delta_pr_auc_vs_d2deep"
                    ]
                )
                > 0.0
                and float(
                    row[
                        "delta_f1_vs_d2deep"
                    ]
                )
                > 0.0
                and float(
                    row[
                        "delta_mcc_vs_d2deep"
                    ]
                )
                > 0.0
            )

        internal_pass = all_four_positive(
            lookup[
                "internal"
            ]
        )

        five_pass = all_four_positive(
            lookup[
                "five_gene"
            ]
        )

        drgn_pass = all_four_positive(
            lookup[
                "drgn"
            ]
        )

        decision_qc_pass = bool(
            (
                per_seed_df[
                    [
                        "internal_decision_changes",
                        "five_decision_changes",
                        "drgn_decision_changes",
                    ]
                ]
                .to_numpy(
                    np.int64
                )
                == 0
            ).all()
        )

        hard_pass = bool(
            internal_pass
            and five_pass
            and drgn_pass
            and decision_qc_pass
        )

        verdict = (
            "PASS"
            if hard_pass
            else "REJECT"
        )

        decision = (
            "FREEZE_STAGE12G"
            if hard_pass
            else "DO_NOT_FREEZE_STAGE12G"
        )
    else:
        verdict = (
            "SMOKE_ONLY"
        )

        decision = (
            "PENDING_SEED42_DIRECTION_CHECK"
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
            "12G"
        ),
        "experiment": (
            "Decision-Preserving D2Deep-Anchored Rank Refiner"
        ),
        "training": True,
        "rescue_path": (
            "frozen CurrentBio"
        ),
        "ranking_anchor": (
            "frozen D2Deep"
        ),
        "trainable_module": (
            "ProteoCast-aware selective rollback gate"
        ),
        "formula": (
            "z_new = z_current + g_eff*(z_d2-z_current)"
        ),
        "decision_preservation": (
            "g_eff is geometrically capped so each context-complete sample "
            "stays on the CurrentBio side of the threshold"
        ),
        "training_loss": (
            "BCE + frozen lambda_rank*pairwise_label_rank + "
            "frozen lambda_preserve*mean(g_eff^2)"
        ),
        "checkpoint_selection": (
            "Internal canonical only; all four core metrics >= D2Deep; "
            "maximin weakest advantage vs D2Deep"
        ),
        "model_seeds": [
            int(
                x
            )
            for x in args.model_seeds
        ],
        "ensemble_protocol": (
            "mean_logit"
        ),
        "verdict": (
            verdict
        ),
        "decision": (
            decision
        ),
        "hard_target": (
            "BioD2Deep > D2Deep on AUROC/AUPRC/F1/MCC for Internal, "
            "Five-Gene and DRGN"
        ),
        "external_labels_usage": (
            "evaluation only; no fitting, checkpoint selection, "
            "threshold fitting, architecture tuning, or hyperparameter tuning"
        ),
        "new_hyperparameter_grid": False,
    }

    (
        out_root
        / "stage12g_summary.json"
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
