#!/usr/bin/env python3
# -*- coding: utf-8 -*-

r"""
================================================================================
Stage 43D-8C — ProteoCast-Anchored Selective PhysChem Fusion
================================================================================

Goal
----
Train a compact SOURCE-LEVEL fusion model after Stage43D-8A/8B established:

1) Grouped ProteoCast has real incremental value over PhysChem on Five-Gene and
   DRGN.
2) ProteoCast behaves more like a contextual/ranking anchor.
3) PhysChem behaves like a high-impact local correction.
4) A fixed boundary-local uncertainty envelope improves the frozen Full model
   slightly but is not sufficient to close DRGN ranking.

Core architecture
-----------------
ProteoCast is ALWAYS kept.

    r_pc =
        r_evo
        + r_struct
        + delta_core
        + delta_semantic

A single compact gate learns how much PhysChem to add:

    g_phys(x) in [0,1]

    z_fused =
        z_d2
        + 0.2 * tanh(
            r_pc
            + g_phys(x) * r_phys
        )

Identity CurrentBioD2Deep:
    g_phys = 1

ProteoCast-only:
    g_phys = 0

Important:
    ProteoCast itself is never gated, reversed or suppressed.

Gate input
----------
Base frozen Stage43B 11D gate features
PLUS two train-standardized ProteoCast-anchor signals:

    z_pc
    u_pc = 4*p_pc*(1-p_pc)

Total:
    13D -> inherited ConservativeSafeGate 13->16->8->1 -> sigmoid

All additional standardization statistics are fit on INTERNAL TRAIN rows only.

Source-utility supervision
--------------------------
For internal labeled training rows only:

    z_pc =
        z_d2 + 0.2*tanh(r_pc)

    z_full =
        z_d2 + 0.2*tanh(r_pc + r_phys)

Define the EXACT PhysChem incremental true-margin utility:

    utility_phys =
        (2y-1) * (z_full - z_pc)

Target:
    helpful_target = 1[utility_phys >= 0]

Magnitude:
    abs(z_full - z_pc)

The auxiliary loss is:
    magnitude-weighted
    class-balanced
    computed from INTERNAL TRAIN only.

Total loss
----------
    L =
        L_BCE
        + lambda_rank(seed) * L_rank
        + lambda_preserve(seed) * L_preserve
        + lambda_source * L_source_utility

Frozen Stage43C lambdas:
    seed42: 0.20 / 0.02
    seed43: 0.05 / 0.05
    seed44: 0.20 / 0.05
    seed45: 0.05 / 0.05
    seed46: 0.10 / 0.02

Internal-only source-utility grid:
    lambda_source in {0, 0.005, 0.01, 0.02}

lambda_source=0 is the required control.

Selection
---------
Config + checkpoint selection:
    INTERNAL canonical validation only.

Five-Gene / DRGN:
    repeated external development/evaluation only.
    Their labels never enter training, lambda selection or checkpoint selection.

Primary target vs D2Deep
------------------------
Internal canonical:
    ΔAUROC >= 0
    ΔAUPRC >= 0
    ΔF1 > 0
    ΔMCC > 0

Five-Gene Mutation-Unseen:
    ΔAUROC >= 0
    ΔAUPRC >= 0
    ΔF1 > 0
    ΔMCC > 0

DRGN Mutation-Unseen:
    ΔAUROC >= 0
    ΔAUPRC >= 0
    ΔF1 > 0
    ΔMCC > 0

Run
---
cd D:\1\D2Deep-PLUS\pythonProject

Smoke:
python .\scripts\02\43d8c_train_pc_anchored_selective_physchem.py --model-seeds 42

Full:
python .\scripts\02\43d8c_train_pc_anchored_selective_physchem.py

Outputs
-------
outputs/final/stage43d8c_pc_anchored_selective_physchem/
    internal_grid.csv
    selected_configs.csv
    per_seed_metrics.csv
    aggregate_metrics.csv
    aggregate_deltas.csv
    gate_behavior.csv
    stage43d8c_summary.json
    seedXX/
        selected_model.pt
        selected_config.json
        gate_preprocessing.json
        five_gene_predictions.csv
        drgn_predictions.csv
================================================================================
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


PROTOCOL = "canonical_grouped"
SPLIT_SEED = 42
DEFAULT_SEEDS = [42, 43, 44, 45, 46]

STAGE43C_SELECTED_LAMBDAS = {
    42: (0.20, 0.02),
    43: (0.05, 0.05),
    44: (0.20, 0.05),
    45: (0.05, 0.05),
    46: (0.10, 0.02),
}

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662

STRENGTH = 0.2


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
        default=DEFAULT_SEEDS,
    )

    ap.add_argument(
        "--lambda-source",
        nargs="+",
        type=float,
        default=[
            0.0,
            0.005,
            0.01,
            0.02,
        ],
    )

    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--gate-init-bias", type=float, default=3.0)

    ap.add_argument(
        "--preserve-margin",
        type=float,
        default=0.50,
    )

    ap.add_argument(
        "--preserve-epsilon",
        type=float,
        default=0.02,
    )

    ap.add_argument(
        "--rank-tolerance",
        type=float,
        default=1e-4,
    )

    ap.add_argument(
        "--decision-tolerance",
        type=float,
        default=0.002,
    )

    ap.add_argument(
        "--bce-tolerance",
        type=float,
        default=0.002,
    )

    ap.add_argument(
        "--min-composite-gain",
        type=float,
        default=1e-5,
    )

    ap.add_argument(
        "--reconstruction-tolerance",
        type=float,
        default=3e-5,
    )

    args = ap.parse_args()

    if not args.lambda_source:
        raise ValueError(
            "--lambda-source cannot be empty."
        )

    if any(
        float(x) < 0.0
        for x in args.lambda_source
    ):
        raise ValueError(
            "--lambda-source values must be >= 0."
        )

    unsupported = [
        int(seed)
        for seed in args.model_seeds
        if int(seed) not in STAGE43C_SELECTED_LAMBDAS
    ]

    if unsupported:
        raise ValueError(
            f"Unsupported seeds: {unsupported}"
        )

    return args


def import_module_from_path(
    name: str,
    path: Path,
):
    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot import: {path}"
        )

    mod = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        mod
    )

    return mod


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def composite_score(
    m: Dict[str, float],
) -> float:
    return float(
        0.35 * m["roc_auc"]
        + 0.35 * m["pr_auc"]
        + 0.15 * m["f1"]
        + 0.15 * m["mcc"]
    )


def candidate_is_acceptable(
    candidate: Dict[str, float],
    baseline: Dict[str, float],
    *,
    rank_tolerance: float,
    decision_tolerance: float,
    bce_tolerance: float,
) -> bool:
    return bool(
        candidate["roc_auc"]
        >= baseline["roc_auc"]
        - rank_tolerance
        and candidate["pr_auc"]
        >= baseline["pr_auc"]
        - rank_tolerance
        and candidate["f1"]
        >= baseline["f1"]
        - decision_tolerance
        and candidate["mcc"]
        >= baseline["mcc"]
        - decision_tolerance
        and candidate["bce_loss"]
        <= baseline["bce_loss"]
        + bce_tolerance
    )


def pairwise_ranking_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    pos = logits[
        y > 0.5
    ]

    neg = logits[
        y <= 0.5
    ]

    if (
        len(pos) == 0
        or len(neg) == 0
    ):
        return logits.new_tensor(
            0.0
        )

    diff = (
        pos[:, None]
        - neg[None, :]
    )

    return F.softplus(
        -diff
    ).mean()


def preserve_d2deep_loss(
    z_new: torch.Tensor,
    z_d2: torch.Tensor,
    y: torch.Tensor,
    *,
    preserve_margin: float,
    preserve_epsilon: float,
) -> Tuple[
    torch.Tensor,
    int,
]:
    sign = (
        2.0 * y
        - 1.0
    )

    m_d2 = (
        sign
        * z_d2
    )

    m_new = (
        sign
        * z_new
    )

    protect = (
        m_d2
        >= preserve_margin
    )

    n = int(
        protect.sum()
        .detach()
        .cpu()
    )

    if n == 0:
        return (
            z_new.new_tensor(0.0),
            0,
        )

    penalty = F.relu(
        m_d2[protect]
        - m_new[protect]
        - preserve_epsilon
    )

    return (
        penalty.mean(),
        n,
    )


class PCAnchoredSelectivePhysChemGate(nn.Module):
    """
    One compact nonnegative PhysChem gate.

    ProteoCast is never gated.
    """

    def __init__(
        self,
        *,
        mod43b,
        input_dim: int,
        dropout: float,
        init_bias: float,
    ):
        super().__init__()

        self.base_gate = mod43b.ConservativeSafeGate(
            input_dim=input_dim,
            dropout=dropout,
            init_bias=init_bias,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        g = self.base_gate(
            x
        )

        if (
            torch.any(
                g < -1e-6
            )
            or torch.any(
                g > 1.0 + 1e-6
            )
        ):
            raise RuntimeError(
                "PhysChem gate left [0,1]."
            )

        return g


def source_anchor_arrays(
    *,
    z_d2: np.ndarray,
    r_phys: np.ndarray,
    r_pc: np.ndarray,
):
    z_d2 = np.asarray(
        z_d2,
        dtype=np.float64,
    )

    r_phys = np.asarray(
        r_phys,
        dtype=np.float64,
    )

    r_pc = np.asarray(
        r_pc,
        dtype=np.float64,
    )

    z_pc = (
        z_d2
        + STRENGTH
        * np.tanh(
            r_pc
        )
    )

    p_pc = (
        1.0
        / (
            1.0
            + np.exp(
                -np.clip(
                    z_pc,
                    -60.0,
                    60.0,
                )
            )
        )
    )

    u_pc = (
        4.0
        * p_pc
        * (
            1.0
            - p_pc
        )
    )

    z_full = (
        z_d2
        + STRENGTH
        * np.tanh(
            r_pc
            + r_phys
        )
    )

    return (
        z_pc,
        p_pc,
        u_pc,
        z_full,
    )


def fit_source_extra_preprocessor(
    *,
    z_pc: np.ndarray,
    u_pc: np.ndarray,
    train_mask: np.ndarray,
):
    raw = np.column_stack(
        [
            np.asarray(
                z_pc,
                dtype=np.float64,
            ),
            np.asarray(
                u_pc,
                dtype=np.float64,
            ),
        ]
    )

    train_mask = np.asarray(
        train_mask,
        dtype=bool,
    )

    mu = np.mean(
        raw[
            train_mask
        ],
        axis=0,
    )

    sd = np.std(
        raw[
            train_mask
        ],
        axis=0,
        ddof=0,
    )

    sd = np.where(
        sd < 1e-8,
        1.0,
        sd,
    )

    return {
        "feature_names": [
            "z_pc",
            "u_pc",
        ],
        "mean": mu.tolist(),
        "std": sd.tolist(),
    }


def transform_source_extra(
    *,
    z_pc: np.ndarray,
    u_pc: np.ndarray,
    prep: dict,
):
    raw = np.column_stack(
        [
            np.asarray(
                z_pc,
                dtype=np.float64,
            ),
            np.asarray(
                u_pc,
                dtype=np.float64,
            ),
        ]
    )

    mu = np.asarray(
        prep["mean"],
        dtype=np.float64,
    )

    sd = np.asarray(
        prep["std"],
        dtype=np.float64,
    )

    return (
        (
            raw
            - mu
        )
        / sd
    ).astype(
        np.float32
    )


def build_source_utility_contract(
    *,
    z_pc: np.ndarray,
    z_full: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
):
    z_pc = np.asarray(
        z_pc,
        dtype=np.float64,
    )

    z_full = np.asarray(
        z_full,
        dtype=np.float64,
    )

    y = np.asarray(
        y,
        dtype=np.float64,
    )

    train_mask = np.asarray(
        train_mask,
        dtype=bool,
    )

    effect = (
        z_full
        - z_pc
    )

    utility = (
        (
            2.0 * y
            - 1.0
        )
        * effect
    )

    target = (
        utility
        >= 0.0
    ).astype(
        np.int64
    )

    informative = (
        train_mask
        & (
            np.abs(
                effect
            )
            > 1e-8
        )
    )

    target_train = target[
        informative
    ]

    n_harmful = int(
        np.sum(
            target_train
            == 0
        )
    )

    n_helpful = int(
        np.sum(
            target_train
            == 1
        )
    )

    if (
        n_harmful == 0
        or n_helpful == 0
    ):
        raise RuntimeError(
            "Source utility target has only one class."
        )

    total = float(
        n_harmful
        + n_helpful
    )

    return {
        "n_harmful": n_harmful,
        "n_helpful": n_helpful,
        "harmful_fraction": float(
            n_harmful
            / total
        ),
        "helpful_fraction": float(
            n_helpful
            / total
        ),
        "weight_harmful": float(
            total
            / (
                2.0
                * n_harmful
            )
        ),
        "weight_helpful": float(
            total
            / (
                2.0
                * n_helpful
            )
        ),
    }


def source_utility_loss(
    *,
    gate: torch.Tensor,
    z_d2: torch.Tensor,
    r_phys: torch.Tensor,
    r_pc: torch.Tensor,
    y: torch.Tensor,
    utility_contract: dict,
):
    z_pc = (
        z_d2
        + STRENGTH
        * torch.tanh(
            r_pc
        )
    )

    z_full = (
        z_d2
        + STRENGTH
        * torch.tanh(
            r_pc
            + r_phys
        )
    )

    effect = (
        z_full
        - z_pc
    )

    utility = (
        (
            2.0 * y
            - 1.0
        )
        * effect
    )

    target = (
        utility
        >= 0.0
    ).to(
        gate.dtype
    )

    gate_safe = torch.clamp(
        gate,
        1e-6,
        1.0 - 1e-6,
    )

    per_sample_bce = F.binary_cross_entropy(
        gate_safe,
        target,
        reduction="none",
    )

    magnitude = torch.abs(
        effect
    ).detach()

    class_weight = torch.where(
        target > 0.5,
        torch.full_like(
            target,
            float(
                utility_contract[
                    "weight_helpful"
                ]
            ),
        ),
        torch.full_like(
            target,
            float(
                utility_contract[
                    "weight_harmful"
                ]
            ),
        ),
    )

    weight = (
        magnitude
        * class_weight
    )

    loss = (
        per_sample_bce
        * weight
    ).sum() / torch.clamp(
        weight.sum(),
        min=1e-8,
    )

    informative = (
        magnitude
        > 1e-8
    )

    if bool(
        informative.any()
    ):
        accuracy = (
            (
                gate[
                    informative
                ]
                >= 0.5
            )
            == (
                target[
                    informative
                ]
                > 0.5
            )
        ).float().mean()
    else:
        accuracy = torch.zeros(
            (),
            device=gate.device,
            dtype=gate.dtype,
        )

    return (
        loss,
        accuracy,
    )


@torch.no_grad()
def infer_fusion(
    *,
    model,
    identity_fallback: bool,
    X_gate: np.ndarray,
    z_d2: np.ndarray,
    r_phys: np.ndarray,
    r_pc: np.ndarray,
    device,
):
    X_gate = np.asarray(
        X_gate,
        dtype=np.float32,
    )

    z_d2 = np.asarray(
        z_d2,
        dtype=np.float64,
    )

    r_phys = np.asarray(
        r_phys,
        dtype=np.float64,
    )

    r_pc = np.asarray(
        r_pc,
        dtype=np.float64,
    )

    if identity_fallback:
        g = np.ones(
            len(z_d2),
            dtype=np.float64,
        )
    else:
        model.eval()

        x = torch.from_numpy(
            X_gate
        ).to(
            device
        )

        g = (
            model(
                x
            )
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

    if (
        np.any(
            g < -1e-6
        )
        or np.any(
            g > 1.0 + 1e-6
        )
    ):
        raise AssertionError(
            "Inference gate left [0,1]."
        )

    g = np.clip(
        g,
        0.0,
        1.0,
    )

    z_fused = (
        z_d2
        + STRENGTH
        * np.tanh(
            r_pc
            + g
            * r_phys
        )
    )

    p_fused = (
        1.0
        / (
            1.0
            + np.exp(
                -np.clip(
                    z_fused,
                    -60.0,
                    60.0,
                )
            )
        )
    )

    return (
        g,
        z_fused,
        p_fused,
    )


def make_full_validation_logits(
    *,
    mod43b,
    model,
    identity_fallback: bool,
    X_gate: np.ndarray,
    z_d2_complete: np.ndarray,
    r_phys_complete: np.ndarray,
    r_pc_complete: np.ndarray,
    val_local_mask: np.ndarray,
    internal_global_indices: np.ndarray,
    val_global_indices: np.ndarray,
    z_current_val_all: np.ndarray,
    device,
):
    (
        g_all,
        z_complete,
        _,
    ) = infer_fusion(
        model=model,
        identity_fallback=(
            identity_fallback
        ),
        X_gate=X_gate,
        z_d2=z_d2_complete,
        r_phys=r_phys_complete,
        r_pc=r_pc_complete,
        device=device,
    )

    val_pos = {
        int(g): i
        for i, g
        in enumerate(
            val_global_indices.tolist()
        )
    }

    z_full_val = np.asarray(
        z_current_val_all,
        dtype=np.float64,
    ).copy()

    for local_pos in np.where(
        val_local_mask
    )[0]:
        global_idx = int(
            internal_global_indices[
                local_pos
            ]
        )

        z_full_val[
            val_pos[
                global_idx
            ]
        ] = float(
            z_complete[
                local_pos
            ]
        )

    p_full_val = (
        mod43b.sigmoid_np(
            z_full_val
        )
    )

    return (
        g_all,
        z_full_val,
        p_full_val,
    )


def train_one_config(
    *,
    mod43b,
    seed: int,
    lambda_rank: float,
    lambda_preserve: float,
    lambda_source: float,
    utility_contract: dict,
    X_gate: np.ndarray,
    z_d2: np.ndarray,
    r_phys: np.ndarray,
    r_pc: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    val_global_indices: np.ndarray,
    internal_global_indices: np.ndarray,
    z_current_val_all: np.ndarray,
    y_val_all: np.ndarray,
    baseline_val_metrics: Dict[str, float],
    device,
    args,
):
    seed_all(
        seed
    )

    X_gate = np.asarray(
        X_gate,
        dtype=np.float32,
    )

    z_d2 = np.asarray(
        z_d2,
        dtype=np.float32,
    )

    r_phys = np.asarray(
        r_phys,
        dtype=np.float32,
    )

    r_pc = np.asarray(
        r_pc,
        dtype=np.float32,
    )

    y = np.asarray(
        y,
        dtype=np.float32,
    )

    train_local = np.where(
        np.asarray(
            train_mask,
            dtype=bool,
        )
    )[0]

    val_mask = np.asarray(
        val_mask,
        dtype=bool,
    )

    model = PCAnchoredSelectivePhysChemGate(
        mod43b=mod43b,
        input_dim=X_gate.shape[1],
        dropout=args.dropout,
        init_bias=args.gate_init_bias,
    ).to(
        device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    bce_fn = nn.BCEWithLogitsLoss()

    baseline_composite = composite_score(
        baseline_val_metrics
    )

    best_state = None
    best_epoch = 0
    best_metrics = dict(
        baseline_val_metrics
    )
    best_composite = float(
        baseline_composite
    )
    best_source = (
        "identity_current_biod2deep"
    )

    history = []
    bad_epochs = 0

    for epoch in range(
        1,
        args.epochs + 1,
    ):
        model.train()

        order = train_local.copy()

        rng = np.random.default_rng(
            seed
            * 100000
            + epoch
        )

        rng.shuffle(
            order
        )

        epoch_total = []
        epoch_bce = []
        epoch_rank = []
        epoch_preserve = []
        epoch_source = []
        epoch_source_acc = []
        epoch_gate = []

        for start in range(
            0,
            len(order),
            args.batch_size,
        ):
            idx = order[
                start:
                start
                + args.batch_size
            ]

            xb = torch.from_numpy(
                X_gate[
                    idx
                ]
            ).to(
                device
            )

            zdb = torch.from_numpy(
                z_d2[
                    idx
                ]
            ).to(
                device
            )

            rpb = torch.from_numpy(
                r_phys[
                    idx
                ]
            ).to(
                device
            )

            rpcb = torch.from_numpy(
                r_pc[
                    idx
                ]
            ).to(
                device
            )

            yb = torch.from_numpy(
                y[
                    idx
                ]
            ).to(
                device
            )

            g = model(
                xb
            )

            z_fused = (
                zdb
                + STRENGTH
                * torch.tanh(
                    rpcb
                    + g
                    * rpb
                )
            )

            loss_bce = bce_fn(
                z_fused,
                yb,
            )

            loss_rank = pairwise_ranking_loss(
                z_fused,
                yb,
            )

            (
                loss_preserve,
                _,
            ) = preserve_d2deep_loss(
                z_fused,
                zdb,
                yb,
                preserve_margin=(
                    args.preserve_margin
                ),
                preserve_epsilon=(
                    args.preserve_epsilon
                ),
            )

            (
                loss_source,
                source_acc,
            ) = source_utility_loss(
                gate=g,
                z_d2=zdb,
                r_phys=rpb,
                r_pc=rpcb,
                y=yb,
                utility_contract=(
                    utility_contract
                ),
            )

            loss = (
                loss_bce
                + lambda_rank
                * loss_rank
                + lambda_preserve
                * loss_preserve
                + lambda_source
                * loss_source
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()
            optimizer.step()

            epoch_total.append(
                float(
                    loss.detach()
                    .cpu()
                )
            )

            epoch_bce.append(
                float(
                    loss_bce.detach()
                    .cpu()
                )
            )

            epoch_rank.append(
                float(
                    loss_rank.detach()
                    .cpu()
                )
            )

            epoch_preserve.append(
                float(
                    loss_preserve.detach()
                    .cpu()
                )
            )

            epoch_source.append(
                float(
                    loss_source.detach()
                    .cpu()
                )
            )

            epoch_source_acc.append(
                float(
                    source_acc.detach()
                    .cpu()
                )
            )

            epoch_gate.append(
                float(
                    g.detach()
                    .mean()
                    .cpu()
                )
            )

        model.eval()

        (
            _,
            z_val,
            p_val,
        ) = make_full_validation_logits(
            mod43b=mod43b,
            model=model,
            identity_fallback=False,
            X_gate=X_gate,
            z_d2_complete=z_d2,
            r_phys_complete=r_phys,
            r_pc_complete=r_pc,
            val_local_mask=val_mask,
            internal_global_indices=(
                internal_global_indices
            ),
            val_global_indices=(
                val_global_indices
            ),
            z_current_val_all=(
                z_current_val_all
            ),
            device=device,
        )

        val_metrics = mod43b.metrics(
            y_val_all,
            p_val,
            z_val,
        )

        val_composite = composite_score(
            val_metrics
        )

        acceptable = candidate_is_acceptable(
            val_metrics,
            baseline_val_metrics,
            rank_tolerance=(
                args.rank_tolerance
            ),
            decision_tolerance=(
                args.decision_tolerance
            ),
            bce_tolerance=(
                args.bce_tolerance
            ),
        )

        history.append({
            "epoch": epoch,
            "lambda_rank": float(
                lambda_rank
            ),
            "lambda_preserve": float(
                lambda_preserve
            ),
            "lambda_source": float(
                lambda_source
            ),
            "train_total_loss": float(
                np.mean(
                    epoch_total
                )
            ),
            "train_bce": float(
                np.mean(
                    epoch_bce
                )
            ),
            "train_rank_loss": float(
                np.mean(
                    epoch_rank
                )
            ),
            "train_preserve_loss": float(
                np.mean(
                    epoch_preserve
                )
            ),
            "train_source_utility_loss": float(
                np.mean(
                    epoch_source
                )
            ),
            "train_source_utility_accuracy": float(
                np.mean(
                    epoch_source_acc
                )
            ),
            "train_gate_mean": float(
                np.mean(
                    epoch_gate
                )
            ),
            "val_bce": (
                val_metrics[
                    "bce_loss"
                ]
            ),
            "val_roc_auc": (
                val_metrics[
                    "roc_auc"
                ]
            ),
            "val_pr_auc": (
                val_metrics[
                    "pr_auc"
                ]
            ),
            "val_f1": (
                val_metrics[
                    "f1"
                ]
            ),
            "val_mcc": (
                val_metrics[
                    "mcc"
                ]
            ),
            "val_composite": (
                val_composite
            ),
            "acceptable": int(
                acceptable
            ),
        })

        improved = (
            acceptable
            and (
                val_composite
                > best_composite
                + args.min_composite_gain
            )
        )

        if improved:
            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_epoch = int(
                epoch
            )

            best_metrics = dict(
                val_metrics
            )

            best_composite = float(
                val_composite
            )

            best_source = (
                "learned_pc_anchored_selective_physchem"
            )

            bad_epochs = 0

        else:
            bad_epochs += 1

        if (
            best_state is not None
            and bad_epochs
            >= args.patience
        ):
            break

        if (
            best_state is None
            and bad_epochs
            >= max(
                2
                * args.patience,
                40,
            )
        ):
            break

    if best_state is not None:
        model.load_state_dict(
            best_state
        )

        model.eval()

    return {
        "model": model,
        "identity_fallback": (
            best_state is None
        ),
        "best_source": best_source,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "best_composite": (
            best_composite
        ),
        "baseline_composite": (
            baseline_composite
        ),
        "composite_gain": (
            best_composite
            - baseline_composite
        ),
        "history": pd.DataFrame(
            history
        ),
        "lambda_source": float(
            lambda_source
        ),
    }


def append_metrics(
    rows: list,
    *,
    audit,
    seed: int,
    benchmark: str,
    scope: str,
    model: str,
    y: np.ndarray,
    p: np.ndarray,
):
    m = audit.safe_metrics(
        y,
        p,
    )

    rows.append({
        "seed": int(
            seed
        ),
        "benchmark": benchmark,
        "scope": scope,
        "model": model,
        "n": int(
            len(y)
        ),
        **m,
    })


def main():
    args = parse_args()

    root = args.project_root.resolve()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "=" * 178
    )
    print(
        "STAGE 43D-8C — PROTEOCAST-ANCHORED SELECTIVE PHYSCHEM FUSION"
    )
    print(
        "=" * 178
    )
    print(
        f"Device:             {device}"
    )
    print(
        f"Protocol:           {PROTOCOL}"
    )
    print(
        f"Model seeds:        {args.model_seeds}"
    )
    print(
        "ProteoCast branch:  ALWAYS ON"
    )
    print(
        "PhysChem gate:      g_phys in [0,1]"
    )
    print(
        f"lambda_source grid: {args.lambda_source} (INTERNAL ONLY)"
    )
    print(
        "Policy: external labels never influence training/config/checkpoint selection."
    )

    stage7c_path = (
        root
        / "scripts"
        / "02"
        / "43d7c_train_physchem_only_signed_gate.py"
    )

    stage8a_path = (
        root
        / "scripts"
        / "02"
        / "43d8a_audit_grouped_source_complementarity.py"
    )

    stage7c = import_module_from_path(
        "stage7c_parent",
        stage7c_path,
    )

    audit = import_module_from_path(
        "stage8a_parent",
        stage8a_path,
    )

    mod43b, stage43b_path = (
        stage7c.import_stage43b(
            root
        )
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

    print(
        "\n[1/8] LOAD DATA CONTRACT"
    )

    training_pool_path = (
        root
        / "data/processed/training"
        / "d2deep_training_pool_2200.csv"
    )

    training_npz_path = (
        root
        / "data/features/d2deep"
        / "d2deep_official_2200.npz"
    )

    split_path = (
        root
        / "data/processed/splits"
        / "d2deep_split_indices_seed42.npz"
    )

    prosite_path = (
        root
        / "data/raw/prositehunter"
        / "labeled_features_meiler2001new.csv"
    )

    training_pool = pd.read_csv(
        training_pool_path
    ).reset_index(
        drop=True
    )

    if len(
        training_pool
    ) != EXPECTED_TRAINING_ROWS:
        raise RuntimeError(
            "Training row mismatch."
        )

    d = np.load(
        training_npz_path,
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
        split_path,
        allow_pickle=False,
    )

    train_idx, val_idx = (
        mod43b.get_canonical_indices(
            splits
        )
    )

    complete_mask = (
        mod43b.complete_context_mask(
            training_pool
        )
    )

    complete_indices = np.where(
        complete_mask
    )[0].astype(
        np.int64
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

    prosite = reference.load_prositehunter_table(
        prosite_path
    )

    five_phys_raw = (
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

    five_membership = (
        five_df[
            "generalization_membership"
        ]
        .astype(
            str
        )
        .str.strip()
    )

    five_unseen = (
        five_membership
        == "seen_protein_unseen_mutation"
    ).to_numpy(
        bool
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

    X_drgn = drgn[
        "X_external"
    ]

    drgn_df = drgn[
        "external_df"
    ]

    drgn_phys_raw = drgn[
        "external_phys_raw"
    ]

    y_drgn = pd.to_numeric(
        drgn_df[
            "binary_label"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    drgn_scopes = helper.evaluation_scopes(
        drgn_df
    )

    drgn_unseen = drgn_scopes[
        "mutation_unseen_1662"
    ]

    if len(
        drgn_df
    ) != EXPECTED_DRGN_READY:
        raise RuntimeError(
            "DRGN row mismatch."
        )

    if int(
        drgn_unseen.sum()
    ) != EXPECTED_DRGN_UNSEEN:
        raise RuntimeError(
            "DRGN unseen mismatch."
        )

    out_root = (
        root
        / "outputs/final"
        / "stage43d8c_pc_anchored_selective_physchem"
    )

    svg_dir = (
        root
        / "svg"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    svg_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    grid_rows = []
    selected_rows = []
    metric_rows = []
    gate_rows = []

    print(
        "\n[2/8] INTERNAL-ONLY TRAINING"
    )

    for seed in [
        int(x)
        for x in args.model_seeds
    ]:
        print(
            "\n"
            + "#" * 178
        )
        print(
            f"SEED {seed}"
        )
        print(
            "#" * 178
        )

        seed_dir = (
            out_root
            / f"seed{seed}"
        )

        seed_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        reference.PROTOCOL = (
            PROTOCOL
        )

        paths = reference.checkpoint_paths(
            root,
            seed,
        )

        internal_df = (
            training_pool
            .iloc[
                complete_indices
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

        X_internal = X_training[
            complete_indices
        ]

        internal_phys_raw = (
            training_pool
            .iloc[
                complete_indices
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
                training_pool=training_pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=X_internal,
                external_df=internal_df,
                external_phys_raw=internal_phys_raw,
                device=device,
                batch_size=args.batch_size,
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        (
            raw_internal,
            plddt_mode,
        ) = mod43b.build_gate_raw_frame(
            internal_df,
            result_internal,
            plddt_mode=None,
        )

        (
            sources_internal,
            qc_internal,
        ) = audit.build_grouped_sources(
            seed=seed,
            benchmark="internal",
            result=result_internal,
            raw_frame=raw_internal,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        print(
            "Reconstruction QC: "
            f"source={qc_internal['source_reconstruction_max_abs_error']:.3e} | "
            f"final={qc_internal['final_logit_reconstruction_max_abs_error']:.3e}"
        )

        r_phys_internal = sources_internal[
            "r_phys"
        ]

        r_pc_internal = sources_internal[
            "r_proteocast"
        ]

        (
            z_pc_internal,
            _,
            u_pc_internal,
            z_full_internal,
        ) = source_anchor_arrays(
            z_d2=(
                result_internal[
                    "z_d2"
                ]
            ),
            r_phys=r_phys_internal,
            r_pc=r_pc_internal,
        )

        full_error = float(
            np.max(
                np.abs(
                    z_full_internal
                    - np.asarray(
                        result_internal[
                            "z_final"
                        ],
                        dtype=np.float64,
                    )
                )
            )
        )

        if (
            full_error
            > args.reconstruction_tolerance
        ):
            raise AssertionError(
                f"Full identity QC failed: {full_error:.3e}"
            )

        local_train_mask = np.isin(
            internal_global,
            train_idx,
        )

        local_val_mask = np.isin(
            internal_global,
            val_idx,
        )

        base_prep = (
            mod43b.fit_gate_preprocessor(
                raw_internal,
                local_train_mask,
            )
        )

        base_prep[
            "plddt_mode"
        ] = plddt_mode

        X_base_internal = (
            mod43b.transform_gate_features(
                raw_internal,
                base_prep,
            )
        )

        extra_prep = (
            fit_source_extra_preprocessor(
                z_pc=z_pc_internal,
                u_pc=u_pc_internal,
                train_mask=(
                    local_train_mask
                ),
            )
        )

        X_extra_internal = (
            transform_source_extra(
                z_pc=z_pc_internal,
                u_pc=u_pc_internal,
                prep=extra_prep,
            )
        )

        X_gate_internal = np.concatenate(
            [
                X_base_internal,
                X_extra_internal,
            ],
            axis=1,
        ).astype(
            np.float32
        )

        if X_gate_internal.shape[1] != 13:
            raise AssertionError(
                f"Expected 13D gate input, got {X_gate_internal.shape}"
            )

        (
            z_d2_val_all,
            z_current_val_all,
            y_val_all,
        ) = mod43b.load_stored_validation(
            paths,
            val_idx,
            y_training,
        )

        p_current_val_all = (
            mod43b.sigmoid_np(
                z_current_val_all
            )
        )

        baseline_val_metrics = (
            mod43b.metrics(
                y_val_all,
                p_current_val_all,
                z_current_val_all,
            )
        )

        baseline_comp = composite_score(
            baseline_val_metrics
        )

        print(
            "CurrentBio internal val: "
            f"AUROC={baseline_val_metrics['roc_auc']:.6f} | "
            f"AUPRC={baseline_val_metrics['pr_auc']:.6f} | "
            f"F1={baseline_val_metrics['f1']:.6f} | "
            f"MCC={baseline_val_metrics['mcc']:.6f} | "
            f"Composite={baseline_comp:.6f}"
        )

        utility_contract = (
            build_source_utility_contract(
                z_pc=z_pc_internal,
                z_full=z_full_internal,
                y=(
                    y_training[
                        internal_global
                    ]
                ),
                train_mask=(
                    local_train_mask
                ),
            )
        )

        print(
            "SOURCE UTILITY CONTRACT: "
            f"helpful={utility_contract['n_helpful']} "
            f"({utility_contract['helpful_fraction']:.3f}) | "
            f"harmful={utility_contract['n_harmful']} "
            f"({utility_contract['harmful_fraction']:.3f})"
        )

        (
            lambda_rank,
            lambda_preserve,
        ) = STAGE43C_SELECTED_LAMBDAS[
            seed
        ]

        candidates = []

        for lambda_source in [
            float(x)
            for x in args.lambda_source
        ]:
            print(
                "CONFIG: "
                f"λ_rank={lambda_rank:.3f} | "
                f"λ_preserve={lambda_preserve:.3f} | "
                f"λ_source={lambda_source:.3f}"
            )

            candidate = train_one_config(
                mod43b=mod43b,
                seed=seed,
                lambda_rank=lambda_rank,
                lambda_preserve=(
                    lambda_preserve
                ),
                lambda_source=(
                    lambda_source
                ),
                utility_contract=(
                    utility_contract
                ),
                X_gate=X_gate_internal,
                z_d2=(
                    result_internal[
                        "z_d2"
                    ]
                ),
                r_phys=r_phys_internal,
                r_pc=r_pc_internal,
                y=(
                    y_training[
                        internal_global
                    ]
                ),
                train_mask=(
                    local_train_mask
                ),
                val_mask=(
                    local_val_mask
                ),
                val_global_indices=(
                    val_idx
                ),
                internal_global_indices=(
                    internal_global
                ),
                z_current_val_all=(
                    z_current_val_all
                ),
                y_val_all=(
                    y_val_all
                ),
                baseline_val_metrics=(
                    baseline_val_metrics
                ),
                device=device,
                args=args,
            )

            m = candidate[
                "best_metrics"
            ]

            grid_rows.append({
                "seed": seed,
                "lambda_rank": lambda_rank,
                "lambda_preserve": (
                    lambda_preserve
                ),
                "lambda_source": (
                    lambda_source
                ),
                "best_source": (
                    candidate[
                        "best_source"
                    ]
                ),
                "identity_fallback": int(
                    candidate[
                        "identity_fallback"
                    ]
                ),
                "best_epoch": (
                    candidate[
                        "best_epoch"
                    ]
                ),
                "best_composite": (
                    candidate[
                        "best_composite"
                    ]
                ),
                "baseline_composite": (
                    candidate[
                        "baseline_composite"
                    ]
                ),
                "composite_gain": (
                    candidate[
                        "composite_gain"
                    ]
                ),
                "val_roc_auc": (
                    m[
                        "roc_auc"
                    ]
                ),
                "val_pr_auc": (
                    m[
                        "pr_auc"
                    ]
                ),
                "val_f1": (
                    m[
                        "f1"
                    ]
                ),
                "val_mcc": (
                    m[
                        "mcc"
                    ]
                ),
            })

            candidates.append(
                candidate
            )

        selected = sorted(
            candidates,
            key=lambda x: (
                float(
                    x[
                        "best_composite"
                    ]
                ),
                -float(
                    x[
                        "lambda_source"
                    ]
                ),
            ),
            reverse=True,
        )[0]

        selected_lambda = float(
            selected[
                "lambda_source"
            ]
        )

        selected_model = selected[
            "model"
        ]

        selected_fallback = bool(
            selected[
                "identity_fallback"
            ]
        )

        best_m = selected[
            "best_metrics"
        ]

        print(
            "SELECTED INTERNAL CONFIG: "
            f"λ_source={selected_lambda:.3f} | "
            f"source={selected['best_source']} | "
            f"epoch={selected['best_epoch']} | "
            f"ΔComposite={selected['composite_gain']:+.6f}"
        )

        selected_rows.append({
            "seed": seed,
            "lambda_rank": lambda_rank,
            "lambda_preserve": (
                lambda_preserve
            ),
            "lambda_source": (
                selected_lambda
            ),
            "best_source": (
                selected[
                    "best_source"
                ]
            ),
            "identity_fallback": (
                selected_fallback
            ),
            "best_epoch": (
                selected[
                    "best_epoch"
                ]
            ),
            "best_composite": (
                selected[
                    "best_composite"
                ]
            ),
            "baseline_composite": (
                selected[
                    "baseline_composite"
                ]
            ),
            "composite_gain": (
                selected[
                    "composite_gain"
                ]
            ),
            "utility_helpful_fraction": (
                utility_contract[
                    "helpful_fraction"
                ]
            ),
            "utility_harmful_fraction": (
                utility_contract[
                    "harmful_fraction"
                ]
            ),
        })

        gate_prep = {
            "base_gate_preprocessor": (
                base_prep
            ),
            "source_extra_preprocessor": (
                extra_prep
            ),
            "input_dim": int(
                X_gate_internal.shape[1]
            ),
        }

        (
            seed_dir
            / "gate_preprocessing.json"
        ).write_text(
            json.dumps(
                gate_prep,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        selected[
            "history"
        ].to_csv(
            seed_dir
            / "selected_training_history.csv",
            index=False,
        )

        if not selected_fallback:
            torch.save(
                selected_model.state_dict(),
                seed_dir
                / "selected_model.pt",
            )

        (
            seed_dir
            / "selected_config.json"
        ).write_text(
            json.dumps(
                selected_rows[-1],
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        # --------------------------------------------------------------
        # Internal selected metrics vs D2Deep / CurrentBio
        # --------------------------------------------------------------
        (
            g_internal,
            z_selected_val,
            p_selected_val,
        ) = make_full_validation_logits(
            mod43b=mod43b,
            model=selected_model,
            identity_fallback=(
                selected_fallback
            ),
            X_gate=X_gate_internal,
            z_d2_complete=(
                result_internal[
                    "z_d2"
                ]
            ),
            r_phys_complete=(
                r_phys_internal
            ),
            r_pc_complete=(
                r_pc_internal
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

        append_metrics(
            metric_rows,
            audit=audit,
            seed=seed,
            benchmark="internal",
            scope="canonical_val_662",
            model="D2Deep",
            y=y_val_all,
            p=mod43b.sigmoid_np(
                z_d2_val_all
            ),
        )

        append_metrics(
            metric_rows,
            audit=audit,
            seed=seed,
            benchmark="internal",
            scope="canonical_val_662",
            model="CurrentBioD2Deep",
            y=y_val_all,
            p=p_current_val_all,
        )

        append_metrics(
            metric_rows,
            audit=audit,
            seed=seed,
            benchmark="internal",
            scope="canonical_val_662",
            model="SelectiveFusion43D8C",
            y=y_val_all,
            p=p_selected_val,
        )

        # --------------------------------------------------------------
        # Five-Gene
        # --------------------------------------------------------------
        result_five = (
            reference.compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=training_pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=X_five,
                external_df=five_df,
                external_phys_raw=(
                    five_phys_raw
                ),
                device=device,
                batch_size=args.batch_size,
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        (
            raw_five,
            _,
        ) = mod43b.build_gate_raw_frame(
            five_df,
            result_five,
            plddt_mode=(
                plddt_mode
            ),
        )

        (
            sources_five,
            _,
        ) = audit.build_grouped_sources(
            seed=seed,
            benchmark="five_gene",
            result=result_five,
            raw_frame=raw_five,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        r_phys_five = sources_five[
            "r_phys"
        ]

        r_pc_five = sources_five[
            "r_proteocast"
        ]

        (
            z_pc_five,
            _,
            u_pc_five,
            _,
        ) = source_anchor_arrays(
            z_d2=(
                result_five[
                    "z_d2"
                ]
            ),
            r_phys=r_phys_five,
            r_pc=r_pc_five,
        )

        X_base_five = (
            mod43b.transform_gate_features(
                raw_five,
                base_prep,
            )
        )

        X_extra_five = (
            transform_source_extra(
                z_pc=z_pc_five,
                u_pc=u_pc_five,
                prep=extra_prep,
            )
        )

        X_gate_five = np.concatenate(
            [
                X_base_five,
                X_extra_five,
            ],
            axis=1,
        ).astype(
            np.float32
        )

        (
            g_five,
            z_fused_five,
            p_fused_five,
        ) = infer_fusion(
            model=selected_model,
            identity_fallback=(
                selected_fallback
            ),
            X_gate=X_gate_five,
            z_d2=(
                result_five[
                    "z_d2"
                ]
            ),
            r_phys=r_phys_five,
            r_pc=r_pc_five,
            device=device,
        )

        for model_name, prob in [
            (
                "D2Deep",
                mod43b.sigmoid_np(
                    result_five[
                        "z_d2"
                    ]
                ),
            ),
            (
                "CurrentBioD2Deep",
                mod43b.sigmoid_np(
                    result_five[
                        "z_final"
                    ]
                ),
            ),
            (
                "SelectiveFusion43D8C",
                p_fused_five,
            ),
        ]:
            append_metrics(
                metric_rows,
                audit=audit,
                seed=seed,
                benchmark="five_gene",
                scope="unseen_mutation_461",
                model=model_name,
                y=y_five[
                    five_unseen
                ],
                p=prob[
                    five_unseen
                ],
            )

        gate_rows.append({
            "seed": seed,
            "benchmark": "five_gene",
            "scope": "unseen_mutation_461",
            "n": int(
                five_unseen.sum()
            ),
            "gate_mean": float(
                np.mean(
                    g_five[
                        five_unseen
                    ]
                )
            ),
            "gate_std": float(
                np.std(
                    g_five[
                        five_unseen
                    ],
                    ddof=1,
                )
            ),
            "frac_gate_lt_025": float(
                np.mean(
                    g_five[
                        five_unseen
                    ]
                    < 0.25
                )
            ),
            "frac_gate_lt_050": float(
                np.mean(
                    g_five[
                        five_unseen
                    ]
                    < 0.50
                )
            ),
            "frac_gate_gt_075": float(
                np.mean(
                    g_five[
                        five_unseen
                    ]
                    > 0.75
                )
            ),
        })

        five_pred = five_df.copy()

        five_pred[
            "d2deep_probability"
        ] = mod43b.sigmoid_np(
            result_five[
                "z_d2"
            ]
        )

        five_pred[
            "currentbio_probability"
        ] = mod43b.sigmoid_np(
            result_five[
                "z_final"
            ]
        )

        five_pred[
            "selectivefusion43d8c_probability"
        ] = p_fused_five

        five_pred[
            "selectivefusion43d8c_gate"
        ] = g_five

        five_pred.to_csv(
            seed_dir
            / "five_gene_predictions.csv",
            index=False,
        )

        # --------------------------------------------------------------
        # DRGN
        # --------------------------------------------------------------
        result_drgn = (
            reference.compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=training_pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=X_drgn,
                external_df=drgn_df,
                external_phys_raw=(
                    drgn_phys_raw
                ),
                device=device,
                batch_size=args.batch_size,
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        (
            raw_drgn,
            _,
        ) = mod43b.build_gate_raw_frame(
            drgn_df,
            result_drgn,
            plddt_mode=(
                plddt_mode
            ),
        )

        (
            sources_drgn,
            _,
        ) = audit.build_grouped_sources(
            seed=seed,
            benchmark="drgn",
            result=result_drgn,
            raw_frame=raw_drgn,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        r_phys_drgn = sources_drgn[
            "r_phys"
        ]

        r_pc_drgn = sources_drgn[
            "r_proteocast"
        ]

        (
            z_pc_drgn,
            _,
            u_pc_drgn,
            _,
        ) = source_anchor_arrays(
            z_d2=(
                result_drgn[
                    "z_d2"
                ]
            ),
            r_phys=r_phys_drgn,
            r_pc=r_pc_drgn,
        )

        X_base_drgn = (
            mod43b.transform_gate_features(
                raw_drgn,
                base_prep,
            )
        )

        X_extra_drgn = (
            transform_source_extra(
                z_pc=z_pc_drgn,
                u_pc=u_pc_drgn,
                prep=extra_prep,
            )
        )

        X_gate_drgn = np.concatenate(
            [
                X_base_drgn,
                X_extra_drgn,
            ],
            axis=1,
        ).astype(
            np.float32
        )

        (
            g_drgn,
            z_fused_drgn,
            p_fused_drgn,
        ) = infer_fusion(
            model=selected_model,
            identity_fallback=(
                selected_fallback
            ),
            X_gate=X_gate_drgn,
            z_d2=(
                result_drgn[
                    "z_d2"
                ]
            ),
            r_phys=r_phys_drgn,
            r_pc=r_pc_drgn,
            device=device,
        )

        for model_name, prob in [
            (
                "D2Deep",
                mod43b.sigmoid_np(
                    result_drgn[
                        "z_d2"
                    ]
                ),
            ),
            (
                "CurrentBioD2Deep",
                mod43b.sigmoid_np(
                    result_drgn[
                        "z_final"
                    ]
                ),
            ),
            (
                "SelectiveFusion43D8C",
                p_fused_drgn,
            ),
        ]:
            append_metrics(
                metric_rows,
                audit=audit,
                seed=seed,
                benchmark="drgn",
                scope="mutation_unseen_1662",
                model=model_name,
                y=y_drgn[
                    drgn_unseen
                ],
                p=prob[
                    drgn_unseen
                ],
            )

        gate_rows.append({
            "seed": seed,
            "benchmark": "drgn",
            "scope": "mutation_unseen_1662",
            "n": int(
                drgn_unseen.sum()
            ),
            "gate_mean": float(
                np.mean(
                    g_drgn[
                        drgn_unseen
                    ]
                )
            ),
            "gate_std": float(
                np.std(
                    g_drgn[
                        drgn_unseen
                    ],
                    ddof=1,
                )
            ),
            "frac_gate_lt_025": float(
                np.mean(
                    g_drgn[
                        drgn_unseen
                    ]
                    < 0.25
                )
            ),
            "frac_gate_lt_050": float(
                np.mean(
                    g_drgn[
                        drgn_unseen
                    ]
                    < 0.50
                )
            ),
            "frac_gate_gt_075": float(
                np.mean(
                    g_drgn[
                        drgn_unseen
                    ]
                    > 0.75
                )
            ),
        })

        drgn_pred = drgn_df.copy()

        drgn_pred[
            "d2deep_probability"
        ] = mod43b.sigmoid_np(
            result_drgn[
                "z_d2"
            ]
        )

        drgn_pred[
            "currentbio_probability"
        ] = mod43b.sigmoid_np(
            result_drgn[
                "z_final"
            ]
        )

        drgn_pred[
            "selectivefusion43d8c_probability"
        ] = p_fused_drgn

        drgn_pred[
            "selectivefusion43d8c_gate"
        ] = g_drgn

        drgn_pred.to_csv(
            seed_dir
            / "drgn_predictions.csv",
            index=False,
        )

        drgn_metrics = audit.safe_metrics(
            y_drgn[
                drgn_unseen
            ],
            p_fused_drgn[
                drgn_unseen
            ],
        )

        d2_drgn_metrics = audit.safe_metrics(
            y_drgn[
                drgn_unseen
            ],
            mod43b.sigmoid_np(
                result_drgn[
                    "z_d2"
                ]
            )[
                drgn_unseen
            ],
        )

        print(
            "DRGN unseen selected: "
            f"AUROC Δ {drgn_metrics['roc_auc'] - d2_drgn_metrics['roc_auc']:+.6f} | "
            f"AUPRC Δ {drgn_metrics['pr_auc'] - d2_drgn_metrics['pr_auc']:+.6f} | "
            f"F1 Δ {drgn_metrics['f1'] - d2_drgn_metrics['f1']:+.6f} | "
            f"MCC Δ {drgn_metrics['mcc'] - d2_drgn_metrics['mcc']:+.6f}"
        )

    print(
        "\n[3/8] SAVE TABLES"
    )

    grid_df = pd.DataFrame(
        grid_rows
    )

    selected_df = pd.DataFrame(
        selected_rows
    )

    metric_df = pd.DataFrame(
        metric_rows
    )

    gate_df = pd.DataFrame(
        gate_rows
    )

    grid_df.to_csv(
        out_root
        / "internal_grid.csv",
        index=False,
    )

    selected_df.to_csv(
        out_root
        / "selected_configs.csv",
        index=False,
    )

    metric_df.to_csv(
        out_root
        / "per_seed_metrics.csv",
        index=False,
    )

    gate_df.to_csv(
        out_root
        / "gate_behavior.csv",
        index=False,
    )

    print(
        "\n[4/8] AGGREGATE METRICS"
    )

    aggregate_metric_df = (
        metric_df
        .groupby(
            [
                "benchmark",
                "scope",
                "model",
            ],
            as_index=False,
        )
        .agg(
            seed_count=(
                "seed",
                "nunique",
            ),
            n=(
                "n",
                "first",
            ),
            roc_auc_mean=(
                "roc_auc",
                "mean",
            ),
            pr_auc_mean=(
                "pr_auc",
                "mean",
            ),
            f1_mean=(
                "f1",
                "mean",
            ),
            mcc_mean=(
                "mcc",
                "mean",
            ),
            bce_loss_mean=(
                "bce_loss",
                "mean",
            ),
        )
    )

    aggregate_metric_df.to_csv(
        out_root
        / "aggregate_metrics.csv",
        index=False,
    )

    delta_rows = []

    for (
        benchmark,
        scope,
    ), sub in metric_df.groupby(
        [
            "benchmark",
            "scope",
        ],
        sort=False,
    ):
        for seed, seed_sub in sub.groupby(
            "seed",
            sort=False,
        ):
            lookup = {
                row[
                    "model"
                ]: row
                for _, row
                in seed_sub.iterrows()
            }

            for comparison, left, right in [
                (
                    "SelectiveFusion43D8C_minus_D2Deep",
                    "SelectiveFusion43D8C",
                    "D2Deep",
                ),
                (
                    "SelectiveFusion43D8C_minus_CurrentBioD2Deep",
                    "SelectiveFusion43D8C",
                    "CurrentBioD2Deep",
                ),
            ]:
                if (
                    left not in lookup
                    or right not in lookup
                ):
                    continue

                delta_rows.append({
                    "seed": int(
                        seed
                    ),
                    "benchmark": benchmark,
                    "scope": scope,
                    "comparison": comparison,
                    "delta_roc_auc": float(
                        lookup[
                            left
                        ][
                            "roc_auc"
                        ]
                        - lookup[
                            right
                        ][
                            "roc_auc"
                        ]
                    ),
                    "delta_pr_auc": float(
                        lookup[
                            left
                        ][
                            "pr_auc"
                        ]
                        - lookup[
                            right
                        ][
                            "pr_auc"
                        ]
                    ),
                    "delta_f1": float(
                        lookup[
                            left
                        ][
                            "f1"
                        ]
                        - lookup[
                            right
                        ][
                            "f1"
                        ]
                    ),
                    "delta_mcc": float(
                        lookup[
                            left
                        ][
                            "mcc"
                        ]
                        - lookup[
                            right
                        ][
                            "mcc"
                        ]
                    ),
                })

    delta_df = pd.DataFrame(
        delta_rows
    )

    aggregate_delta_df = (
        delta_df
        .groupby(
            [
                "benchmark",
                "scope",
                "comparison",
            ],
            as_index=False,
        )
        .agg(
            seed_count=(
                "seed",
                "nunique",
            ),
            delta_roc_auc_mean=(
                "delta_roc_auc",
                "mean",
            ),
            delta_pr_auc_mean=(
                "delta_pr_auc",
                "mean",
            ),
            delta_f1_mean=(
                "delta_f1",
                "mean",
            ),
            delta_mcc_mean=(
                "delta_mcc",
                "mean",
            ),
        )
    )

    aggregate_delta_df.to_csv(
        out_root
        / "aggregate_deltas.csv",
        index=False,
    )

    print(
        "\n[5/8] HEADLINES"
    )

    headline = aggregate_delta_df[
        aggregate_delta_df[
            "comparison"
        ]
        == "SelectiveFusion43D8C_minus_D2Deep"
    ]

    print(
        headline.to_string(
            index=False
        )
    )

    print(
        "\n[6/8] GATE BEHAVIOR"
    )

    gate_head = (
        gate_df
        .groupby(
            [
                "benchmark",
                "scope",
            ],
            as_index=False,
        )
        .agg(
            gate_mean=(
                "gate_mean",
                "mean",
            ),
            gate_std_across_seeds=(
                "gate_mean",
                "std",
            ),
            frac_gate_lt_025=(
                "frac_gate_lt_025",
                "mean",
            ),
            frac_gate_lt_050=(
                "frac_gate_lt_050",
                "mean",
            ),
            frac_gate_gt_075=(
                "frac_gate_gt_075",
                "mean",
            ),
        )
    )

    print(
        gate_head.to_string(
            index=False
        )
    )

    print(
        "\n[7/8] SAVE SUMMARY"
    )

    all_zero = bool(
        len(
            selected_df
        ) > 0
        and np.allclose(
            selected_df[
                "lambda_source"
            ].to_numpy(
                np.float64
            ),
            0.0,
        )
    )

    summary = {
        "stage": "43D-8C",
        "experiment": (
            "ProteoCast-Anchored Selective PhysChem Fusion"
        ),
        "training": True,
        "architecture": (
            "ProteoCast always on; one 13D compact sigmoid gate scales PhysChem in [0,1]"
        ),
        "lambda_source_grid": [
            float(x)
            for x in args.lambda_source
        ],
        "selection": (
            "internal canonical only"
        ),
        "all_selected_lambda_source_zero": (
            all_zero
        ),
        "decision_rule": (
            "If 5/5 seeds select lambda_source=0, reject direct source-utility "
            "supervision rather than micro-tuning it. Otherwise complete fair "
            "mean-logit ensemble evaluation before final judgment."
        ),
        "external_labels_usage": (
            "repeated development evaluation only"
        ),
    }

    (
        out_root
        / "stage43d8c_summary.json"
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
        "\n[8/8] COMPLETE"
    )
    print(
        "Output:",
        out_root,
    )


if __name__ == "__main__":
    main()
