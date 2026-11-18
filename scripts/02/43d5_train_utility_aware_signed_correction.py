#!/usr/bin/env python3
# -*- coding: utf-8 -*-

r"""
================================================================================
Stage 43D-5 — Utility-Aware Signed Selective Context Correction
================================================================================

Goal
----
Stage43D-4 proved that signed correction capacity can be activated, but DRGN
Mutation-Unseen AUROC/AUPRC remained below D2Deep.

Stage43D-5 does NOT enlarge the model. It teaches the existing signed controller
an explicit train-only concept:

    "Does the current biological-context direction help or hurt the true label?"

Internal training utility
-------------------------
For an internal labeled sample:

    y_sign = 2*y - 1
    c_dir  = tanh(r_context)
    utility = y_sign * c_dir

If:
    utility > 0:
        the original context direction improves the true-class margin
        -> prefer positive signed coefficient.

If:
    utility < 0:
        the original context direction hurts the true-class margin
        -> prefer negative signed coefficient.

The Stage43D-4 signed controller is inherited:

    g_base in [0,1]
    s = 2*g_base - 1 in [-1,1]

So we create an auxiliary train-only target:

    helpful_target = 1[utility >= 0]

and optimize:

    L_utility = weighted_BCE(g_base, helpful_target)

Weights:
    - magnitude weight = abs(tanh(r_context))
    - inverse-frequency class balancing computed only on internal train rows

Total loss
----------
    L_total
        = L_BCE
        + lambda_rank(seed) * L_rank
        + lambda_preserve(seed) * L_preserve
        + lambda_utility * L_utility

Frozen Stage43C lambdas:
    seed42: 0.20 / 0.02
    seed43: 0.05 / 0.05
    seed44: 0.20 / 0.05
    seed45: 0.05 / 0.05
    seed46: 0.10 / 0.02

Only lambda_utility is searched INTERNAL ONLY:
    [0.05, 0.10, 0.20]

External Five-Gene / DRGN labels:
    - never used for gradient
    - never used for lambda selection
    - never used for checkpoint selection

Architecture
------------
Unchanged from Stage43D-4:
    11D input
    -> inherited ConservativeSafeGate 11 -> 16 -> 8 -> 1 -> sigmoid
    -> s = 2*g_base - 1

Run location
------------
Save this file as:

    pythonProject/scripts/02/43d5_train_utility_aware_signed_correction.py

Run:

    cd D:\1\D2Deep-PLUS\pythonProject
    python .\scripts\02\43d5_train_utility_aware_signed_correction.py

Single-seed smoke test:

    python .\scripts\02\43d5_train_utility_aware_signed_correction.py --model-seeds 42

Outputs
-------
outputs/final/stage43d5_utility_aware_signed_correction/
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
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


# =============================================================================
# 0. 固定实验设置
# =============================================================================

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
EXPECTED_CANONICAL_TRAIN = 5946
EXPECTED_CANONICAL_VAL = 662

EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662
EXPECTED_DRGN_SEEN = 916

STRENGTH = 0.2
THRESHOLD = 0.5

CORE_METRICS = [
    "bce_loss",
    "roc_auc",
    "pr_auc",
    "f1",
    "mcc",
    "accuracy",
    "precision",
    "recall",
    "specificity",
]


# =============================================================================
# 1. CLI
# =============================================================================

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

    # Gate optimization — inherited.
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--gate-init-bias", type=float, default=3.0)

    ap.add_argument(
        "--lambda-utility",
        nargs="+",
        type=float,
        default=[0.05, 0.10, 0.20],
        help="INTERNAL-ONLY grid for correction-utility supervision.",
    )

    # Stage43D-5 preserve objective — inherited.
    ap.add_argument(
        "--preserve-margin",
        type=float,
        default=0.50,
        help="Only preserve D2Deep-correct samples with signed margin >= this value.",
    )

    ap.add_argument(
        "--preserve-epsilon",
        type=float,
        default=0.02,
        help="Allowed reduction in D2Deep signed margin before preserve penalty.",
    )

    # Internal model-selection constraints — inherited.
    ap.add_argument(
        "--rank-tolerance",
        type=float,
        default=1e-4,
        help="Allowed AUROC/AUPRC degradation vs CurrentBioD2Deep.",
    )

    ap.add_argument(
        "--decision-tolerance",
        type=float,
        default=0.002,
        help="Allowed F1/MCC degradation vs CurrentBioD2Deep.",
    )

    ap.add_argument(
        "--bce-tolerance",
        type=float,
        default=0.002,
        help="Allowed BCE degradation vs CurrentBioD2Deep.",
    )

    ap.add_argument(
        "--min-composite-gain",
        type=float,
        default=1e-5,
        help="Learned candidate must beat CurrentBio composite by this amount.",
    )

    ap.add_argument(
        "--reconstruction-tolerance",
        type=float,
        default=3e-5,
    )

    args = ap.parse_args()

    if not args.lambda_utility:
        raise ValueError("--lambda-utility cannot be empty.")

    if any(float(x) < 0.0 for x in args.lambda_utility):
        raise ValueError("--lambda-utility values must be >= 0.")

    unsupported = [
        int(seed)
        for seed in args.model_seeds
        if int(seed) not in STAGE43C_SELECTED_LAMBDAS
    ]

    if unsupported:
        raise ValueError(
            "Stage43D-5 inherits frozen Stage43D-5 lambdas only for seeds "
            f"{sorted(STAGE43C_SELECTED_LAMBDAS)}; unsupported={unsupported}"
        )

    return args



# =============================================================================
# 2. 动态导入 Stage43B / frozen pipeline
# =============================================================================

def import_module_from_path(name: str, path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import: {path}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    return mod


def import_stage43b(root: Path):
    path = (
        root
        / "scripts"
        / "43b_train_conservative_safegate.py"
    )

    mod = import_module_from_path(
        "stage43b_base",
        path,
    )

    required = [
        "ConservativeSafeGate",
        "import_references",
        "get_canonical_indices",
        "complete_context_mask",
        "build_gate_raw_frame",
        "fit_gate_preprocessor",
        "transform_gate_features",
        "load_stored_validation",
        "infer_safegate",
        "append_metric_rows",
        "add_delta_rows",
        "aggregate_metrics",
        "aggregate_deltas",
        "rescue_counts",
        "metrics",
        "sigmoid_np",
    ]

    missing = [
        name
        for name in required
        if not hasattr(mod, name)
    ]

    if missing:
        raise RuntimeError(
            f"Stage43B interface changed; missing: {missing}"
        )

    return mod, path



class SignedSelectiveGate(nn.Module):
    """
    Exact Stage43B Gate hidden architecture wrapped with a signed output.

    base_gate(x) = g in [0,1]
    signed coefficient s = 2g - 1 in [-1,1]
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

        return (
            2.0 * g
            - 1.0
        )


@torch.no_grad()
def infer_signedgate(
    *,
    model,
    identity_fallback: bool,
    X_gate: np.ndarray,
    z_d2: np.ndarray,
    context_total: np.ndarray,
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

    context_total = np.asarray(
        context_total,
        dtype=np.float64,
    )

    if identity_fallback:
        coefficient = np.ones(
            len(z_d2),
            dtype=np.float64,
        )

    else:
        model.eval()

        x = torch.from_numpy(
            X_gate
        ).to(device)

        coefficient = (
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

    if np.any(
        coefficient < -1.000001
    ) or np.any(
        coefficient > 1.000001
    ):
        raise AssertionError(
            "Signed coefficient left [-1,1]."
        )

    coefficient = np.clip(
        coefficient,
        -1.0,
        1.0,
    )

    z_signed = (
        z_d2
        + STRENGTH
        * coefficient
        * np.tanh(
            context_total
        )
    )

    p_signed = (
        1.0
        / (
            1.0
            + np.exp(
                -np.clip(
                    z_signed,
                    -60.0,
                    60.0,
                )
            )
        )
    )

    return (
        coefficient,
        z_signed,
        p_signed,
    )



def build_utility_contract(
    *,
    context_total: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
) -> Dict[str, float]:
    """
    Build class-balance weights from INTERNAL TRAIN rows only.

    target=1:
        original context direction helps true-class margin.
    target=0:
        original context direction hurts true-class margin.
    """
    context_total = np.asarray(
        context_total,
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

    direction = np.tanh(
        context_total
    )
    utility = (
        (
            2.0 * y
            - 1.0
        )
        * direction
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
                direction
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
            "Utility target has only one class on internal training rows."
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


def correction_utility_loss(
    *,
    coefficient: torch.Tensor,
    context_total: torch.Tensor,
    y: torch.Tensor,
    weight_harmful: float,
    weight_helpful: float,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
]:
    """
    Magnitude-weighted, train-class-balanced utility supervision.

    coefficient:
        signed s in [-1,1]

    g_base:
        (s+1)/2 in [0,1]

    helpful_target:
        1[(2y-1)*tanh(context_total) >= 0]
    """
    direction = torch.tanh(
        context_total
    )
    utility = (
        (
            2.0 * y
            - 1.0
        )
        * direction
    )

    target = (
        utility
        >= 0.0
    ).to(
        coefficient.dtype
    )

    g_base = torch.clamp(
        (
            coefficient
            + 1.0
        )
        / 2.0,
        1e-6,
        1.0 - 1e-6,
    )

    per_sample_bce = F.binary_cross_entropy(
        g_base,
        target,
        reduction="none",
    )

    magnitude_weight = torch.abs(
        direction
    ).detach()

    class_weight = torch.where(
        target
        > 0.5,
        torch.full_like(
            target,
            float(
                weight_helpful
            ),
        ),
        torch.full_like(
            target,
            float(
                weight_harmful
            ),
        ),
    )

    weight = (
        magnitude_weight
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
        magnitude_weight
        > 1e-8
    )

    if bool(
        informative.any()
    ):
        sign_accuracy = (
            (
                coefficient[
                    informative
                ]
                >= 0.0
            )
            == (
                target[
                    informative
                ]
                > 0.5
            )
        ).float().mean()
    else:
        sign_accuracy = torch.zeros(
            (),
            device=coefficient.device,
            dtype=coefficient.dtype,
        )

    return (
        loss,
        sign_accuracy,
    )


# =============================================================================
# 3. 通用 helper
# =============================================================================

def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def composite_score(m: Dict[str, float]) -> float:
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

    if (
        candidate["roc_auc"]
        < baseline["roc_auc"]
        - rank_tolerance
    ):
        return False

    if (
        candidate["pr_auc"]
        < baseline["pr_auc"]
        - rank_tolerance
    ):
        return False

    if (
        candidate["f1"]
        < baseline["f1"]
        - decision_tolerance
    ):
        return False

    if (
        candidate["mcc"]
        < baseline["mcc"]
        - decision_tolerance
    ):
        return False

    if (
        candidate["bce_loss"]
        > baseline["bce_loss"]
        + bce_tolerance
    ):
        return False

    return True


def make_full_validation_logits(
    *,
    mod43b,
    model,
    identity_fallback: bool,
    X_gate: np.ndarray,
    z_d2_complete: np.ndarray,
    context_total_complete: np.ndarray,
    val_local_mask: np.ndarray,
    internal_global_indices: np.ndarray,
    val_global_indices: np.ndarray,
    z_current_val_all: np.ndarray,
    device,
):
    """
    Context-complete validation rows:
        UtilitySignedGate43D5 output.

    Context-incomplete validation rows:
        keep CurrentBioD2Deep exactly.

    Returns:
        signed_coefficient_complete_all
        z_signed_val_all
        p_signed_val_all
    """

    (
        coefficient_all,
        z_signed_complete_all,
        _,
    ) = infer_signedgate(
        model=model,
        identity_fallback=identity_fallback,
        X_gate=X_gate,
        z_d2=z_d2_complete,
        context_total=context_total_complete,
        device=device,
    )

    val_pos = {
        int(g): i
        for i, g
        in enumerate(
            val_global_indices.tolist()
        )
    }

    z_signed_val_all = (
        np.asarray(
            z_current_val_all,
            dtype=np.float64,
        )
        .copy()
    )

    local_positions = np.where(
        val_local_mask
    )[0]

    for local_pos in local_positions:
        global_idx = int(
            internal_global_indices[
                local_pos
            ]
        )

        if global_idx not in val_pos:
            raise AssertionError(
                f"Validation global index missing: {global_idx}"
            )

        z_signed_val_all[
            val_pos[
                global_idx
            ]
        ] = float(
            z_signed_complete_all[
                local_pos
            ]
        )

    p_signed_val_all = (
        mod43b.sigmoid_np(
            z_signed_val_all
        )
    )

    return (
        coefficient_all,
        z_signed_val_all,
        p_signed_val_all,
    )


# =============================================================================
# 4. Stage43D-5 losses
# =============================================================================

def pairwise_ranking_loss(
    z: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """
    All positive-negative pairs inside one minibatch.

    L_rank =
        mean softplus(
            -(z_pos - z_neg)
        )

    如果当前 batch 只有单一类别，返回0。
    """
    pos = z[
        y >= 0.5
    ]

    neg = z[
        y < 0.5
    ]

    if (
        pos.numel() == 0
        or neg.numel() == 0
    ):
        return z.new_tensor(0.0)

    diff = (
        pos[:, None]
        - neg[None, :]
    )

    return F.softplus(
        -diff
    ).mean()


def preserve_d2deep_loss(
    z_safe: torch.Tensor,
    z_d2: torch.Tensor,
    y: torch.Tensor,
    *,
    preserve_margin: float,
    preserve_epsilon: float,
) -> Tuple[torch.Tensor, int]:
    """
    仅保护：
        D2Deep 原本正确
        且 signed margin 足够大

    m_D =
        (2y-1) * z_d2

    m_safe =
        (2y-1) * z_safe

    penalty =
        relu(
            m_D
            - m_safe
            - epsilon
        )
    """
    sign = (
        2.0 * y
        - 1.0
    )

    m_d = (
        sign
        * z_d2
    )

    m_safe = (
        sign
        * z_safe
    )

    protect = (
        m_d
        >= preserve_margin
    )

    n_protect = int(
        protect.sum()
        .detach()
        .cpu()
    )

    if n_protect == 0:
        return (
            z_safe.new_tensor(0.0),
            0,
        )

    penalty = F.relu(
        m_d[protect]
        - m_safe[protect]
        - preserve_epsilon
    )

    return (
        penalty.mean(),
        n_protect,
    )


# =============================================================================
# 5. 训练单个 lambda 组合
# =============================================================================

def train_one_config(
    *,
    mod43b,
    seed: int,
    lambda_rank: float,
    lambda_preserve: float,
    lambda_utility: float,
    utility_contract: Dict[str, float],
    X_gate: np.ndarray,
    z_d2: np.ndarray,
    context_total: np.ndarray,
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
    """
    Train one pre-frozen Stage43D-5 configuration.

    The only geometric change vs Stage43D-5 is:
        coefficient s in [-1,1]
    instead of:
        gate g in [0,1]

    Checkpoint selection remains internal canonical validation only.
    """
    seed_all(seed)

    X_gate = np.asarray(
        X_gate,
        dtype=np.float32,
    )

    z_d2 = np.asarray(
        z_d2,
        dtype=np.float32,
    )

    context_total = np.asarray(
        context_total,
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

    val_local_mask = np.asarray(
        val_mask,
        dtype=bool,
    )

    model = SignedSelectiveGate(
        mod43b=mod43b,
        input_dim=X_gate.shape[1],
        dropout=args.dropout,
        init_bias=args.gate_init_bias,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    bce_fn = nn.BCEWithLogitsLoss()

    baseline_composite = composite_score(
        baseline_val_metrics
    )

    # Safety fallback = identity CurrentBio (coefficient s=1).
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
            seed * 100000
            + epoch
        )

        rng.shuffle(
            order
        )

        epoch_total = []
        epoch_bce = []
        epoch_rank = []
        epoch_preserve = []
        epoch_utility = []
        epoch_utility_sign_accuracy = []
        epoch_coefficient = []
        epoch_negative_frac = []
        epoch_near_zero_frac = []
        epoch_n_protected = []

        for start in range(
            0,
            len(order),
            args.batch_size,
        ):
            idx = order[
                start:
                start + args.batch_size
            ]

            xb = torch.from_numpy(
                X_gate[
                    idx
                ]
            ).to(device)

            zdb = torch.from_numpy(
                z_d2[
                    idx
                ]
            ).to(device)

            ctb = torch.from_numpy(
                context_total[
                    idx
                ]
            ).to(device)

            yb = torch.from_numpy(
                y[
                    idx
                ]
            ).to(device)

            coefficient = model(
                xb
            )

            z_signed = (
                zdb
                + STRENGTH
                * coefficient
                * torch.tanh(
                    ctb
                )
            )

            loss_bce = bce_fn(
                z_signed,
                yb,
            )

            loss_rank = (
                pairwise_ranking_loss(
                    z_signed,
                    yb,
                )
            )

            (
                loss_preserve,
                n_protected,
            ) = preserve_d2deep_loss(
                z_signed,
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
                loss_utility,
                utility_sign_accuracy,
            ) = correction_utility_loss(
                coefficient=coefficient,
                context_total=ctb,
                y=yb,
                weight_harmful=(
                    utility_contract[
                        "weight_harmful"
                    ]
                ),
                weight_helpful=(
                    utility_contract[
                        "weight_helpful"
                    ]
                ),
            )

            loss = (
                loss_bce
                + lambda_rank
                * loss_rank
                + lambda_preserve
                * loss_preserve
                + lambda_utility
                * loss_utility
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()
            optimizer.step()

            coefficient_detached = (
                coefficient.detach()
            )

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

            epoch_utility.append(
                float(
                    loss_utility.detach()
                    .cpu()
                )
            )

            epoch_utility_sign_accuracy.append(
                float(
                    utility_sign_accuracy.detach()
                    .cpu()
                )
            )

            epoch_coefficient.append(
                float(
                    coefficient_detached
                    .mean()
                    .cpu()
                )
            )

            epoch_negative_frac.append(
                float(
                    (
                        coefficient_detached
                        < 0.0
                    )
                    .float()
                    .mean()
                    .cpu()
                )
            )

            epoch_near_zero_frac.append(
                float(
                    (
                        torch.abs(
                            coefficient_detached
                        )
                        < 0.20
                    )
                    .float()
                    .mean()
                    .cpu()
                )
            )

            epoch_n_protected.append(
                n_protected
            )

        # Clean internal validation.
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
            context_total_complete=(
                context_total
            ),
            val_local_mask=(
                val_local_mask
            ),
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

        composite_gain = (
            val_composite
            - baseline_composite
        )

        history.append({
            "epoch": epoch,
            "lambda_rank": float(
                lambda_rank
            ),
            "lambda_preserve": float(
                lambda_preserve
            ),
            "lambda_utility": float(
                lambda_utility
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
            "train_utility_loss": float(
                np.mean(
                    epoch_utility
                )
            ),
            "train_utility_sign_accuracy": float(
                np.mean(
                    epoch_utility_sign_accuracy
                )
            ),
            "train_coefficient_mean": float(
                np.mean(
                    epoch_coefficient
                )
            ),
            "train_negative_coefficient_frac": float(
                np.mean(
                    epoch_negative_frac
                )
            ),
            "train_near_zero_coefficient_frac": float(
                np.mean(
                    epoch_near_zero_frac
                )
            ),
            "train_protected_mean_per_batch": float(
                np.mean(
                    epoch_n_protected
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
            "baseline_composite": (
                baseline_composite
            ),
            "composite_gain": (
                composite_gain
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
                "learned_signed_selective_gate"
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
                2 * args.patience,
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
        "best_composite": best_composite,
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
        "lambda_rank": float(
            lambda_rank
        ),
        "lambda_preserve": float(
            lambda_preserve
        ),
        "lambda_utility": float(
            lambda_utility
        ),
    }


# =============================================================================
# 6. Stage43D-5 external results / figures
# =============================================================================

def save_external_delta_figure(
    agg_delta: pd.DataFrame,
    svg_dir: Path,
):
    target = agg_delta[
        (
            agg_delta[
                "comparison"
            ]
            == "UtilitySignedGate43D5_minus_D2Deep"
        )
        & (
            (
                (
                    agg_delta[
                        "benchmark"
                    ]
                    == "five_gene"
                )
                & (
                    agg_delta[
                        "scope"
                    ]
                    == "unseen_mutation_461"
                )
            )
            |
            (
                (
                    agg_delta[
                        "benchmark"
                    ]
                    == "drgn"
                )
                & (
                    agg_delta[
                        "scope"
                    ]
                    == "mutation_unseen_1662"
                )
            )
        )
    ].copy()

    if len(target) != 2:
        return

    metric_names = [
        "roc_auc",
        "pr_auc",
        "f1",
        "mcc",
        "recall",
    ]

    display = [
        "AUROC",
        "AUPRC",
        "F1",
        "MCC",
        "Recall",
    ]

    y = np.arange(
        len(
            metric_names
        )
    )

    fig, ax = plt.subplots(
        figsize=(8.2, 4.8)
    )

    offsets = [
        -0.10,
        0.10,
    ]

    markers = [
        "o",
        "s",
    ]

    labels = {
        "five_gene": (
            "Five-Gene unseen"
        ),
        "drgn": (
            "DRGN unseen"
        ),
    }

    for (
        offset,
        marker,
        (_, row),
    ) in zip(
        offsets,
        markers,
        target.iterrows(),
    ):
        vals = [
            float(
                row[
                    f"delta_{m}_mean"
                ]
            )
            for m
            in metric_names
        ]

        ax.scatter(
            vals,
            y + offset,
            marker=marker,
            s=58,
            label=labels[
                row[
                    "benchmark"
                ]
            ],
        )

    ax.axvline(
        0.0,
        linewidth=1.0,
    )

    ax.set_yticks(
        y
    )

    ax.set_yticklabels(
        display
    )

    ax.set_xlabel(
        "Δ metric (Stage43D-5 − D2Deep)"
    )

    ax.set_title(
        "Stage43D-5 · External Mutation-Unseen"
    )

    ax.legend(
        frameon=False
    )

    ax.grid(
        axis="x",
        alpha=0.22,
    )

    fig.tight_layout()

    fig.savefig(
        svg_dir
        / "stage43d5_unseen_metric_delta.svg",
        format="svg",
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


def save_lambda_figure(
    selected_df: pd.DataFrame,
    svg_dir: Path,
):
    if selected_df.empty:
        return

    fig, ax = plt.subplots(
        figsize=(7.2, 4.7)
    )

    x = np.arange(
        len(
            selected_df
        )
    )

    ax.scatter(
        x,
        selected_df[
            "lambda_utility"
        ],
        s=70,
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        [
            f"Seed {int(x)}"
            for x
            in selected_df[
                "seed"
            ]
        ]
    )

    ax.set_ylabel(
        "Selected λ_utility"
    )

    ax.set_title(
        "Stage43D-5 · Internal-only Utility Loss Selection"
    )

    ax.grid(
        axis="y",
        alpha=0.22,
    )

    for spine in [
        "top",
        "right",
    ]:
        ax.spines[
            spine
        ].set_visible(
            False
        )

    fig.tight_layout()

    fig.savefig(
        svg_dir
        / "stage43d5_selected_lambda_utility.svg",
        format="svg",
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


def save_gate_behavior_figure(
    gate_df: pd.DataFrame,
    svg_dir: Path,
):
    target = gate_df[
        gate_df[
            "scope"
        ].isin(
            [
                "unseen_mutation_461",
                "mutation_unseen_1662",
            ]
        )
    ].copy()

    if target.empty:
        return

    fig, ax = plt.subplots(
        figsize=(7.7, 4.9)
    )

    groups = [
        (
            "five_gene",
            "unseen_mutation_461",
            0,
        ),
        (
            "drgn",
            "mutation_unseen_1662",
            1,
        ),
    ]

    for (
        benchmark,
        scope,
        xpos,
    ) in groups:
        sub = target[
            (
                target[
                    "benchmark"
                ]
                == benchmark
            )
            & (
                target[
                    "scope"
                ]
                == scope
            )
        ]

        if sub.empty:
            continue

        jitter = np.linspace(
            -0.08,
            0.08,
            len(sub),
        )

        ax.scatter(
            np.full(
                len(sub),
                xpos,
            )
            + jitter,
            sub[
                "coefficient_mean"
            ],
            s=50,
        )

    ax.axhline(
        0.0,
        linewidth=1.0,
    )

    ax.set_xticks(
        [0, 1]
    )

    ax.set_xticklabels(
        [
            "Five-Gene unseen",
            "DRGN unseen",
        ]
    )

    ax.set_ylabel(
        "Mean signed context coefficient s(x)"
    )

    ax.set_ylim(
        -1.03,
        1.03,
    )

    ax.set_title(
        "Stage43D-5 · Signed Context Selection"
    )

    ax.grid(
        axis="y",
        alpha=0.22,
    )

    fig.tight_layout()

    fig.savefig(
        svg_dir
        / "stage43d5_coefficient_behavior.svg",
        format="svg",
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


# =============================================================================
# 7. Main
# =============================================================================

def main():
    args = parse_args()

    root = (
        args.project_root
        .resolve()
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "=" * 180
    )

    print(
        "STAGE 43D-5 — UTILITY-AWARE SIGNED SELECTIVE CONTEXT CORRECTION"
    )

    print(
        "=" * 180
    )

    print(
        f"Device:              {device}"
    )

    print(
        f"Protocol:            {PROTOCOL}"
    )

    print(
        f"Split seed:          {SPLIT_SEED}"
    )

    print(
        f"Model seeds:         {args.model_seeds}"
    )

    print(
        f"Strength ceiling:    {STRENGTH}"
    )

    print(
        "Stage43C lambdas:     FROZEN / inherited per seed"
    )

    print(
        "Signed coefficient:   s = 2*sigmoid(base_gate)-1 in [-1,1]"
    )

    print(
        f"lambda_utility grid:  {args.lambda_utility} (INTERNAL ONLY)"
    )

    print(
        f"Preserve margin:      {args.preserve_margin}"
    )

    print(
        "Policy: checkpoint selection INTERNAL ONLY; "
        "Five-Gene/DRGN are repeated external development evaluation only."
    )

    # =========================================================================
    # [1/10] Import Stage43B + frozen model references
    # =========================================================================

    print(
        "\n[1/10] IMPORT STAGE43B + FROZEN PIPELINE"
    )

    mod43b, stage43b_path = (
        import_stage43b(
            root
        )
    )

    (
        reference,
        helper,
        stage40d_path,
        stage41y_path,
    ) = mod43b.import_references(
        root
    )

    reference.PROTOCOL = (
        PROTOCOL
    )

    print(
        "Stage43B:",
        stage43b_path,
    )

    print(
        "Stage40D:",
        stage40d_path,
    )

    print(
        "Stage41Y:",
        stage41y_path,
    )

    # =========================================================================
    # [2/10] Frozen training assets
    # =========================================================================

    print(
        "\n[2/10] LOAD 6608 TRAINING CONTRACT"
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
        / f"d2deep_split_indices_seed{SPLIT_SEED}.npz"
    )

    prosite_path = (
        root
        / "data/raw/prositehunter"
        / "labeled_features_meiler2001new.csv"
    )

    for path in [
        training_pool_path,
        training_npz_path,
        split_path,
        prosite_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    training_pool = pd.read_csv(
        training_pool_path
    ).reset_index(
        drop=True
    )

    if (
        len(
            training_pool
        )
        != EXPECTED_TRAINING_ROWS
    ):
        raise RuntimeError(
            f"Training rows mismatch: {len(training_pool)}"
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

    complete_train = np.intersect1d(
        complete_indices,
        train_idx,
    )

    complete_val = np.intersect1d(
        complete_indices,
        val_idx,
    )

    print(
        f"Training rows:          {len(training_pool)}"
    )

    print(
        f"Canonical train / val: {len(train_idx)} / {len(val_idx)}"
    )

    print(
        f"Context-complete:       {len(complete_indices)}"
    )

    print(
        f"Gate train / val:       {len(complete_train)} / {len(complete_val)}"
    )

    # =========================================================================
    # [3/10] External inputs
    # =========================================================================

    print(
        "\n[3/10] LOAD FIVE-GENE + DRGN"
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
        reference
        .load_prositehunter_table(
            prosite_path
        )
    )

    five_phys_raw = (
        reference
        .build_physchem_raw(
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

    five_scopes = {
        "all_594": np.ones(
            len(
                five_df
            ),
            dtype=bool,
        ),
        "unseen_mutation_461": (
            five_membership
            == "seen_protein_unseen_mutation"
        ).to_numpy(
            bool
        ),
        "seen_mutation_133": (
            five_membership
            == "seen_protein_seen_mutation"
        ).to_numpy(
            bool
        ),
    }

    if (
        int(
            five_scopes[
                "unseen_mutation_461"
            ].sum()
        )
        != EXPECTED_FIVE_UNSEEN
    ):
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

    drgn_scopes = (
        helper
        .evaluation_scopes(
            drgn_df
        )
    )

    if (
        len(
            drgn_df
        )
        != EXPECTED_DRGN_READY
    ):
        raise RuntimeError(
            "DRGN ready count mismatch."
        )

    if (
        int(
            drgn_scopes[
                "mutation_unseen_1662"
            ].sum()
        )
        != EXPECTED_DRGN_UNSEEN
    ):
        raise RuntimeError(
            "DRGN unseen mismatch."
        )

    print(
        f"Five-Gene: {len(five_df)} | unseen={int(five_scopes['unseen_mutation_461'].sum())}"
    )

    print(
        f"DRGN:      {len(drgn_df)} | unseen={int(drgn_scopes['mutation_unseen_1662'].sum())}"
    )

    # =========================================================================
    # Output dirs
    # =========================================================================

    out_root = (
        root
        / "outputs/final"
        / "stage43d5_utility_aware_signed_correction"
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

    metric_rows = []
    gate_rows = []
    rescue_rows = []
    grid_rows = []
    selected_rows = []

    # =========================================================================
    # [4/10] Seed loop
    # =========================================================================

    print(
        "\n[4/10] INTERNAL UTILITY-GRID TRAINING + SELECTED EXTERNAL EVALUATION"
    )

    for seed in [
        int(
            x
        )
        for x
        in args.model_seeds
    ]:
        print(
            "\n"
            + "#" * 180
        )

        print(
            f"SEED {seed}"
        )

        print(
            "#" * 180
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

        paths = (
            reference
            .checkpoint_paths(
                root,
                seed,
            )
        )

        # ---------------------------------------------------------------------
        # Frozen internal context-complete inference
        # ---------------------------------------------------------------------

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

        X_internal = (
            X_training[
                complete_indices
            ]
        )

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
            reference
            .compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=(
                    training_pool
                ),
                X_training=(
                    X_training
                ),
                y_training=(
                    y_training
                ),
                train_idx=(
                    train_idx
                ),
                val_idx=(
                    val_idx
                ),
                X_external=(
                    X_internal
                ),
                external_df=(
                    internal_df
                ),
                external_phys_raw=(
                    internal_phys_raw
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

        rec = result_internal[
            "reconstruction"
        ]

        print(
            "Reconstruction QC: "
            f"D2={rec['d2deep_validation_max_abs_error']:.3e} | "
            f"Bio={rec['final_validation_max_abs_error']:.3e}"
        )

        # ---------------------------------------------------------------------
        # Gate preprocessing
        # ---------------------------------------------------------------------

        (
            raw_internal,
            plddt_mode,
        ) = mod43b.build_gate_raw_frame(
            internal_df,
            result_internal,
            plddt_mode=None,
        )

        local_train_mask = (
            np.isin(
                internal_global,
                train_idx,
            )
        )

        local_val_mask = (
            np.isin(
                internal_global,
                val_idx,
            )
        )

        prep = (
            mod43b
            .fit_gate_preprocessor(
                raw_internal,
                local_train_mask,
            )
        )

        prep[
            "plddt_mode"
        ] = plddt_mode

        prep[
            "protocol"
        ] = PROTOCOL

        prep[
            "split_seed"
        ] = SPLIT_SEED

        prep[
            "seed"
        ] = seed

        X_gate_internal = (
            mod43b
            .transform_gate_features(
                raw_internal,
                prep,
            )
        )

        context_total_internal = (
            np.asarray(
                result_internal[
                    "r_core"
                ],
                dtype=np.float64,
            )
            + np.asarray(
                result_internal[
                    "delta_semantic"
                ],
                dtype=np.float64,
            )
        )

        # ---------------------------------------------------------------------
        # Current Bio validation baseline
        # ---------------------------------------------------------------------

        (
            z_d2_val_all,
            z_current_val_all,
            y_val_all,
        ) = (
            mod43b
            .load_stored_validation(
                paths,
                val_idx,
                y_training,
            )
        )

        p_current_val_all = (
            mod43b
            .sigmoid_np(
                z_current_val_all
            )
        )

        baseline_val_metrics = (
            mod43b
            .metrics(
                y_val_all,
                p_current_val_all,
                z_current_val_all,
            )
        )

        baseline_comp = (
            composite_score(
                baseline_val_metrics
            )
        )

        print(
            "CurrentBio internal val: "
            f"BCE={baseline_val_metrics['bce_loss']:.6f} | "
            f"AUROC={baseline_val_metrics['roc_auc']:.6f} | "
            f"AUPRC={baseline_val_metrics['pr_auc']:.6f} | "
            f"F1={baseline_val_metrics['f1']:.6f} | "
            f"MCC={baseline_val_metrics['mcc']:.6f} | "
            f"Composite={baseline_comp:.6f}"
        )

        # ---------------------------------------------------------------------
        # Stage43D-5 INTERNAL-ONLY lambda_utility grid.
        # Stage43C lambda_rank/lambda_preserve stay frozen.
        # ---------------------------------------------------------------------

        (
            selected_lr,
            selected_lp,
        ) = STAGE43C_SELECTED_LAMBDAS[
            int(
                seed
            )
        ]

        utility_contract = build_utility_contract(
            context_total=(
                context_total_internal
            ),
            y=(
                y_training[
                    internal_global
                ]
            ),
            train_mask=(
                local_train_mask
            ),
        )

        print(
            "UTILITY CONTRACT: "
            f"helpful={utility_contract['n_helpful']} "
            f"({utility_contract['helpful_fraction']:.3f}) | "
            f"harmful={utility_contract['n_harmful']} "
            f"({utility_contract['harmful_fraction']:.3f})"
        )

        candidates = []

        for lambda_utility in [
            float(
                x
            )
            for x
            in args.lambda_utility
        ]:
            print(
                "CONFIG: "
                f"λ_rank={selected_lr:.3f} | "
                f"λ_preserve={selected_lp:.3f} | "
                f"λ_utility={lambda_utility:.3f}"
            )

            candidate = train_one_config(
                mod43b=mod43b,
                seed=seed,
                lambda_rank=(
                    float(
                        selected_lr
                    )
                ),
                lambda_preserve=(
                    float(
                        selected_lp
                    )
                ),
                lambda_utility=(
                    float(
                        lambda_utility
                    )
                ),
                utility_contract=(
                    utility_contract
                ),
                X_gate=(
                    X_gate_internal
                ),
                z_d2=(
                    result_internal[
                        "z_d2"
                    ]
                ),
                context_total=(
                    context_total_internal
                ),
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

            grid_row = {
                "seed": seed,
                "lambda_rank": float(
                    selected_lr
                ),
                "lambda_preserve": float(
                    selected_lp
                ),
                "lambda_utility": float(
                    lambda_utility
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
                "val_bce": (
                    m[
                        "bce_loss"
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
            }

            grid_rows.append(
                grid_row
            )

            candidates.append(
                candidate
            )

        # INTERNAL ONLY selection:
        # highest selected internal composite.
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
                        "lambda_utility"
                    ]
                ),
            ),
            reverse=True,
        )[0]

        selected_lambda_utility = float(
            selected[
                "lambda_utility"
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
            f"λ_utility={selected_lambda_utility:.3f} | "
            f"source={selected['best_source']} | "
            f"epoch={selected['best_epoch']} | "
            f"ΔComposite={selected['composite_gain']:+.6f} | "
            f"AUROC={best_m['roc_auc']:.6f} | "
            f"AUPRC={best_m['pr_auc']:.6f}"
        )

        selected_row = {
            "seed": seed,
            "lambda_rank": float(
                selected_lr
            ),
            "lambda_preserve": float(
                selected_lp
            ),
            "lambda_utility": float(
                selected_lambda_utility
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
            "utility_train_helpful_fraction": (
                utility_contract[
                    "helpful_fraction"
                ]
            ),
            "utility_train_harmful_fraction": (
                utility_contract[
                    "harmful_fraction"
                ]
            ),
        }

        selected_rows.append(
            selected_row
        )

        # ---------------------------------------------------------------------
        # Save selected gate artifacts
        # ---------------------------------------------------------------------

        (
            seed_dir
            / "gate_preprocessing.json"
        ).write_text(
            json.dumps(
                prep,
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

        (
            seed_dir
            / "selected_config.json"
        ).write_text(
            json.dumps(
                selected_row,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        torch.save(
            {
                "model_state_dict": (
                    selected_model
                    .state_dict()
                ),
                "identity_fallback": (
                    selected_fallback
                ),
                "best_source": (
                    selected[
                        "best_source"
                    ]
                ),
                "best_epoch": (
                    selected[
                        "best_epoch"
                    ]
                ),
                "lambda_rank": (
                    selected_lr
                ),
                "lambda_preserve": (
                    selected_lp
                ),
                "lambda_utility": (
                    selected_lambda_utility
                ),
                "utility_training_contract": (
                    utility_contract
                ),
                "coefficient_range": (
                    "[-1,1]"
                ),
                "coefficient_parameterization": (
                    "2 * ConservativeSafeGate(x) - 1"
                ),
                "preserve_margin": (
                    args.preserve_margin
                ),
                "preserve_epsilon": (
                    args.preserve_epsilon
                ),
                "protocol": PROTOCOL,
                "split_seed": (
                    SPLIT_SEED
                ),
                "model_seed": seed,
                "strength_ceiling": (
                    STRENGTH
                ),
                "architecture": (
                    "11-16-8-1 inherited ConservativeSafeGate + signed output transform"
                ),
                "selection": (
                    "internal canonical validation only"
                ),
            },
            seed_dir
            / "best_utility_signedgate.pt",
        )

        # ---------------------------------------------------------------------
        # Internal validation selected model
        # ---------------------------------------------------------------------

        (
            g_internal,
            z_safe_val_all,
            p_safe_val_all,
        ) = make_full_validation_logits(
            mod43b=mod43b,
            model=selected_model,
            identity_fallback=(
                selected_fallback
            ),
            X_gate=(
                X_gate_internal
            ),
            z_d2_complete=(
                result_internal[
                    "z_d2"
                ]
            ),
            context_total_complete=(
                context_total_internal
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

        p_d2_val_all = (
            mod43b
            .sigmoid_np(
                z_d2_val_all
            )
        )

        mod43b.append_metric_rows(
            metric_rows,
            seed=seed,
            benchmark="internal",
            scope="canonical_val_662",
            y=y_val_all,
            models={
                "D2Deep": (
                    p_d2_val_all,
                    z_d2_val_all,
                ),
                "CurrentBioD2Deep": (
                    p_current_val_all,
                    z_current_val_all,
                ),
                "UtilitySignedGate43D5": (
                    p_safe_val_all,
                    z_safe_val_all,
                ),
            },
        )

        internal_pred = pd.DataFrame({
            "training_row_index": (
                val_idx
            ),
            "label": (
                y_val_all
            ),
            "d2deep_probability": (
                p_d2_val_all
            ),
            "current_biod2deep_probability": (
                p_current_val_all
            ),
            "utilitysignedgate43d5_probability": (
                p_safe_val_all
            ),
            "context_complete_for_gate": (
                np.isin(
                    val_idx,
                    complete_val,
                ).astype(
                    int
                )
            ),
        })

        internal_pred.to_csv(
            seed_dir
            / "internal_validation_predictions.csv",
            index=False,
        )

        # ---------------------------------------------------------------------
        # FIVE-GENE — first external use after internal selection
        # ---------------------------------------------------------------------

        result_five = (
            reference
            .compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=(
                    training_pool
                ),
                X_training=(
                    X_training
                ),
                y_training=(
                    y_training
                ),
                train_idx=(
                    train_idx
                ),
                val_idx=(
                    val_idx
                ),
                X_external=(
                    X_five
                ),
                external_df=(
                    five_df
                ),
                external_phys_raw=(
                    five_phys_raw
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

        X_gate_five = (
            mod43b
            .transform_gate_features(
                raw_five,
                prep,
            )
        )

        context_total_five = (
            result_five[
                "r_core"
            ]
            + result_five[
                "delta_semantic"
            ]
        )

        (
            g_five,
            z_safe_five,
            p_safe_five,
        ) = infer_signedgate(
            model=(
                selected_model
            ),
            identity_fallback=(
                selected_fallback
            ),
            X_gate=(
                X_gate_five
            ),
            z_d2=(
                result_five[
                    "z_d2"
                ]
            ),
            context_total=(
                context_total_five
            ),
            device=device,
        )

        p_d2_five = np.asarray(
            result_five[
                "p_d2"
            ],
            dtype=np.float64,
        )

        z_d2_five = np.asarray(
            result_five[
                "z_d2"
            ],
            dtype=np.float64,
        )

        p_bio_five = np.asarray(
            result_five[
                "p_final"
            ],
            dtype=np.float64,
        )

        z_bio_five = np.asarray(
            result_five[
                "z_final"
            ],
            dtype=np.float64,
        )

        for (
            scope_name,
            mask,
        ) in five_scopes.items():

            mod43b.append_metric_rows(
                metric_rows,
                seed=seed,
                benchmark="five_gene",
                scope=scope_name,
                y=y_five[
                    mask
                ],
                models={
                    "D2Deep": (
                        p_d2_five[
                            mask
                        ],
                        z_d2_five[
                            mask
                        ],
                    ),
                    "CurrentBioD2Deep": (
                        p_bio_five[
                            mask
                        ],
                        z_bio_five[
                            mask
                        ],
                    ),
                    "UtilitySignedGate43D5": (
                        p_safe_five[
                            mask
                        ],
                        z_safe_five[
                            mask
                        ],
                    ),
                },
            )

            gate_rows.append({
                "seed": seed,
                "benchmark": "five_gene",
                "scope": scope_name,
                "n": int(
                    mask.sum()
                ),
                "coefficient_mean": float(
                    np.mean(
                        g_five[
                            mask
                        ]
                    )
                ),
                "coefficient_sd": float(
                    np.std(
                        g_five[
                            mask
                        ],
                        ddof=1,
                    )
                ),
                "frac_coefficient_negative": float(
                    np.mean(
                        g_five[
                            mask
                        ]
                        < 0.0
                    )
                ),
                "frac_abs_coefficient_lt_020": float(
                    np.mean(
                        np.abs(
                            g_five[
                                mask
                            ]
                        )
                        < 0.20
                    )
                ),
            })

            rescue_rows.append({
                "seed": seed,
                "benchmark": (
                    "five_gene"
                ),
                "scope": (
                    scope_name
                ),
                "comparison": (
                    "UtilitySignedGate43D5_vs_D2Deep"
                ),
                **mod43b.rescue_counts(
                    y_five[
                        mask
                    ],
                    p_d2_five[
                        mask
                    ],
                    p_safe_five[
                        mask
                    ],
                ),
            })

        five_pred = (
            five_df
            .copy()
        )

        five_pred[
            "seed"
        ] = seed

        five_pred[
            "d2deep_probability"
        ] = p_d2_five

        five_pred[
            "current_biod2deep_probability"
        ] = p_bio_five

        five_pred[
            "utilitysignedgate43d5_probability"
        ] = p_safe_five

        five_pred[
            "utilitysignedgate43d5_coefficient"
        ] = g_five

        five_pred[
            "effective_signed_strength"
        ] = (
            STRENGTH
            * g_five
        )

        five_pred.to_csv(
            seed_dir
            / "five_gene_predictions.csv",
            index=False,
        )

        # ---------------------------------------------------------------------
        # DRGN — first external use after internal selection
        # ---------------------------------------------------------------------

        result_drgn = (
            reference
            .compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=(
                    training_pool
                ),
                X_training=(
                    X_training
                ),
                y_training=(
                    y_training
                ),
                train_idx=(
                    train_idx
                ),
                val_idx=(
                    val_idx
                ),
                X_external=(
                    X_drgn
                ),
                external_df=(
                    drgn_df
                ),
                external_phys_raw=(
                    drgn_phys_raw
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

        X_gate_drgn = (
            mod43b
            .transform_gate_features(
                raw_drgn,
                prep,
            )
        )

        context_total_drgn = (
            result_drgn[
                "r_core"
            ]
            + result_drgn[
                "delta_semantic"
            ]
        )

        (
            g_drgn,
            z_safe_drgn,
            p_safe_drgn,
        ) = infer_signedgate(
            model=(
                selected_model
            ),
            identity_fallback=(
                selected_fallback
            ),
            X_gate=(
                X_gate_drgn
            ),
            z_d2=(
                result_drgn[
                    "z_d2"
                ]
            ),
            context_total=(
                context_total_drgn
            ),
            device=device,
        )

        p_d2_drgn = np.asarray(
            result_drgn[
                "p_d2"
            ],
            dtype=np.float64,
        )

        z_d2_drgn = np.asarray(
            result_drgn[
                "z_d2"
            ],
            dtype=np.float64,
        )

        p_bio_drgn = np.asarray(
            result_drgn[
                "p_final"
            ],
            dtype=np.float64,
        )

        z_bio_drgn = np.asarray(
            result_drgn[
                "z_final"
            ],
            dtype=np.float64,
        )

        for scope_name in [
            "context_ready_full_2578",
            "mutation_unseen_1662",
            "exact_mutation_seen_916",
        ]:
            mask = drgn_scopes[
                scope_name
            ]

            mod43b.append_metric_rows(
                metric_rows,
                seed=seed,
                benchmark="drgn",
                scope=scope_name,
                y=y_drgn[
                    mask
                ],
                models={
                    "D2Deep": (
                        p_d2_drgn[
                            mask
                        ],
                        z_d2_drgn[
                            mask
                        ],
                    ),
                    "CurrentBioD2Deep": (
                        p_bio_drgn[
                            mask
                        ],
                        z_bio_drgn[
                            mask
                        ],
                    ),
                    "UtilitySignedGate43D5": (
                        p_safe_drgn[
                            mask
                        ],
                        z_safe_drgn[
                            mask
                        ],
                    ),
                },
            )

            gate_rows.append({
                "seed": seed,
                "benchmark": "drgn",
                "scope": scope_name,
                "n": int(
                    mask.sum()
                ),
                "coefficient_mean": float(
                    np.mean(
                        g_drgn[
                            mask
                        ]
                    )
                ),
                "coefficient_sd": float(
                    np.std(
                        g_drgn[
                            mask
                        ],
                        ddof=1,
                    )
                ),
                "frac_coefficient_negative": float(
                    np.mean(
                        g_drgn[
                            mask
                        ]
                        < 0.0
                    )
                ),
                "frac_abs_coefficient_lt_020": float(
                    np.mean(
                        np.abs(
                            g_drgn[
                                mask
                            ]
                        )
                        < 0.20
                    )
                ),
            })

            rescue_rows.append({
                "seed": seed,
                "benchmark": "drgn",
                "scope": (
                    scope_name
                ),
                "comparison": (
                    "UtilitySignedGate43D5_vs_D2Deep"
                ),
                **mod43b.rescue_counts(
                    y_drgn[
                        mask
                    ],
                    p_d2_drgn[
                        mask
                    ],
                    p_safe_drgn[
                        mask
                    ],
                ),
            })

        drgn_pred = (
            drgn_df
            .copy()
        )

        drgn_pred[
            "seed"
        ] = seed

        drgn_pred[
            "d2deep_probability"
        ] = p_d2_drgn

        drgn_pred[
            "current_biod2deep_probability"
        ] = p_bio_drgn

        drgn_pred[
            "utilitysignedgate43d5_probability"
        ] = p_safe_drgn

        drgn_pred[
            "utilitysignedgate43d5_coefficient"
        ] = g_drgn

        drgn_pred[
            "effective_signed_strength"
        ] = (
            STRENGTH
            * g_drgn
        )

        drgn_pred.to_csv(
            seed_dir
            / "drgn_predictions.csv",
            index=False,
        )

        # ---------------------------------------------------------------------
        # seed headline
        # ---------------------------------------------------------------------

        mu = drgn_scopes[
            "mutation_unseen_1662"
        ]

        d2_mu = mod43b.metrics(
            y_drgn[
                mu
            ],
            p_d2_drgn[
                mu
            ],
            z_d2_drgn[
                mu
            ],
        )

        safe_mu = mod43b.metrics(
            y_drgn[
                mu
            ],
            p_safe_drgn[
                mu
            ],
            z_safe_drgn[
                mu
            ],
        )

        print(
            "DRGN unseen selected: "
            f"AUROC Δ {safe_mu['roc_auc']-d2_mu['roc_auc']:+.6f} | "
            f"AUPRC Δ {safe_mu['pr_auc']-d2_mu['pr_auc']:+.6f} | "
            f"F1 Δ {safe_mu['f1']-d2_mu['f1']:+.6f} | "
            f"MCC Δ {safe_mu['mcc']-d2_mu['mcc']:+.6f}"
        )

    # =========================================================================
    # [5/10] Aggregate metric data
    # =========================================================================

    print(
        "\n[5/10] AGGREGATE METRICS"
    )

    metric_df = pd.DataFrame(
        metric_rows
    )

    # Stage43B helper expects model name "SafeGate".
    # Here temporarily remap only for delta calculation.
    metric_for_delta = (
        metric_df.copy()
    )

    metric_for_delta[
        "model"
    ] = metric_for_delta[
        "model"
    ].replace({
        "UtilitySignedGate43D5":
        "SafeGate",
    })

    delta_df = (
        mod43b
        .add_delta_rows(
            metric_for_delta
        )
    )

    delta_df[
        "comparison"
    ] = (
        delta_df[
            "comparison"
        ]
        .str.replace(
            "SafeGate_minus_",
            "UtilitySignedGate43D5_minus_",
            regex=False,
        )
    )

    agg_metric = (
        mod43b
        .aggregate_metrics(
            metric_df
        )
    )

    agg_delta = (
        mod43b
        .aggregate_deltas(
            delta_df
        )
    )

    grid_df = pd.DataFrame(
        grid_rows
    )

    selected_df = pd.DataFrame(
        selected_rows
    )

    gate_df = pd.DataFrame(
        gate_rows
    )

    rescue_df = pd.DataFrame(
        rescue_rows
    )

    # =========================================================================
    # [6/10] Save tables
    # =========================================================================

    print(
        "\n[6/10] SAVE TABLES"
    )

    metric_df.to_csv(
        out_root
        / "per_seed_metrics.csv",
        index=False,
    )

    delta_df.to_csv(
        out_root
        / "paired_deltas.csv",
        index=False,
    )

    agg_metric.to_csv(
        out_root
        / "aggregate_metrics.csv",
        index=False,
    )

    agg_delta.to_csv(
        out_root
        / "aggregate_deltas.csv",
        index=False,
    )

    grid_df.to_csv(
        out_root
        / "utility_grid_results.csv",
        index=False,
    )

    selected_df.to_csv(
        out_root
        / "selected_configs.csv",
        index=False,
    )

    gate_df.to_csv(
        out_root
        / "coefficient_behavior.csv",
        index=False,
    )

    rescue_df.to_csv(
        out_root
        / "rescue_summary.csv",
        index=False,
    )

    # =========================================================================
    # [7/10] Figures
    # =========================================================================

    print(
        "\n[7/10] SAVE SVG FIGURES"
    )

    save_external_delta_figure(
        agg_delta,
        svg_dir,
    )

    save_lambda_figure(
        selected_df,
        svg_dir,
    )

    save_gate_behavior_figure(
        gate_df,
        svg_dir,
    )

    # =========================================================================
    # [8/10] Console summaries
    # =========================================================================

    print(
        "\n"
        + "=" * 180
    )

    print(
        "STAGE 43D-5 — INTERNAL CANONICAL VALIDATION"
    )

    print(
        "=" * 180
    )

    internal = agg_delta[
        (
            agg_delta[
                "benchmark"
            ]
            == "internal"
        )
        & (
            agg_delta[
                "scope"
            ]
            == "canonical_val_662"
        )
    ]

    display_cols = [
        "benchmark",
        "scope",
        "comparison",
        "delta_bce_loss_mean",
        "delta_roc_auc_mean",
        "delta_pr_auc_mean",
        "delta_f1_mean",
        "delta_mcc_mean",
        "delta_recall_mean",
    ]

    print(
        internal[
            [
                c
                for c
                in display_cols
                if c
                in internal.columns
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 180
    )

    print(
        "STAGE 43D-5 — INTERNAL-ONLY UTILITY CONFIG SELECTION"
    )

    print(
        "=" * 180
    )

    print(
        selected_df.to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 180
    )

    print(
        "STAGE 43D-5 — EXTERNAL MUTATION-UNSEEN HEADLINE"
    )

    print(
        "=" * 180
    )

    external = agg_delta[
        (
            (
                (
                    agg_delta[
                        "benchmark"
                    ]
                    == "five_gene"
                )
                & (
                    agg_delta[
                        "scope"
                    ]
                    == "unseen_mutation_461"
                )
            )
            |
            (
                (
                    agg_delta[
                        "benchmark"
                    ]
                    == "drgn"
                )
                & (
                    agg_delta[
                        "scope"
                    ]
                    == "mutation_unseen_1662"
                )
            )
        )
    ]

    print(
        external[
            [
                c
                for c
                in display_cols
                if c
                in external.columns
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 180
    )

    print(
        "STAGE 43D-5 — EXTERNAL SIGNED-COEFFICIENT BEHAVIOR"
    )

    print(
        "=" * 180
    )

    gate_head = (
        gate_df[
            gate_df[
                "scope"
            ].isin(
                [
                    "unseen_mutation_461",
                    "mutation_unseen_1662",
                ]
            )
        ]
        .groupby(
            [
                "benchmark",
                "scope",
            ],
            as_index=False,
        )
        .agg(
            coefficient_mean=(
                "coefficient_mean",
                "mean",
            ),
            coefficient_sd_across_seeds=(
                "coefficient_mean",
                "std",
            ),
            frac_coefficient_negative=(
                "frac_coefficient_negative",
                "mean",
            ),
            frac_abs_coefficient_lt_020=(
                "frac_abs_coefficient_lt_020",
                "mean",
            ),
        )
    )

    print(
        gate_head.to_string(
            index=False
        )
    )

    # =========================================================================
    # [9/10] Summary JSON
    # =========================================================================

    print(
        "\n[9/10] SAVE SUMMARY"
    )

    summary = {
        "stage": "43D-4",
        "experiment": (
            "Signed Selective Context Correction"
        ),
        "protocol": PROTOCOL,
        "split_seed": SPLIT_SEED,
        "model_seeds": [
            int(
                x
            )
            for x
            in args.model_seeds
        ],
        "strength_ceiling": (
            STRENGTH
        ),
        "lambda_utility_grid_internal_only": [
            float(
                x
            )
            for x
            in args.lambda_utility
        ],
        "stage43c_selected_lambdas_frozen": {
            str(seed): {
                "lambda_rank": float(values[0]),
                "lambda_preserve": float(values[1]),
            }
            for seed, values
            in STAGE43C_SELECTED_LAMBDAS.items()
        },
        "signed_coefficient": {
            "range": "[-1,1]",
            "parameterization": "2 * ConservativeSafeGate(x) - 1",
            "strength_ceiling_absolute": float(
                STRENGTH
            ),
        },
        "preserve_margin": (
            args.preserve_margin
        ),
        "preserve_epsilon": (
            args.preserve_epsilon
        ),
        "utility_supervision": {
            "target": "1[(2y-1)*tanh(context_total) >= 0]",
            "magnitude_weight": "abs(tanh(context_total))",
            "class_balance": "internal-train inverse frequency only",
            "external_labels_used": False,
        },
        "selection_policy": {
            "external_used_for_selection": False,
            "composite": (
                "0.35 AUROC + 0.35 AUPRC + 0.15 F1 + 0.15 MCC"
            ),
            "rank_tolerance": (
                args.rank_tolerance
            ),
            "decision_tolerance": (
                args.decision_tolerance
            ),
            "bce_tolerance": (
                args.bce_tolerance
            ),
            "min_composite_gain": (
                args.min_composite_gain
            ),
        },
        "selected_configs": (
            selected_df
            .to_dict(
                orient="records"
            )
        ),
        "aggregate_deltas": (
            agg_delta
            .to_dict(
                orient="records"
            )
        ),
    }

    (
        out_root
        / "stage43d5_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # =========================================================================
    # [10/10] Done
    # =========================================================================

    print(
        "\n[10/10] SAVED OUTPUTS"
    )

    for path in [
        out_root
        / "utility_grid_results.csv",
        out_root
        / "selected_configs.csv",
        out_root
        / "per_seed_metrics.csv",
        out_root
        / "paired_deltas.csv",
        out_root
        / "aggregate_metrics.csv",
        out_root
        / "aggregate_deltas.csv",
        out_root
        / "coefficient_behavior.csv",
        out_root
        / "rescue_summary.csv",
        out_root
        / "stage43d5_summary.json",
        svg_dir
        / "stage43d5_unseen_metric_delta.svg",
        svg_dir
        / "stage43d5_selected_lambda_utility.svg",
        svg_dir
        / "stage43d5_coefficient_behavior.svg",
    ]:
        print(
            path
        )

    print(
        "\n"
        + "=" * 180
    )

    print(
        "STAGE 43D-5: COMPLETE"
    )

    print(
        "=" * 180
    )


if __name__ == "__main__":
    main()
