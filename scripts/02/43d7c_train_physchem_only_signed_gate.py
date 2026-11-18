#!/usr/bin/env python3
# -*- coding: utf-8 -*-

r"""
================================================================================
Stage 43D-7C — PhysChem-Only Signed Reliability Gate
================================================================================

Purpose
-------
Stage43D-7A identified r_phys as the dominant high-amplitude rescue/harm
component. Stage43D-7C allowed both PhysChem and Rest to move, but the seed42
smoke test mainly changed Rest:

    s_phys ≈ 0.983
    s_rest ≈ 0.728

Therefore Stage43D-7C did not isolate the PhysChem-specific hypothesis.

Stage43D-7C is the direct causal test:

    ONLY PhysChem is learnable.
    Rest context is fixed at coefficient 1.

Model
-----
    rest_context
        = r_core + delta_semantic - r_phys

    z =
        z_d2
        + 0.2 * tanh(
            s_phys * r_phys
            + rest_context
        )

    s_phys in [-1,1]

Identity CurrentBioD2Deep:
    s_phys = 1

Architecture
------------
One inherited Stage43B ConservativeSafeGate:

    11 -> 16 -> 8 -> 1 -> sigmoid
    s_phys = 2*g_phys - 1

This uses half the controller count of Stage43D-7C.

Training
--------
No new loss.
No new hyperparameter grid.

Frozen Stage43C objective:

    L =
        L_BCE
        + lambda_rank(seed) * L_rank
        + lambda_preserve(seed) * L_preserve

Checkpoint selection:
    INTERNAL canonical validation only.

Five-Gene / DRGN:
    repeated external development/evaluation only.

Location
--------
pythonProject/scripts/02/43d7c_train_physchem_only_signed_gate.py

Run
---
cd D:\1\D2Deep-PLUS\pythonProject

Smoke:
python .\scripts\02\43d7c_train_physchem_only_signed_gate.py --model-seeds 42

Full:
python .\scripts\02\43d7c_train_physchem_only_signed_gate.py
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

    # Stage43D-7C preserve objective — inherited.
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

    unsupported = [
        int(seed)
        for seed in args.model_seeds
        if int(seed) not in STAGE43C_SELECTED_LAMBDAS
    ]

    if unsupported:
        raise ValueError(
            "Stage43D-7C inherits frozen Stage43D-7C lambdas only for seeds "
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



class PhysChemOnlySignedGate(nn.Module):
    """
    One inherited Stage43B signed controller for PhysChem only.
    Rest context is fixed at coefficient 1.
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

        self.phys_gate = mod43b.ConservativeSafeGate(
            input_dim=input_dim,
            dropout=dropout,
            init_bias=init_bias,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g_phys = self.phys_gate(x)

        s_phys = (
            2.0 * g_phys
            - 1.0
        )

        # Frozen complementary context.
        s_rest = torch.ones_like(
            s_phys
        )

        return (
            s_phys,
            s_rest,
        )


@torch.no_grad()
def infer_physchem_only_gate(
    *,
    model,
    identity_fallback: bool,
    X_gate: np.ndarray,
    z_d2: np.ndarray,
    r_phys: np.ndarray,
    rest_context: np.ndarray,
    device,
):
    X_gate = np.asarray(X_gate, dtype=np.float32)
    z_d2 = np.asarray(z_d2, dtype=np.float64)
    r_phys = np.asarray(r_phys, dtype=np.float64)
    rest_context = np.asarray(rest_context, dtype=np.float64)

    if not (
        len(X_gate)
        == len(z_d2)
        == len(r_phys)
        == len(rest_context)
    ):
        raise AssertionError(
            "PhysChem-vs-rest mixer input lengths do not match."
        )

    if identity_fallback:
        s_phys = np.ones(len(z_d2), dtype=np.float64)
        s_rest = np.ones(len(z_d2), dtype=np.float64)
    else:
        model.eval()
        x = torch.from_numpy(X_gate).to(device)
        s_phys_t, s_rest_t = model(x)

        s_phys = (
            s_phys_t.detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        s_rest = (
            s_rest_t.detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    for name, values in [
        ("s_phys", s_phys),
        ("s_rest", s_rest),
    ]:
        if (
            np.any(values < -1.000001)
            or np.any(values > 1.000001)
        ):
            raise AssertionError(
                f"{name} left [-1,1]."
            )

    s_phys = np.clip(s_phys, -1.0, 1.0)
    s_rest = np.clip(s_rest, -1.0, 1.0)

    rest_fixed_error = float(
        np.max(
            np.abs(
                s_rest
                - 1.0
            )
        )
    )

    if rest_fixed_error > 1e-7:
        raise AssertionError(
            "Stage43D-7C Rest coefficient changed from 1: "
            f"max_abs_error={rest_fixed_error:.3e}"
        )

    mixed_context = (
        s_phys * r_phys
        + s_rest * rest_context
    )

    z_mix = (
        z_d2
        + STRENGTH
        * np.tanh(mixed_context)
    )

    p_mix = 1.0 / (
        1.0
        + np.exp(
            -np.clip(
                z_mix,
                -60.0,
                60.0,
            )
        )
    )

    return (
        s_phys,
        s_rest,
        z_mix,
        p_mix,
    )



def extract_physchem_and_rest_context(
    *,
    result: dict,
    raw_frame: pd.DataFrame,
    tolerance: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Extract frozen r_phys; define the exact complementary CurrentBio context.

    rest_context = r_core + delta_semantic - r_phys
    """

    if "r_phys" in result:
        r_phys = np.asarray(
            result["r_phys"],
            dtype=np.float64,
        )
    elif "r_phys" in raw_frame.columns:
        r_phys = pd.to_numeric(
            raw_frame["r_phys"],
            errors="raise",
        ).to_numpy(np.float64)
    else:
        raise KeyError(
            "Cannot locate frozen r_phys."
        )

    r_core = np.asarray(
        result["r_core"],
        dtype=np.float64,
    )
    delta_semantic = np.asarray(
        result["delta_semantic"],
        dtype=np.float64,
    )
    z_d2 = np.asarray(
        result["z_d2"],
        dtype=np.float64,
    )
    z_final = np.asarray(
        result["z_final"],
        dtype=np.float64,
    )

    if not (
        len(r_phys)
        == len(r_core)
        == len(delta_semantic)
        == len(z_d2)
        == len(z_final)
    ):
        raise AssertionError(
            "Frozen PhysChem/rest component lengths do not match."
        )

    if not np.all(np.isfinite(r_phys)):
        raise AssertionError(
            "Non-finite r_phys detected."
        )

    rest_context = (
        r_core
        + delta_semantic
        - r_phys
    )

    z_identity = (
        z_d2
        + STRENGTH
        * np.tanh(
            r_phys
            + rest_context
        )
    )

    identity_error = float(
        np.max(
            np.abs(
                z_identity
                - z_final
            )
        )
    )

    if identity_error > tolerance:
        raise AssertionError(
            "PhysChem-vs-rest identity reconstruction failed: "
            f"{identity_error:.6e} > {tolerance:.6e}"
        )

    return (
        r_phys,
        rest_context,
        identity_error,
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
    r_phys_complete: np.ndarray,
    rest_context_complete: np.ndarray,
    val_local_mask: np.ndarray,
    internal_global_indices: np.ndarray,
    val_global_indices: np.ndarray,
    z_current_val_all: np.ndarray,
    device,
):
    """Apply PhysChem-vs-rest mixer on context-complete validation rows."""

    (
        s_phys_all,
        s_rest_all,
        z_mix_complete_all,
        _,
    ) = infer_physchem_only_gate(
        model=model,
        identity_fallback=identity_fallback,
        X_gate=X_gate,
        z_d2=z_d2_complete,
        r_phys=r_phys_complete,
        rest_context=rest_context_complete,
        device=device,
    )

    val_pos = {
        int(g): i
        for i, g
        in enumerate(
            val_global_indices.tolist()
        )
    }

    z_mix_val_all = np.asarray(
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

        if global_idx not in val_pos:
            raise AssertionError(
                f"Validation global index missing: {global_idx}"
            )

        z_mix_val_all[
            val_pos[global_idx]
        ] = float(
            z_mix_complete_all[
                local_pos
            ]
        )

    p_mix_val_all = mod43b.sigmoid_np(
        z_mix_val_all
    )

    return (
        s_phys_all,
        s_rest_all,
        z_mix_val_all,
        p_mix_val_all,
    )


# =============================================================================
# 4. Stage43D-7C losses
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
    X_gate: np.ndarray,
    z_d2: np.ndarray,
    r_phys: np.ndarray,
    rest_context: np.ndarray,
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
    """Train one fixed PhysChem-vs-rest signed reliability mixer."""

    seed_all(seed)

    X_gate = np.asarray(X_gate, dtype=np.float32)
    z_d2 = np.asarray(z_d2, dtype=np.float32)
    r_phys = np.asarray(r_phys, dtype=np.float32)
    rest_context = np.asarray(
        rest_context,
        dtype=np.float32,
    )
    y = np.asarray(y, dtype=np.float32)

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

    model = PhysChemOnlySignedGate(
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
            seed * 100000 + epoch
        )
        rng.shuffle(order)

        epoch_total = []
        epoch_bce = []
        epoch_rank = []
        epoch_preserve = []

        epoch_phys_mean = []
        epoch_rest_mean = []
        epoch_phys_neg = []
        epoch_rest_neg = []
        epoch_phys_near0 = []
        epoch_rest_near0 = []
        epoch_opposite_sign = []
        epoch_abs_gap = []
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
                X_gate[idx]
            ).to(device)
            zdb = torch.from_numpy(
                z_d2[idx]
            ).to(device)
            rpb = torch.from_numpy(
                r_phys[idx]
            ).to(device)
            rrb = torch.from_numpy(
                rest_context[idx]
            ).to(device)
            yb = torch.from_numpy(
                y[idx]
            ).to(device)

            (
                s_phys,
                s_rest,
            ) = model(xb)

            mixed_context = (
                s_phys * rpb
                + s_rest * rrb
            )

            z_mix = (
                zdb
                + STRENGTH
                * torch.tanh(
                    mixed_context
                )
            )

            loss_bce = bce_fn(
                z_mix,
                yb,
            )

            loss_rank = pairwise_ranking_loss(
                z_mix,
                yb,
            )

            (
                loss_preserve,
                n_protected,
            ) = preserve_d2deep_loss(
                z_mix,
                zdb,
                yb,
                preserve_margin=(
                    args.preserve_margin
                ),
                preserve_epsilon=(
                    args.preserve_epsilon
                ),
            )

            loss = (
                loss_bce
                + lambda_rank * loss_rank
                + lambda_preserve
                * loss_preserve
            )

            optimizer.zero_grad(
                set_to_none=True
            )
            loss.backward()
            optimizer.step()

            sp = s_phys.detach()
            sr = s_rest.detach()

            epoch_total.append(
                float(loss.detach().cpu())
            )
            epoch_bce.append(
                float(loss_bce.detach().cpu())
            )
            epoch_rank.append(
                float(loss_rank.detach().cpu())
            )
            epoch_preserve.append(
                float(loss_preserve.detach().cpu())
            )

            epoch_phys_mean.append(
                float(sp.mean().cpu())
            )
            epoch_rest_mean.append(
                float(sr.mean().cpu())
            )
            epoch_phys_neg.append(
                float(
                    (sp < 0.0)
                    .float()
                    .mean()
                    .cpu()
                )
            )
            epoch_rest_neg.append(
                float(
                    (sr < 0.0)
                    .float()
                    .mean()
                    .cpu()
                )
            )
            epoch_phys_near0.append(
                float(
                    (
                        torch.abs(sp)
                        < 0.20
                    )
                    .float()
                    .mean()
                    .cpu()
                )
            )
            epoch_rest_near0.append(
                float(
                    (
                        torch.abs(sr)
                        < 0.20
                    )
                    .float()
                    .mean()
                    .cpu()
                )
            )
            epoch_opposite_sign.append(
                float(
                    (
                        sp * sr
                        < 0.0
                    )
                    .float()
                    .mean()
                    .cpu()
                )
            )
            epoch_abs_gap.append(
                float(
                    torch.abs(
                        sp - sr
                    )
                    .mean()
                    .cpu()
                )
            )
            epoch_n_protected.append(
                n_protected
            )

        model.eval()

        (
            _,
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
            rest_context_complete=(
                rest_context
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
            "train_total_loss": float(
                np.mean(epoch_total)
            ),
            "train_bce": float(
                np.mean(epoch_bce)
            ),
            "train_rank_loss": float(
                np.mean(epoch_rank)
            ),
            "train_preserve_loss": float(
                np.mean(epoch_preserve)
            ),
            "train_phys_coefficient_mean": float(
                np.mean(epoch_phys_mean)
            ),
            "train_rest_coefficient_mean": float(
                np.mean(epoch_rest_mean)
            ),
            "train_phys_negative_frac": float(
                np.mean(epoch_phys_neg)
            ),
            "train_rest_negative_frac": float(
                np.mean(epoch_rest_neg)
            ),
            "train_phys_near_zero_frac": float(
                np.mean(epoch_phys_near0)
            ),
            "train_rest_near_zero_frac": float(
                np.mean(epoch_rest_near0)
            ),
            "train_opposite_sign_frac": float(
                np.mean(epoch_opposite_sign)
            ),
            "train_mean_abs_component_gap": float(
                np.mean(epoch_abs_gap)
            ),
            "train_protected_mean_per_batch": float(
                np.mean(epoch_n_protected)
            ),
            "val_bce": (
                val_metrics["bce_loss"]
            ),
            "val_roc_auc": (
                val_metrics["roc_auc"]
            ),
            "val_pr_auc": (
                val_metrics["pr_auc"]
            ),
            "val_f1": (
                val_metrics["f1"]
            ),
            "val_mcc": (
                val_metrics["mcc"]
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
            best_epoch = int(epoch)
            best_metrics = dict(
                val_metrics
            )
            best_composite = float(
                val_composite
            )
            best_source = (
                "learned_physchem_only_signed_gate"
            )
            bad_epochs = 0
        else:
            bad_epochs += 1

        if (
            best_state is not None
            and bad_epochs >= args.patience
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
        "lambda_rank": float(
            lambda_rank
        ),
        "lambda_preserve": float(
            lambda_preserve
        ),
    }


# =============================================================================
# 6. Stage43D-7C external results / figures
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
            == "PhysChemOnlyGate43D7C_minus_D2Deep"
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
        "Δ metric (Stage43D-7C − D2Deep)"
    )

    ax.set_title(
        "Stage43D-7C · External Mutation-Unseen"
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
        / "stage43d7c_unseen_metric_delta.svg",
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
        figsize=(7.4, 4.7)
    )

    x = selected_df[
        "lambda_rank"
    ].to_numpy(
        float
    )

    y = selected_df[
        "lambda_preserve"
    ].to_numpy(
        float
    )

    ax.scatter(
        x,
        y,
        s=72,
    )

    for _, row in selected_df.iterrows():
        ax.annotate(
            f"seed {int(row['seed'])}",
            (
                float(
                    row[
                        "lambda_rank"
                    ]
                ),
                float(
                    row[
                        "lambda_preserve"
                    ]
                ),
            ),
            xytext=(5, 5),
            textcoords="offset points",
        )

    ax.set_xlabel(
        "Inherited Stage43C λ_rank"
    )

    ax.set_ylabel(
        "Inherited Stage43C λ_preserve"
    )

    ax.set_title(
        "Stage43D-7C · Frozen Stage43C λ inherited by Stage43D-7C"
    )

    ax.grid(
        alpha=0.22
    )

    fig.tight_layout()

    fig.savefig(
        svg_dir
        / "stage43d7c_fixed_stage43c_lambda.svg",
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
        figsize=(8.0, 4.9)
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

    for benchmark, scope, xpos in groups:
        sub = target[
            (
                target["benchmark"]
                == benchmark
            )
            & (
                target["scope"]
                == scope
            )
        ]

        if sub.empty:
            continue

        jitter = np.linspace(
            -0.06,
            0.06,
            len(sub),
        )

        ax.scatter(
            np.full(
                len(sub),
                xpos - 0.12,
            )
            + jitter,
            sub[
                "phys_coefficient_mean"
            ],
            marker="o",
            s=48,
            label=(
                "PhysChem coefficient"
                if xpos == 0
                else None
            ),
        )

        ax.scatter(
            np.full(
                len(sub),
                xpos + 0.12,
            )
            + jitter,
            sub[
                "rest_coefficient_mean"
            ],
            marker="s",
            s=48,
            label=(
                "Rest coefficient (fixed = 1)"
                if xpos == 0
                else None
            ),
        )

    ax.axhline(0.0, linewidth=1.0)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(
        [
            "Five-Gene unseen",
            "DRGN unseen",
        ]
    )
    ax.set_ylabel(
        "Mean signed reliability coefficient"
    )
    ax.set_ylim(-1.03, 1.03)
    ax.set_title(
        "Stage43D-7C · PhysChem-Only Reliability Control"
    )
    ax.legend(frameon=False)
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
        ].set_visible(False)

    fig.tight_layout()
    fig.savefig(
        svg_dir
        / "stage43d7c_component_behavior.svg",
        format="svg",
        bbox_inches="tight",
    )
    plt.close(fig)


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
        "STAGE 43D-7C — PHYSCHEM-ONLY SIGNED RELIABILITY GATE"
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
        "Reliability coefficient: s_phys in [-1,1] | s_rest fixed at 1"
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
        / "stage43d7c_physchem_only_signed_gate"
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
        "\n[4/10] FIXED SIGNED-CONTROLLER TRAINING + SELECTED EXTERNAL EVALUATION"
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

        component_identity_z = (
            np.asarray(
                result_internal[
                    "z_d2"
                ],
                dtype=np.float64,
            )
            + STRENGTH
            * np.tanh(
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
        )

        component_identity_error = float(
            np.max(
                np.abs(
                    component_identity_z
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
            component_identity_error
            > args.reconstruction_tolerance
        ):
            raise AssertionError(
                "Stage43D-7C identity formula does not reconstruct CurrentBio: "
                f"max_abs_error={component_identity_error:.3e}"
            )

        print(
            "Component identity QC: "
            f"max_abs_error={component_identity_error:.3e}"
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

        (
            r_phys_internal,
            rest_context_internal,
            phys_rest_identity_error,
        ) = extract_physchem_and_rest_context(
            result=result_internal,
            raw_frame=raw_internal,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        print(
            "PhysChem/rest identity QC: "
            f"max_abs_error={phys_rest_identity_error:.3e}"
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
        # Stage43D-7C fixed per-seed configuration.
        # lambda_rank / lambda_preserve are inherited from frozen Stage43C.
        # No new lambda grid is searched.
        # ---------------------------------------------------------------------

        (
            selected_lr,
            selected_lp,
        ) = STAGE43C_SELECTED_LAMBDAS[
            int(
                seed
            )
        ]

        print(
            "FIXED CONFIG: "
            f"λ_rank={selected_lr:.3f} | "
            f"λ_preserve={selected_lp:.3f} | "
            "PhysChem-only signed coefficient; Rest fixed at 1"
        )

        selected = train_one_config(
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
            X_gate=(
                X_gate_internal
            ),
            z_d2=(
                result_internal[
                    "z_d2"
                ]
            ),
            r_phys=(
                r_phys_internal
            ),
            rest_context=(
                rest_context_internal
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

        best_m = selected[
            "best_metrics"
        ]

        config_row = {
            "seed": seed,
            "lambda_rank": float(
                selected_lr
            ),
            "lambda_preserve": float(
                selected_lp
            ),
            "best_source": (
                selected[
                    "best_source"
                ]
            ),
            "identity_fallback": int(
                selected[
                    "identity_fallback"
                ]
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
            "val_bce": (
                best_m[
                    "bce_loss"
                ]
            ),
            "val_roc_auc": (
                best_m[
                    "roc_auc"
                ]
            ),
            "val_pr_auc": (
                best_m[
                    "pr_auc"
                ]
            ),
            "val_f1": (
                best_m[
                    "f1"
                ]
            ),
            "val_mcc": (
                best_m[
                    "mcc"
                ]
            ),
        }

        grid_rows.append(
            config_row
        )

        selected_model = selected[
            "model"
        ]

        selected_fallback = bool(
            selected[
                "identity_fallback"
            ]
        )

        print(
            "SELECTED INTERNAL CHECKPOINT: "
            f"source={selected['best_source']} | "
            f"epoch={selected['best_epoch']} | "
            f"ΔComposite={selected['composite_gain']:+.6f} | "
            f"AUROC={best_m['roc_auc']:.6f} | "
            f"AUPRC={best_m['pr_auc']:.6f}"
        )

        selected_row = {
            "seed": seed,
            "lambda_rank": (
                float(
                    selected_lr
                )
            ),
            "lambda_preserve": (
                float(
                    selected_lp
                )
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
                "coefficient_range": (
                    "s_phys in [-1,1]; s_rest fixed at 1"
                ),
                "coefficient_parameterization": (
                    "one inherited ConservativeSafeGate for PhysChem; Rest fixed at 1; s=2g-1"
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
                    "one inherited 11-16-8-1 ConservativeSafeGate; half the controller count of Stage43D-7B"
                ),
                "selection": (
                    "internal canonical validation only"
                ),
            },
            seed_dir
            / "best_physchem_only_gate.pt",
        )

        # ---------------------------------------------------------------------
        # Internal validation selected model
        # ---------------------------------------------------------------------

        (
            s_phys_internal,
            s_rest_internal,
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
            r_phys_complete=(
                r_phys_internal
            ),
            rest_context_complete=(
                rest_context_internal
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
                "PhysChemOnlyGate43D7C": (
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
            "physchemonly43d7c_probability": (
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

        (
            r_phys_five,
            rest_context_five,
            phys_rest_five_error,
        ) = extract_physchem_and_rest_context(
            result=result_five,
            raw_frame=raw_five,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        X_gate_five = (
            mod43b
            .transform_gate_features(
                raw_five,
                prep,
            )
        )

        (
            s_phys_five,
            s_rest_five,
            z_safe_five,
            p_safe_five,
        ) = infer_physchem_only_gate(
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
            r_phys=(
                r_phys_five
            ),
            rest_context=(
                rest_context_five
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
                    "PhysChemOnlyGate43D7C": (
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
                "phys_coefficient_mean": float(
                    np.mean(
                        s_phys_five[
                            mask
                        ]
                    )
                ),
                "rest_coefficient_mean": float(
                    np.mean(
                        s_rest_five[
                            mask
                        ]
                    )
                ),
                "phys_coefficient_sd": float(
                    np.std(
                        s_phys_five[
                            mask
                        ],
                        ddof=1,
                    )
                ),
                "rest_coefficient_sd": float(
                    np.std(
                        s_rest_five[
                            mask
                        ],
                        ddof=1,
                    )
                ),
                "frac_phys_negative": float(
                    np.mean(
                        s_phys_five[
                            mask
                        ]
                        < 0.0
                    )
                ),
                "frac_rest_negative": float(
                    np.mean(
                        s_rest_five[
                            mask
                        ]
                        < 0.0
                    )
                ),
                "frac_phys_near_zero": float(
                    np.mean(
                        np.abs(
                            s_phys_five[
                                mask
                            ]
                        )
                        < 0.20
                    )
                ),
                "frac_rest_near_zero": float(
                    np.mean(
                        np.abs(
                            s_rest_five[
                                mask
                            ]
                        )
                        < 0.20
                    )
                ),
                "frac_opposite_sign": float(
                    np.mean(
                        s_phys_five[
                            mask
                        ]
                        * s_rest_five[
                            mask
                        ]
                        < 0.0
                    )
                ),
                "mean_abs_component_gap": float(
                    np.mean(
                        np.abs(
                            s_phys_five[
                                mask
                            ]
                            - s_rest_five[
                                mask
                            ]
                        )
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
                    "PhysChemOnlyGate43D7C_vs_D2Deep"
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
            "physchemonly43d7c_probability"
        ] = p_safe_five

        five_pred[
            "physchemonly43d7c_phys_coefficient"
        ] = s_phys_five

        five_pred[
            "physchemonly43d7c_rest_coefficient"
        ] = s_rest_five

        five_pred[
            "physchemonly43d7c_mixed_context"
        ] = (
            s_phys_five
            * r_phys_five
            + s_rest_five
            * rest_context_five
        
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

        (
            r_phys_drgn,
            rest_context_drgn,
            phys_rest_drgn_error,
        ) = extract_physchem_and_rest_context(
            result=result_drgn,
            raw_frame=raw_drgn,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        X_gate_drgn = (
            mod43b
            .transform_gate_features(
                raw_drgn,
                prep,
            )
        )

        (
            s_phys_drgn,
            s_rest_drgn,
            z_safe_drgn,
            p_safe_drgn,
        ) = infer_physchem_only_gate(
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
            r_phys=(
                r_phys_drgn
            ),
            rest_context=(
                rest_context_drgn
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
                    "PhysChemOnlyGate43D7C": (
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
                "phys_coefficient_mean": float(
                    np.mean(
                        s_phys_drgn[
                            mask
                        ]
                    )
                ),
                "rest_coefficient_mean": float(
                    np.mean(
                        s_rest_drgn[
                            mask
                        ]
                    )
                ),
                "phys_coefficient_sd": float(
                    np.std(
                        s_phys_drgn[
                            mask
                        ],
                        ddof=1,
                    )
                ),
                "rest_coefficient_sd": float(
                    np.std(
                        s_rest_drgn[
                            mask
                        ],
                        ddof=1,
                    )
                ),
                "frac_phys_negative": float(
                    np.mean(
                        s_phys_drgn[
                            mask
                        ]
                        < 0.0
                    )
                ),
                "frac_rest_negative": float(
                    np.mean(
                        s_rest_drgn[
                            mask
                        ]
                        < 0.0
                    )
                ),
                "frac_phys_near_zero": float(
                    np.mean(
                        np.abs(
                            s_phys_drgn[
                                mask
                            ]
                        )
                        < 0.20
                    )
                ),
                "frac_rest_near_zero": float(
                    np.mean(
                        np.abs(
                            s_rest_drgn[
                                mask
                            ]
                        )
                        < 0.20
                    )
                ),
                "frac_opposite_sign": float(
                    np.mean(
                        s_phys_drgn[
                            mask
                        ]
                        * s_rest_drgn[
                            mask
                        ]
                        < 0.0
                    )
                ),
                "mean_abs_component_gap": float(
                    np.mean(
                        np.abs(
                            s_phys_drgn[
                                mask
                            ]
                            - s_rest_drgn[
                                mask
                            ]
                        )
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
                    "PhysChemOnlyGate43D7C_vs_D2Deep"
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
            "physchemonly43d7c_probability"
        ] = p_safe_drgn

        drgn_pred[
            "physchemonly43d7c_phys_coefficient"
        ] = s_phys_drgn

        drgn_pred[
            "physchemonly43d7c_rest_coefficient"
        ] = s_rest_drgn

        drgn_pred[
            "physchemonly43d7c_mixed_context"
        ] = (
            s_phys_drgn
            * r_phys_drgn
            + s_rest_drgn
            * rest_context_drgn
        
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
        "PhysChemOnlyGate43D7C":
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
            "PhysChemOnlyGate43D7C_minus_",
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
        / "training_config_results.csv",
        index=False,
    )

    selected_df.to_csv(
        out_root
        / "selected_configs.csv",
        index=False,
    )

    gate_df.to_csv(
        out_root
        / "component_coefficient_behavior.csv",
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
        "STAGE 43D-7C — INTERNAL CANONICAL VALIDATION"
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
        "STAGE 43D-7C — FROZEN STAGE43C LAMBDAS"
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
        "STAGE 43D-7C — EXTERNAL MUTATION-UNSEEN HEADLINE"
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
        "STAGE 43D-7C — EXTERNAL PHYSCHEM-ONLY COEFFICIENT BEHAVIOR"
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
            phys_coefficient_mean=(
                "phys_coefficient_mean",
                "mean",
            ),
            rest_coefficient_mean=(
                "rest_coefficient_mean",
                "mean",
            ),
            phys_sd_across_seeds=(
                "phys_coefficient_mean",
                "std",
            ),
            rest_sd_across_seeds=(
                "rest_coefficient_mean",
                "std",
            ),
            frac_phys_negative=(
                "frac_phys_negative",
                "mean",
            ),
            frac_rest_negative=(
                "frac_rest_negative",
                "mean",
            ),
            frac_opposite_sign=(
                "frac_opposite_sign",
                "mean",
            ),
            mean_abs_component_gap=(
                "mean_abs_component_gap",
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
        "stage": "43D-7C",
        "experiment": (
            "PhysChem-Only Signed Reliability Gate"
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
        "stage43c_selected_lambdas_frozen": {
            str(seed): {
                "lambda_rank": float(values[0]),
                "lambda_preserve": float(values[1]),
            }
            for seed, values
            in STAGE43C_SELECTED_LAMBDAS.items()
        },
        "physchem_only_signed_gate": {
            "learned_component": "r_phys",
            "fixed_component": (
                "rest_context = r_core + delta_semantic - r_phys"
            ),
            "controller_count": 1,
            "coefficient_range": "s_phys in [-1,1]",
            "fixed_rest_coefficient": 1.0,
            "parameterization": (
                "one inherited ConservativeSafeGate; s_phys=2g-1"
            ),
            "final_logit": (
                "z_d2 + 0.2*tanh(s_phys*r_phys + rest_context)"
            ),
            "identity_fallback": (
                "s_phys=1 -> exact CurrentBioD2Deep"
            ),
            "rationale": (
                "Stage43D-7A implicated r_phys; Stage43D-7B mainly altered Rest, "
                "so Stage43D-7C freezes Rest and directly tests PhysChem reliability."
            ),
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
        / "stage43d7c_summary.json"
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
        / "training_config_results.csv",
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
        / "component_coefficient_behavior.csv",
        out_root
        / "rescue_summary.csv",
        out_root
        / "stage43d7c_summary.json",
        svg_dir
        / "stage43d7c_unseen_metric_delta.svg",
        svg_dir
        / "stage43d7c_fixed_stage43c_lambda.svg",
        svg_dir
        / "stage43d7c_component_behavior.svg",
    ]:
        print(
            path
        )

    print(
        "\n"
        + "=" * 180
    )

    print(
        "STAGE 43D-7C: COMPLETE"
    )

    print(
        "=" * 180
    )


if __name__ == "__main__":
    main()
