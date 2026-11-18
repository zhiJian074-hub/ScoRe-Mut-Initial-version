#!/usr/bin/env python3
# -*- coding: utf-8 -*-

r"""
================================================================================
Stage 43C — Ranking + Preserve Conservative SafeGate
================================================================================

核心目标
--------
Stage43B 已经验证：
    仅使用 BCE 学习 Conservative SafeGate 时，
    Gate 能轻微改善 calibration / MCC，
    但不足以稳定解决 AUROC / AUPRC ranking gap。

Stage43C 保持模型结构不变，只修改训练信号：

    L_total
        = L_BCE
        + lambda_rank * L_rank
        + lambda_preserve * L_preserve

其中：

1) BCE
    保持基本分类与概率拟合。

2) Pairwise Ranking Loss
    显式要求：
        z_positive > z_negative

    L_rank = mean softplus(-(z_pos - z_neg))

    目标：
        直接增强 AUROC / AUPRC 所需要的排序能力。

3) Preserve-D2Deep Loss
    仅保护 D2Deep 已经正确且 margin 足够高的样本。

    m_D    = (2y - 1) * z_D
    m_safe = (2y - 1) * z_safe

    当 m_D >= preserve_margin：
        L_preserve =
            mean relu(m_D - m_safe - preserve_epsilon)

    目标：
        防止 biological context 把 D2Deep 原本高置信正确样本误伤，
        尤其针对 Stage43A 中观察到的 TN -> FP。

模型结构
--------
仍然使用 Stage43B 的 11D Conservative SafeGate：

    11 -> 16 -> 8 -> 1 -> sigmoid

最终：
    z_safe =
        z_d2
        + 0.2 * g(x) * tanh(r_context)

限制：
    0 <= g(x) <= 1

因此 Stage43C 仍然只能“削弱”当前 context correction，
不能把 correction 放大到 0.2 以上。

开发政策
--------
- canonical_grouped
- split seed = 42
- model seeds = 42..46
- 上游 D2Deep / BioD2Deep 全冻结
- SafeGate 只在内部 6608 training pool 上训练
- Five-Gene / DRGN 不参与 gradient / lambda 选择 / checkpoint 选择
- lambda_rank / lambda_preserve 只根据 internal canonical validation 选择
- 每个 seed 独立选择最优 lambda 组合
- identity CurrentBioD2Deep 始终作为安全 fallback

内部 checkpoint / hyperparameter selection
------------------------------------------
不再只按 BCE 选择。

Candidate 首先必须满足：
    AUROC >= CurrentBioD2Deep AUROC - rank_tolerance
    AUPRC >= CurrentBioD2Deep AUPRC - rank_tolerance
    F1    >= CurrentBioD2Deep F1    - decision_tolerance
    MCC   >= CurrentBioD2Deep MCC   - decision_tolerance
    BCE   <= CurrentBioD2Deep BCE   + bce_tolerance

在满足约束的候选中，按：

    composite =
        0.35 * AUROC
        + 0.35 * AUPRC
        + 0.15 * F1
        + 0.15 * MCC

选择。

只有 learned candidate 的 composite 真正超过 CurrentBioD2Deep
才接受；否则 fallback 到 g=1。

默认内部 grid
-------------
lambda_rank:
    0.05, 0.10, 0.20

lambda_preserve:
    0.02, 0.05, 0.10

共 9 个组合 / seed。

运行
----
python .\scripts\43c_train_rank_preserve_safegate.py

快速单 seed：
python .\scripts\43c_train_rank_preserve_safegate.py --model-seeds 45

输出
----
outputs/final/stage43c_rank_preserve_safegate/
    grid_search_results.csv
    selected_configs.csv
    per_seed_metrics.csv
    paired_deltas.csv
    aggregate_metrics.csv
    aggregate_deltas.csv
    gate_behavior.csv
    rescue_summary.csv
    stage43c_summary.json
    seedXX/
        best_safegate.pt
        selected_config.json
        gate_preprocessing.json
        selected_training_history.csv
        internal_validation_predictions.csv
        five_gene_predictions.csv
        drgn_predictions.csv

SVG
---
svg/
    stage43c_unseen_metric_delta.svg
    stage43c_selected_lambda.svg
    stage43c_gate_behavior.svg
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
        default=Path(__file__).resolve().parents[1],
    )

    ap.add_argument(
        "--model-seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
    )

    # ------------------------------------------------------------
    # Gate optimization
    # ------------------------------------------------------------
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--gate-init-bias", type=float, default=3.0)

    # ------------------------------------------------------------
    # Stage43C loss grid
    # ------------------------------------------------------------
    ap.add_argument(
        "--lambda-rank",
        nargs="+",
        type=float,
        default=[0.05, 0.10, 0.20],
    )

    ap.add_argument(
        "--lambda-preserve",
        nargs="+",
        type=float,
        default=[0.02, 0.05, 0.10],
    )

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

    # ------------------------------------------------------------
    # Internal model-selection constraints
    # ------------------------------------------------------------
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

    return ap.parse_args()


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
    context-complete validation rows:
        用 Gate 输出。

    context-incomplete validation rows:
        保持 CurrentBioD2Deep。

    返回：
        gate_complete_all
        z_safe_val_all
        p_safe_val_all
    """
    g_all, z_safe_complete_all, _ = mod43b.infer_safegate(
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

    z_safe_val_all = (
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

        z_safe_val_all[
            val_pos[global_idx]
        ] = float(
            z_safe_complete_all[
                local_pos
            ]
        )

    p_safe_val_all = mod43b.sigmoid_np(
        z_safe_val_all
    )

    return (
        g_all,
        z_safe_val_all,
        p_safe_val_all,
    )


# =============================================================================
# 4. Stage43C losses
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
    每个 lambda 组合从相同 initialization 开始。
    epoch checkpoint 仅根据 internal validation constraints + composite 选择。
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

    model = mod43b.ConservativeSafeGate(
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

    # ------------------------------------------------------------
    # identity CurrentBio 始终是安全 baseline
    # ------------------------------------------------------------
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

        # 所有 lambda 组合同 seed / epoch 使用相同 order，
        # 保证 grid 比较公平。
        rng = np.random.default_rng(
            seed * 100000
            + epoch
        )
        rng.shuffle(order)

        epoch_total = []
        epoch_bce = []
        epoch_rank = []
        epoch_preserve = []
        epoch_gate = []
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

            ctb = torch.from_numpy(
                context_total[idx]
            ).to(device)

            yb = torch.from_numpy(
                y[idx]
            ).to(device)

            g = model(
                xb
            )

            z_safe = (
                zdb
                + STRENGTH
                * g
                * torch.tanh(
                    ctb
                )
            )

            loss_bce = bce_fn(
                z_safe,
                yb,
            )

            loss_rank = (
                pairwise_ranking_loss(
                    z_safe,
                    yb,
                )
            )

            (
                loss_preserve,
                n_protected,
            ) = preserve_d2deep_loss(
                z_safe,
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
                + lambda_rank
                * loss_rank
                + lambda_preserve
                * loss_preserve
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

            epoch_gate.append(
                float(
                    g.detach()
                    .mean()
                    .cpu()
                )
            )

            epoch_n_protected.append(
                n_protected
            )

        # --------------------------------------------------------
        # Internal full-662 validation
        # --------------------------------------------------------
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

        acceptable = (
            candidate_is_acceptable(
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
        )

        composite_gain = (
            val_composite
            - baseline_composite
        )

        history.append({
            "epoch": epoch,
            "lambda_rank": lambda_rank,
            "lambda_preserve": (
                lambda_preserve
            ),
            "train_total_loss": (
                float(
                    np.mean(
                        epoch_total
                    )
                )
            ),
            "train_bce": (
                float(
                    np.mean(
                        epoch_bce
                    )
                )
            ),
            "train_rank_loss": (
                float(
                    np.mean(
                        epoch_rank
                    )
                )
            ),
            "train_preserve_loss": (
                float(
                    np.mean(
                        epoch_preserve
                    )
                )
            ),
            "train_gate_mean": (
                float(
                    np.mean(
                        epoch_gate
                    )
                )
            ),
            "train_protected_mean_per_batch": (
                float(
                    np.mean(
                        epoch_n_protected
                    )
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

        # --------------------------------------------------------
        # 只有满足 hard constraints 且 composite 真正提高，
        # 才允许替换 identity baseline。
        # --------------------------------------------------------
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
                "learned_rank_preserve_safegate"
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

        # 如果始终没有 candidate 能超过 identity baseline，
        # 也不必机械跑满全部 epochs；给它更宽松的 2×patience 搜索窗口。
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
    }


# =============================================================================
# 6. 外部结果/图表 helper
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
            == "SafeGate43C_minus_D2Deep"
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
        "Δ metric (Stage43C − D2Deep)"
    )

    ax.set_title(
        "Stage43C · External Mutation-Unseen"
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
        / "stage43c_unseen_metric_delta.svg",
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
        "Selected λ_rank"
    )

    ax.set_ylabel(
        "Selected λ_preserve"
    )

    ax.set_title(
        "Stage43C · Internal-only λ selection"
    )

    ax.grid(
        alpha=0.22
    )

    fig.tight_layout()

    fig.savefig(
        svg_dir
        / "stage43c_selected_lambda.svg",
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
        figsize=(7.7, 4.7)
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
                "gate_mean"
            ],
            s=50,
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
        "Mean Stage43C Gate g(x)"
    )

    ax.set_ylim(
        0.0,
        1.03,
    )

    ax.set_title(
        "Stage43C · Correction Retention"
    )

    ax.grid(
        axis="y",
        alpha=0.22,
    )

    fig.tight_layout()

    fig.savefig(
        svg_dir
        / "stage43c_gate_behavior.svg",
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
        "STAGE 43C — RANKING + PRESERVE CONSERVATIVE SAFEGATE"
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
        f"lambda_rank grid:    {args.lambda_rank}"
    )

    print(
        f"lambda_preserve:     {args.lambda_preserve}"
    )

    print(
        f"Preserve margin:     {args.preserve_margin}"
    )

    print(
        "Policy: lambda/checkpoint selection INTERNAL ONLY; Five-Gene/DRGN frozen evaluation."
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
        / "stage43c_rank_preserve_safegate"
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
        "\n[4/10] INTERNAL GRID SEARCH + SELECTED EXTERNAL EVALUATION"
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
        # 9-combo internal-only grid
        # ---------------------------------------------------------------------

        config_results = []

        for lambda_rank in args.lambda_rank:
            for lambda_preserve in args.lambda_preserve:

                print(
                    f"  grid λ_rank={lambda_rank:.3f} | "
                    f"λ_preserve={lambda_preserve:.3f}"
                )

                result = train_one_config(
                    mod43b=mod43b,
                    seed=seed,
                    lambda_rank=(
                        float(
                            lambda_rank
                        )
                    ),
                    lambda_preserve=(
                        float(
                            lambda_preserve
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

                config_results.append(
                    result
                )

                best_m = result[
                    "best_metrics"
                ]

                grid_row = {
                    "seed": seed,
                    "lambda_rank": (
                        float(
                            lambda_rank
                        )
                    ),
                    "lambda_preserve": (
                        float(
                            lambda_preserve
                        )
                    ),
                    "best_source": (
                        result[
                            "best_source"
                        ]
                    ),
                    "identity_fallback": (
                        int(
                            result[
                                "identity_fallback"
                            ]
                        )
                    ),
                    "best_epoch": (
                        result[
                            "best_epoch"
                        ]
                    ),
                    "best_composite": (
                        result[
                            "best_composite"
                        ]
                    ),
                    "baseline_composite": (
                        result[
                            "baseline_composite"
                        ]
                    ),
                    "composite_gain": (
                        result[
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
                    grid_row
                )

                print(
                    "    -> "
                    f"{grid_row['best_source']} | "
                    f"epoch={grid_row['best_epoch']} | "
                    f"ΔComposite={grid_row['composite_gain']:+.6f} | "
                    f"AUROC={grid_row['val_roc_auc']:.6f} | "
                    f"AUPRC={grid_row['val_pr_auc']:.6f}"
                )

        # ---------------------------------------------------------------------
        # Select best config for this seed using INTERNAL ONLY.
        # Identity baseline is valid if every combo falls back.
        # ---------------------------------------------------------------------

        learned_candidates = [
            x
            for x
            in config_results
            if not x[
                "identity_fallback"
            ]
        ]

        if learned_candidates:
            selected = max(
                learned_candidates,
                key=lambda x: (
                    x[
                        "best_composite"
                    ],
                    -x[
                        "best_metrics"
                    ][
                        "bce_loss"
                    ],
                ),
            )
        else:
            # 任意 config 都是 identity，选第一项作为占位；
            # inference 使用 identity_fallback=True。
            selected = (
                config_results[
                    0
                ]
            )

        selected_lr = float(
            selected[
                "lambda_rank"
            ]
        )

        selected_lp = float(
            selected[
                "lambda_preserve"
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

        print(
            "SELECTED INTERNAL CONFIG: "
            f"λ_rank={selected_lr:.3f} | "
            f"λ_preserve={selected_lp:.3f} | "
            f"source={selected['best_source']} | "
            f"epoch={selected['best_epoch']} | "
            f"ΔComposite={selected['composite_gain']:+.6f}"
        )

        selected_row = {
            "seed": seed,
            "lambda_rank": (
                selected_lr
            ),
            "lambda_preserve": (
                selected_lp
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
                    "11-16-8-1 conservative sigmoid gate"
                ),
                "selection": (
                    "internal canonical validation only"
                ),
            },
            seed_dir
            / "best_safegate.pt",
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
                "SafeGate43C": (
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
            "safegate43c_probability": (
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
        ) = mod43b.infer_safegate(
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
                    "SafeGate43C": (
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
                "gate_mean": float(
                    np.mean(
                        g_five[
                            mask
                        ]
                    )
                ),
                "gate_sd": float(
                    np.std(
                        g_five[
                            mask
                        ],
                        ddof=1,
                    )
                ),
                "frac_gate_lt_095": float(
                    np.mean(
                        g_five[
                            mask
                        ]
                        < 0.95
                    )
                ),
                "frac_gate_lt_080": float(
                    np.mean(
                        g_five[
                            mask
                        ]
                        < 0.80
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
                    "SafeGate43C_vs_D2Deep"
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
            "safegate43c_probability"
        ] = p_safe_five

        five_pred[
            "safegate43c_g"
        ] = g_five

        five_pred[
            "effective_strength"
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
        ) = mod43b.infer_safegate(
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
                    "SafeGate43C": (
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
                "gate_mean": float(
                    np.mean(
                        g_drgn[
                            mask
                        ]
                    )
                ),
                "gate_sd": float(
                    np.std(
                        g_drgn[
                            mask
                        ],
                        ddof=1,
                    )
                ),
                "frac_gate_lt_095": float(
                    np.mean(
                        g_drgn[
                            mask
                        ]
                        < 0.95
                    )
                ),
                "frac_gate_lt_080": float(
                    np.mean(
                        g_drgn[
                            mask
                        ]
                        < 0.80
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
                    "SafeGate43C_vs_D2Deep"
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
            "safegate43c_probability"
        ] = p_safe_drgn

        drgn_pred[
            "safegate43c_g"
        ] = g_drgn

        drgn_pred[
            "effective_strength"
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
        "SafeGate43C":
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
            "SafeGate43C_minus_",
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
        / "grid_search_results.csv",
        index=False,
    )

    selected_df.to_csv(
        out_root
        / "selected_configs.csv",
        index=False,
    )

    gate_df.to_csv(
        out_root
        / "gate_behavior.csv",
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
        "STAGE 43C — INTERNAL CANONICAL VALIDATION"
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
        "STAGE 43C — SELECTED INTERNAL LAMBDAS"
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
        "STAGE 43C — EXTERNAL MUTATION-UNSEEN HEADLINE"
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
        "STAGE 43C — EXTERNAL GATE BEHAVIOR"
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
            gate_mean=(
                "gate_mean",
                "mean",
            ),
            gate_sd_across_seeds=(
                "gate_mean",
                "std",
            ),
            frac_gate_lt_095=(
                "frac_gate_lt_095",
                "mean",
            ),
            frac_gate_lt_080=(
                "frac_gate_lt_080",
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
        "stage": "43C",
        "experiment": (
            "Ranking + Preserve Conservative SafeGate"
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
        "lambda_rank_grid": [
            float(
                x
            )
            for x
            in args.lambda_rank
        ],
        "lambda_preserve_grid": [
            float(
                x
            )
            for x
            in args.lambda_preserve
        ],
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
        / "stage43c_summary.json"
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
        / "grid_search_results.csv",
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
        / "gate_behavior.csv",
        out_root
        / "rescue_summary.csv",
        out_root
        / "stage43c_summary.json",
        svg_dir
        / "stage43c_unseen_metric_delta.svg",
        svg_dir
        / "stage43c_selected_lambda.svg",
        svg_dir
        / "stage43c_gate_behavior.svg",
    ]:
        print(
            path
        )

    print(
        "\n"
        + "=" * 180
    )

    print(
        "STAGE 43C: COMPLETE"
    )

    print(
        "=" * 180
    )


if __name__ == "__main__":
    main()
