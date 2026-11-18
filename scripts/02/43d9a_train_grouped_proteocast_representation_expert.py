#!/usr/bin/env python3
# -*- coding: utf-8 -*-

r"""
================================================================================
Stage 43D-9A — Grouped ProteoCast Residual Representation Expert
================================================================================

Scientific motivation
---------------------
Stage43D-8A established that grouped ProteoCast context has real source-level
incremental value, especially on Five-Gene and DRGN.

Stage43D-8C/8C1 then showed that repeatedly learning "how much PhysChem to use"
does not solve the remaining DRGN ranking gap. The fair mean-logit ensemble is
essentially CurrentBio on external benchmarks.

Therefore Stage43D-9A ends the Gate-tuning route and tests a different
hypothesis:

    The current ProteoCast source is useful, but its scalar additive
    representation is too coarse.

Current frozen grouped source
-----------------------------
    r_pc_base =
        r_evo
        + r_struct
        + delta_core
        + delta_semantic

Stage43D-9A keeps this already useful source and learns only a small bounded
NONLINEAR RESIDUAL representation:

    delta_pc = tanh(Expert(h_pc))

    r_pc_new =
        r_pc_base
        + delta_pc

Final model:
    z_new =
        z_d2
        + 0.2 * tanh(
            r_phys
            + r_pc_new
        )

Exact identity
--------------
The expert final layer is zero-initialized:

    delta_pc = 0

at initialization, so the model starts EXACTLY at CurrentBioD2Deep.

If no acceptable internal improvement is found:
    fallback = CurrentBioD2Deep

ProteoCast-only expert input
----------------------------
No PhysChem input.
No external label.
No external-domain indicator.

Evolution group:
    r_evo
    gemme_variant_score
    gemme_segment_mean
    local_confidence

Structure group:
    r_struct
    plddt_01

Core/Semantic group:
    delta_core
    delta_semantic

All 8 input features are standardized using INTERNAL TRAIN rows only.

Compact grouped expert
----------------------
Evolution:
    4 -> 8 -> 4

Structure:
    2 -> 4 -> 2

Core/Semantic:
    2 -> 4 -> 2

Fusion:
    concat(4+2+2=8)
    8 -> 8 -> 1
    tanh

The final 1D layer is zero-initialized.

No new hyperparameter grid
--------------------------
Training objective inherits frozen Stage43C:

    L =
        L_BCE
        + lambda_rank(seed) * L_rank
        + lambda_preserve(seed) * L_preserve

Frozen per-seed lambdas:
    seed42: 0.20 / 0.02
    seed43: 0.05 / 0.05
    seed44: 0.20 / 0.05
    seed45: 0.05 / 0.05
    seed46: 0.10 / 0.02

Checkpoint selection:
    INTERNAL canonical validation only.

Five-Gene / DRGN:
    repeated external development/evaluation only.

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

Smoke test:
python .\scripts\02\43d9a_train_grouped_proteocast_representation_expert.py --model-seeds 42

Full five seeds:
python .\scripts\02\43d9a_train_grouped_proteocast_representation_expert.py

Outputs
-------
outputs/final/stage43d9a_grouped_proteocast_representation_expert/
    selected_configs.csv
    per_seed_metrics.csv
    aggregate_metrics.csv
    aggregate_deltas.csv
    expert_behavior.csv
    stage43d9a_summary.json
    seedXX/
        selected_model.pt
        selected_config.json
        proteocast_preprocessing.json
        selected_training_history.csv
        five_gene_predictions.csv
        drgn_predictions.csv
================================================================================
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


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

EVOLUTION_FEATURES = [
    "r_evo",
    "gemme_variant_score",
    "gemme_segment_mean",
    "local_confidence",
]

STRUCTURE_FEATURES = [
    "r_struct",
    "plddt_01",
]

CORE_SEMANTIC_FEATURES = [
    "delta_core",
    "delta_semantic",
]

PC_FEATURES = (
    EVOLUTION_FEATURES
    + STRUCTURE_FEATURES
    + CORE_SEMANTIC_FEATURES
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
        default=DEFAULT_SEEDS,
    )

    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--patience", type=int, default=20)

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

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import: {path}"
        )

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    return mod


def seed_all(seed: int):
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
    pos = logits[y > 0.5]
    neg = logits[y <= 0.5]

    if len(pos) == 0 or len(neg) == 0:
        return logits.new_tensor(0.0)

    diff = pos[:, None] - neg[None, :]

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
) -> Tuple[torch.Tensor, int]:
    sign = 2.0 * y - 1.0

    m_d2 = sign * z_d2
    m_new = sign * z_new

    protect = (
        m_d2 >= preserve_margin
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


def extract_pc_feature_frame(
    raw_frame: pd.DataFrame,
) -> pd.DataFrame:
    missing = [
        col
        for col in PC_FEATURES
        if col not in raw_frame.columns
    ]

    if missing:
        raise KeyError(
            "Missing ProteoCast expert features: "
            f"{missing}. Available columns: "
            f"{list(raw_frame.columns)}"
        )

    out = (
        raw_frame[
            PC_FEATURES
        ]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .astype(
            np.float64
        )
    )

    arr = out.to_numpy(
        np.float64
    )

    if not np.all(
        np.isfinite(arr)
    ):
        raise RuntimeError(
            "Non-finite ProteoCast expert features detected."
        )

    return out


def fit_pc_preprocessor(
    frame: pd.DataFrame,
    train_mask: np.ndarray,
) -> dict:
    train_mask = np.asarray(
        train_mask,
        dtype=bool,
    )

    arr = frame.to_numpy(
        np.float64
    )

    train_arr = arr[
        train_mask
    ]

    mu = np.mean(
        train_arr,
        axis=0,
    )

    sd = np.std(
        train_arr,
        axis=0,
        ddof=0,
    )

    sd = np.where(
        sd < 1e-8,
        1.0,
        sd,
    )

    return {
        "feature_names": list(
            frame.columns
        ),
        "mean": mu.tolist(),
        "std": sd.tolist(),
        "fit_scope": (
            "internal canonical train context-complete rows only"
        ),
    }


def transform_pc_features(
    frame: pd.DataFrame,
    prep: dict,
) -> np.ndarray:
    names = list(
        prep[
            "feature_names"
        ]
    )

    if list(
        frame.columns
    ) != names:
        raise AssertionError(
            "ProteoCast feature order mismatch."
        )

    arr = frame.to_numpy(
        np.float64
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
            arr - mu
        )
        / sd
    ).astype(
        np.float32
    )


class GroupedProteoCastResidualExpert(
    nn.Module
):
    """
    Compact nonlinear representation of ProteoCast context.

    Input order:
        evolution 4D
        structure 2D
        core/semantic 2D

    Output:
        bounded scalar residual delta_pc in [-1,1]

    Final layer is zero initialized so:
        delta_pc == 0 at initialization
        => exact CurrentBio identity.
    """

    def __init__(
        self,
        *,
        dropout: float,
    ):
        super().__init__()

        self.evolution = nn.Sequential(
            nn.Linear(4, 8),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(8, 4),
            nn.GELU(),
        )

        self.structure = nn.Sequential(
            nn.Linear(2, 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4, 2),
            nn.GELU(),
        )

        self.core_semantic = nn.Sequential(
            nn.Linear(2, 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4, 2),
            nn.GELU(),
        )

        self.fusion_hidden = nn.Sequential(
            nn.Linear(8, 8),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.output = nn.Linear(
            8,
            1,
        )

        nn.init.zeros_(
            self.output.weight
        )

        nn.init.zeros_(
            self.output.bias
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if (
            x.ndim != 2
            or x.shape[1] != 8
        ):
            raise RuntimeError(
                f"Expected [N,8] ProteoCast input, got {tuple(x.shape)}"
            )

        evo = self.evolution(
            x[:, 0:4]
        )

        struct = self.structure(
            x[:, 4:6]
        )

        core_sem = self.core_semantic(
            x[:, 6:8]
        )

        h = torch.cat(
            [
                evo,
                struct,
                core_sem,
            ],
            dim=1,
        )

        h = self.fusion_hidden(
            h
        )

        delta_pc = torch.tanh(
            self.output(
                h
            ).squeeze(-1)
        )

        return delta_pc


@torch.no_grad()
def infer_expert(
    *,
    model,
    identity_fallback: bool,
    X_pc: np.ndarray,
    z_d2: np.ndarray,
    r_phys: np.ndarray,
    r_pc_base: np.ndarray,
    device,
):
    X_pc = np.asarray(
        X_pc,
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

    r_pc_base = np.asarray(
        r_pc_base,
        dtype=np.float64,
    )

    if not (
        len(X_pc)
        == len(z_d2)
        == len(r_phys)
        == len(r_pc_base)
    ):
        raise AssertionError(
            "Grouped ProteoCast expert input lengths do not match."
        )

    if identity_fallback:
        delta_pc = np.zeros(
            len(z_d2),
            dtype=np.float64,
        )
    else:
        model.eval()

        x = torch.from_numpy(
            X_pc
        ).to(
            device
        )

        delta_pc = (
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
            delta_pc < -1.000001
        )
        or np.any(
            delta_pc > 1.000001
        )
    ):
        raise AssertionError(
            "delta_pc left [-1,1]."
        )

    delta_pc = np.clip(
        delta_pc,
        -1.0,
        1.0,
    )

    r_pc_new = (
        r_pc_base
        + delta_pc
    )

    z_new = (
        z_d2
        + STRENGTH
        * np.tanh(
            r_phys
            + r_pc_new
        )
    )

    p_new = (
        1.0
        / (
            1.0
            + np.exp(
                -np.clip(
                    z_new,
                    -60.0,
                    60.0,
                )
            )
        )
    )

    return (
        delta_pc,
        r_pc_new,
        z_new,
        p_new,
    )


def make_full_validation_logits(
    *,
    mod43b,
    model,
    identity_fallback: bool,
    X_pc: np.ndarray,
    z_d2_complete: np.ndarray,
    r_phys_complete: np.ndarray,
    r_pc_base_complete: np.ndarray,
    val_local_mask: np.ndarray,
    internal_global_indices: np.ndarray,
    val_global_indices: np.ndarray,
    z_current_val_all: np.ndarray,
    device,
):
    (
        delta_pc_all,
        _,
        z_complete,
        _,
    ) = infer_expert(
        model=model,
        identity_fallback=(
            identity_fallback
        ),
        X_pc=X_pc,
        z_d2=z_d2_complete,
        r_phys=r_phys_complete,
        r_pc_base=(
            r_pc_base_complete
        ),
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
        delta_pc_all,
        z_full_val,
        p_full_val,
    )


def train_one_seed(
    *,
    mod43b,
    seed: int,
    lambda_rank: float,
    lambda_preserve: float,
    X_pc: np.ndarray,
    z_d2: np.ndarray,
    r_phys: np.ndarray,
    r_pc_base: np.ndarray,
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
    seed_all(seed)

    X_pc = np.asarray(
        X_pc,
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

    r_pc_base = np.asarray(
        r_pc_base,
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

    model = GroupedProteoCastResidualExpert(
        dropout=args.dropout,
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
            seed * 100000
            + epoch
        )

        rng.shuffle(order)

        epoch_total = []
        epoch_bce = []
        epoch_rank = []
        epoch_preserve = []
        epoch_delta_mean = []
        epoch_delta_abs = []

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
                X_pc[idx]
            ).to(device)

            zdb = torch.from_numpy(
                z_d2[idx]
            ).to(device)

            rpb = torch.from_numpy(
                r_phys[idx]
            ).to(device)

            rpcb = torch.from_numpy(
                r_pc_base[idx]
            ).to(device)

            yb = torch.from_numpy(
                y[idx]
            ).to(device)

            delta_pc = model(
                xb
            )

            z_new = (
                zdb
                + STRENGTH
                * torch.tanh(
                    rpb
                    + rpcb
                    + delta_pc
                )
            )

            loss_bce = bce_fn(
                z_new,
                yb,
            )

            loss_rank = pairwise_ranking_loss(
                z_new,
                yb,
            )

            (
                loss_preserve,
                _,
            ) = preserve_d2deep_loss(
                z_new,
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

            epoch_delta_mean.append(
                float(
                    delta_pc.detach()
                    .mean()
                    .cpu()
                )
            )

            epoch_delta_abs.append(
                float(
                    torch.abs(
                        delta_pc.detach()
                    )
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
            X_pc=X_pc,
            z_d2_complete=z_d2,
            r_phys_complete=r_phys,
            r_pc_base_complete=(
                r_pc_base
            ),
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
            "train_delta_pc_mean": float(
                np.mean(
                    epoch_delta_mean
                )
            ),
            "train_delta_pc_abs_mean": float(
                np.mean(
                    epoch_delta_abs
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
                "learned_grouped_proteocast_representation_expert"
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
        "seed": int(seed),
        "benchmark": benchmark,
        "scope": scope,
        "model": model,
        "n": int(len(y)),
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

    print("=" * 180)
    print(
        "STAGE 43D-9A — GROUPED PROTEOCAST RESIDUAL REPRESENTATION EXPERT"
    )
    print("=" * 180)
    print(f"Device:          {device}")
    print(f"Protocol:        {PROTOCOL}")
    print(f"Model seeds:     {args.model_seeds}")
    print("Expert input:    ProteoCast-only 8D")
    print("PhysChem input:  NONE")
    print("Initialization:  exact CurrentBio identity")
    print(
        "Policy: internal-only checkpoint selection; "
        "Five-Gene/DRGN evaluation only."
    )

    stage8a_path = (
        root
        / "scripts"
        / "02"
        / "43d8a_audit_grouped_source_complementarity.py"
    )

    stage7c_path = (
        root
        / "scripts"
        / "02"
        / "43d7c_train_physchem_only_signed_gate.py"
    )

    audit = import_module_from_path(
        "stage8a_parent",
        stage8a_path,
    )

    stage7c = import_module_from_path(
        "stage7c_parent",
        stage7c_path,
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

    print("\n[1/8] LOAD DATA CONTRACT")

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

    prosite = (
        reference.load_prositehunter_table(
            prosite_path
        )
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
        .astype(str)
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

    drgn_scopes = (
        helper.evaluation_scopes(
            drgn_df
        )
    )

    drgn_unseen = (
        drgn_scopes[
            "mutation_unseen_1662"
        ]
    )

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
        / "stage43d9a_grouped_proteocast_representation_expert"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected_rows = []
    metric_rows = []
    expert_rows = []

    print("\n[2/8] INTERNAL-ONLY TRAINING")

    for seed in [
        int(x)
        for x in args.model_seeds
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
            reference.compute_frozen_pipeline(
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
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=X_internal,
                external_df=internal_df,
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

        pc_frame_internal = (
            extract_pc_feature_frame(
                raw_internal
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

        pc_prep = fit_pc_preprocessor(
            pc_frame_internal,
            local_train_mask,
        )

        pc_prep[
            "plddt_mode"
        ] = plddt_mode

        X_pc_internal = (
            transform_pc_features(
                pc_frame_internal,
                pc_prep,
            )
        )

        if (
            X_pc_internal.shape[1]
            != 8
        ):
            raise AssertionError(
                f"Expected 8D PC input, got {X_pc_internal.shape}"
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

        (
            lambda_rank,
            lambda_preserve,
        ) = STAGE43C_SELECTED_LAMBDAS[
            seed
        ]

        selected = train_one_seed(
            mod43b=mod43b,
            seed=seed,
            lambda_rank=(
                lambda_rank
            ),
            lambda_preserve=(
                lambda_preserve
            ),
            X_pc=X_pc_internal,
            z_d2=(
                result_internal[
                    "z_d2"
                ]
            ),
            r_phys=(
                sources_internal[
                    "r_phys"
                ]
            ),
            r_pc_base=(
                sources_internal[
                    "r_proteocast"
                ]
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

        selected_model = (
            selected[
                "model"
            ]
        )

        identity_fallback = bool(
            selected[
                "identity_fallback"
            ]
        )

        print(
            "SELECTED INTERNAL CHECKPOINT: "
            f"source={selected['best_source']} | "
            f"epoch={selected['best_epoch']} | "
            f"ΔComposite={selected['composite_gain']:+.6f} | "
            f"AUROC={selected['best_metrics']['roc_auc']:.6f} | "
            f"AUPRC={selected['best_metrics']['pr_auc']:.6f}"
        )

        selected_row = {
            "seed": seed,
            "lambda_rank": (
                lambda_rank
            ),
            "lambda_preserve": (
                lambda_preserve
            ),
            "best_source": (
                selected[
                    "best_source"
                ]
            ),
            "identity_fallback": (
                identity_fallback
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

        (
            seed_dir
            / "proteocast_preprocessing.json"
        ).write_text(
            json.dumps(
                pc_prep,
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

        if not identity_fallback:
            torch.save(
                selected_model.state_dict(),
                seed_dir
                / "selected_model.pt",
            )

        # --------------------------------------------------------------
        # INTERNAL SELECTED
        # --------------------------------------------------------------
        (
            delta_pc_internal,
            z_selected_val,
            p_selected_val,
        ) = make_full_validation_logits(
            mod43b=mod43b,
            model=selected_model,
            identity_fallback=(
                identity_fallback
            ),
            X_pc=X_pc_internal,
            z_d2_complete=(
                result_internal[
                    "z_d2"
                ]
            ),
            r_phys_complete=(
                sources_internal[
                    "r_phys"
                ]
            ),
            r_pc_base_complete=(
                sources_internal[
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
            model="ProteoCastExpert43D9A",
            y=y_val_all,
            p=p_selected_val,
        )

        # --------------------------------------------------------------
        # FIVE-GENE
        # --------------------------------------------------------------
        result_five = (
            reference.compute_frozen_pipeline(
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
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=X_five,
                external_df=five_df,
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

        pc_frame_five = (
            extract_pc_feature_frame(
                raw_five
            )
        )

        X_pc_five = (
            transform_pc_features(
                pc_frame_five,
                pc_prep,
            )
        )

        (
            delta_pc_five,
            r_pc_new_five,
            z_new_five,
            p_new_five,
        ) = infer_expert(
            model=selected_model,
            identity_fallback=(
                identity_fallback
            ),
            X_pc=X_pc_five,
            z_d2=(
                result_five[
                    "z_d2"
                ]
            ),
            r_phys=(
                sources_five[
                    "r_phys"
                ]
            ),
            r_pc_base=(
                sources_five[
                    "r_proteocast"
                ]
            ),
            device=device,
        )

        for (
            model_name,
            prob,
        ) in [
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
                "ProteoCastExpert43D9A",
                p_new_five,
            ),
        ]:
            append_metrics(
                metric_rows,
                audit=audit,
                seed=seed,
                benchmark="five_gene",
                scope="unseen_mutation_461",
                model=model_name,
                y=(
                    y_five[
                        five_unseen
                    ]
                ),
                p=(
                    prob[
                        five_unseen
                    ]
                ),
            )

        expert_rows.append({
            "seed": seed,
            "benchmark": "five_gene",
            "scope": "unseen_mutation_461",
            "n": int(
                five_unseen.sum()
            ),
            "delta_pc_mean": float(
                np.mean(
                    delta_pc_five[
                        five_unseen
                    ]
                )
            ),
            "delta_pc_std": float(
                np.std(
                    delta_pc_five[
                        five_unseen
                    ],
                    ddof=1,
                )
            ),
            "delta_pc_abs_mean": float(
                np.mean(
                    np.abs(
                        delta_pc_five[
                            five_unseen
                        ]
                    )
                )
            ),
            "frac_delta_pc_negative": float(
                np.mean(
                    delta_pc_five[
                        five_unseen
                    ]
                    < 0.0
                )
            ),
            "frac_abs_delta_pc_gt_025": float(
                np.mean(
                    np.abs(
                        delta_pc_five[
                            five_unseen
                        ]
                    )
                    > 0.25
                )
            ),
            "frac_abs_delta_pc_gt_050": float(
                np.mean(
                    np.abs(
                        delta_pc_five[
                            five_unseen
                        ]
                    )
                    > 0.50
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
            "proteocastexpert43d9a_probability"
        ] = p_new_five

        five_pred[
            "proteocastexpert43d9a_delta_pc"
        ] = delta_pc_five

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
                training_pool=(
                    training_pool
                ),
                X_training=(
                    X_training
                ),
                y_training=(
                    y_training
                ),
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=X_drgn,
                external_df=drgn_df,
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

        pc_frame_drgn = (
            extract_pc_feature_frame(
                raw_drgn
            )
        )

        X_pc_drgn = (
            transform_pc_features(
                pc_frame_drgn,
                pc_prep,
            )
        )

        (
            delta_pc_drgn,
            r_pc_new_drgn,
            z_new_drgn,
            p_new_drgn,
        ) = infer_expert(
            model=selected_model,
            identity_fallback=(
                identity_fallback
            ),
            X_pc=X_pc_drgn,
            z_d2=(
                result_drgn[
                    "z_d2"
                ]
            ),
            r_phys=(
                sources_drgn[
                    "r_phys"
                ]
            ),
            r_pc_base=(
                sources_drgn[
                    "r_proteocast"
                ]
            ),
            device=device,
        )

        for (
            model_name,
            prob,
        ) in [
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
                "ProteoCastExpert43D9A",
                p_new_drgn,
            ),
        ]:
            append_metrics(
                metric_rows,
                audit=audit,
                seed=seed,
                benchmark="drgn",
                scope="mutation_unseen_1662",
                model=model_name,
                y=(
                    y_drgn[
                        drgn_unseen
                    ]
                ),
                p=(
                    prob[
                        drgn_unseen
                    ]
                ),
            )

        expert_rows.append({
            "seed": seed,
            "benchmark": "drgn",
            "scope": "mutation_unseen_1662",
            "n": int(
                drgn_unseen.sum()
            ),
            "delta_pc_mean": float(
                np.mean(
                    delta_pc_drgn[
                        drgn_unseen
                    ]
                )
            ),
            "delta_pc_std": float(
                np.std(
                    delta_pc_drgn[
                        drgn_unseen
                    ],
                    ddof=1,
                )
            ),
            "delta_pc_abs_mean": float(
                np.mean(
                    np.abs(
                        delta_pc_drgn[
                            drgn_unseen
                        ]
                    )
                )
            ),
            "frac_delta_pc_negative": float(
                np.mean(
                    delta_pc_drgn[
                        drgn_unseen
                    ]
                    < 0.0
                )
            ),
            "frac_abs_delta_pc_gt_025": float(
                np.mean(
                    np.abs(
                        delta_pc_drgn[
                            drgn_unseen
                        ]
                    )
                    > 0.25
                )
            ),
            "frac_abs_delta_pc_gt_050": float(
                np.mean(
                    np.abs(
                        delta_pc_drgn[
                            drgn_unseen
                        ]
                    )
                    > 0.50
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
            "proteocastexpert43d9a_probability"
        ] = p_new_drgn

        drgn_pred[
            "proteocastexpert43d9a_delta_pc"
        ] = delta_pc_drgn

        drgn_pred.to_csv(
            seed_dir
            / "drgn_predictions.csv",
            index=False,
        )

        drgn_metrics = (
            audit.safe_metrics(
                y_drgn[
                    drgn_unseen
                ],
                p_new_drgn[
                    drgn_unseen
                ],
            )
        )

        d2_metrics = (
            audit.safe_metrics(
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
        )

        print(
            "DRGN unseen selected: "
            f"AUROC Δ {drgn_metrics['roc_auc'] - d2_metrics['roc_auc']:+.6f} | "
            f"AUPRC Δ {drgn_metrics['pr_auc'] - d2_metrics['pr_auc']:+.6f} | "
            f"F1 Δ {drgn_metrics['f1'] - d2_metrics['f1']:+.6f} | "
            f"MCC Δ {drgn_metrics['mcc'] - d2_metrics['mcc']:+.6f}"
        )

    print("\n[3/8] SAVE TABLES")

    selected_df = pd.DataFrame(
        selected_rows
    )

    metric_df = pd.DataFrame(
        metric_rows
    )

    expert_df = pd.DataFrame(
        expert_rows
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

    expert_df.to_csv(
        out_root
        / "expert_behavior.csv",
        index=False,
    )

    print("\n[4/8] AGGREGATE METRICS")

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
        seed,
    ), sub in metric_df.groupby(
        [
            "benchmark",
            "scope",
            "seed",
        ],
        sort=False,
    ):
        lookup = {
            row["model"]: row
            for _, row
            in sub.iterrows()
        }

        for (
            comparison,
            left,
            right,
        ) in [
            (
                "ProteoCastExpert43D9A_minus_D2Deep",
                "ProteoCastExpert43D9A",
                "D2Deep",
            ),
            (
                "ProteoCastExpert43D9A_minus_CurrentBioD2Deep",
                "ProteoCastExpert43D9A",
                "CurrentBioD2Deep",
            ),
        ]:
            if (
                left not in lookup
                or right not in lookup
            ):
                continue

            delta_rows.append({
                "seed": int(seed),
                "benchmark": benchmark,
                "scope": scope,
                "comparison": comparison,
                "delta_roc_auc": float(
                    lookup[left]["roc_auc"]
                    - lookup[right]["roc_auc"]
                ),
                "delta_pr_auc": float(
                    lookup[left]["pr_auc"]
                    - lookup[right]["pr_auc"]
                ),
                "delta_f1": float(
                    lookup[left]["f1"]
                    - lookup[right]["f1"]
                ),
                "delta_mcc": float(
                    lookup[left]["mcc"]
                    - lookup[right]["mcc"]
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

    print("\n[5/8] HEADLINES")

    headline = aggregate_delta_df[
        aggregate_delta_df[
            "comparison"
        ]
        == "ProteoCastExpert43D9A_minus_D2Deep"
    ]

    print(
        headline.to_string(
            index=False
        )
    )

    print("\n[6/8] EXPERT BEHAVIOR")

    expert_head = (
        expert_df
        .groupby(
            [
                "benchmark",
                "scope",
            ],
            as_index=False,
        )
        .agg(
            delta_pc_mean=(
                "delta_pc_mean",
                "mean",
            ),
            delta_pc_abs_mean=(
                "delta_pc_abs_mean",
                "mean",
            ),
            frac_delta_pc_negative=(
                "frac_delta_pc_negative",
                "mean",
            ),
            frac_abs_delta_pc_gt_025=(
                "frac_abs_delta_pc_gt_025",
                "mean",
            ),
            frac_abs_delta_pc_gt_050=(
                "frac_abs_delta_pc_gt_050",
                "mean",
            ),
        )
    )

    print(
        expert_head.to_string(
            index=False
        )
    )

    print("\n[7/8] SAVE SUMMARY")

    learned_count = int(
        np.sum(
            ~selected_df[
                "identity_fallback"
            ].astype(bool)
        )
    )

    summary = {
        "stage": "43D-9A",
        "experiment": (
            "Grouped ProteoCast Residual Representation Expert"
        ),
        "training": True,
        "proteocast_input_features": (
            PC_FEATURES
        ),
        "physchem_is_expert_input": False,
        "architecture": (
            "grouped ProteoCast-only 8D nonlinear residual expert; "
            "zero-initialized exact CurrentBio identity"
        ),
        "loss": (
            "frozen Stage43C BCE + rank + preserve"
        ),
        "new_hyperparameter_grid": False,
        "selection": (
            "internal canonical only"
        ),
        "learned_checkpoints": (
            learned_count
        ),
        "external_labels_usage": (
            "repeated development evaluation only"
        ),
        "next_decision_rule": (
            "Run seed42 smoke first. If implementation passes and the expert "
            "learns a nontrivial residual without degrading internal validation, "
            "run full five seeds. Final judgment requires fair mean-logit ensemble."
        ),
    }

    (
        out_root
        / "stage43d9a_summary.json"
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

    print("\n[8/8] COMPLETE")
    print("Output:", out_root)


if __name__ == "__main__":
    main()
