#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 43D-10B — D2Deep Correct-Pair No-Regret Residual Corrector

NO EXTERNAL FITTING.
NO NEW HYPERPARAMETER GRID.

Parent
------
Frozen Stage43D-9A grouped ProteoCast representation expert.

Motivation
----------
Stage43D-9E showed that DRGN AUROC loss is caused by positive-negative pair
inversions, almost entirely in small-margin pairs.

Stage43D-10A proved that a small residual corrector has substantial decision
capacity, but GroupDRO over source masks pushed classification more strongly
than ranking and did not meet the frozen target.

Stage43D-10B therefore uses a direct pairwise "no-regret" constraint.

Key idea
--------
For every INTERNAL TRAIN positive-negative pair:

    d_D2  = z_D2(pos)  - z_D2(neg)
    d_new = z_new(pos) - z_new(neg)

If D2Deep is already correct:

    d_D2 > 0

then BioD2Deep is penalized whenever it reduces that correct margin:

    L_no_regret =
        mean(
            ReLU(
                d_D2 - d_new
            )
        )

If D2Deep is wrong (d_D2 <= 0), there is NO no-regret constraint.
The ordinary label-ranking loss is still free to rescue those pairs.

This is intentionally different from Stage43D-9C:
    9C preserved CurrentBio pairwise geometry for all pairs.
    10B preserves only D2Deep-correct positive-negative margins.

Architecture
------------
Frozen Stage43D-9A parent:

    z_parent

Small signed residual corrector:

    delta_safe(x) in [-1,1]

    z_10B =
        z_parent
        + 0.2*tanh(delta_safe)

The final corrector layer is zero initialized:

    delta_safe = 0

so initialization is EXACT Stage43D-9A.

Corrector input (11D)
---------------------
D2Deep:
    z_d2
    uncertainty = 4*p_d2*(1-p_d2)

PhysChem:
    r_phys

ProteoCast 8D:
    r_evo
    gemme_variant_score
    gemme_segment_mean
    local_confidence
    r_struct
    plddt_01
    delta_core
    delta_semantic

All preprocessing is INTERNAL-TRAIN only.

Loss
----
Frozen Stage43C lambda_rank / lambda_preserve are reused.

    L_rank_safe =
        0.5 * (
            L_label_rank
            + L_D2_correct_pair_no_regret
        )

    L =
        BCE
        + lambda_rank * L_rank_safe
        + lambda_preserve * L_preserve

No new lambda.

Checkpoint selection
--------------------
INTERNAL canonical validation only.

A checkpoint is eligible ONLY if all four clean internal metrics are at least
the frozen Stage43D-9A parent:

    AUROC >= parent
    AUPRC >= parent
    F1    >= parent
    MCC   >= parent

Otherwise fallback = exact Stage43D-9A.

Final frozen guardrail after fair mean-logit
--------------------------------------------
DRGN vs D2Deep:
    ΔAUROC >= 0
    ΔAUPRC >= 0
    ΔF1 > 0
    ΔMCC > 0

Internal and Five-Gene vs Stage43D-9A:
    ΔAUROC >= 0
    ΔAUPRC >= 0
    ΔF1 >= 0
    ΔMCC >= 0

Five-Gene / DRGN labels are evaluation only.

Run
---
cd D:\\1\\D2Deep-PLUS\\pythonProject

Smoke:
python .\\scripts\\02\\43d10b_train_d2_correct_pair_no_regret.py --model-seeds 42

Full:
python .\\scripts\\02\\43d10b_train_d2_correct_pair_no_regret.py
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path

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

CORE_METRICS = [
    "roc_auc",
    "pr_auc",
    "f1",
    "mcc",
]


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


def probability_to_logit(p):
    p = np.clip(
        np.asarray(
            p,
            dtype=np.float64,
        ),
        1e-12,
        1.0 - 1e-12,
    )

    return np.log(
        p / (1.0 - p)
    )


def composite_score(m: dict):
    return float(
        0.35 * m["roc_auc"]
        + 0.35 * m["pr_auc"]
        + 0.15 * m["f1"]
        + 0.15 * m["mcc"]
    )


def strict_parent_preservation(
    candidate: dict,
    parent: dict,
    tol: float = 1e-12,
):
    return bool(
        candidate["roc_auc"]
        >= parent["roc_auc"] - tol
        and candidate["pr_auc"]
        >= parent["pr_auc"] - tol
        and candidate["f1"]
        >= parent["f1"] - tol
        and candidate["mcc"]
        >= parent["mcc"] - tol
    )


def fit_extra_scaler(
    z_d2: np.ndarray,
    r_phys: np.ndarray,
    train_mask: np.ndarray,
):
    z_d2 = np.asarray(
        z_d2,
        dtype=np.float64,
    )

    r_phys = np.asarray(
        r_phys,
        dtype=np.float64,
    )

    p_d2 = sigmoid_np(
        z_d2
    )

    uncertainty = (
        4.0
        * p_d2
        * (
            1.0
            - p_d2
        )
    )

    raw = np.stack(
        [
            z_d2,
            uncertainty,
            r_phys,
        ],
        axis=1,
    )

    train = raw[
        np.asarray(
            train_mask,
            dtype=bool,
        )
    ]

    mu = np.mean(
        train,
        axis=0,
    )

    sd = np.std(
        train,
        axis=0,
        ddof=0,
    )

    sd = np.where(
        sd < 1e-8,
        1.0,
        sd,
    )

    return {
        "mean": mu.tolist(),
        "std": sd.tolist(),
        "feature_names": [
            "z_d2",
            "d2deep_uncertainty",
            "r_phys",
        ],
        "fit_scope": (
            "internal canonical train context-complete rows only"
        ),
    }


def build_corrector_input(
    *,
    z_d2: np.ndarray,
    r_phys: np.ndarray,
    X_pc: np.ndarray,
    scaler: dict,
):
    z_d2 = np.asarray(
        z_d2,
        dtype=np.float64,
    )

    r_phys = np.asarray(
        r_phys,
        dtype=np.float64,
    )

    X_pc = np.asarray(
        X_pc,
        dtype=np.float32,
    )

    p_d2 = sigmoid_np(
        z_d2
    )

    uncertainty = (
        4.0
        * p_d2
        * (
            1.0
            - p_d2
        )
    )

    extra = np.stack(
        [
            z_d2,
            uncertainty,
            r_phys,
        ],
        axis=1,
    )

    mu = np.asarray(
        scaler["mean"],
        dtype=np.float64,
    )

    sd = np.asarray(
        scaler["std"],
        dtype=np.float64,
    )

    extra = (
        (
            extra - mu
        )
        / sd
    ).astype(
        np.float32
    )

    X = np.concatenate(
        [
            extra,
            X_pc,
        ],
        axis=1,
    )

    if X.shape[1] != 11:
        raise AssertionError(
            f"Expected 11D corrector input, got {X.shape}"
        )

    if not np.all(
        np.isfinite(
            X
        )
    ):
        raise RuntimeError(
            "Non-finite corrector input."
        )

    return X


class D2NoRegretResidualCorrector(
    nn.Module
):
    """
    Compact 11D signed residual corrector.

    Final layer is zero initialized => exact Stage43D-9A identity.
    """

    def __init__(
        self,
        dropout: float,
    ):
        super().__init__()

        self.d2_branch = nn.Sequential(
            nn.Linear(2, 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4, 2),
            nn.GELU(),
        )

        self.phys_branch = nn.Sequential(
            nn.Linear(1, 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4, 2),
            nn.GELU(),
        )

        self.pc_branch = nn.Sequential(
            nn.Linear(8, 8),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(8, 4),
            nn.GELU(),
        )

        self.fusion = nn.Sequential(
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
    ):
        if (
            x.ndim != 2
            or x.shape[1] != 11
        ):
            raise RuntimeError(
                f"Expected [N,11], got {tuple(x.shape)}"
            )

        h_d2 = self.d2_branch(
            x[:, 0:2]
        )

        h_phys = self.phys_branch(
            x[:, 2:3]
        )

        h_pc = self.pc_branch(
            x[:, 3:11]
        )

        h = torch.cat(
            [
                h_d2,
                h_phys,
                h_pc,
            ],
            dim=1,
        )

        h = self.fusion(
            h
        )

        return torch.tanh(
            self.output(
                h
            ).squeeze(-1)
        )


def d2_correct_pair_no_regret_loss(
    z_new: torch.Tensor,
    z_d2: torch.Tensor,
    y: torch.Tensor,
):
    """
    Penalize reduction of D2Deep-correct positive-negative margins.

    For pairs with:
        d_D2 = z_D2(pos) - z_D2(neg) > 0

    enforce:
        d_new >= d_D2

    D2Deep-wrong pairs are unconstrained here and remain available for rescue
    through BCE + label-ranking supervision.
    """
    pos_mask = (
        y > 0.5
    )

    neg_mask = (
        y <= 0.5
    )

    znew_pos = z_new[
        pos_mask
    ]

    znew_neg = z_new[
        neg_mask
    ]

    zd2_pos = z_d2[
        pos_mask
    ]

    zd2_neg = z_d2[
        neg_mask
    ]

    if (
        len(
            znew_pos
        )
        == 0
        or len(
            znew_neg
        )
        == 0
    ):
        return (
            z_new.new_tensor(
                0.0
            ),
            0,
        )

    d2_gap = (
        zd2_pos[
            :,
            None
        ]
        - zd2_neg[
            None,
            :
        ]
    ).detach()

    new_gap = (
        znew_pos[
            :,
            None
        ]
        - znew_neg[
            None,
            :
        ]
    )

    correct = (
        d2_gap > 0.0
    )

    n_correct = int(
        correct.sum()
        .detach()
        .cpu()
    )

    if n_correct == 0:
        return (
            z_new.new_tensor(
                0.0
            ),
            0,
        )

    margin_reduction = (
        d2_gap[
            correct
        ]
        - new_gap[
            correct
        ]
    )

    loss = F.relu(
        margin_reduction
    ).mean()

    return (
        loss,
        n_correct,
    )


@torch.no_grad()
def infer_corrector(
    *,
    model,
    identity_fallback: bool,
    X_corrector: np.ndarray,
    z_parent: np.ndarray,
    device,
):
    z_parent = np.asarray(
        z_parent,
        dtype=np.float64,
    )

    if identity_fallback:
        delta = np.zeros(
            len(
                z_parent
            ),
            dtype=np.float64,
        )
    else:
        model.eval()

        x = torch.from_numpy(
            np.asarray(
                X_corrector,
                dtype=np.float32,
            )
        ).to(
            device
        )

        delta = (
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

    z_new = (
        z_parent
        + STRENGTH
        * np.tanh(
            delta
        )
    )

    return (
        delta,
        z_new,
        sigmoid_np(
            z_new
        ),
    )


def build_parent_validation(
    *,
    stage9a,
    mod43b,
    parent_model,
    parent_fallback,
    X_pc_complete,
    z_d2_complete,
    r_phys_complete,
    r_pc_complete,
    val_local_mask,
    internal_global_indices,
    val_global_indices,
    z_current_val_all,
    device,
):
    (
        _,
        z_parent_val,
        p_parent_val,
    ) = stage9a.make_full_validation_logits(
        mod43b=mod43b,
        model=parent_model,
        identity_fallback=(
            parent_fallback
        ),
        X_pc=X_pc_complete,
        z_d2_complete=(
            z_d2_complete
        ),
        r_phys_complete=(
            r_phys_complete
        ),
        r_pc_base_complete=(
            r_pc_complete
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

    return (
        z_parent_val,
        p_parent_val,
    )


def make_candidate_validation(
    *,
    stage9a,
    mod43b,
    parent_model,
    parent_fallback,
    corrector_model,
    corrector_fallback,
    X_pc_complete,
    X_corrector_complete,
    z_d2_complete,
    r_phys_complete,
    r_pc_complete,
    val_local_mask,
    internal_global_indices,
    val_global_indices,
    z_current_val_all,
    device,
):
    (
        _,
        _,
        z_parent_complete,
        _,
    ) = stage9a.infer_expert(
        model=parent_model,
        identity_fallback=(
            parent_fallback
        ),
        X_pc=X_pc_complete,
        z_d2=z_d2_complete,
        r_phys=r_phys_complete,
        r_pc_base=r_pc_complete,
        device=device,
    )

    (
        _,
        z_candidate_complete,
        _,
    ) = infer_corrector(
        model=corrector_model,
        identity_fallback=(
            corrector_fallback
        ),
        X_corrector=(
            X_corrector_complete
        ),
        z_parent=(
            z_parent_complete
        ),
        device=device,
    )

    (
        z_parent_val,
        _,
    ) = build_parent_validation(
        stage9a=stage9a,
        mod43b=mod43b,
        parent_model=parent_model,
        parent_fallback=(
            parent_fallback
        ),
        X_pc_complete=(
            X_pc_complete
        ),
        z_d2_complete=(
            z_d2_complete
        ),
        r_phys_complete=(
            r_phys_complete
        ),
        r_pc_complete=(
            r_pc_complete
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

    z_full_val = np.asarray(
        z_parent_val,
        dtype=np.float64,
    ).copy()

    val_pos = {
        int(g): i
        for i, g
        in enumerate(
            val_global_indices.tolist()
        )
    }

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
            z_candidate_complete[
                local_pos
            ]
        )

    return (
        z_full_val,
        sigmoid_np(
            z_full_val
        ),
    )


def train_one_seed(
    *,
    stage9a,
    mod43b,
    seed,
    lambda_rank,
    lambda_preserve,
    X_corrector,
    z_parent,
    z_d2,
    y,
    train_mask,
    validation_callback,
    parent_val_metrics,
    device,
    args,
):
    seed_all(
        seed
    )

    X_corrector = np.asarray(
        X_corrector,
        dtype=np.float32,
    )

    z_parent = np.asarray(
        z_parent,
        dtype=np.float32,
    )

    z_d2 = np.asarray(
        z_d2,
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

    model = (
        D2NoRegretResidualCorrector(
            dropout=args.dropout,
        )
        .to(device)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    bce_fn = nn.BCEWithLogitsLoss()

    parent_composite = (
        composite_score(
            parent_val_metrics
        )
    )

    best_state = None
    best_epoch = 0
    best_metrics = dict(
        parent_val_metrics
    )
    best_composite = float(
        parent_composite
    )
    best_source = (
        "identity_stage43d9a"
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
        epoch_label_rank = []
        epoch_no_regret = []
        epoch_preserve = []
        epoch_correct_pair_count = []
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
                X_corrector[
                    idx
                ]
            ).to(
                device
            )

            zpb = torch.from_numpy(
                z_parent[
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

            yb = torch.from_numpy(
                y[
                    idx
                ]
            ).to(
                device
            )

            delta = model(
                xb
            )

            z_new = (
                zpb
                + STRENGTH
                * torch.tanh(
                    delta
                )
            )

            loss_bce = bce_fn(
                z_new,
                yb,
            )

            loss_label_rank = (
                stage9a.pairwise_ranking_loss(
                    z_new,
                    yb,
                )
            )

            (
                loss_no_regret,
                n_correct_pairs,
            ) = d2_correct_pair_no_regret_loss(
                z_new,
                zdb,
                yb,
            )

            loss_rank_safe = (
                0.5
                * (
                    loss_label_rank
                    + loss_no_regret
                )
            )

            (
                loss_preserve,
                _,
            ) = stage9a.preserve_d2deep_loss(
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
                * loss_rank_safe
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

            epoch_label_rank.append(
                float(
                    loss_label_rank.detach()
                    .cpu()
                )
            )

            epoch_no_regret.append(
                float(
                    loss_no_regret.detach()
                    .cpu()
                )
            )

            epoch_preserve.append(
                float(
                    loss_preserve.detach()
                    .cpu()
                )
            )

            epoch_correct_pair_count.append(
                int(
                    n_correct_pairs
                )
            )

            epoch_delta_abs.append(
                float(
                    torch.abs(
                        delta.detach()
                    )
                    .mean()
                    .cpu()
                )
            )

        model.eval()

        (
            val_metrics,
            _,
            _,
        ) = validation_callback(
            model
        )

        val_composite = (
            composite_score(
                val_metrics
            )
        )

        acceptable = (
            strict_parent_preservation(
                val_metrics,
                parent_val_metrics,
            )
        )

        history.append({
            "epoch": int(
                epoch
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
            "train_label_rank_loss": float(
                np.mean(
                    epoch_label_rank
                )
            ),
            "train_d2_correct_pair_no_regret_loss": float(
                np.mean(
                    epoch_no_regret
                )
            ),
            "train_preserve_loss": float(
                np.mean(
                    epoch_preserve
                )
            ),
            "train_d2_correct_pair_count_mean": float(
                np.mean(
                    epoch_correct_pair_count
                )
            ),
            "train_delta_abs_mean": float(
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
            "strict_parent_preservation": int(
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
                "learned_d2_correct_pair_no_regret_corrector"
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
        "best_epoch": (
            best_epoch
        ),
        "best_metrics": (
            best_metrics
        ),
        "best_composite": (
            best_composite
        ),
        "parent_composite": (
            parent_composite
        ),
        "composite_gain": (
            best_composite
            - parent_composite
        ),
        "history": pd.DataFrame(
            history
        ),
    }


def add_metric(
    rows,
    *,
    audit,
    seed,
    benchmark,
    scope,
    model_name,
    y,
    p,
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
        "model": model_name,
        "n": int(
            len(
                y
            )
        ),
        **m,
    })


def add_ensemble_metric(
    rows,
    *,
    audit,
    benchmark,
    scope,
    model_name,
    y,
    logits,
):
    stack = np.stack(
        [
            np.asarray(
                x,
                dtype=np.float64,
            )
            for x in logits
        ],
        axis=0,
    )

    z_bar = np.mean(
        stack,
        axis=0,
    )

    p_bar = sigmoid_np(
        z_bar
    )

    m = audit.safe_metrics(
        y,
        p_bar,
    )

    rows.append({
        "benchmark": benchmark,
        "scope": scope,
        "model": model_name,
        "n": int(
            len(
                y
            )
        ),
        "seed_count": int(
            stack.shape[0]
        ),
        "ensemble_protocol": (
            "mean_logit"
        ),
        **m,
    })


def build_ensemble_deltas(
    metric_df: pd.DataFrame,
):
    comparisons = [
        (
            "Stage43D10B_minus_D2Deep",
            "Stage43D10B",
            "D2Deep",
        ),
        (
            "Stage43D10B_minus_Stage43D9A",
            "Stage43D10B",
            "Stage43D9A",
        ),
        (
            "Stage43D9A_minus_D2Deep",
            "Stage43D9A",
            "D2Deep",
        ),
    ]

    rows = []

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
        lookup = {
            row[
                "model"
            ]: row
            for _, row
            in sub.iterrows()
        }

        for (
            comparison,
            left,
            right,
        ) in comparisons:
            row = {
                "benchmark": benchmark,
                "scope": scope,
                "comparison": comparison,
            }

            for metric in CORE_METRICS:
                row[
                    f"delta_{metric}"
                ] = float(
                    lookup[
                        left
                    ][
                        metric
                    ]
                    - lookup[
                        right
                    ][
                        metric
                    ]
                )

            rows.append(
                row
            )

    return pd.DataFrame(
        rows
    )


def main():
    args = parse_args()

    root = args.project_root.resolve()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 184)
    print(
        "STAGE 43D-10B — D2DEEP CORRECT-PAIR NO-REGRET RESIDUAL CORRECTOR"
    )
    print("=" * 184)
    print(
        f"Device:          {device}"
    )
    print(
        f"Protocol:        {PROTOCOL}"
    )
    print(
        f"Model seeds:     {args.model_seeds}"
    )
    print(
        "Parent:          frozen Stage43D-9A"
    )
    print(
        "Initialization:  exact Stage43D-9A identity"
    )
    print(
        "New lambda grid: NONE"
    )
    print(
        "Safe-rank:       preserve D2Deep-correct positive-negative margins"
    )
    print(
        "Selection:       internal only + strict 9A four-core preservation"
    )

    stage9a_path = (
        root
        / "scripts"
        / "02"
        / "43d9a_train_grouped_proteocast_representation_expert.py"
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

    stage9a = import_module_from_path(
        "stage9a_parent",
        stage9a_path,
    )

    audit = import_module_from_path(
        "stage8a_parent",
        stage8a_path,
    )

    stage7c = import_module_from_path(
        "stage7c_parent",
        stage7c_path,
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

    training_pool = pd.read_csv(
        root
        / "data/processed/training"
        / "d2deep_training_pool_2200.csv"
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
        root
        / "data/features/d2deep"
        / "d2deep_official_2200.npz",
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
        / "data/processed/splits"
        / "d2deep_split_indices_seed42.npz",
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
            root
            / "data/raw/prositehunter"
            / "labeled_features_meiler2001new.csv"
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
        / "outputs/final"
        / "stage43d9a_grouped_proteocast_representation_expert"
    )

    out_root = (
        root
        / "outputs/final"
        / "stage43d10b_d2_correct_pair_no_regret"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected_rows = []
    per_seed_metric_rows = []
    behavior_rows = []

    ensemble = {
        (
            "internal",
            "canonical_val_662",
        ): {
            "y": None,
            "logits": {
                "D2Deep": [],
                "Stage43D9A": [],
                "Stage43D10B": [],
            },
        },
        (
            "five_gene",
            "unseen_mutation_461",
        ): {
            "y": y_five[
                five_unseen
            ].copy(),
            "logits": {
                "D2Deep": [],
                "Stage43D9A": [],
                "Stage43D10B": [],
            },
        },
        (
            "drgn",
            "mutation_unseen_1662",
        ): {
            "y": y_drgn[
                drgn_unseen
            ].copy(),
            "logits": {
                "D2Deep": [],
                "Stage43D9A": [],
                "Stage43D10B": [],
            },
        },
    }

    print(
        "\n[1/6] INTERNAL-ONLY TRAINING"
    )

    for seed in [
        int(x)
        for x in args.model_seeds
    ]:
        print(
            "\n"
            + "#" * 184
        )
        print(
            f"SEED {seed}"
        )
        print(
            "#" * 184
        )

        seed_dir = (
            out_root
            / f"seed{seed}"
        )

        seed_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        parent_seed_dir = (
            stage9a_root
            / f"seed{seed}"
        )

        parent_config = json.loads(
            (
                parent_seed_dir
                / "selected_config.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        pc_prep = json.loads(
            (
                parent_seed_dir
                / "proteocast_preprocessing.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        parent_fallback = bool(
            parent_config[
                "identity_fallback"
            ]
        )

        parent_model = (
            stage9a.GroupedProteoCastResidualExpert(
                dropout=0.10
            )
            .to(device)
        )

        if not parent_fallback:
            parent_state = torch.load(
                parent_seed_dir
                / "selected_model.pt",
                map_location=device,
            )

            parent_model.load_state_dict(
                parent_state
            )

            parent_model.eval()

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
                X_external=(
                    X_training[
                        complete_indices
                    ]
                ),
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
            _,
        ) = mod43b.build_gate_raw_frame(
            internal_df,
            result_internal,
            plddt_mode=(
                pc_prep[
                    "plddt_mode"
                ]
            ),
        )

        (
            sources_internal,
            qc,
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
            f"source={qc['source_reconstruction_max_abs_error']:.3e} | "
            f"final={qc['final_logit_reconstruction_max_abs_error']:.3e}"
        )

        X_pc_internal = (
            stage9a.transform_pc_features(
                stage9a.extract_pc_feature_frame(
                    raw_internal
                ),
                pc_prep,
            )
        )

        local_train = np.isin(
            internal_global,
            train_idx,
        )

        local_val = np.isin(
            internal_global,
            val_idx,
        )

        extra_scaler = fit_extra_scaler(
            result_internal[
                "z_d2"
            ],
            sources_internal[
                "r_phys"
            ],
            local_train,
        )

        X_corrector_internal = (
            build_corrector_input(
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
                X_pc=(
                    X_pc_internal
                ),
                scaler=(
                    extra_scaler
                ),
            )
        )

        (
            _,
            _,
            z_parent_complete,
            _,
        ) = stage9a.infer_expert(
            model=parent_model,
            identity_fallback=(
                parent_fallback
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
            device=device,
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

        (
            z_parent_val_all,
            p_parent_val_all,
        ) = build_parent_validation(
            stage9a=stage9a,
            mod43b=mod43b,
            parent_model=parent_model,
            parent_fallback=(
                parent_fallback
            ),
            X_pc_complete=(
                X_pc_internal
            ),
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
            r_pc_complete=(
                sources_internal[
                    "r_proteocast"
                ]
            ),
            val_local_mask=(
                local_val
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

        parent_val_metrics = (
            mod43b.metrics(
                y_val_all,
                p_parent_val_all,
                z_parent_val_all,
            )
        )

        (
            lambda_rank,
            lambda_preserve,
        ) = STAGE43C_SELECTED_LAMBDAS[
            seed
        ]

        def validation_callback(
            candidate_model,
        ):
            (
                z_candidate_val,
                p_candidate_val,
            ) = make_candidate_validation(
                stage9a=stage9a,
                mod43b=mod43b,
                parent_model=parent_model,
                parent_fallback=(
                    parent_fallback
                ),
                corrector_model=(
                    candidate_model
                ),
                corrector_fallback=False,
                X_pc_complete=(
                    X_pc_internal
                ),
                X_corrector_complete=(
                    X_corrector_internal
                ),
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
                r_pc_complete=(
                    sources_internal[
                        "r_proteocast"
                    ]
                ),
                val_local_mask=(
                    local_val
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

            metrics = mod43b.metrics(
                y_val_all,
                p_candidate_val,
                z_candidate_val,
            )

            return (
                metrics,
                z_candidate_val,
                p_candidate_val,
            )

        selected = train_one_seed(
            stage9a=stage9a,
            mod43b=mod43b,
            seed=seed,
            lambda_rank=(
                lambda_rank
            ),
            lambda_preserve=(
                lambda_preserve
            ),
            X_corrector=(
                X_corrector_internal
            ),
            z_parent=(
                z_parent_complete
            ),
            z_d2=(
                result_internal[
                    "z_d2"
                ]
            ),
            y=(
                y_training[
                    internal_global
                ]
            ),
            train_mask=(
                local_train
            ),
            validation_callback=(
                validation_callback
            ),
            parent_val_metrics=(
                parent_val_metrics
            ),
            device=device,
            args=args,
        )

        corrector_model = (
            selected[
                "model"
            ]
        )

        corrector_fallback = bool(
            selected[
                "identity_fallback"
            ]
        )

        print(
            "SELECTED INTERNAL CHECKPOINT: "
            f"source={selected['best_source']} | "
            f"epoch={selected['best_epoch']} | "
            f"ΔComposite_vs_9A={selected['composite_gain']:+.6f} | "
            f"AUROC={selected['best_metrics']['roc_auc']:.6f} | "
            f"AUPRC={selected['best_metrics']['pr_auc']:.6f} | "
            f"F1={selected['best_metrics']['f1']:.6f} | "
            f"MCC={selected['best_metrics']['mcc']:.6f}"
        )

        config = {
            "seed": seed,
            "parent": (
                "Stage43D-9A"
            ),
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
                corrector_fallback
            ),
            "best_epoch": (
                selected[
                    "best_epoch"
                ]
            ),
            "composite_gain_vs_9a": (
                selected[
                    "composite_gain"
                ]
            ),
        }

        selected_rows.append(
            config
        )

        (
            seed_dir
            / "selected_config.json"
        ).write_text(
            json.dumps(
                config,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        (
            seed_dir
            / "corrector_preprocessing.json"
        ).write_text(
            json.dumps(
                {
                    "pc_preprocessor": (
                        pc_prep
                    ),
                    "extra_scaler": (
                        extra_scaler
                    ),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        selected[
            "history"
        ].to_csv(
            seed_dir
            / "training_history.csv",
            index=False,
        )

        if not corrector_fallback:
            torch.save(
                corrector_model.state_dict(),
                seed_dir
                / "selected_corrector.pt",
            )

        (
            z_candidate_val,
            p_candidate_val,
        ) = make_candidate_validation(
            stage9a=stage9a,
            mod43b=mod43b,
            parent_model=parent_model,
            parent_fallback=(
                parent_fallback
            ),
            corrector_model=(
                corrector_model
            ),
            corrector_fallback=(
                corrector_fallback
            ),
            X_pc_complete=(
                X_pc_internal
            ),
            X_corrector_complete=(
                X_corrector_internal
            ),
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
            r_pc_complete=(
                sources_internal[
                    "r_proteocast"
                ]
            ),
            val_local_mask=(
                local_val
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

        for model_name, p in [
            (
                "D2Deep",
                sigmoid_np(
                    z_d2_val_all
                ),
            ),
            (
                "Stage43D9A",
                p_parent_val_all,
            ),
            (
                "Stage43D10B",
                p_candidate_val,
            ),
        ]:
            add_metric(
                per_seed_metric_rows,
                audit=audit,
                seed=seed,
                benchmark="internal",
                scope="canonical_val_662",
                model_name=(
                    model_name
                ),
                y=y_val_all,
                p=p,
            )

        key = (
            "internal",
            "canonical_val_662",
        )

        if (
            ensemble[
                key
            ][
                "y"
            ]
            is None
        ):
            ensemble[
                key
            ][
                "y"
            ] = y_val_all.copy()

        ensemble[
            key
        ][
            "logits"
        ][
            "D2Deep"
        ].append(
            np.asarray(
                z_d2_val_all,
                dtype=np.float64,
            )
        )

        ensemble[
            key
        ][
            "logits"
        ][
            "Stage43D9A"
        ].append(
            np.asarray(
                z_parent_val_all,
                dtype=np.float64,
            )
        )

        ensemble[
            key
        ][
            "logits"
        ][
            "Stage43D10B"
        ].append(
            np.asarray(
                z_candidate_val,
                dtype=np.float64,
            )
        )

        def run_external(
            *,
            benchmark,
            scope,
            X_external,
            external_df,
            external_phys_raw,
            y_external,
            mask,
        ):
            result = (
                reference.compute_frozen_pipeline(
                    seed=seed,
                    root=root,
                    training_pool=training_pool,
                    X_training=X_training,
                    y_training=y_training,
                    train_idx=train_idx,
                    val_idx=val_idx,
                    X_external=X_external,
                    external_df=external_df,
                    external_phys_raw=(
                        external_phys_raw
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

            raw, _ = mod43b.build_gate_raw_frame(
                external_df,
                result,
                plddt_mode=(
                    pc_prep[
                        "plddt_mode"
                    ]
                ),
            )

            sources, _ = (
                audit.build_grouped_sources(
                    seed=seed,
                    benchmark=benchmark,
                    result=result,
                    raw_frame=raw,
                    tolerance=(
                        args.reconstruction_tolerance
                    ),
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

            X_corr = (
                build_corrector_input(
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
                    X_pc=(
                        X_pc
                    ),
                    scaler=(
                        extra_scaler
                    ),
                )
            )

            (
                _,
                _,
                z_parent,
                _,
            ) = stage9a.infer_expert(
                model=parent_model,
                identity_fallback=(
                    parent_fallback
                ),
                X_pc=X_pc,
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

            (
                delta,
                z_candidate,
                p_candidate,
            ) = infer_corrector(
                model=corrector_model,
                identity_fallback=(
                    corrector_fallback
                ),
                X_corrector=(
                    X_corr
                ),
                z_parent=(
                    z_parent
                ),
                device=device,
            )

            probs = {
                "D2Deep": sigmoid_np(
                    result[
                        "z_d2"
                    ]
                ),
                "Stage43D9A": sigmoid_np(
                    z_parent
                ),
                "Stage43D10B": (
                    p_candidate
                ),
            }

            y_scope = np.asarray(
                y_external,
                dtype=np.int64,
            )[
                mask
            ]

            for model_name, prob in probs.items():
                add_metric(
                    per_seed_metric_rows,
                    audit=audit,
                    seed=seed,
                    benchmark=benchmark,
                    scope=scope,
                    model_name=(
                        model_name
                    ),
                    y=y_scope,
                    p=(
                        prob[
                            mask
                        ]
                    ),
                )

                ensemble[
                    (
                        benchmark,
                        scope,
                    )
                ][
                    "logits"
                ][
                    model_name
                ].append(
                    probability_to_logit(
                        prob[
                            mask
                        ]
                    )
                )

            behavior_rows.append({
                "seed": seed,
                "benchmark": benchmark,
                "scope": scope,
                "delta_mean": float(
                    np.mean(
                        delta[
                            mask
                        ]
                    )
                ),
                "delta_abs_mean": float(
                    np.mean(
                        np.abs(
                            delta[
                                mask
                            ]
                        )
                    )
                ),
                "frac_delta_negative": float(
                    np.mean(
                        delta[
                            mask
                        ]
                        < 0.0
                    )
                ),
            })

            return probs

        five_probs = run_external(
            benchmark="five_gene",
            scope="unseen_mutation_461",
            X_external=X_five,
            external_df=five_df,
            external_phys_raw=(
                five_phys_raw
            ),
            y_external=y_five,
            mask=five_unseen,
        )

        drgn_probs = run_external(
            benchmark="drgn",
            scope="mutation_unseen_1662",
            X_external=X_drgn,
            external_df=drgn_df,
            external_phys_raw=(
                drgn_phys_raw
            ),
            y_external=y_drgn,
            mask=drgn_unseen,
        )

        drgn_new = audit.safe_metrics(
            y_drgn[
                drgn_unseen
            ],
            drgn_probs[
                "Stage43D10B"
            ][
                drgn_unseen
            ],
        )

        drgn_d2 = audit.safe_metrics(
            y_drgn[
                drgn_unseen
            ],
            drgn_probs[
                "D2Deep"
            ][
                drgn_unseen
            ],
        )

        print(
            "DRGN unseen selected: "
            f"AUROC Δ {drgn_new['roc_auc'] - drgn_d2['roc_auc']:+.6f} | "
            f"AUPRC Δ {drgn_new['pr_auc'] - drgn_d2['pr_auc']:+.6f} | "
            f"F1 Δ {drgn_new['f1'] - drgn_d2['f1']:+.6f} | "
            f"MCC Δ {drgn_new['mcc'] - drgn_d2['mcc']:+.6f}"
        )

    print(
        "\n[2/6] SAVE PER-SEED OUTPUTS"
    )

    selected_df = pd.DataFrame(
        selected_rows
    )

    per_seed_metric_df = pd.DataFrame(
        per_seed_metric_rows
    )

    behavior_df = pd.DataFrame(
        behavior_rows
    )

    selected_df.to_csv(
        out_root
        / "selected_configs.csv",
        index=False,
    )

    per_seed_metric_df.to_csv(
        out_root
        / "per_seed_metrics.csv",
        index=False,
    )

    behavior_df.to_csv(
        out_root
        / "corrector_behavior.csv",
        index=False,
    )

    print(
        "\n[3/6] FAIR MEAN-LOGIT ENSEMBLE"
    )

    ensemble_metric_rows = []

    for (
        benchmark,
        scope,
    ), payload in ensemble.items():
        for model_name in [
            "D2Deep",
            "Stage43D9A",
            "Stage43D10B",
        ]:
            add_ensemble_metric(
                ensemble_metric_rows,
                audit=audit,
                benchmark=benchmark,
                scope=scope,
                model_name=(
                    model_name
                ),
                y=payload[
                    "y"
                ],
                logits=payload[
                    "logits"
                ][
                    model_name
                ],
            )

    ensemble_metric_df = pd.DataFrame(
        ensemble_metric_rows
    )

    ensemble_delta_df = build_ensemble_deltas(
        ensemble_metric_df
    )

    ensemble_metric_df.to_csv(
        out_root
        / "ensemble_metrics.csv",
        index=False,
    )

    ensemble_delta_df.to_csv(
        out_root
        / "ensemble_deltas.csv",
        index=False,
    )

    headline = ensemble_delta_df[
        ensemble_delta_df[
            "comparison"
        ]
        == "Stage43D10B_minus_D2Deep"
    ][
        [
            "benchmark",
            "scope",
            "delta_roc_auc",
            "delta_pr_auc",
            "delta_f1",
            "delta_mcc",
        ]
    ]

    print(
        "\nMEAN-LOGIT ENSEMBLE · Stage43D-10B vs D2Deep"
    )

    print(
        headline.to_string(
            index=False
        )
    )

    vs_9a = ensemble_delta_df[
        ensemble_delta_df[
            "comparison"
        ]
        == "Stage43D10B_minus_Stage43D9A"
    ][
        [
            "benchmark",
            "scope",
            "delta_roc_auc",
            "delta_pr_auc",
            "delta_f1",
            "delta_mcc",
        ]
    ]

    print(
        "\nMEAN-LOGIT ENSEMBLE · Stage43D-10B vs Stage43D-9A"
    )

    print(
        vs_9a.to_string(
            index=False
        )
    )

    print(
        "\n[4/6] INTERNAL PRESERVATION AUDIT"
    )

    learned_count = int(
        np.sum(
            ~selected_df[
                "identity_fallback"
            ].astype(bool)
        )
    )

    print(
        f"Learned checkpoints: {learned_count}/{len(selected_df)}"
    )

    print(
        "\n[5/6] HARD ACCEPTANCE"
    )

    if len(
        args.model_seeds
    ) < 5:
        verdict = (
            "SMOKE_ONLY"
        )

        decision = (
            "PENDING_FULL_5SEED"
        )

        interpretation = (
            "Single/fewer-seed run is a smoke test only."
        )

    else:
        headline_lookup = {
            (
                row[
                    "benchmark"
                ],
                row[
                    "scope"
                ],
            ): row
            for _, row
            in headline.iterrows()
        }

        vs9a_lookup = {
            (
                row[
                    "benchmark"
                ],
                row[
                    "scope"
                ],
            ): row
            for _, row
            in vs_9a.iterrows()
        }

        drgn = headline_lookup[
            (
                "drgn",
                "mutation_unseen_1662",
            )
        ]

        drgn_ok = bool(
            float(
                drgn[
                    "delta_roc_auc"
                ]
            ) >= 0.0
            and float(
                drgn[
                    "delta_pr_auc"
                ]
            ) >= 0.0
            and float(
                drgn[
                    "delta_f1"
                ]
            ) > 0.0
            and float(
                drgn[
                    "delta_mcc"
                ]
            ) > 0.0
        )

        preserve_ok = True

        for key in [
            (
                "internal",
                "canonical_val_662",
            ),
            (
                "five_gene",
                "unseen_mutation_461",
            ),
        ]:
            row = vs9a_lookup[
                key
            ]

            for metric in CORE_METRICS:
                preserve_ok = (
                    preserve_ok
                    and float(
                        row[
                            f"delta_{metric}"
                        ]
                    ) >= 0.0
                )

        if (
            drgn_ok
            and preserve_ok
        ):
            verdict = (
                "ALL_HARD_GUARDRAILS_MET"
            )

            decision = (
                "PASS_CANDIDATE"
            )

            interpretation = (
                "Stage43D-10B satisfies the frozen DRGN improvement and "
                "Internal/Five-Gene preservation requirements."
            )

        else:
            verdict = (
                "HARD_GUARDRAILS_NOT_MET"
            )

            decision = (
                "REJECT_AS_FINAL"
            )

            interpretation = (
                "At least one frozen requirement is not met. "
                "Do not tune this loss using external labels."
            )

    print(
        "\n[6/6] SAVE SUMMARY"
    )

    summary = {
        "stage": "43D-10B",
        "experiment": (
            "D2Deep Correct-Pair No-Regret Residual Corrector"
        ),
        "parent": (
            "frozen Stage43D-9A"
        ),
        "initialization": (
            "exact Stage43D-9A identity"
        ),
        "training": True,
        "new_hyperparameter_grid": False,
        "safe_rank_objective": (
            "0.5*label_pairwise_rank + "
            "0.5*D2Deep-correct-pair margin no-regret"
        ),
        "selection": (
            "internal canonical only; strict Stage43D-9A "
            "AUROC/AUPRC/F1/MCC preservation"
        ),
        "learned_checkpoints": (
            learned_count
        ),
        "ensemble_protocol": (
            "mean_logit"
        ),
        "verdict": verdict,
        "decision": decision,
        "interpretation": interpretation,
        "hard_guardrails": {
            "drgn_vs_d2deep": {
                "delta_auroc": ">=0",
                "delta_auprc": ">=0",
                "delta_f1": ">0",
                "delta_mcc": ">0",
            },
            "internal_vs_stage9a": (
                "all four core deltas >=0"
            ),
            "five_gene_vs_stage9a": (
                "all four core deltas >=0"
            ),
        },
        "external_labels_usage": (
            "evaluation only; no fitting or selection"
        ),
    }

    (
        out_root
        / "stage43d10b_summary.json"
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
