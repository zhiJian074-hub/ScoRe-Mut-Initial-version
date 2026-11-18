#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage12F — D2Deep-Advantage-Constrained ProteoCast Expert

THIS STAGE REPLACES THE STAGE43D-9A PROTEOCAST EXPERT AT INFERENCE.

Final inference path
--------------------
    D2Deep
      |
      +--> frozen PhysChem residual r_phys
      |
      +--> frozen ProteoCast base components
              r_evo
              r_struct
              delta_core
              delta_semantic
                    |
                    v
          NEW Multi-Component ProteoCast Expert
                    |
                    v
                 delta_pc_new

    z_v2 =
        z_D2Deep
        + 0.2 * tanh(
            r_phys
            + r_pc_base
            + delta_pc_new
        )

where:
    r_pc_base =
        r_evo
        + r_struct
        + delta_core
        + delta_semantic

IMPORTANT:
Stage43D-9A is used ONLY as a TRAINING-TIME TEACHER / VALIDATION REFERENCE.
It is NOT part of the accepted Stage12F inference graph.

Why
---
Stage12A-v1 stacked another ProteoCast correction on top of Stage43D-9A:

    z_12A-v1 = z_9A + residual

That was useful as a prototype, but architecturally redundant.

Stage12F instead learns a NEW delta_pc_new that directly replaces the old
Stage43D-9A delta_pc teacher:

    old:
        r_pc_new = r_pc_base + delta_pc_9A

    new:
        r_pc_new = r_pc_base + delta_pc_v2

Thus the final paper model stays clean:

    D2Deep
    + frozen PhysChem
    + one Multi-Component ProteoCast Expert

Two-phase teacher-warm-start training
-------------------------------------
Stage43D-9A is still valuable because it already learned useful ProteoCast
corrections on Internal / Five-Gene.

Phase 1 first distills Stage43D-9A on INTERNAL TRAIN only so the new direct
replacement learns the old expert's behavior before label fine-tuning.

Phase 2 then uses z_9A as a TRAINING-TIME anchor:

    L =
        BCE(z_v2, y)
        + lambda_rank * pairwise_label_rank(z_v2, y)
        + lambda_preserve * (
              MSE(z_v2, z_9A_teacher)
              + weight_balance
          )

No new lambda grid.

Frozen Stage43C lambdas:
    seed42: lambda_rank=0.20, lambda_preserve=0.02
    seed43: lambda_rank=0.05, lambda_preserve=0.05
    seed44: lambda_rank=0.20, lambda_preserve=0.05
    seed45: lambda_rank=0.05, lambda_preserve=0.05
    seed46: lambda_rank=0.10, lambda_preserve=0.02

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

D2Deep-state branch:
    [z_d2,
     4*p_d2*(1-p_d2)]
    2 -> 4 -> 4

Each biological branch produces:
    signed branch correction in [-1, 1]

Soft fusion:
    sample-specific softmax weights:
        w_evo
        w_struct
        w_core
        w_semantic

    delta_pc_v2 =
        sum_k w_k * delta_k

Initialization
--------------
All branch scalar heads are zero-initialized.
Attention final logits are zero-initialized.

Therefore at initialization:
    delta_pc_v2 = 0

and:
    z_v2 = CurrentBio

NOT Stage43D-9A.

This is intentional:
Stage12F is a true replacement model, not a Stage43D-9A residual stack.

Checkpoint selection
--------------------
INTERNAL canonical validation only.

A learned replacement checkpoint is eligible only if, versus frozen
Stage43D-9A full canonical validation:

    delta AUROC >= 0
    delta AUPRC >= 0
    delta F1 >= 0
    delta MCC >= 0

and mean four-core delta > 1e-5.

If no checkpoint satisfies this:
    replacement training is considered unsuccessful for that seed.
For reporting continuity only, the script falls back to Stage43D-9A teacher
predictions, and marks:
    identity_fallback_to_stage9a_teacher = true

Such a fallback is NOT an accepted direct-replacement model.

Internal headline
-----------------
Full canonical validation = 662 rows.

Rows lacking complete biological context:
    Stage12F uses CurrentBio.
Stage43D-9A reference also uses CurrentBio on those rows.
Thus the full validation comparison is aligned and fair.

External benchmarks
-------------------
Five-Gene unseen mutation = 461
DRGN mutation-unseen = 1662

External labels are EVALUATION ONLY.

Hard final acceptance
---------------------
Only after five-seed FAIR MEAN-LOGIT:

DRGN vs D2Deep:
    delta AUROC >= 0
    delta AUPRC >= 0
    delta F1 > 0
    delta MCC > 0

Internal vs Stage43D-9A:
    all four core deltas >= 0

Five-Gene vs Stage43D-9A:
    all four core deltas >= 0

AND:
    all five selected seeds must be genuine direct-replacement checkpoints
    rather than Stage43D-9A teacher fallbacks.

Recommended first run
---------------------
cd D:\\1\\D2Deep-PLUS\\pythonProject

python .\\scripts\\02\\12f_train_d2deep_advantage_constrained_proteocast_expert.py `
  --model-seeds 42

Do NOT run all five seeds until seed42 smoke is inspected.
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

STRENGTH = 0.2

DEFAULT_DISTILL_EPOCHS = 30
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
        "--distill-epochs",
        type=int,
        default=DEFAULT_DISTILL_EPOCHS,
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
            1.0
            - p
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
        "bio_columns": list(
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

    X_state = (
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
        "state": X_state,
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


class Branch(
    nn.Module
):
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


class ComponentStructuredInteractionProteoCastExpert(
    nn.Module
):
    """
    Direct ProteoCast replacement model with four explicit biological
    branches and one cross-component nonlinear interaction mixer.

    Unlike earlier softmax-convex fusion:
        - Evolution, Structure, Core and Semantic stay separate;
        - D2Deep state is an additional conditioning branch;
        - their learned representations are concatenated;
        - one compact MLP models cross-component interactions directly.

    Stage43D-9A is used only as a training-time teacher/reference.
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
            2,
            4,
            2,
            dropout,
        )

        # 4 + 2 + 2 + 2 + 2 = 12.
        self.interaction_mixer = nn.Sequential(
            nn.Linear(
                12,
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

        self._init_currentbio_identity()

    def _init_currentbio_identity(
        self,
    ):
        # Exact CurrentBio initialization:
        # delta_pc_new == 0 before optimization.
        final = self.interaction_mixer[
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

        delta_pc_new = torch.tanh(
            self.interaction_mixer(
                fusion_input
            ).squeeze(
                1
            )
        )

        # Diagnostic branch activity only.
        # It is not used as a fusion coefficient.
        branch_activity = torch.stack(
            [
                torch.mean(
                    torch.abs(
                        h_evo
                    ),
                    dim=1,
                ),
                torch.mean(
                    torch.abs(
                        h_struct
                    ),
                    dim=1,
                ),
                torch.mean(
                    torch.abs(
                        h_core
                    ),
                    dim=1,
                ),
                torch.mean(
                    torch.abs(
                        h_sem
                    ),
                    dim=1,
                ),
            ],
            dim=1,
        )

        activity_share = (
            branch_activity
            / (
                torch.sum(
                    branch_activity,
                    dim=1,
                    keepdim=True,
                )
                + 1e-8
            )
        )

        return (
            delta_pc_new,
            activity_share,
            branch_activity,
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
    diagnostic_activity_share: torch.Tensor,
):
    """
    Stage12F has no learned softmax fusion weights.
    The previous balance term is therefore intentionally disabled.

    Returning zero preserves stable training plumbing without introducing
    a new regularizer or hyperparameter.
    """
    return diagnostic_activity_share.new_tensor(
        0.0
    )


def uncertainty_weighted_teacher_logit_loss(
    z_student: torch.Tensor,
    z_teacher: torch.Tensor,
):
    """
    Boundary-aware teacher logit matching.

    weight = 1 + 4*p_teacher*(1-p_teacher), in [1,2].
    This is deterministic and introduces no fitted threshold.
    """
    with torch.no_grad():
        p_teacher = torch.sigmoid(
            z_teacher
        )
        weight = (
            1.0
            + 4.0
            * p_teacher
            * (
                1.0
                - p_teacher
            )
        )

    return torch.mean(
        weight
        * (
            z_student
            - z_teacher
        )
        ** 2
    )


def teacher_pairwise_gap_loss(
    z_student: torch.Tensor,
    z_teacher: torch.Tensor,
):
    """
    Preserve teacher pairwise logit gaps without explicit O(B^2) pairs.

    Let d_i = student_i - teacher_i.
    Mean pairwise gap error equals 2 * Var(d).
    """
    diff = (
        z_student
        - z_teacher
    )

    centered = (
        diff
        - torch.mean(
            diff
        )
    )

    return (
        2.0
        * torch.mean(
            centered
            ** 2
        )
    )


def latent_teacher_residual_loss(
    delta_student: torch.Tensor,
    delta_teacher: torch.Tensor,
):
    """
    Directly imitate Stage43D-9A's learned ProteoCast latent residual.
    """
    return torch.mean(
        (
            delta_student
            - delta_teacher
        )
        ** 2
    )


def compute_total_loss(
    *,
    z_new,
    z_teacher,
    delta_pc,
    delta_teacher,
    weights,
    labels,
    lambda_rank,
    lambda_preserve,
):
    bce = F.binary_cross_entropy_with_logits(
        z_new,
        labels,
    )

    label_rank = pairwise_label_rank_loss(
        z_new,
        labels,
    )

    teacher_gap = teacher_pairwise_gap_loss(
        z_new,
        z_teacher,
    )

    # Same frozen lambda_rank, now shared between label ranking and
    # preservation of the teacher's ranking geometry.
    rank = (
        0.5
        * (
            label_rank
            + teacher_gap
        )
    )

    teacher_logit = (
        uncertainty_weighted_teacher_logit_loss(
            z_new,
            z_teacher,
        )
    )

    latent_preserve = (
        latent_teacher_residual_loss(
            delta_pc,
            delta_teacher,
        )
    )

    # Keep one preserve scalar so all existing Stage12B bookkeeping stays
    # valid. It now protects BOTH teacher logits and latent PC residuals.
    teacher_preserve = (
        teacher_logit
        + latent_preserve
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
            teacher_preserve
            + balance
        )
    )

    return {
        "total": total,
        "bce": bce,
        "rank": rank,
        "teacher_preserve": teacher_preserve,
        "balance": balance,
    }



def compute_release_loss(
    *,
    z_new,
    z_teacher,
    labels,
    lambda_rank,
):
    """
    Phase-2 teacher-release objective.

    IMPORTANT:
    Stage43D-9A is NOT part of the optimization objective here.

    Optimization:
        BCE(label)
        + frozen lambda_rank * label pairwise ranking

    z_teacher is used ONLY to report teacher drift as a diagnostic.
    No teacher logit / latent residual / pairwise teacher constraint is active.

    This tests whether the direct Stage12F architecture can preserve the
    distilled biological representation but escape the teacher's systematic
    external ranking behavior.
    """
    bce = F.binary_cross_entropy_with_logits(
        z_new,
        labels,
    )

    rank = pairwise_label_rank_loss(
        z_new,
        labels,
    )

    total = (
        bce
        + lambda_rank
        * rank
    )

    with torch.no_grad():
        teacher_drift = torch.mean(
            (
                z_new
                - z_teacher
            )
            ** 2
        )

    return {
        "total": total,
        "bce": bce,
        "rank": rank,
        # diagnostic only; NOT included in total loss
        "teacher_preserve": teacher_drift,
        "balance": z_new.new_tensor(
            0.0
        ),
    }

def make_loader(
    *,
    inputs: dict,
    z_d2: np.ndarray,
    r_phys: np.ndarray,
    r_pc_base: np.ndarray,
    z_teacher: np.ndarray,
    delta_teacher: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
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
                z_d2,
                dtype=np.float32,
            )[
                idx
            ]
        ),
        torch.from_numpy(
            np.asarray(
                r_phys,
                dtype=np.float32,
            )[
                idx
            ]
        ),
        torch.from_numpy(
            np.asarray(
                r_pc_base,
                dtype=np.float32,
            )[
                idx
            ]
        ),
        torch.from_numpy(
            np.asarray(
                z_teacher,
                dtype=np.float32,
            )[
                idx
            ]
        ),
        torch.from_numpy(
            np.asarray(
                delta_teacher,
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
def infer_direct_model(
    model,
    *,
    inputs,
    z_d2,
    r_phys,
    r_pc_base,
    device,
    batch_size,
):
    """
    Direct inference:
        z = z_d2 + 0.2*tanh(r_phys + r_pc_base + delta_pc_new)

    Stage43D-9A is NOT used here.
    """
    model.eval()

    n = len(
        z_d2
    )

    outputs = []
    weight_outputs = []
    branch_outputs = []
    delta_outputs = []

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

        delta_pc, weights, branch_delta = (
            model(
                *tensors
            )
        )

        delta_np = (
            delta_pc
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

        z_np = (
            np.asarray(
                z_d2[
                    start:end
                ],
                dtype=np.float64,
            )
            + STRENGTH
            * np.tanh(
                np.asarray(
                    r_phys[
                        start:end
                    ],
                    dtype=np.float64,
                )
                + np.asarray(
                    r_pc_base[
                        start:end
                    ],
                    dtype=np.float64,
                )
                + delta_np
            )
        )

        outputs.append(
            z_np
        )

        weight_outputs.append(
            weights
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

        branch_outputs.append(
            branch_delta
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

        delta_outputs.append(
            delta_np
        )

    return (
        np.concatenate(
            outputs,
            axis=0,
        ),
        np.concatenate(
            weight_outputs,
            axis=0,
        ),
        np.concatenate(
            branch_outputs,
            axis=0,
        ),
        np.concatenate(
            delta_outputs,
            axis=0,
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
    d2deep_metrics,
):
    """
    Stage12F selection rule.

    The scientific target is BioD2Deep > D2Deep, not necessarily
    BioD2Deep > Stage43D-9A.

    Eligibility on INTERNAL canonical validation:
        AUROC >= same-seed D2Deep
        AUPRC >= same-seed D2Deep
        F1    >= same-seed D2Deep
        MCC   >= same-seed D2Deep

    Among eligible checkpoints, selection uses a maximin rule:
        first maximize the weakest of the four metric deltas;
        then maximize their mean delta.

    This prevents a large F1/MCC improvement from hiding a ranking loss.
    No Five-Gene / DRGN label is used here.
    """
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


def replace_context_complete_val(
    *,
    z_missing_context_base_val,
    z_candidate_complete,
    local_val_mask,
    internal_global_indices,
    val_global_indices,
):
    """
    Full 662 candidate:
        context-complete rows -> direct Stage12F
        missing-context rows  -> CurrentBio

    This keeps the final inference graph independent of Stage43D-9A.
    """
    z_out = np.asarray(
        z_missing_context_base_val,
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
    teacher_model,
    teacher_fallback,
    pc_prep,
    device,
    tolerance,
):
    """
    Reconstruct frozen sources and Stage43D-9A teacher logits.

    Teacher logits are used only for:
        training anchor
        validation reference
        external comparison

    Direct Stage12F inference does NOT consume them.
    """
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

    X_pc_teacher = (
        stage9a.transform_pc_features(
            stage9a.extract_pc_feature_frame(
                raw
            ),
            pc_prep,
        )
    )

    (
        delta_pc_teacher,
        _,
        z_teacher,
        _,
    ) = stage9a.infer_expert(
        model=teacher_model,
        identity_fallback=(
            teacher_fallback
        ),
        X_pc=(
            X_pc_teacher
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

    z_d2 = np.asarray(
        result[
            "z_d2"
        ],
        dtype=np.float64,
    )

    r_phys = np.asarray(
        sources[
            "r_phys"
        ],
        dtype=np.float64,
    )

    r_pc_base = np.asarray(
        sources[
            "r_proteocast"
        ],
        dtype=np.float64,
    )

    z_current_reconstructed = (
        z_d2
        + STRENGTH
        * np.tanh(
            r_phys
            + r_pc_base
        )
    )

    current_error = float(
        np.max(
            np.abs(
                z_current_reconstructed
                - np.asarray(
                    result[
                        "z_final"
                    ],
                    dtype=np.float64,
                )
            )
        )
    )

    if current_error > tolerance:
        raise RuntimeError(
            f"{benchmark} CurrentBio reconstruction failed: "
            f"{current_error:.3e}"
        )

    return {
        "raw": raw,
        "sources": sources,
        "X_pc_teacher": (
            X_pc_teacher
        ),
        "delta_pc_teacher": np.asarray(
            delta_pc_teacher,
            dtype=np.float64,
        ),
        "z_d2": (
            z_d2
        ),
        "r_phys": (
            r_phys
        ),
        "r_pc_base": (
            r_pc_base
        ),
        "z_current": np.asarray(
            result[
                "z_final"
            ],
            dtype=np.float64,
        ),
        "z_teacher": np.asarray(
            z_teacher,
            dtype=np.float64,
        ),
        "current_reconstruction_error": (
            current_error
        ),
        "qc": qc,
    }


def summarize_weights(
    activity_share: np.ndarray,
    branch_activity: np.ndarray,
    delta_pc: np.ndarray,
):
    """
    Stage12F diagnostics.

    activity_share reflects branch embedding magnitude only.
    It is NOT a learned fusion weight.
    """
    activity_share = np.asarray(
        activity_share,
        dtype=np.float64,
    )

    branch_activity = np.asarray(
        branch_activity,
        dtype=np.float64,
    )

    delta_pc = np.asarray(
        delta_pc,
        dtype=np.float64,
    )

    names = [
        "evolution",
        "structure",
        "core",
        "semantic",
    ]

    out = {
        "diagnostic_only": True,
        "activity_share_is_fusion_weight": False,
        "delta_pc_mean": float(
            np.mean(
                delta_pc
            )
        ),
        "delta_pc_abs_mean": float(
            np.mean(
                np.abs(
                    delta_pc
                )
            )
        ),
        "delta_pc_std": float(
            np.std(
                delta_pc,
                ddof=0,
            )
        ),
    }

    for i, name in enumerate(
        names
    ):
        out[
            f"{name}_activity_share_mean"
        ] = float(
            np.mean(
                activity_share[
                    :,
                    i
                ]
            )
        )

        out[
            f"{name}_activity_share_std"
        ] = float(
            np.std(
                activity_share[
                    :,
                    i
                ],
                ddof=0,
            )
        )

        out[
            f"{name}_branch_activity_mean"
        ] = float(
            np.mean(
                branch_activity[
                    :,
                    i
                ]
            )
        )

    return out


def save_seed_predictions(
    seed_dir: Path,
    *,
    internal: dict,
    five: dict,
    drgn: dict,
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
        internal_z_current=(
            internal[
                "z_current"
            ]
        ),
        internal_z_stage9a_teacher=(
            internal[
                "z_teacher"
            ]
        ),
        internal_z_stage12a_v2=(
            internal[
                "z_v2"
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
        five_z_stage9a_teacher=(
            five[
                "z_teacher"
            ]
        ),
        five_z_stage12a_v2=(
            five[
                "z_v2"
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
        drgn_z_stage9a_teacher=(
            drgn[
                "z_teacher"
            ]
        ),
        drgn_z_stage12a_v2=(
            drgn[
                "z_v2"
            ]
        ),
    )


def main():
    args = parse_args()

    root = args.project_root.resolve()

    for seed in args.model_seeds:
        if seed not in FROZEN_LAMBDAS:
            raise ValueError(
                f"Unsupported model seed {seed}; "
                f"frozen seeds are {sorted(FROZEN_LAMBDAS)}."
            )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 194)
    print(
        "STAGE 12F — D2DEEP-ADVANTAGE-CONSTRAINED PROTEOCAST EXPERT"
    )
    print("=" * 194)
    print(f"Device:              {device}")
    print(f"Protocol:            {PROTOCOL}")
    print(f"Model seeds:         {args.model_seeds}")
    print("Inference parent:    D2Deep + frozen PhysChem + frozen PC base")
    print("Stage43D-9A role:    TRAINING-TIME TEACHER / REFERENCE ONLY")
    print("Inference Stage9A:   NONE")
    print("Initialization:      exact CurrentBio identity")
    print(f"Latent distillation:  {args.distill_epochs} epochs, INTERNAL train only")
    print("Distill targets:      Stage9A delta_pc + boundary-aware logits + pairwise gaps")
    print("New lambda grid:     NONE")
    print("Selection:           INTERNAL only; all four core >= D2Deep; maximin weakest advantage")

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
        / "outputs/final/stage12f_d2deep_advantage_constrained_proteocast"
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
            "teacher": [],
            "v2": [],
        },
        (
            "five_gene",
            "unseen_mutation_461",
        ): {
            "y": y_five[
                five_unseen
            ].copy(),
            "d2": [],
            "teacher": [],
            "v2": [],
        },
        (
            "drgn",
            "mutation_unseen_1662",
        ): {
            "y": y_drgn[
                drgn_unseen
            ].copy(),
            "d2": [],
            "teacher": [],
            "v2": [],
        },
    }

    per_seed_summary = []

    print(
        "\n[1/6] DIRECT REPLACEMENT TRAINING"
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

        teacher_dir = (
            stage9a_root
            / f"seed{seed}"
        )

        teacher_cfg = json.loads(
            (
                teacher_dir
                / "selected_config.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        pc_prep = json.loads(
            (
                teacher_dir
                / "proteocast_preprocessing.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        teacher_fallback = bool(
            teacher_cfg[
                "identity_fallback"
            ]
        )

        teacher_model = (
            stage9a.GroupedProteoCastResidualExpert(
                dropout=0.10
            )
            .to(
                device
            )
        )

        if not teacher_fallback:
            teacher_state = torch.load(
                teacher_dir
                / "selected_model.pt",
                map_location=device,
            )

            teacher_model.load_state_dict(
                teacher_state
            )

        teacher_model.eval()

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
                teacher_model=(
                    teacher_model
                ),
                teacher_fallback=(
                    teacher_fallback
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
            z_teacher_val_all,
            _,
        ) = (
            stage9a.make_full_validation_logits(
                mod43b=mod43b,
                model=(
                    teacher_model
                ),
                identity_fallback=(
                    teacher_fallback
                ),
                X_pc=(
                    frozen_internal[
                        "X_pc_teacher"
                    ]
                ),
                z_d2_complete=(
                    frozen_internal[
                        "z_d2"
                    ]
                ),
                r_phys_complete=(
                    frozen_internal[
                        "r_phys"
                    ]
                ),
                r_pc_base_complete=(
                    frozen_internal[
                        "r_pc_base"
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

        z_teacher_val_all = np.asarray(
            z_teacher_val_all,
            dtype=np.float64,
        )

        teacher_metrics = metrics_from_logits(
            audit,
            y_val_all,
            z_teacher_val_all,
        )

        # Primary Stage12F checkpoint reference.
        d2deep_val_metrics = metrics_from_logits(
            audit,
            y_val_all,
            np.asarray(
                z_d2_val_all,
                dtype=np.float64,
            ),
        )

        model = (
            ComponentStructuredInteractionProteoCastExpert(
                dropout=(
                    args.dropout
                )
            )
            .to(
                device
            )
        )

        # ----------------------------------------------------------
        # Initialization QC: exact CurrentBio identity.
        # ----------------------------------------------------------
        (
            z_init_complete,
            w_init,
            branch_init,
            delta_init,
        ) = infer_direct_model(
            model,
            inputs=(
                inputs_internal
            ),
            z_d2=(
                frozen_internal[
                    "z_d2"
                ]
            ),
            r_phys=(
                frozen_internal[
                    "r_phys"
                ]
            ),
            r_pc_base=(
                frozen_internal[
                    "r_pc_base"
                ]
            ),
            device=device,
            batch_size=(
                args.batch_size
            ),
        )

        init_error = float(
            np.max(
                np.abs(
                    z_init_complete
                    - frozen_internal[
                        "z_current"
                    ]
                )
            )
        )

        delta_init_abs = float(
            np.max(
                np.abs(
                    delta_init
                )
            )
        )

        if init_error > 1e-10:
            raise RuntimeError(
                f"CurrentBio identity initialization failed: {init_error:.3e}"
            )

        if delta_init_abs > 1e-12:
            raise RuntimeError(
                f"Initial delta_pc_new is not zero: {delta_init_abs:.3e}"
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
            r_phys=(
                frozen_internal[
                    "r_phys"
                ]
            ),
            r_pc_base=(
                frozen_internal[
                    "r_pc_base"
                ]
            ),
            z_teacher=(
                frozen_internal[
                    "z_teacher"
                ]
            ),
            delta_teacher=(
                frozen_internal[
                    "delta_pc_teacher"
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

        # ==========================================================
        # PHASE 1 — INTERNAL-ONLY TEACHER WARM START
        # ==========================================================
        # The direct replacement starts as exact CurrentBio. Before
        # asking it to outperform Stage43D-9A, first teach it to
        # reproduce the Stage43D-9A behavior using INTERNAL TRAIN only.
        #
        # This is knowledge distillation at training time only.
        # Stage43D-9A is never used by the accepted inference graph.
        print(
            f"\n[Distill] INTERNAL teacher warm-start for "
            f"{args.distill_epochs} epochs"
        )

        distill_optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=(
                args.lr
            ),
            weight_decay=(
                args.weight_decay
            ),
        )

        distill_history_rows = []

        for distill_epoch in range(
            1,
            args.distill_epochs
            + 1,
        ):
            model.train()

            distill_sum = 0.0
            latent_sum = 0.0
            gap_sum = 0.0
            balance_sum = 0.0
            n_seen = 0

            for batch in train_loader:
                (
                    x_evo,
                    x_struct,
                    x_core,
                    x_sem,
                    x_state,
                    z_d2_batch,
                    r_phys_batch,
                    r_pc_base_batch,
                    z_teacher_batch,
                    delta_teacher_batch,
                    y_batch,
                ) = [
                    t.to(
                        device,
                        non_blocking=True,
                    )
                    for t in batch
                ]

                distill_optimizer.zero_grad(
                    set_to_none=True
                )

                (
                    delta_pc,
                    weights,
                    _,
                ) = model(
                    x_evo,
                    x_struct,
                    x_core,
                    x_sem,
                    x_state,
                )

                z_student = (
                    z_d2_batch
                    + STRENGTH
                    * torch.tanh(
                        r_phys_batch
                        + r_pc_base_batch
                        + delta_pc
                    )
                )

                latent_loss = latent_teacher_residual_loss(
                    delta_pc,
                    delta_teacher_batch,
                )

                teacher_loss = (
                    uncertainty_weighted_teacher_logit_loss(
                        z_student,
                        z_teacher_batch,
                    )
                )

                teacher_gap_loss = (
                    teacher_pairwise_gap_loss(
                        z_student,
                        z_teacher_batch,
                    )
                )

                balance_loss = weight_balance_loss(
                    weights
                )

                # Direct latent imitation + boundary-aware output imitation +
                # teacher pairwise-gap preservation.
                # Existing frozen lambdas are reused; no new grid.
                distill_loss = (
                    latent_loss
                    + teacher_loss
                    + lambda_rank
                    * teacher_gap_loss
                    + lambda_preserve
                    * balance_loss
                )

                distill_loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0,
                )

                distill_optimizer.step()

                batch_n = int(
                    len(
                        y_batch
                    )
                )

                n_seen += batch_n

                distill_sum += (
                    float(
                        teacher_loss
                        .detach()
                        .cpu()
                    )
                    * batch_n
                )

                latent_sum += (
                    float(
                        latent_loss
                        .detach()
                        .cpu()
                    )
                    * batch_n
                )

                gap_sum += (
                    float(
                        teacher_gap_loss
                        .detach()
                        .cpu()
                    )
                    * batch_n
                )

                balance_sum += (
                    float(
                        balance_loss
                        .detach()
                        .cpu()
                    )
                    * batch_n
                )

            (
                z_distill_complete,
                w_distill,
                branch_distill,
                delta_distill,
            ) = infer_direct_model(
                model,
                inputs=(
                    inputs_internal
                ),
                z_d2=(
                    frozen_internal[
                        "z_d2"
                    ]
                ),
                r_phys=(
                    frozen_internal[
                        "r_phys"
                    ]
                ),
                r_pc_base=(
                    frozen_internal[
                        "r_pc_base"
                    ]
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
            )

            z_distill_val_all = (
                replace_context_complete_val(
                    z_missing_context_base_val=(
                        z_current_val_all
                    ),
                    z_candidate_complete=(
                        z_distill_complete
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

            distill_metrics = metrics_from_logits(
                audit,
                y_val_all,
                z_distill_val_all,
            )

            distill_delta = metric_deltas(
                distill_metrics,
                teacher_metrics,
            )

            distill_history_rows.append({
                "distill_epoch": (
                    distill_epoch
                ),
                "train_teacher_mse": (
                    distill_sum
                    / max(
                        1,
                        n_seen
                    )
                ),
                "train_balance": (
                    balance_sum
                    / max(
                        1,
                        n_seen
                    )
                ),
                **{
                    f"val_{m}": (
                        distill_metrics[
                            m
                        ]
                    )
                    for m in CORE_METRICS
                },
                **{
                    f"delta_{m}_vs_stage9a": (
                        distill_delta[
                            m
                        ]
                    )
                    for m in CORE_METRICS
                },
            })

            if (
                distill_epoch == 1
                or distill_epoch % 5 == 0
                or distill_epoch == args.distill_epochs
            ):
                print(
                    f"[Distill {distill_epoch:03d}/{args.distill_epochs:03d}] "
                    f"LatentMSE={latent_sum / max(1,n_seen):.6f} | "
                    f"LogitLoss={distill_sum / max(1,n_seen):.6f} | "
                    f"Gap={gap_sum / max(1,n_seen):.6f} | "
                    f"Balance(no-op)={balance_sum / max(1,n_seen):.6f} | "
                    f"ΔAUROC={distill_delta['roc_auc']:+.6f} | "
                    f"ΔAUPRC={distill_delta['pr_auc']:+.6f} | "
                    f"ΔF1={distill_delta['f1']:+.6f} | "
                    f"ΔMCC={distill_delta['mcc']:+.6f}"
                )

        pd.DataFrame(
            distill_history_rows
        ).to_csv(
            seed_dir
            / "distillation_history.csv",
            index=False,
        )

        # ==========================================================
        # PHASE 2 — DISTILL-THEN-RELEASE FINE-TUNING
        # ==========================================================
        # The component encoders have already learned the teacher's
        # ProteoCast representation during Phase 1.
        #
        # We now FREEZE Evolution / Structure / Core / Semantic / D2-state
        # encoders and RELEASE the interaction mixer from Stage43D-9A.
        #
        # Phase-2 loss contains NO teacher-preservation term. This is the
        # intended scientific change of Stage12F.
        print(
            f"\n[Release] INTERNAL label-only interaction fine-tuning for "
            f"{args.epochs} epochs"
        )
        print(
            "[Release] Frozen: Evolution / Structure / Core / Semantic / "
            "D2-state branches"
        )
        print(
            "[Release] Trainable: interaction_mixer only | "
            "Teacher loss: NONE"
        )

        frozen_modules = [
            model.evo_branch,
            model.struct_branch,
            model.core_branch,
            model.semantic_branch,
            model.state_branch,
        ]

        for module in frozen_modules:
            for parameter in module.parameters():
                parameter.requires_grad = False

        for parameter in model.interaction_mixer.parameters():
            parameter.requires_grad = True

        optimizer = torch.optim.AdamW(
            model.interaction_mixer.parameters(),
            lr=(
                args.lr
            ),
            weight_decay=(
                args.weight_decay
            ),
        )

        # The distilled endpoint itself is allowed to compete for
        # checkpoint selection before supervised fine-tuning.
        best = None

        (
            eligible_distill,
            min_advantage_distill,
            mean_advantage_distill,
            delta_distill_vs_d2,
        ) = eligible_internal_checkpoint(
            distill_metrics,
            d2deep_val_metrics,
        )

        if eligible_distill:
            best = {
                "epoch": 0,
                "phase": (
                    "distilled_endpoint"
                ),
                "min_advantage": (
                    min_advantage_distill
                ),
                "mean_advantage": (
                    mean_advantage_distill
                ),
                "metrics": (
                    distill_metrics
                ),
                "deltas_vs_d2deep": (
                    delta_distill_vs_d2
                ),
                "deltas_vs_stage9a": (
                    metric_deltas(
                        distill_metrics,
                        teacher_metrics,
                    )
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

        history_rows = []

        for epoch in range(
            1,
            args.epochs
            + 1,
        ):
            model.train()

            # Frozen distilled encoders should be deterministic during
            # release fine-tuning; only the interaction mixer remains in
            # training mode.
            for module in frozen_modules:
                module.eval()

            model.interaction_mixer.train()

            loss_acc = {
                "total": 0.0,
                "bce": 0.0,
                "rank": 0.0,
                "teacher_preserve": 0.0,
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
                    z_d2_batch,
                    r_phys_batch,
                    r_pc_base_batch,
                    z_teacher_batch,
                    delta_teacher_batch,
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

                (
                    delta_pc,
                    weights,
                    _,
                ) = model(
                    x_evo,
                    x_struct,
                    x_core,
                    x_sem,
                    x_state,
                )

                z_new = (
                    z_d2_batch
                    + STRENGTH
                    * torch.tanh(
                        r_phys_batch
                        + r_pc_base_batch
                        + delta_pc
                    )
                )

                losses = compute_release_loss(
                    z_new=(
                        z_new
                    ),
                    z_teacher=(
                        z_teacher_batch
                    ),
                    labels=(
                        y_batch
                    ),
                    lambda_rank=(
                        lambda_rank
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
                ] += (
                    batch_n
                )

                for key in [
                    "total",
                    "bce",
                    "rank",
                    "teacher_preserve",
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
                delta_complete,
            ) = infer_direct_model(
                model,
                inputs=(
                    inputs_internal
                ),
                z_d2=(
                    frozen_internal[
                        "z_d2"
                    ]
                ),
                r_phys=(
                    frozen_internal[
                        "r_phys"
                    ]
                ),
                r_pc_base=(
                    frozen_internal[
                        "r_pc_base"
                    ]
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
            )

            z_candidate_val_all = (
                replace_context_complete_val(
                    z_missing_context_base_val=(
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

            candidate_metrics = (
                metrics_from_logits(
                    audit,
                    y_val_all,
                    z_candidate_val_all,
                )
            )

            (
                eligible,
                min_advantage,
                mean_advantage,
                delta_metrics_vs_d2deep,
            ) = eligible_internal_checkpoint(
                candidate_metrics,
                d2deep_val_metrics,
            )

            delta_metrics_vs_stage9a = metric_deltas(
                candidate_metrics,
                teacher_metrics,
            )

            history_rows.append({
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
                        "teacher_preserve",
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
                    f"delta_{m}_vs_stage9a": (
                        delta_metrics_vs_stage9a[
                            m
                        ]
                    )
                    for m in CORE_METRICS
                },
                **{
                    f"delta_{m}_vs_d2deep": (
                        delta_metrics_vs_d2deep[
                            m
                        ]
                    )
                    for m in CORE_METRICS
                },
            })

            if (
                epoch == 1
                or epoch % 5 == 0
                or epoch == args.epochs
            ):
                print(
                    f"[Release {epoch:03d}/{args.epochs:03d}] "
                    f"Loss={loss_acc['total'] / max(1,loss_acc['n']):.6f} | "
                    f"BCE={loss_acc['bce'] / max(1,loss_acc['n']):.6f} | "
                    f"Rank={loss_acc['rank'] / max(1,loss_acc['n']):.6f} | "
                    f"TeacherDrift(diag)={loss_acc['teacher_preserve'] / max(1,loss_acc['n']):.6f} | "
                    f"Balance(no-op)={loss_acc['balance'] / max(1,loss_acc['n']):.6f} | "
                    f"MinCore_vsD2={min_advantage:+.6f} | "
                    f"MeanCore_vsD2={mean_advantage:+.6f} | "
                    f"ΔAUROC_vs9A={delta_metrics_vs_stage9a['roc_auc']:+.6f} | "
                    f"ΔAUPRC_vs9A={delta_metrics_vs_stage9a['pr_auc']:+.6f} | "
                    f"ELIGIBLE_vs_D2={'YES' if eligible else 'NO'}"
                )

            if eligible:
                if (
                    best is None
                    or (
                        min_advantage,
                        mean_advantage,
                    )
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
                        "phase": (
                            "teacher_released_interaction_finetune"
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
                        "deltas_vs_d2deep": (
                            delta_metrics_vs_d2deep
                        ),
                        "deltas_vs_stage9a": (
                            delta_metrics_vs_stage9a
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

            selected_phase = str(
                best.get(
                    "phase",
                    "teacher_released_interaction_finetune",
                )
            )

            selected_source = (
                "learned_distill_then_release_direct_replacement"
            )

            teacher_fallback_reporting = (
                False
            )

            torch.save(
                model.state_dict(),
                seed_dir
                / "selected_model.pt",
            )
        else:
            selected_epoch = 0

            selected_source = (
                "no_eligible_replacement_checkpoint"
            )

            selected_phase = (
                "none"
            )

            teacher_fallback_reporting = (
                True
            )

        # ----------------------------------------------------------
        # Selected Internal predictions.
        # ----------------------------------------------------------
        if learned:
            (
                z_selected_internal_complete,
                weights_internal,
                branch_internal,
                delta_internal,
            ) = infer_direct_model(
                model,
                inputs=(
                    inputs_internal
                ),
                z_d2=(
                    frozen_internal[
                        "z_d2"
                    ]
                ),
                r_phys=(
                    frozen_internal[
                        "r_phys"
                    ]
                ),
                r_pc_base=(
                    frozen_internal[
                        "r_pc_base"
                    ]
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
            )

            z_selected_internal_val = (
                replace_context_complete_val(
                    z_missing_context_base_val=(
                        z_current_val_all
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
        else:
            # Reporting fallback only.
            z_selected_internal_val = (
                z_teacher_val_all.copy()
            )

            weights_internal = np.full(
                (
                    len(
                        frozen_internal[
                            "z_d2"
                        ]
                    ),
                    4,
                ),
                0.25,
                dtype=np.float64,
            )

            branch_internal = np.zeros(
                (
                    len(
                        frozen_internal[
                            "z_d2"
                        ]
                    ),
                    4,
                ),
                dtype=np.float64,
            )

            delta_internal = np.zeros(
                len(
                    frozen_internal[
                        "z_d2"
                    ]
                ),
                dtype=np.float64,
            )

        selected_internal_metrics = (
            metrics_from_logits(
                audit,
                y_val_all,
                z_selected_internal_val,
            )
        )

        selected_internal_delta_vs_stage9a = (
            metric_deltas(
                selected_internal_metrics,
                teacher_metrics,
            )
        )

        selected_internal_delta_vs_d2deep = (
            metric_deltas(
                selected_internal_metrics,
                d2deep_val_metrics,
            )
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
            prepare_frozen_dataset(
                seed=seed,
                benchmark="five_gene",
                df=five_df,
                result=result_five,
                stage9a=stage9a,
                audit=audit,
                mod43b=mod43b,
                teacher_model=(
                    teacher_model
                ),
                teacher_fallback=(
                    teacher_fallback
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
                delta_five,
            ) = infer_direct_model(
                model,
                inputs=(
                    inputs_five
                ),
                z_d2=(
                    frozen_five[
                        "z_d2"
                    ]
                ),
                r_phys=(
                    frozen_five[
                        "r_phys"
                    ]
                ),
                r_pc_base=(
                    frozen_five[
                        "r_pc_base"
                    ]
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
            )
        else:
            z_selected_five = (
                frozen_five[
                    "z_teacher"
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

            delta_five = np.zeros(
                len(
                    z_selected_five
                ),
                dtype=np.float64,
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
            prepare_frozen_dataset(
                seed=seed,
                benchmark="drgn",
                df=drgn_df,
                result=result_drgn,
                stage9a=stage9a,
                audit=audit,
                mod43b=mod43b,
                teacher_model=(
                    teacher_model
                ),
                teacher_fallback=(
                    teacher_fallback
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
                delta_drgn,
            ) = infer_direct_model(
                model,
                inputs=(
                    inputs_drgn
                ),
                z_d2=(
                    frozen_drgn[
                        "z_d2"
                    ]
                ),
                r_phys=(
                    frozen_drgn[
                        "r_phys"
                    ]
                ),
                r_pc_base=(
                    frozen_drgn[
                        "r_pc_base"
                    ]
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
            )
        else:
            z_selected_drgn = (
                frozen_drgn[
                    "z_teacher"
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

            delta_drgn = np.zeros(
                len(
                    z_selected_drgn
                ),
                dtype=np.float64,
            )

        five_scope = (
            five_unseen
        )

        drgn_scope = (
            drgn_unseen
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

        five_teacher_metrics = metrics_from_logits(
            audit,
            y_five[
                five_scope
            ],
            frozen_five[
                "z_teacher"
            ][
                five_scope
            ],
        )

        five_v2_metrics = metrics_from_logits(
            audit,
            y_five[
                five_scope
            ],
            z_selected_five[
                five_scope
            ],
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

        drgn_teacher_metrics = metrics_from_logits(
            audit,
            y_drgn[
                drgn_scope
            ],
            frozen_drgn[
                "z_teacher"
            ][
                drgn_scope
            ],
        )

        drgn_v2_metrics = metrics_from_logits(
            audit,
            y_drgn[
                drgn_scope
            ],
            z_selected_drgn[
                drgn_scope
            ],
        )

        five_vs_teacher = metric_deltas(
            five_v2_metrics,
            five_teacher_metrics,
        )

        five_vs_d2 = metric_deltas(
            five_v2_metrics,
            five_d2_metrics,
        )

        drgn_vs_d2 = metric_deltas(
            drgn_v2_metrics,
            drgn_d2_metrics,
        )

        drgn_vs_teacher = metric_deltas(
            drgn_v2_metrics,
            drgn_teacher_metrics,
        )

        # ----------------------------------------------------------
        # Save.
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

        weight_summary = {
            "internal_context_complete": summarize_weights(
                weights_internal,
                branch_internal,
                delta_internal,
            ),
            "five_gene_all": summarize_weights(
                weights_five,
                branch_five,
                delta_five,
            ),
            "drgn_context_ready": summarize_weights(
                weights_drgn,
                branch_drgn,
                delta_drgn,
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
                "12F"
            ),
            "seed": (
                seed
            ),
            "source": (
                selected_source
            ),
            "genuine_direct_replacement_checkpoint": bool(
                learned
            ),
            "identity_fallback_to_stage9a_teacher_for_reporting": bool(
                teacher_fallback_reporting
            ),
            "selected_epoch": (
                selected_epoch
            ),
            "selected_phase": (
                selected_phase
            ),
            "distill_epochs": (
                args.distill_epochs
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
            "inference_graph": (
                "z_D2 + 0.2*tanh(r_phys + r_pc_base + delta_pc_v2)"
            ),
            "stage9a_role": (
                "training-time teacher and evaluation reference only"
            ),
            "stage9a_used_at_accepted_inference": False,
            "initialization": (
                "exact CurrentBio identity: delta_pc_v2=0"
            ),
            "selection": (
                "internal canonical validation only; require all four core metrics "
                "to be >= same-seed D2Deep; select by maximin weakest advantage"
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
                "y": (
                    y_val_all
                ),
                "z_d2": (
                    z_d2_val_all
                ),
                "z_current": (
                    z_current_val_all
                ),
                "z_teacher": (
                    z_teacher_val_all
                ),
                "z_v2": (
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
                "z_teacher": (
                    frozen_five[
                        "z_teacher"
                    ][
                        five_scope
                    ]
                ),
                "z_v2": (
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
                "z_teacher": (
                    frozen_drgn[
                        "z_teacher"
                    ][
                        drgn_scope
                    ]
                ),
                "z_v2": (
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
            "teacher"
        ].append(
            np.asarray(
                z_teacher_val_all,
                dtype=np.float64,
            )
        )

        ensemble_store[
            (
                "internal",
                "canonical_val_662",
            )
        ][
            "v2"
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
            "teacher"
        ].append(
            frozen_five[
                "z_teacher"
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
            "v2"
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
            "teacher"
        ].append(
            frozen_drgn[
                "z_teacher"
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
            "v2"
        ].append(
            z_selected_drgn[
                drgn_scope
            ]
        )

        print(
            "Reconstruction QC: "
            f"source="
            f"{frozen_internal['qc']['source_reconstruction_max_abs_error']:.3e} "
            f"| CurrentBio="
            f"{frozen_internal['current_reconstruction_error']:.3e} "
            f"| init_currentbio_identity="
            f"{init_error:.3e}"
        )

        if learned:
            print(
                "SELECTED DIRECT REPLACEMENT: "
                f"phase={selected_phase} "
                f"| epoch={selected_epoch} "
                f"| MinCore_vs_D2={best['min_advantage']:+.6f} "
                f"| MeanCore_vs_D2={best['mean_advantage']:+.6f} "
                f"| AUROC={selected_internal_metrics['roc_auc']:.6f} "
                f"| AUPRC={selected_internal_metrics['pr_auc']:.6f} "
                f"| F1={selected_internal_metrics['f1']:.6f} "
                f"| MCC={selected_internal_metrics['mcc']:.6f}"
            )
        else:
            print(
                "SELECTED DIRECT REPLACEMENT: NONE "
                "| reporting fallback=Stage43D-9A teacher"
            )

        print(
            "Internal vs D2Deep: "
            f"AUROC Δ {selected_internal_delta_vs_d2deep['roc_auc']:+.6f} | "
            f"AUPRC Δ {selected_internal_delta_vs_d2deep['pr_auc']:+.6f} | "
            f"F1 Δ {selected_internal_delta_vs_d2deep['f1']:+.6f} | "
            f"MCC Δ {selected_internal_delta_vs_d2deep['mcc']:+.6f}"
        )

        print(
            "Five-Gene vs D2Deep: "
            f"AUROC Δ {five_vs_d2['roc_auc']:+.6f} | "
            f"AUPRC Δ {five_vs_d2['pr_auc']:+.6f} | "
            f"F1 Δ {five_vs_d2['f1']:+.6f} | "
            f"MCC Δ {five_vs_d2['mcc']:+.6f}"
        )

        print(
            "Five-Gene vs 9A teacher: "
            f"AUROC Δ {five_vs_teacher['roc_auc']:+.6f} | "
            f"AUPRC Δ {five_vs_teacher['pr_auc']:+.6f} | "
            f"F1 Δ {five_vs_teacher['f1']:+.6f} | "
            f"MCC Δ {five_vs_teacher['mcc']:+.6f}"
        )

        print(
            "DRGN vs D2Deep: "
            f"AUROC Δ {drgn_vs_d2['roc_auc']:+.6f} | "
            f"AUPRC Δ {drgn_vs_d2['pr_auc']:+.6f} | "
            f"F1 Δ {drgn_vs_d2['f1']:+.6f} | "
            f"MCC Δ {drgn_vs_d2['mcc']:+.6f}"
        )

        print(
            "DRGN vs 9A teacher: "
            f"AUROC Δ {drgn_vs_teacher['roc_auc']:+.6f} | "
            f"AUPRC Δ {drgn_vs_teacher['pr_auc']:+.6f} | "
            f"F1 Δ {drgn_vs_teacher['f1']:+.6f} | "
            f"MCC Δ {drgn_vs_teacher['mcc']:+.6f}"
        )

        per_seed_summary.append({
            "seed": (
                seed
            ),
            "genuine_direct_checkpoint": int(
                learned
            ),
            "selected_epoch": (
                selected_epoch
            ),
            "selected_phase": (
                selected_phase
            ),
            "selected_source": (
                selected_source
            ),
            "currentbio_identity_error": (
                init_error
            ),
            **{
                f"internal_delta_{m}_vs_stage9a": (
                    selected_internal_delta_vs_stage9a[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"internal_delta_{m}_vs_d2deep": (
                    selected_internal_delta_vs_d2deep[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"five_delta_{m}_vs_stage9a": (
                    five_vs_teacher[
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
                f"drgn_delta_{m}_vs_stage9a": (
                    drgn_vs_teacher[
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

        z_teacher = np.mean(
            np.stack(
                payload[
                    "teacher"
                ],
                axis=0,
            ),
            axis=0,
        )

        z_v2 = np.mean(
            np.stack(
                payload[
                    "v2"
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

        m_teacher = metrics_from_logits(
            audit,
            y,
            z_teacher,
        )

        m_v2 = metrics_from_logits(
            audit,
            y,
            z_v2,
        )

        d_vs_d2 = metric_deltas(
            m_v2,
            m_d2,
        )

        d_vs_teacher = metric_deltas(
            m_v2,
            m_teacher,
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
                f"stage12f_{m}": (
                    m_v2[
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
                    d_vs_teacher[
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
        "\nMEAN-LOGIT · Stage12F vs D2Deep"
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
        "\nMEAN-LOGIT · Stage12F vs Stage43D-9A"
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
        "\n[4/6] DIRECT-REPLACEMENT CHECKPOINT AUDIT"
    )

    genuine_count = int(
        per_seed_df[
            "genuine_direct_checkpoint"
        ].sum()
    )

    print(
        f"Genuine direct replacement checkpoints: "
        f"{genuine_count}/{len(args.model_seeds)}"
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
        internal = lookup[
            "internal"
        ]

        five = lookup[
            "five_gene"
        ]

        drgn_row = lookup[
            "drgn"
        ]

        def all_four_positive_vs_d2deep(row):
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

        internal_target = all_four_positive_vs_d2deep(
            internal
        )

        five_target = all_four_positive_vs_d2deep(
            five
        )

        drgn_target = all_four_positive_vs_d2deep(
            drgn_row
        )

        all_genuine = bool(
            genuine_count
            == len(
                args.model_seeds
            )
        )

        hard_pass = bool(
            internal_target
            and five_target
            and drgn_target
            and all_genuine
        )

        verdict = (
            "PASS"
            if hard_pass
            else "REJECT"
        )

        decision = (
            "FREEZE_STAGE12F"
            if hard_pass
            else "DO_NOT_FREEZE_STAGE12F"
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
            "12F"
        ),
        "experiment": (
            "D2Deep-Advantage-Constrained ProteoCast Expert"
        ),
        "training": True,
        "inference_graph": (
            "D2Deep + frozen PhysChem + frozen PC base + "
            "one component-structured interaction ProteoCast Expert"
        ),
        "stage9a_role": (
            "training-time teacher and diagnostic reference only"
        ),
        "stage9a_in_accepted_inference_graph": False,
        "initialization": (
            "exact CurrentBio identity; Phase1 Stage9A latent/logit distillation; Phase2 teacher release with frozen component encoders"
        ),
        "new_hyperparameter_grid": False,
        "architectural_change_from_previous_stage": (
            "architecture frozen from Stage12F; change only training strategy: "
            "distill first, then release teacher and tune interaction mixer only"
        ),
        "softmax_fusion_weights": False,
        "balance_regularizer_active": False,
        "phase2_teacher_constraint_active": False,
        "phase2_frozen_modules": (
            "Evolution/Structure/Core/Semantic/D2-state branches"
        ),
        "phase2_trainable_module": (
            "interaction_mixer only"
        ),
        "primary_project_objective": (
            "BioD2Deep must outperform D2Deep on Internal canonical, "
            "Five-Gene unseen mutation, and DRGN mutation-unseen for "
            "AUROC/AUPRC/F1/MCC"
        ),
        "stage9a_preservation_is_hard_constraint": False,
        "internal_checkpoint_priority": (
            "maximize weakest core delta vs D2Deep, then mean core delta"
        ),
        "training_schedule": (
            "Phase1 INTERNAL-only latent residual + boundary-aware logit + pairwise-gap distillation; "
            "Phase2 freeze biological/state encoders and fine-tune interaction mixer with labels only"
        ),
        "distill_epochs": (
            args.distill_epochs
        ),
        "loss": (
            "Phase1: latent delta_pc MSE + boundary-aware teacher-logit loss + "
            "frozen lambda_rank*teacher-pairwise-gap; "
            "Phase2: BCE + frozen lambda_rank*label-pairwise-rank only; "
            "no Stage9A teacher constraint in Phase2"
        ),
        "selection": (
            "Internal canonical validation only; require all four core metrics "
            "to be >= same-seed D2Deep; select by maximin weakest advantage"
        ),
        "model_seeds": [
            int(
                x
            )
            for x in args.model_seeds
        ],
        "genuine_direct_replacement_checkpoints": (
            genuine_count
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
            "drgn_vs_d2deep": (
                "AUROC>=0, AUPRC>=0, F1>0, MCC>0"
            ),
            "internal_vs_d2deep": (
                "AUROC>0, AUPRC>0, F1>0, MCC>0"
            ),
            "five_gene_vs_d2deep": (
                "AUROC>0, AUPRC>0, F1>0, MCC>0"
            ),
            "all_selected_seeds": (
                "must be genuine direct-replacement checkpoints"
            ),
        },
        "external_labels_usage": (
            "evaluation only; no fitting, checkpoint selection, "
            "architecture tuning, loss tuning, or hyperparameter tuning"
        ),
    }

    (
        out_root
        / "stage12f_summary.json"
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
