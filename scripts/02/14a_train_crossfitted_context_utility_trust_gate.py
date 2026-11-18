#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage14A — Cross-Fitted Context Utility Trust Gate
==================================================

Scientific motivation
---------------------
Stage13A showed that BioD2Deep has real correction capacity, but its
cross-domain selectivity is incomplete:

Five-Gene:
    rescue = 13
    harm   = 1
    correction precision = 92.86%

DRGN:
    rescue = 43
    harm   = 43
    correction precision = 50%

Pairwise DRGN:
    rank rescued = 5473
    rank harmed  = 6190

The key problem is therefore not:
    "Can biological context correct D2Deep?"

but:
    "When should a biological correction be trusted?"

Stage14A treats the already-trained Stage12H BioD2Deep prediction as a
FROZEN candidate correction and trains a separate utility/trust model.

This is intentionally different from the earlier Stage43D-5 utility gate:
    1) the correction model is NOT jointly optimized with utility;
    2) utility is a separate meta-learning task;
    3) the trust model operates on five-seed ensemble reliability features;
    4) INTERNAL utility estimates are evaluated with 5-fold cross-fitting;
    5) there is NO lambda_utility grid;
    6) Five-Gene / DRGN labels are never used for fitting or selection.

Frozen source model
-------------------
Default source:
    outputs/final/stage12h_decision_preserving_intraside_rank_refiner

For each sample and seed:
    z_d2[s]
    z_bio[s]

Candidate biological correction:
    c[s] = z_bio[s] - z_d2[s]

Mean-logit source predictions:
    z_D  = mean_s z_d2[s]
    z_B  = mean_s z_bio[s]
    cbar = z_B - z_D

Utility target
--------------
On INTERNAL only:

    gain_i
      = BCE(z_D2_i, y_i)
        - BCE(z_Bio_i, y_i)

gain > 0:
    accepting the frozen BioD2Deep correction reduces classification loss.

gain < 0:
    accepting the correction increases classification loss.

Binary utility target:
    t_i = 1[gain_i > 0]

The utility model predicts:
    g_i = P(context correction is useful | reliability state)

Final selective intervention:
    z_final_i
      = z_D2_i
        + g_i * (z_Bio_i - z_D2_i)

Thus:
    g ≈ 0 -> preserve D2Deep
    g ≈ 1 -> accept BioD2Deep correction

No hard gate threshold is used.

Trust features
--------------
All features are label-free at inference time and derived from the frozen
five-seed D2Deep / BioD2Deep outputs:

    z_d2_mean
    z_d2_std
    z_bio_mean
    z_bio_std
    correction_mean
    correction_std
    mean_abs_correction
    correction_sign_agreement
    d2_uncertainty
    bio_uncertainty
    abs_z_d2_mean
    abs_z_bio_mean
    probability_shift
    probability_shift_std
    d2_seed_decision_disagreement
    bio_seed_decision_disagreement

These features quantify:
    - correction magnitude,
    - cross-seed epistemic stability,
    - baseline uncertainty,
    - prediction-boundary proximity.

Cross-fitting
-------------
The INTERNAL canonical samples are divided into fixed 5-fold stratified
meta-folds.

For each fold:
    - preprocessing is fit on the other four folds only;
    - utility model is trained on the other four folds only;
    - trust probability is predicted for the held-out fold.

This produces an OOF INTERNAL Stage14A prediction.

After OOF evaluation:
    one final utility model is trained on all INTERNAL samples and applied
    unchanged to Five-Gene and DRGN.

Important limitation
--------------------
Stage12H itself was developed/selected using the existing INTERNAL development
protocol. Therefore Stage14A OOF estimates protect against utility-model
self-fitting, but they do not create a brand-new untouched final test.
A truly untouched final benchmark (e.g. temporal ClinVar or TP53 DMS) should
still be reserved for the final paper claim.

Primary success target
----------------------
The project-level hard target remains unchanged:

    BioD2Deep > D2Deep

for:
    AUROC / AUPRC / F1 / MCC

on:
    INTERNAL canonical OOF
    Five-Gene unseen mutation
    DRGN mutation-unseen

Extended rescue/ranking metrics are diagnostic and complementary only.

Recommended run
---------------
cd D:\\1\\D2Deep-PLUS\\pythonProject

python .\\scripts\\02\\14a_train_crossfitted_context_utility_trust_gate.py
"""

from __future__ import annotations

import argparse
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

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold


DEFAULT_FOLDS = 5
DEFAULT_EPOCHS = 120
DEFAULT_BATCH_SIZE = 128
DEFAULT_LR = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_DROPOUT = 0.10
RANDOM_SEED = 42

CORE_METRICS = [
    "roc_auc",
    "pr_auc",
    "f1",
    "mcc",
]

SCOPES = {
    "internal": "canonical_val_662",
    "five": "unseen_mutation_461",
    "drgn": "mutation_unseen_1662",
}

FEATURE_NAMES = [
    "z_d2_mean",
    "z_d2_std",
    "z_bio_mean",
    "z_bio_std",
    "correction_mean",
    "correction_std",
    "mean_abs_correction",
    "correction_sign_agreement",
    "d2_uncertainty",
    "bio_uncertainty",
    "abs_z_d2_mean",
    "abs_z_bio_mean",
    "probability_shift",
    "probability_shift_std",
    "d2_seed_decision_disagreement",
    "bio_seed_decision_disagreement",
]


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )

    ap.add_argument(
        "--source-stage",
        type=Path,
        default=None,
        help=(
            "Frozen source stage containing seed*/selected_predictions.npz. "
            "Defaults to Stage12H."
        ),
    )

    ap.add_argument(
        "--folds",
        type=int,
        default=DEFAULT_FOLDS,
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

    return ap.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sigmoid_np(z):
    z = np.asarray(
        z,
        dtype=np.float64,
    )

    return 1.0 / (
        1.0
        + np.exp(
            -np.clip(
                z,
                -60.0,
                60.0,
            )
        )
    )


def bce_from_logit_np(z, y):
    z = np.asarray(
        z,
        dtype=np.float64,
    )

    y = np.asarray(
        y,
        dtype=np.float64,
    )

    # Numerically stable BCE-with-logits:
    # max(z,0) - z*y + log(1+exp(-abs(z)))
    return (
        np.maximum(
            z,
            0.0,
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


def safe_div(num, den):
    if den == 0:
        return float("nan")
    return float(
        num / den
    )


def safe_roc_auc(y, p):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    if len(
        np.unique(
            y
        )
    ) < 2:
        return float("nan")

    return float(
        roc_auc_score(
            y,
            p,
        )
    )


def metrics_from_logits(y, z):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    z = np.asarray(
        z,
        dtype=np.float64,
    )

    p = sigmoid_np(
        z
    )

    pred = (
        z >= 0.0
    ).astype(
        np.int64
    )

    return {
        "roc_auc": safe_roc_auc(
            y,
            p,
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
        "brier": float(
            brier_score_loss(
                y,
                p,
            )
        ),
        "bce": float(
            np.mean(
                bce_from_logit_np(
                    z,
                    y,
                )
            )
        ),
    }


def metric_deltas(left, right):
    return {
        m: float(
            left[
                m
            ]
            - right[
                m
            ]
        )
        for m in CORE_METRICS
    }


def detect_candidate_key(npz, scope):
    prefix = (
        f"{scope}_z_"
    )

    ignore = {
        f"{scope}_z_d2",
        f"{scope}_z_current",
    }

    candidates = [
        k
        for k in npz.files
        if k.startswith(
            prefix
        )
        and k not in ignore
    ]

    if len(
        candidates
    ) != 1:
        raise RuntimeError(
            f"Expected exactly one source BioD2Deep key for scope={scope}. "
            f"Found={candidates}; all keys={npz.files}"
        )

    return candidates[
        0
    ]


def discover_seed_dirs(stage_dir: Path):
    dirs = []

    for p in stage_dir.glob(
        "seed*"
    ):
        if (
            p.is_dir()
            and (
                p
                / "selected_predictions.npz"
            ).exists()
        ):
            try:
                seed = int(
                    p.name.replace(
                        "seed",
                        "",
                    )
                )
            except ValueError:
                continue

            dirs.append(
                (
                    seed,
                    p,
                )
            )

    dirs.sort(
        key=lambda x: x[
            0
        ]
    )

    if len(
        dirs
    ) < 2:
        raise RuntimeError(
            f"Need multiple source seeds; found {len(dirs)} under {stage_dir}"
        )

    return dirs


def load_source_predictions(stage_dir: Path):
    seed_dirs = discover_seed_dirs(
        stage_dir
    )

    seeds = [
        seed
        for seed, _
        in seed_dirs
    ]

    store = {
        scope: {
            "y": None,
            "z_d2": [],
            "z_bio": [],
            "bio_key": None,
        }
        for scope
        in SCOPES
    }

    for seed, seed_dir in seed_dirs:
        path = (
            seed_dir
            / "selected_predictions.npz"
        )

        d = np.load(
            path,
            allow_pickle=False,
        )

        for scope in SCOPES:
            y_key = (
                f"{scope}_y"
            )

            d2_key = (
                f"{scope}_z_d2"
            )

            bio_key = detect_candidate_key(
                d,
                scope,
            )

            y = d[
                y_key
            ].astype(
                np.int64
            )

            z_d2 = d[
                d2_key
            ].astype(
                np.float64
            )

            z_bio = d[
                bio_key
            ].astype(
                np.float64
            )

            if store[
                scope
            ][
                "y"
            ] is None:
                store[
                    scope
                ][
                    "y"
                ] = y
            else:
                if not np.array_equal(
                    store[
                        scope
                    ][
                        "y"
                    ],
                    y,
                ):
                    raise RuntimeError(
                        f"Label mismatch across seeds for {scope}"
                    )

            store[
                scope
            ][
                "z_d2"
            ].append(
                z_d2
            )

            store[
                scope
            ][
                "z_bio"
            ].append(
                z_bio
            )

            if store[
                scope
            ][
                "bio_key"
            ] is None:
                store[
                    scope
                ][
                    "bio_key"
                ] = (
                    bio_key
                )

    for scope in SCOPES:
        store[
            scope
        ][
            "z_d2"
        ] = np.stack(
            store[
                scope
            ][
                "z_d2"
            ],
            axis=0,
        )

        store[
            scope
        ][
            "z_bio"
        ] = np.stack(
            store[
                scope
            ][
                "z_bio"
            ],
            axis=0,
        )

    return (
        seeds,
        store,
    )


def seed_decision_disagreement(
    z_seed,
):
    """
    Fraction of seeds disagreeing with the majority binary decision.
    Range [0, 0.5] for odd seed counts.
    """
    decisions = (
        z_seed >= 0.0
    ).astype(
        np.float64
    )

    positive_fraction = np.mean(
        decisions,
        axis=0,
    )

    return np.minimum(
        positive_fraction,
        1.0 - positive_fraction,
    )


def build_reliability_features(
    z_d2_seed,
    z_bio_seed,
):
    z_d2_seed = np.asarray(
        z_d2_seed,
        dtype=np.float64,
    )

    z_bio_seed = np.asarray(
        z_bio_seed,
        dtype=np.float64,
    )

    if (
        z_d2_seed.ndim != 2
        or z_bio_seed.ndim != 2
        or z_d2_seed.shape
        != z_bio_seed.shape
    ):
        raise RuntimeError(
            "Expected z_d2_seed and z_bio_seed as [n_seeds, n_samples]."
        )

    correction = (
        z_bio_seed
        - z_d2_seed
    )

    z_d2_mean = np.mean(
        z_d2_seed,
        axis=0,
    )

    z_bio_mean = np.mean(
        z_bio_seed,
        axis=0,
    )

    z_d2_std = np.std(
        z_d2_seed,
        axis=0,
        ddof=0,
    )

    z_bio_std = np.std(
        z_bio_seed,
        axis=0,
        ddof=0,
    )

    correction_mean = np.mean(
        correction,
        axis=0,
    )

    correction_std = np.std(
        correction,
        axis=0,
        ddof=0,
    )

    mean_abs_correction = np.mean(
        np.abs(
            correction
        ),
        axis=0,
    )

    sign_correction = np.sign(
        correction
    )

    correction_sign_agreement = np.abs(
        np.mean(
            sign_correction,
            axis=0,
        )
    )

    p_d2_seed = sigmoid_np(
        z_d2_seed
    )

    p_bio_seed = sigmoid_np(
        z_bio_seed
    )

    p_d2_mean = sigmoid_np(
        z_d2_mean
    )

    p_bio_mean = sigmoid_np(
        z_bio_mean
    )

    d2_uncertainty = (
        4.0
        * p_d2_mean
        * (
            1.0
            - p_d2_mean
        )
    )

    bio_uncertainty = (
        4.0
        * p_bio_mean
        * (
            1.0
            - p_bio_mean
        )
    )

    probability_shift_seed = (
        p_bio_seed
        - p_d2_seed
    )

    probability_shift = (
        p_bio_mean
        - p_d2_mean
    )

    probability_shift_std = np.std(
        probability_shift_seed,
        axis=0,
        ddof=0,
    )

    d2_seed_decision_disagreement = (
        seed_decision_disagreement(
            z_d2_seed
        )
    )

    bio_seed_decision_disagreement = (
        seed_decision_disagreement(
            z_bio_seed
        )
    )

    X = np.stack(
        [
            z_d2_mean,
            z_d2_std,
            z_bio_mean,
            z_bio_std,
            correction_mean,
            correction_std,
            mean_abs_correction,
            correction_sign_agreement,
            d2_uncertainty,
            bio_uncertainty,
            np.abs(
                z_d2_mean
            ),
            np.abs(
                z_bio_mean
            ),
            probability_shift,
            probability_shift_std,
            d2_seed_decision_disagreement,
            bio_seed_decision_disagreement,
        ],
        axis=1,
    ).astype(
        np.float64
    )

    if not np.all(
        np.isfinite(
            X
        )
    ):
        raise RuntimeError(
            "Non-finite reliability features detected."
        )

    return {
        "X": X,
        "z_d2_mean": z_d2_mean,
        "z_bio_mean": z_bio_mean,
        "correction_mean": correction_mean,
    }


def build_utility_target(
    y,
    z_d2_mean,
    z_bio_mean,
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    d2_loss = bce_from_logit_np(
        z_d2_mean,
        y,
    )

    bio_loss = bce_from_logit_np(
        z_bio_mean,
        y,
    )

    gain = (
        d2_loss
        - bio_loss
    )

    target = (
        gain > 0.0
    ).astype(
        np.int64
    )

    return {
        "gain": gain,
        "target": target,
        "d2_loss": d2_loss,
        "bio_loss": bio_loss,
    }


def fit_scaler(
    X,
):
    X = np.asarray(
        X,
        dtype=np.float64,
    )

    mean = np.mean(
        X,
        axis=0,
    )

    std = np.std(
        X,
        axis=0,
        ddof=0,
    )

    std = np.where(
        std < 1e-8,
        1.0,
        std,
    )

    return {
        "mean": mean,
        "std": std,
    }


def apply_scaler(
    X,
    scaler,
):
    return (
        (
            np.asarray(
                X,
                dtype=np.float64,
            )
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


class UtilityTrustMLP(
    nn.Module
):
    def __init__(
        self,
        input_dim,
        dropout=DEFAULT_DROPOUT,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(
                input_dim,
                16,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                16,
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

    def forward(
        self,
        x,
    ):
        return self.net(
            x
        ).squeeze(
            1
        )


def make_loader(
    X,
    target,
    *,
    batch_size,
    shuffle,
    seed,
):
    X_t = torch.from_numpy(
        np.asarray(
            X,
            dtype=np.float32,
        )
    )

    y_t = torch.from_numpy(
        np.asarray(
            target,
            dtype=np.float32,
        )
    )

    ds = TensorDataset(
        X_t,
        y_t,
    )

    gen = torch.Generator()
    gen.manual_seed(
        seed
    )

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=(
            gen
            if shuffle
            else None
        ),
        drop_last=False,
    )


def train_utility_model(
    X_train,
    y_train,
    *,
    device,
    epochs,
    batch_size,
    lr,
    weight_decay,
    dropout,
    seed,
):
    """
    Fixed-protocol utility classifier.

    No hyperparameter grid.
    No external validation.
    No checkpoint search.

    The final epoch is used deliberately to avoid selecting a utility model
    with external labels or a secondary benchmark.
    """
    set_seed(
        seed
    )

    model = UtilityTrustMLP(
        input_dim=(
            X_train.shape[
                1
            ]
        ),
        dropout=dropout,
    ).to(
        device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    loader = make_loader(
        X_train,
        y_train,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )

    history = []

    for epoch in range(
        1,
        epochs + 1,
    ):
        model.train()

        total_loss = 0.0
        total_n = 0

        for xb, yb in loader:
            xb = xb.to(
                device,
                non_blocking=True,
            )

            yb = yb.to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(
                xb
            )

            loss = (
                F.binary_cross_entropy_with_logits(
                    logits,
                    yb,
                )
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

            n = int(
                len(
                    yb
                )
            )

            total_loss += float(
                loss.detach().cpu()
            ) * n

            total_n += n

        history.append({
            "epoch": epoch,
            "train_bce": (
                total_loss
                / max(
                    1,
                    total_n,
                )
            ),
        })

    model.eval()

    return (
        model,
        pd.DataFrame(
            history
        ),
    )


@torch.no_grad()
def predict_trust(
    model,
    X,
    *,
    device,
    batch_size,
):
    X = np.asarray(
        X,
        dtype=np.float32,
    )

    out = []

    for start in range(
        0,
        len(
            X
        ),
        batch_size,
    ):
        end = min(
            len(
                X
            ),
            start
            + batch_size,
        )

        xb = torch.from_numpy(
            X[
                start:end
            ]
        ).to(
            device,
            non_blocking=True,
        )

        logits = model(
            xb
        )

        g = torch.sigmoid(
            logits
        )

        out.append(
            g.detach()
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

    return np.concatenate(
        out,
        axis=0,
    )


def selective_intervention(
    z_d2,
    z_bio,
    trust,
):
    z_d2 = np.asarray(
        z_d2,
        dtype=np.float64,
    )

    z_bio = np.asarray(
        z_bio,
        dtype=np.float64,
    )

    trust = np.asarray(
        trust,
        dtype=np.float64,
    )

    return (
        z_d2
        + trust
        * (
            z_bio
            - z_d2
        )
    )


def decision_correction_metrics(
    y,
    z_d2,
    z_new,
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    d2 = (
        np.asarray(
            z_d2
        )
        >= 0.0
    ).astype(
        np.int64
    )

    new = (
        np.asarray(
            z_new
        )
        >= 0.0
    ).astype(
        np.int64
    )

    d2_ok = (
        d2 == y
    )

    new_ok = (
        new == y
    )

    changed = (
        d2 != new
    )

    rescued = (
        (~d2_ok)
        & new_ok
    )

    harmed = (
        d2_ok
        & (~new_ok)
    )

    return {
        "decision_changes": int(
            changed.sum()
        ),
        "rescued": int(
            rescued.sum()
        ),
        "harmed": int(
            harmed.sum()
        ),
        "net_rescued": int(
            rescued.sum()
            - harmed.sum()
        ),
        "error_rescue_rate": safe_div(
            int(
                rescued.sum()
            ),
            int(
                (~d2_ok).sum()
            ),
        ),
        "correction_precision": safe_div(
            int(
                rescued.sum()
            ),
            int(
                changed.sum()
            ),
        ),
    }


def pairwise_rank_metrics(
    y,
    z_d2,
    z_new,
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    pos = y == 1
    neg = y == 0

    d2_gap = (
        np.asarray(
            z_d2
        )[
            pos
        ][
            :,
            None
        ]
        - np.asarray(
            z_d2
        )[
            neg
        ][
            None,
            :
        ]
    )

    new_gap = (
        np.asarray(
            z_new
        )[
            pos
        ][
            :,
            None
        ]
        - np.asarray(
            z_new
        )[
            neg
        ][
            None,
            :
        ]
    )

    d2_good = (
        d2_gap > 0.0
    )

    new_good = (
        new_gap > 0.0
    )

    rescue = (
        (~d2_good)
        & new_good
    )

    harm = (
        d2_good
        & (~new_good)
    )

    return {
        "rank_rescued_pairs": int(
            rescue.sum()
        ),
        "rank_harmed_pairs": int(
            harm.sum()
        ),
        "net_pair_rescue": int(
            rescue.sum()
            - harm.sum()
        ),
    }


def utility_classifier_metrics(
    target,
    trust,
):
    target = np.asarray(
        target,
        dtype=np.int64,
    )

    trust = np.asarray(
        trust,
        dtype=np.float64,
    )

    pred = (
        trust >= 0.5
    ).astype(
        np.int64
    )

    return {
        "utility_auroc": safe_roc_auc(
            target,
            trust,
        ),
        "utility_auprc": float(
            average_precision_score(
                target,
                trust,
            )
        ),
        "utility_accuracy": float(
            accuracy_score(
                target,
                pred,
            )
        ),
        "utility_brier": float(
            brier_score_loss(
                target,
                trust,
            )
        ),
        "helpful_fraction": float(
            np.mean(
                target
            )
        ),
        "trust_mean": float(
            np.mean(
                trust
            )
        ),
        "trust_std": float(
            np.std(
                trust,
                ddof=0,
            )
        ),
    }


def all_four_positive(delta):
    return bool(
        all(
            float(
                delta[
                    m
                ]
            )
            > 0.0
            for m in CORE_METRICS
        )
    )


def main():
    args = parse_args()

    root = (
        args.project_root
        .resolve()
    )

    if args.source_stage is None:
        source_stage = (
            root
            / "outputs/final/stage12h_decision_preserving_intraside_rank_refiner"
        )
    else:
        source_stage = (
            args.source_stage
            if args.source_stage.is_absolute()
            else (
                root
                / args.source_stage
            )
        ).resolve()

    if not source_stage.exists():
        raise FileNotFoundError(
            source_stage
        )

    if args.folds < 2:
        raise ValueError(
            "--folds must be >= 2"
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    out_root = (
        root
        / "outputs/final/stage14a_crossfitted_context_utility_trust_gate"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 152)
    print(
        "STAGE14A — CROSS-FITTED CONTEXT UTILITY TRUST GATE"
    )
    print("=" * 152)
    print(f"Device:         {device}")
    print(f"Source stage:   {source_stage}")
    print(f"Meta folds:     {args.folds}")
    print(f"Epochs:         {args.epochs} (fixed; no external tuning)")
    print("Correction:     frozen Stage12H ensemble correction")
    print("Trainable:      standalone ensemble-level utility/trust MLP")
    print("Utility target: INTERNAL BCE improvement of BioD2Deep over D2Deep")
    print("Internal eval:  cross-fitted OOF trust predictions")
    print("Five/DRGN:      evaluation only")
    print("Lambda grid:    NONE")
    print("Hard threshold: NONE (soft trust interpolation)")
    print()

    seeds, store = load_source_predictions(
        source_stage
    )

    print(
        f"Source seeds:   {seeds}"
    )

    source_key = store[
        "internal"
    ][
        "bio_key"
    ]

    print(
        f"Source Bio key: {source_key}"
    )

    # ---------------------------------------------------------
    # Build frozen ensemble reliability features.
    # ---------------------------------------------------------
    bundle = {}

    for scope in SCOPES:
        rel = build_reliability_features(
            store[
                scope
            ][
                "z_d2"
            ],
            store[
                scope
            ][
                "z_bio"
            ],
        )

        bundle[
            scope
        ] = {
            "y": store[
                scope
            ][
                "y"
            ],
            **rel,
        }

    internal = bundle[
        "internal"
    ]

    utility = build_utility_target(
        internal[
            "y"
        ],
        internal[
            "z_d2_mean"
        ],
        internal[
            "z_bio_mean"
        ],
    )

    y_utility = utility[
        "target"
    ]

    gain = utility[
        "gain"
    ]

    n_helpful = int(
        np.sum(
            y_utility == 1
        )
    )

    n_harmful = int(
        np.sum(
            y_utility == 0
        )
    )

    print(
        "\n[1/7] INTERNAL UTILITY TARGET"
    )

    print(
        f"Rows:     {len(y_utility)}"
    )
    print(
        f"Helpful:  {n_helpful} ({n_helpful/len(y_utility):.3f})"
    )
    print(
        f"Harmful:  {n_harmful} ({n_harmful/len(y_utility):.3f})"
    )
    print(
        f"Mean BCE gain Bio-D2: {np.mean(gain):+.6f}"
    )

    if min(
        n_helpful,
        n_harmful,
    ) < args.folds:
        raise RuntimeError(
            "Utility target has too few examples for stratified cross-fitting."
        )

    # ---------------------------------------------------------
    # 5-fold cross-fitted utility predictions.
    # ---------------------------------------------------------
    print(
        "\n[2/7] CROSS-FITTED OOF UTILITY TRAINING"
    )

    splitter = StratifiedKFold(
        n_splits=args.folds,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    X_internal_raw = internal[
        "X"
    ]

    trust_oof = np.full(
        len(
            y_utility
        ),
        np.nan,
        dtype=np.float64,
    )

    fold_rows = []

    for fold_idx, (
        train_idx,
        hold_idx,
    ) in enumerate(
        splitter.split(
            X_internal_raw,
            y_utility,
        ),
        start=1,
    ):
        scaler = fit_scaler(
            X_internal_raw[
                train_idx
            ]
        )

        X_train = apply_scaler(
            X_internal_raw[
                train_idx
            ],
            scaler,
        )

        X_hold = apply_scaler(
            X_internal_raw[
                hold_idx
            ],
            scaler,
        )

        model, hist = train_utility_model(
            X_train,
            y_utility[
                train_idx
            ],
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            seed=(
                RANDOM_SEED
                + fold_idx
            ),
        )

        trust_hold = predict_trust(
            model,
            X_hold,
            device=device,
            batch_size=args.batch_size,
        )

        trust_oof[
            hold_idx
        ] = trust_hold

        fold_utility_metrics = (
            utility_classifier_metrics(
                y_utility[
                    hold_idx
                ],
                trust_hold,
            )
        )

        z_hold = selective_intervention(
            internal[
                "z_d2_mean"
            ][
                hold_idx
            ],
            internal[
                "z_bio_mean"
            ][
                hold_idx
            ],
            trust_hold,
        )

        m_d2 = metrics_from_logits(
            internal[
                "y"
            ][
                hold_idx
            ],
            internal[
                "z_d2_mean"
            ][
                hold_idx
            ],
        )

        m_new = metrics_from_logits(
            internal[
                "y"
            ][
                hold_idx
            ],
            z_hold,
        )

        fold_rows.append({
            "fold": fold_idx,
            "n_train": int(
                len(
                    train_idx
                )
            ),
            "n_holdout": int(
                len(
                    hold_idx
                )
            ),
            "final_train_bce": float(
                hist.iloc[
                    -1
                ][
                    "train_bce"
                ]
            ),
            **fold_utility_metrics,
            **{
                f"delta_{m}_vs_d2deep": float(
                    m_new[
                        m
                    ]
                    - m_d2[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
        })

        print(
            f"Fold {fold_idx}/{args.folds} | "
            f"UtilityAUROC={fold_utility_metrics['utility_auroc']:.4f} | "
            f"UtilityAUPRC={fold_utility_metrics['utility_auprc']:.4f} | "
            f"TrustMean={fold_utility_metrics['trust_mean']:.4f}"
        )

    if not np.all(
        np.isfinite(
            trust_oof
        )
    ):
        raise RuntimeError(
            "OOF trust prediction contains missing values."
        )

    fold_df = pd.DataFrame(
        fold_rows
    )

    fold_df.to_csv(
        out_root
        / "crossfit_fold_summary.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # OOF internal final prediction.
    # ---------------------------------------------------------
    print(
        "\n[3/7] INTERNAL OOF SELECTIVE INTERVENTION"
    )

    z_internal_14a = selective_intervention(
        internal[
            "z_d2_mean"
        ],
        internal[
            "z_bio_mean"
        ],
        trust_oof,
    )

    internal_d2_metrics = metrics_from_logits(
        internal[
            "y"
        ],
        internal[
            "z_d2_mean"
        ],
    )

    internal_bio_metrics = metrics_from_logits(
        internal[
            "y"
        ],
        internal[
            "z_bio_mean"
        ],
    )

    internal_14a_metrics = metrics_from_logits(
        internal[
            "y"
        ],
        z_internal_14a,
    )

    internal_delta_d2 = metric_deltas(
        internal_14a_metrics,
        internal_d2_metrics,
    )

    internal_delta_bio = metric_deltas(
        internal_14a_metrics,
        internal_bio_metrics,
    )

    utility_oof_metrics = (
        utility_classifier_metrics(
            y_utility,
            trust_oof,
        )
    )

    print(
        "Utility OOF: "
        f"AUROC={utility_oof_metrics['utility_auroc']:.6f} | "
        f"AUPRC={utility_oof_metrics['utility_auprc']:.6f} | "
        f"Brier={utility_oof_metrics['utility_brier']:.6f} | "
        f"TrustMean={utility_oof_metrics['trust_mean']:.6f}"
    )

    print(
        "Internal OOF vs D2Deep: "
        f"AUROC Δ {internal_delta_d2['roc_auc']:+.6f} | "
        f"AUPRC Δ {internal_delta_d2['pr_auc']:+.6f} | "
        f"F1 Δ {internal_delta_d2['f1']:+.6f} | "
        f"MCC Δ {internal_delta_d2['mcc']:+.6f}"
    )

    print(
        "Internal OOF vs Stage12H: "
        f"AUROC Δ {internal_delta_bio['roc_auc']:+.6f} | "
        f"AUPRC Δ {internal_delta_bio['pr_auc']:+.6f} | "
        f"F1 Δ {internal_delta_bio['f1']:+.6f} | "
        f"MCC Δ {internal_delta_bio['mcc']:+.6f}"
    )

    # ---------------------------------------------------------
    # Train final trust model on ALL internal meta-data.
    # ---------------------------------------------------------
    print(
        "\n[4/7] TRAIN FINAL INTERNAL-ONLY TRUST MODEL"
    )

    final_scaler = fit_scaler(
        X_internal_raw
    )

    X_internal = apply_scaler(
        X_internal_raw,
        final_scaler,
    )

    final_model, final_history = (
        train_utility_model(
            X_internal,
            y_utility,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            seed=RANDOM_SEED,
        )
    )

    torch.save(
        final_model.state_dict(),
        out_root
        / "utility_trust_model.pt",
    )

    final_history.to_csv(
        out_root
        / "final_utility_training_history.csv",
        index=False,
    )

    scaler_json = {
        "feature_names": (
            FEATURE_NAMES
        ),
        "mean": final_scaler[
            "mean"
        ].astype(
            float
        ).tolist(),
        "std": final_scaler[
            "std"
        ].astype(
            float
        ).tolist(),
    }

    (
        out_root
        / "utility_preprocessing.json"
    ).write_text(
        json.dumps(
            scaler_json,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ---------------------------------------------------------
    # External evaluation.
    # ---------------------------------------------------------
    print(
        "\n[5/7] EXTERNAL EVALUATION — NO FITTING / NO SELECTION"
    )

    result_rows = []
    correction_rows = []
    rank_rows = []
    prediction_frames = []

    # Internal uses OOF trust.
    eval_payloads = {
        "internal": {
            "trust": trust_oof,
            "z_final": (
                z_internal_14a
            ),
            "evaluation": (
                "cross_fitted_oof"
            ),
        }
    }

    for scope in [
        "five",
        "drgn",
    ]:
        X_ext = apply_scaler(
            bundle[
                scope
            ][
                "X"
            ],
            final_scaler,
        )

        trust_ext = predict_trust(
            final_model,
            X_ext,
            device=device,
            batch_size=args.batch_size,
        )

        z_ext = selective_intervention(
            bundle[
                scope
            ][
                "z_d2_mean"
            ],
            bundle[
                scope
            ][
                "z_bio_mean"
            ],
            trust_ext,
        )

        eval_payloads[
            scope
        ] = {
            "trust": (
                trust_ext
            ),
            "z_final": (
                z_ext
            ),
            "evaluation": (
                "external_frozen"
            ),
        }

    for scope, scope_name in SCOPES.items():
        y = bundle[
            scope
        ][
            "y"
        ]

        z_d2 = bundle[
            scope
        ][
            "z_d2_mean"
        ]

        z_bio = bundle[
            scope
        ][
            "z_bio_mean"
        ]

        trust = eval_payloads[
            scope
        ][
            "trust"
        ]

        z_final = eval_payloads[
            scope
        ][
            "z_final"
        ]

        m_d2 = metrics_from_logits(
            y,
            z_d2,
        )

        m_bio = metrics_from_logits(
            y,
            z_bio,
        )

        m_final = metrics_from_logits(
            y,
            z_final,
        )

        d_d2 = metric_deltas(
            m_final,
            m_d2,
        )

        d_bio = metric_deltas(
            m_final,
            m_bio,
        )

        corr = decision_correction_metrics(
            y,
            z_d2,
            z_final,
        )

        rank = pairwise_rank_metrics(
            y,
            z_d2,
            z_final,
        )

        result_rows.append({
            "benchmark": scope,
            "scope": scope_name,
            "evaluation": eval_payloads[
                scope
            ][
                "evaluation"
            ],
            "trust_mean": float(
                np.mean(
                    trust
                )
            ),
            "trust_std": float(
                np.std(
                    trust,
                    ddof=0,
                )
            ),
            **{
                f"d2_{m}": (
                    m_d2[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"stage12h_{m}": (
                    m_bio[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"stage14a_{m}": (
                    m_final[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"delta_{m}_vs_d2deep": (
                    d_d2[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"delta_{m}_vs_stage12h": (
                    d_bio[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            "d2_bce": (
                m_d2[
                    "bce"
                ]
            ),
            "stage12h_bce": (
                m_bio[
                    "bce"
                ]
            ),
            "stage14a_bce": (
                m_final[
                    "bce"
                ]
            ),
            "benefit_bce_vs_d2deep": float(
                m_d2[
                    "bce"
                ]
                - m_final[
                    "bce"
                ]
            ),
            "benefit_brier_vs_d2deep": float(
                m_d2[
                    "brier"
                ]
                - m_final[
                    "brier"
                ]
            ),
        })

        correction_rows.append({
            "benchmark": scope,
            "scope": scope_name,
            **corr,
        })

        rank_rows.append({
            "benchmark": scope,
            "scope": scope_name,
            **rank,
        })

        prediction_frames.append(
            pd.DataFrame({
                "benchmark": (
                    scope
                ),
                "scope": (
                    scope_name
                ),
                "row_index": np.arange(
                    len(
                        y
                    )
                ),
                "label": y,
                "z_d2": (
                    z_d2
                ),
                "z_stage12h": (
                    z_bio
                ),
                "trust_stage14a": (
                    trust
                ),
                "z_stage14a": (
                    z_final
                ),
            })
        )

        print(
            f"{scope:8s} vs D2Deep | "
            f"AUROC Δ {d_d2['roc_auc']:+.6f} | "
            f"AUPRC Δ {d_d2['pr_auc']:+.6f} | "
            f"F1 Δ {d_d2['f1']:+.6f} | "
            f"MCC Δ {d_d2['mcc']:+.6f} | "
            f"Trust={np.mean(trust):.4f}"
        )

        print(
            f"{scope:8s} rescue/harm | "
            f"{corr['rescued']}/{corr['harmed']} | "
            f"net={corr['net_rescued']:+d} | "
            f"precision={corr['correction_precision']:.4f}"
        )

    result_df = pd.DataFrame(
        result_rows
    )

    correction_df = pd.DataFrame(
        correction_rows
    )

    rank_df = pd.DataFrame(
        rank_rows
    )

    predictions_df = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    result_df.to_csv(
        out_root
        / "stage14a_metrics.csv",
        index=False,
    )

    correction_df.to_csv(
        out_root
        / "stage14a_decision_correction.csv",
        index=False,
    )

    rank_df.to_csv(
        out_root
        / "stage14a_rank_pair_decomposition.csv",
        index=False,
    )

    predictions_df.to_csv(
        out_root
        / "stage14a_predictions.csv",
        index=False,
    )

    pd.DataFrame({
        "row_index": np.arange(
            len(
                y_utility
            )
        ),
        "label": internal[
            "y"
        ],
        "utility_gain_bce": gain,
        "utility_target": y_utility,
        "trust_oof": trust_oof,
        "z_d2": internal[
            "z_d2_mean"
        ],
        "z_stage12h": internal[
            "z_bio_mean"
        ],
        "z_stage14a_oof": z_internal_14a,
    }).to_csv(
        out_root
        / "internal_oof_utility_predictions.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Hard acceptance.
    # ---------------------------------------------------------
    print(
        "\n[6/7] HARD ACCEPTANCE"
    )

    lookup = {
        row[
            "benchmark"
        ]: row
        for row
        in result_rows
    }

    passes = {}

    for scope in SCOPES:
        delta = {
            m: float(
                lookup[
                    scope
                ][
                    f"delta_{m}_vs_d2deep"
                ]
            )
            for m in CORE_METRICS
        }

        passes[
            scope
        ] = (
            all_four_positive(
                delta
            )
        )

    hard_pass = bool(
        passes[
            "internal"
        ]
        and passes[
            "five"
        ]
        and passes[
            "drgn"
        ]
    )

    verdict = (
        "PASS"
        if hard_pass
        else "REJECT"
    )

    decision = (
        "FREEZE_STAGE14A"
        if hard_pass
        else "DO_NOT_FREEZE_STAGE14A"
    )

    print(
        f"Internal 4-core: {'PASS' if passes['internal'] else 'FAIL'}"
    )
    print(
        f"FiveGene 4-core: {'PASS' if passes['five'] else 'FAIL'}"
    )
    print(
        f"DRGN 4-core:     {'PASS' if passes['drgn'] else 'FAIL'}"
    )
    print(
        f"Verdict:          {verdict}"
    )
    print(
        f"Decision:         {decision}"
    )

    # ---------------------------------------------------------
    # Summary.
    # ---------------------------------------------------------
    print(
        "\n[7/7] SAVE SUMMARY"
    )

    summary = {
        "stage": (
            "14A"
        ),
        "experiment": (
            "Cross-Fitted Context Utility Trust Gate"
        ),
        "source_stage": str(
            source_stage
        ),
        "source_seeds": (
            seeds
        ),
        "source_bio_key": (
            source_key
        ),
        "utility_target": (
            "INTERNAL mean-logit BCE(D2Deep)-BCE(Stage12H); "
            "helpful iff gain > 0"
        ),
        "utility_features": (
            FEATURE_NAMES
        ),
        "utility_model": (
            "16D -> 16 -> 8 -> 1 sigmoid trust MLP"
        ),
        "internal_meta_evaluation": (
            f"{args.folds}-fold stratified cross-fitted OOF"
        ),
        "final_formula": (
            "z_final = z_D2Deep_mean + trust * "
            "(z_Stage12H_mean - z_D2Deep_mean)"
        ),
        "hard_gate_threshold": False,
        "lambda_grid": False,
        "external_labels_used_for_training": False,
        "external_labels_used_for_selection": False,
        "five_gene_role": (
            "evaluation only"
        ),
        "drgn_role": (
            "evaluation only"
        ),
        "utility_oof_metrics": (
            utility_oof_metrics
        ),
        "hard_target": (
            "Stage14A > D2Deep on AUROC/AUPRC/F1/MCC for "
            "Internal OOF, Five-Gene unseen and DRGN mutation-unseen"
        ),
        "benchmark_pass": (
            passes
        ),
        "verdict": (
            verdict
        ),
        "decision": (
            decision
        ),
        "important_limit": (
            "Stage12H was already developed under the existing internal "
            "development protocol. Stage14A cross-fitting prevents direct "
            "utility-model self-fitting but does not replace a final untouched "
            "benchmark."
        ),
    }

    (
        out_root
        / "stage14a_summary.json"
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
        "\nOutput:",
        out_root,
    )


if __name__ == "__main__":
    main()
