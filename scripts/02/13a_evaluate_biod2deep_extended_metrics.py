#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage13A — BioD2Deep Extended Evaluation Suite

Purpose
-------
This script DOES NOT retrain BioD2Deep.

It evaluates an already-trained BioD2Deep stage against D2Deep using
additional metrics that are scientifically aligned with BioD2Deep's design:

1) Standard predictive performance
   - AUROC / AUPRC / F1 / MCC
   - Accuracy / Precision / Recall / Specificity / Balanced Accuracy

2) Probability quality / calibration
   - BCE (log loss)
   - Brier score
   - ECE-10 (fixed bins; no tuning)
   - AURC (area under the risk-coverage curve)

3) Decision-correction metrics
   - Decision Change Rate
   - Error Rescue Rate
   - Harm Rate
   - Correction Precision
   - Net Rescue Rate
   - FN Rescue Rate
   - FP Rescue Rate

4) Pairwise ranking-correction metrics
   - Rank Rescue Rate
   - Rank Harm Rate
   - Net Pair Gain
   - Strict pair rescue/harm counts

Scientific guardrail
--------------------
These metrics are COMPLEMENTARY, not substitutes for AUROC/AUPRC/F1/MCC.

Do not claim BioD2Deep is better merely because one newly-added metric is
favorable. The primary benchmark metrics remain unchanged.

The extended metrics are intended to test BioD2Deep's stated mechanism:
a bounded context-aware correction should:
    - rescue some D2Deep errors,
    - preserve most D2Deep correct decisions,
    - improve probability quality,
    - and ideally repair more ranking pairs than it breaks.

Input
-----
Reads Stage12H/12I-style per-seed files:

    <stage-output>/seed42/selected_predictions.npz
    ...

The script auto-detects the candidate logit key, e.g.
    internal_z_stage12h
    internal_z_stage12i

and evaluates:
    internal
    five
    drgn

Recommended usage
-----------------
cd D:\\1\\D2Deep-PLUS\\pythonProject

python .\\scripts\\02\\13a_evaluate_biod2deep_extended_metrics.py `
  --stage-output .\\outputs\\final\\stage12h_decision_preserving_intraside_rank_refiner
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        brier_score_loss,
        f1_score,
        log_loss,
        matthews_corrcoef,
        precision_score,
        recall_score,
        roc_auc_score,
    )
except ImportError as exc:
    raise RuntimeError(
        "scikit-learn is required for Stage13A. "
        "Install it in the existing D2Deep-PLUS environment."
    ) from exc


SCOPES = {
    "internal": "canonical_val_662",
    "five": "unseen_mutation_461",
    "drgn": "mutation_unseen_1662",
}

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
        "--stage-output",
        type=Path,
        default=None,
        help=(
            "Existing trained-stage output directory containing "
            "seed*/selected_predictions.npz. "
            "If omitted, Stage12H output is used."
        ),
    )

    ap.add_argument(
        "--ece-bins",
        type=int,
        default=10,
        help=(
            "Fixed equal-width ECE bins. Keep at 10 for the frozen "
            "evaluation protocol; do not tune on external results."
        ),
    )

    return ap.parse_args()


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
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


def safe_div(num, den):
    if den == 0:
        return float("nan")
    return float(num / den)


def ece_fixed_bins(y, p, n_bins=10):
    """
    Standard fixed-width Expected Calibration Error.

    Confidence is the probability assigned to the predicted class:
        confidence = max(p, 1-p)
    Accuracy is correctness at threshold 0.5.

    Binning is fixed and never optimized on a benchmark.
    """
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)

    pred = (p >= 0.5).astype(np.int64)
    correct = (pred == y).astype(np.float64)
    conf = np.maximum(p, 1.0 - p)

    edges = np.linspace(
        0.5,
        1.0,
        n_bins + 1,
    )

    ece = 0.0
    n = len(y)

    for i in range(n_bins):
        left = edges[i]
        right = edges[i + 1]

        if i == n_bins - 1:
            mask = (
                (conf >= left)
                & (conf <= right)
            )
        else:
            mask = (
                (conf >= left)
                & (conf < right)
            )

        count = int(mask.sum())
        if count == 0:
            continue

        bin_acc = float(
            correct[mask].mean()
        )
        bin_conf = float(
            conf[mask].mean()
        )

        ece += (
            count / n
        ) * abs(
            bin_acc
            - bin_conf
        )

    return float(ece)


def aurc(y, p):
    """
    Area under the risk-coverage curve.

    Lower is better.

    Confidence = max(p, 1-p).
    At each coverage level, risk = error rate among the most confident
    retained samples.
    """
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)

    pred = (
        p >= 0.5
    ).astype(
        np.int64
    )

    err = (
        pred != y
    ).astype(
        np.float64
    )

    conf = np.maximum(
        p,
        1.0 - p,
    )

    order = np.argsort(
        -conf,
        kind="mergesort",
    )

    err_sorted = err[order]

    cumulative_errors = np.cumsum(
        err_sorted
    )

    coverage_counts = np.arange(
        1,
        len(y) + 1,
        dtype=np.float64,
    )

    risks = (
        cumulative_errors
        / coverage_counts
    )

    # Discrete average over all coverage levels.
    return float(
        np.mean(
            risks
        )
    )


def specificity_score(y, pred):
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)

    neg = y == 0
    if not np.any(neg):
        return float("nan")

    return float(
        np.mean(
            pred[neg] == 0
        )
    )


def standard_metrics(y, z, ece_bins=10):
    y = np.asarray(y, dtype=np.int64)
    z = np.asarray(z, dtype=np.float64)
    p = sigmoid(z)

    pred = (
        z >= 0.0
    ).astype(
        np.int64
    )

    out = {
        "roc_auc": float(
            roc_auc_score(
                y,
                p,
            )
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
        "balanced_accuracy": float(
            balanced_accuracy_score(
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
        "specificity": specificity_score(
            y,
            pred,
        ),
        "bce": float(
            log_loss(
                y,
                np.clip(
                    p,
                    1e-7,
                    1.0 - 1e-7,
                ),
                labels=[0, 1],
            )
        ),
        "brier": float(
            brier_score_loss(
                y,
                p,
            )
        ),
        "ece10": float(
            ece_fixed_bins(
                y,
                p,
                n_bins=ece_bins,
            )
        ),
        "aurc": float(
            aurc(
                y,
                p,
            )
        ),
    }

    return out


def decision_correction_metrics(
    y,
    z_d2,
    z_bio,
):
    """
    Pairwise decision comparison at the frozen threshold 0.5 / logit 0.
    """
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    pred_d2 = (
        np.asarray(
            z_d2,
            dtype=np.float64,
        )
        >= 0.0
    ).astype(
        np.int64
    )

    pred_bio = (
        np.asarray(
            z_bio,
            dtype=np.float64,
        )
        >= 0.0
    ).astype(
        np.int64
    )

    d2_correct = (
        pred_d2 == y
    )

    bio_correct = (
        pred_bio == y
    )

    changed = (
        pred_d2
        != pred_bio
    )

    rescued = (
        (~d2_correct)
        & bio_correct
    )

    harmed = (
        d2_correct
        & (~bio_correct)
    )

    d2_wrong = ~d2_correct

    d2_fn = (
        (y == 1)
        & (
            pred_d2 == 0
        )
    )

    d2_fp = (
        (y == 0)
        & (
            pred_d2 == 1
        )
    )

    fn_rescued = (
        d2_fn
        & (
            pred_bio == 1
        )
    )

    fp_rescued = (
        d2_fp
        & (
            pred_bio == 0
        )
    )

    n = len(y)

    rescued_n = int(
        rescued.sum()
    )

    harmed_n = int(
        harmed.sum()
    )

    changed_n = int(
        changed.sum()
    )

    d2_wrong_n = int(
        d2_wrong.sum()
    )

    d2_correct_n = int(
        d2_correct.sum()
    )

    return {
        "n": int(n),
        "d2_wrong": d2_wrong_n,
        "d2_correct": d2_correct_n,
        "decision_changes": changed_n,
        "rescued": rescued_n,
        "harmed": harmed_n,
        "net_rescued": int(
            rescued_n
            - harmed_n
        ),
        "decision_change_rate": safe_div(
            changed_n,
            n,
        ),
        "error_rescue_rate": safe_div(
            rescued_n,
            d2_wrong_n,
        ),
        "harm_rate_on_d2_correct": safe_div(
            harmed_n,
            d2_correct_n,
        ),
        "correction_precision": safe_div(
            rescued_n,
            changed_n,
        ),
        "net_rescue_rate": safe_div(
            rescued_n
            - harmed_n,
            n,
        ),
        "fn_rescue_rate": safe_div(
            int(
                fn_rescued.sum()
            ),
            int(
                d2_fn.sum()
            ),
        ),
        "fp_rescue_rate": safe_div(
            int(
                fp_rescued.sum()
            ),
            int(
                d2_fp.sum()
            ),
        ),
    }


def pairwise_rank_correction_metrics(
    y,
    z_d2,
    z_bio,
):
    """
    Strict positive-negative pair decomposition.

    A pair is correctly ordered when:
        z_positive > z_negative

    Ties are reported separately and not counted as strict correct.

    This decomposition helps explain AUROC changes:
        rank_rescue:
            D2Deep misordered/tied -> BioD2Deep correctly ordered

        rank_harm:
            D2Deep correctly ordered -> BioD2Deep misordered/tied
    """
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    z_d2 = np.asarray(
        z_d2,
        dtype=np.float64,
    )

    z_bio = np.asarray(
        z_bio,
        dtype=np.float64,
    )

    pos = y == 1
    neg = y == 0

    d2_gap = (
        z_d2[
            pos
        ][
            :,
            None
        ]
        - z_d2[
            neg
        ][
            None,
            :
        ]
    )

    bio_gap = (
        z_bio[
            pos
        ][
            :,
            None
        ]
        - z_bio[
            neg
        ][
            None,
            :
        ]
    )

    d2_good = (
        d2_gap > 0.0
    )
    d2_bad_or_tie = (
        d2_gap <= 0.0
    )

    bio_good = (
        bio_gap > 0.0
    )
    bio_bad_or_tie = (
        bio_gap <= 0.0
    )

    rescue = (
        d2_bad_or_tie
        & bio_good
    )

    harm = (
        d2_good
        & bio_bad_or_tie
    )

    n_pairs = int(
        d2_gap.size
    )

    rescue_n = int(
        rescue.sum()
    )

    harm_n = int(
        harm.sum()
    )

    d2_bad_n = int(
        d2_bad_or_tie.sum()
    )

    d2_good_n = int(
        d2_good.sum()
    )

    # AUC-style pair score including ties as 0.5.
    d2_pair_score = np.mean(
        (d2_gap > 0.0).astype(
            np.float64
        )
        + 0.5
        * (
            d2_gap == 0.0
        ).astype(
            np.float64
        )
    )

    bio_pair_score = np.mean(
        (bio_gap > 0.0).astype(
            np.float64
        )
        + 0.5
        * (
            bio_gap == 0.0
        ).astype(
            np.float64
        )
    )

    return {
        "positive_negative_pairs": (
            n_pairs
        ),
        "d2_correct_pairs_strict": (
            d2_good_n
        ),
        "d2_bad_or_tied_pairs": (
            d2_bad_n
        ),
        "rank_rescued_pairs": (
            rescue_n
        ),
        "rank_harmed_pairs": (
            harm_n
        ),
        "net_pair_rescue": int(
            rescue_n
            - harm_n
        ),
        "rank_rescue_rate": safe_div(
            rescue_n,
            d2_bad_n,
        ),
        "rank_harm_rate": safe_div(
            harm_n,
            d2_good_n,
        ),
        "net_pair_gain_rate": safe_div(
            rescue_n
            - harm_n,
            n_pairs,
        ),
        "pair_score_d2": float(
            d2_pair_score
        ),
        "pair_score_bio": float(
            bio_pair_score
        ),
        "pair_score_delta": float(
            bio_pair_score
            - d2_pair_score
        ),
    }


def detect_candidate_suffix(npz, scope):
    prefix = f"{scope}_z_"

    ignored = {
        f"{scope}_z_d2",
        f"{scope}_z_current",
    }

    candidates = [
        key
        for key
        in npz.files
        if key.startswith(prefix)
        and key not in ignored
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one BioD2Deep candidate key for scope={scope}; "
            f"found {candidates}. Keys={npz.files}"
        )

    return candidates[0]


def load_seed_predictions(seed_dir):
    path = (
        seed_dir
        / "selected_predictions.npz"
    )

    if not path.exists():
        raise FileNotFoundError(
            path
        )

    d = np.load(
        path,
        allow_pickle=False,
    )

    out = {}

    for scope in SCOPES:
        y_key = (
            f"{scope}_y"
        )

        d2_key = (
            f"{scope}_z_d2"
        )

        current_key = (
            f"{scope}_z_current"
        )

        bio_key = detect_candidate_suffix(
            d,
            scope,
        )

        out[
            scope
        ] = {
            "y": d[
                y_key
            ].astype(
                np.int64
            ),
            "z_d2": d[
                d2_key
            ].astype(
                np.float64
            ),
            "z_current": d[
                current_key
            ].astype(
                np.float64
            ),
            "z_bio": d[
                bio_key
            ].astype(
                np.float64
            ),
            "bio_key": (
                bio_key
            ),
        }

    return out


def delta_dict(
    bio_metrics,
    d2_metrics,
):
    out = {}

    lower_is_better = {
        "bce",
        "brier",
        "ece10",
        "aurc",
    }

    for key in bio_metrics:
        if key not in d2_metrics:
            continue

        if key in lower_is_better:
            # Positive delta_benefit means BioD2Deep is better.
            out[
                f"benefit_{key}"
            ] = float(
                d2_metrics[
                    key
                ]
                - bio_metrics[
                    key
                ]
            )
        else:
            out[
                f"benefit_{key}"
            ] = float(
                bio_metrics[
                    key
                ]
                - d2_metrics[
                    key
                ]
            )

    return out


def main():
    args = parse_args()

    root = (
        args.project_root
        .resolve()
    )

    if args.stage_output is None:
        stage_output = (
            root
            / "outputs/final/stage12h_decision_preserving_intraside_rank_refiner"
        )
    else:
        stage_output = (
            args.stage_output
            if args.stage_output.is_absolute()
            else (
                root
                / args.stage_output
            )
        ).resolve()

    if not stage_output.exists():
        raise FileNotFoundError(
            stage_output
        )

    seed_dirs = sorted(
        [
            p
            for p
            in stage_output.glob(
                "seed*"
            )
            if p.is_dir()
            and (
                p
                / "selected_predictions.npz"
            ).exists()
        ],
        key=lambda p: int(
            p.name.replace(
                "seed",
                "",
            )
        ),
    )

    if not seed_dirs:
        raise RuntimeError(
            f"No seed*/selected_predictions.npz found under {stage_output}"
        )

    seeds = [
        int(
            p.name.replace(
                "seed",
                "",
            )
        )
        for p in seed_dirs
    ]

    print("=" * 120)
    print("STAGE13A — BIOD2DEEP EXTENDED EVALUATION SUITE")
    print("=" * 120)
    print(f"Stage output: {stage_output}")
    print(f"Seeds:        {seeds}")
    print(f"ECE bins:     {args.ece_bins} (fixed; not tuned)")
    print("Training:     NONE")
    print("Selection:    NONE")
    print("Purpose:      complementary calibration / rescue / ranking-mechanism evaluation")

    loaded = {
        seed: load_seed_predictions(
            seed_dir
        )
        for seed, seed_dir
        in zip(
            seeds,
            seed_dirs,
        )
    }

    out_dir = (
        stage_output
        / "extended_evaluation"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    per_seed_metric_rows = []
    per_seed_correction_rows = []
    per_seed_pair_rows = []

    for seed in seeds:
        for scope, scope_name in SCOPES.items():
            payload = loaded[
                seed
            ][
                scope
            ]

            y = payload[
                "y"
            ]

            z_d2 = payload[
                "z_d2"
            ]

            z_bio = payload[
                "z_bio"
            ]

            d2m = standard_metrics(
                y,
                z_d2,
                ece_bins=(
                    args.ece_bins
                ),
            )

            biom = standard_metrics(
                y,
                z_bio,
                ece_bins=(
                    args.ece_bins
                ),
            )

            benefits = delta_dict(
                biom,
                d2m,
            )

            per_seed_metric_rows.append({
                "seed": seed,
                "benchmark": scope,
                "scope": scope_name,
                "bio_key": payload[
                    "bio_key"
                ],
                **{
                    f"d2_{k}": v
                    for k, v
                    in d2m.items()
                },
                **{
                    f"bio_{k}": v
                    for k, v
                    in biom.items()
                },
                **benefits,
            })

            corr = (
                decision_correction_metrics(
                    y,
                    z_d2,
                    z_bio,
                )
            )

            per_seed_correction_rows.append({
                "seed": seed,
                "benchmark": scope,
                "scope": scope_name,
                **corr,
            })

            pairs = (
                pairwise_rank_correction_metrics(
                    y,
                    z_d2,
                    z_bio,
                )
            )

            per_seed_pair_rows.append({
                "seed": seed,
                "benchmark": scope,
                "scope": scope_name,
                **pairs,
            })

    pd.DataFrame(
        per_seed_metric_rows
    ).to_csv(
        out_dir
        / "extended_metrics_per_seed.csv",
        index=False,
    )

    pd.DataFrame(
        per_seed_correction_rows
    ).to_csv(
        out_dir
        / "decision_correction_per_seed.csv",
        index=False,
    )

    pd.DataFrame(
        per_seed_pair_rows
    ).to_csv(
        out_dir
        / "rank_pair_decomposition_per_seed.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Mean-logit ensemble evaluation.
    # ---------------------------------------------------------
    mean_rows = []
    correction_rows = []
    pair_rows = []

    for scope, scope_name in SCOPES.items():
        y_ref = loaded[
            seeds[
                0
            ]
        ][
            scope
        ][
            "y"
        ]

        for seed in seeds[
            1:
        ]:
            y_cur = loaded[
                seed
            ][
                scope
            ][
                "y"
            ]

            if not np.array_equal(
                y_ref,
                y_cur,
            ):
                raise RuntimeError(
                    f"Label alignment differs across seeds for {scope}"
                )

        z_d2 = np.mean(
            np.stack(
                [
                    loaded[
                        seed
                    ][
                        scope
                    ][
                        "z_d2"
                    ]
                    for seed in seeds
                ],
                axis=0,
            ),
            axis=0,
        )

        z_bio = np.mean(
            np.stack(
                [
                    loaded[
                        seed
                    ][
                        scope
                    ][
                        "z_bio"
                    ]
                    for seed in seeds
                ],
                axis=0,
            ),
            axis=0,
        )

        z_current = np.mean(
            np.stack(
                [
                    loaded[
                        seed
                    ][
                        scope
                    ][
                        "z_current"
                    ]
                    for seed in seeds
                ],
                axis=0,
            ),
            axis=0,
        )

        d2m = standard_metrics(
            y_ref,
            z_d2,
            ece_bins=(
                args.ece_bins
            ),
        )

        biom = standard_metrics(
            y_ref,
            z_bio,
            ece_bins=(
                args.ece_bins
            ),
        )

        currentm = standard_metrics(
            y_ref,
            z_current,
            ece_bins=(
                args.ece_bins
            ),
        )

        benefits = delta_dict(
            biom,
            d2m,
        )

        mean_rows.append({
            "benchmark": scope,
            "scope": scope_name,
            "seed_count": len(
                seeds
            ),
            **{
                f"d2_{k}": v
                for k, v
                in d2m.items()
            },
            **{
                f"current_{k}": v
                for k, v
                in currentm.items()
            },
            **{
                f"bio_{k}": v
                for k, v
                in biom.items()
            },
            **benefits,
        })

        corr = (
            decision_correction_metrics(
                y_ref,
                z_d2,
                z_bio,
            )
        )

        correction_rows.append({
            "benchmark": scope,
            "scope": scope_name,
            "seed_count": len(
                seeds
            ),
            **corr,
        })

        pairs = (
            pairwise_rank_correction_metrics(
                y_ref,
                z_d2,
                z_bio,
            )
        )

        pair_rows.append({
            "benchmark": scope,
            "scope": scope_name,
            "seed_count": len(
                seeds
            ),
            **pairs,
        })

    mean_df = pd.DataFrame(
        mean_rows
    )

    correction_df = pd.DataFrame(
        correction_rows
    )

    pair_df = pd.DataFrame(
        pair_rows
    )

    mean_df.to_csv(
        out_dir
        / "extended_metrics_mean_logit.csv",
        index=False,
    )

    correction_df.to_csv(
        out_dir
        / "decision_correction_mean_logit.csv",
        index=False,
    )

    pair_df.to_csv(
        out_dir
        / "rank_pair_decomposition_mean_logit.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Compact paper-facing scorecard.
    # ---------------------------------------------------------
    scorecard_cols = [
        "benchmark",
        "scope",
        "benefit_roc_auc",
        "benefit_pr_auc",
        "benefit_f1",
        "benefit_mcc",
        "benefit_bce",
        "benefit_brier",
        "benefit_ece10",
        "benefit_aurc",
    ]

    scorecard = mean_df[
        scorecard_cols
    ].copy()

    scorecard.to_csv(
        out_dir
        / "paper_scorecard_mean_logit.csv",
        index=False,
    )

    print(
        "\n[1] PRIMARY + PROBABILITY-QUALITY SCORECARD"
    )

    print(
        scorecard.to_string(
            index=False
        )
    )

    print(
        "\nPositive benefit means BioD2Deep is better for every displayed column."
    )

    print(
        "\n[2] DECISION-CORRECTION PROFILE"
    )

    print(
        correction_df[
            [
                "benchmark",
                "scope",
                "decision_changes",
                "rescued",
                "harmed",
                "net_rescued",
                "error_rescue_rate",
                "correction_precision",
                "net_rescue_rate",
                "fn_rescue_rate",
                "fp_rescue_rate",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n[3] PAIRWISE RANK-CORRECTION PROFILE"
    )

    print(
        pair_df[
            [
                "benchmark",
                "scope",
                "rank_rescued_pairs",
                "rank_harmed_pairs",
                "net_pair_rescue",
                "rank_rescue_rate",
                "rank_harm_rate",
                "net_pair_gain_rate",
                "pair_score_delta",
            ]
        ].to_string(
            index=False
        )
    )

    # ---------------------------------------------------------
    # Summary JSON.
    # ---------------------------------------------------------
    summary = {
        "stage": "13A",
        "experiment": (
            "BioD2Deep Extended Evaluation Suite"
        ),
        "source_stage_output": str(
            stage_output
        ),
        "seeds": seeds,
        "training": False,
        "checkpoint_selection": False,
        "new_primary_metric": False,
        "primary_metrics_remain": (
            "AUROC/AUPRC/F1/MCC"
        ),
        "extended_metrics": {
            "probability_quality": [
                "BCE",
                "Brier",
                "ECE-10",
                "AURC",
            ],
            "decision_correction": [
                "Decision Change Rate",
                "Error Rescue Rate",
                "Harm Rate",
                "Correction Precision",
                "Net Rescue Rate",
                "FN Rescue Rate",
                "FP Rescue Rate",
            ],
            "ranking_correction": [
                "Rank Rescue Rate",
                "Rank Harm Rate",
                "Net Pair Gain",
            ],
        },
        "scientific_guardrail": (
            "Extended metrics are complementary mechanism/probability-quality "
            "evidence and must not replace or selectively override "
            "AUROC/AUPRC/F1/MCC."
        ),
        "ece_bins": int(
            args.ece_bins
        ),
        "ece_protocol": (
            "fixed-width bins; no external tuning"
        ),
        "output_dir": str(
            out_dir
        ),
    }

    (
        out_dir
        / "stage13a_extended_evaluation_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        "\n[4] SCIENTIFIC GUARDRAIL"
    )
    print(
        "Do NOT replace AUROC/AUPRC/F1/MCC with favorable new metrics. "
        "Use the extended suite as complementary evidence for calibration, "
        "error rescue, conservative correction, and ranking repair."
    )

    print(
        "\nOutput:",
        out_dir,
    )


if __name__ == "__main__":
    main()
