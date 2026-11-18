#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage15A — Context Utility Trust Transfer Audit
===============================================

Purpose
-------
Stage14A showed:

    INTERNAL utility OOF AUROC ~0.71

but the final soft trust interpolation still failed the full DRGN hard target.

Before changing the trust model again, this audit asks the more important
question:

    Does the INTERNAL-learned trust score actually transfer as a utility
    ranking signal to Five-Gene and DRGN?

This script performs EVALUATION ONLY.

It does NOT:
    - retrain any model,
    - choose a trust threshold,
    - tune bins,
    - tune hyperparameters,
    - change Stage14A predictions.

Input
-----
Reads:

    outputs/final/stage14a_crossfitted_context_utility_trust_gate/
        stage14a_predictions.csv

Expected columns:
    benchmark
    scope
    row_index
    label
    z_d2
    z_stage12h
    trust_stage14a
    z_stage14a

Utility definition
------------------
Exactly the same utility concept as Stage14A:

    utility_gain_i
      = BCE(z_D2_i, y_i)
        - BCE(z_Stage12H_i, y_i)

    utility_target_i
      = 1[utility_gain_i > 0]

This target is used for EXTERNAL EVALUATION ONLY on Five-Gene and DRGN.

Primary audit metrics
---------------------
For each benchmark:

    Utility AUROC:
        Can trust rank useful Stage12H corrections above harmful ones?

    Utility AUPRC:
        Precision-recall quality for useful correction detection.

    Utility Brier:
        Calibration of trust as a helpful-correction probability.

    Spearman(trust, utility_gain):
        Does larger trust correspond to larger actual BCE benefit?

    Fixed trust bins:
        [0.0,0.2), [0.2,0.4), [0.4,0.6), [0.6,0.8), [0.8,1.0]

Within each bin report:
    n
    mean trust
    helpful fraction
    mean utility gain
    Stage12H rescue/harm
    Stage14A rescue/harm

Interpretation
--------------
A transferable trust model should ideally show:

    Utility AUROC > 0.5
    positive trust-vs-gain association
    helpful fraction increasing with trust bins

If INTERNAL is strong but DRGN is ~random/non-monotonic, the correct
conclusion is DOMAIN SHIFT IN CORRECTION UTILITY.

That would be a reason to STOP utility-gate micro-tuning rather than
introducing a DRGN-driven threshold/grid.

Recommended run
---------------
cd D:\\1\\D2Deep-PLUS\\pythonProject

python .\\scripts\\02\\15a_audit_context_utility_trust_transfer.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)


FIXED_EDGES = np.array(
    [
        0.0,
        0.2,
        0.4,
        0.6,
        0.8,
        1.0,
    ],
    dtype=np.float64,
)

BENCHMARK_ORDER = [
    "internal",
    "five",
    "drgn",
]


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )

    ap.add_argument(
        "--stage14a-output",
        type=Path,
        default=None,
        help=(
            "Stage14A output directory. Defaults to "
            "outputs/final/stage14a_crossfitted_context_utility_trust_gate"
        ),
    )

    return ap.parse_args()


def bce_from_logit(z, y):
    z = np.asarray(
        z,
        dtype=np.float64,
    )

    y = np.asarray(
        y,
        dtype=np.float64,
    )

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


def safe_roc_auc(y, score):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    score = np.asarray(
        score,
        dtype=np.float64,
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
            score,
        )
    )


def safe_spearman(x, y):
    x = pd.Series(
        np.asarray(
            x,
            dtype=np.float64,
        )
    )

    y = pd.Series(
        np.asarray(
            y,
            dtype=np.float64,
        )
    )

    return float(
        x.rank(
            method="average"
        ).corr(
            y.rank(
                method="average"
            ),
            method="pearson",
        )
    )


def decision_profile(
    y,
    z_d2,
    z_candidate,
):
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

    pred_candidate = (
        np.asarray(
            z_candidate,
            dtype=np.float64,
        )
        >= 0.0
    ).astype(
        np.int64
    )

    d2_correct = (
        pred_d2 == y
    )

    candidate_correct = (
        pred_candidate == y
    )

    rescued = (
        (~d2_correct)
        & candidate_correct
    )

    harmed = (
        d2_correct
        & (~candidate_correct)
    )

    changed = (
        pred_d2
        != pred_candidate
    )

    rescued_n = int(
        rescued.sum()
    )

    harmed_n = int(
        harmed.sum()
    )

    changed_n = int(
        changed.sum()
    )

    return {
        "decision_changes": (
            changed_n
        ),
        "rescued": (
            rescued_n
        ),
        "harmed": (
            harmed_n
        ),
        "net_rescued": int(
            rescued_n
            - harmed_n
        ),
        "correction_precision": (
            float(
                rescued_n
                / changed_n
            )
            if changed_n > 0
            else float("nan")
        ),
    }


def fixed_bin_labels():
    return [
        "[0.0,0.2)",
        "[0.2,0.4)",
        "[0.4,0.6)",
        "[0.6,0.8)",
        "[0.8,1.0]",
    ]


def assign_fixed_bin(trust):
    trust = np.asarray(
        trust,
        dtype=np.float64,
    )

    idx = np.digitize(
        trust,
        FIXED_EDGES[
            1:-1
        ],
        right=False,
    )

    return idx


def monotonic_helpfulness_score(
    bin_df,
):
    """
    Diagnostic only.

    Spearman correlation between ordinal trust-bin index and helpful fraction
    across non-empty bins.

    No thresholding or model selection uses this value.
    """
    nonempty = bin_df[
        bin_df[
            "n"
        ] > 0
    ].copy()

    if len(
        nonempty
    ) < 2:
        return float("nan")

    return safe_spearman(
        nonempty[
            "bin_index"
        ].to_numpy(),
        nonempty[
            "helpful_fraction"
        ].to_numpy(),
    )


def main():
    args = parse_args()

    root = args.project_root.resolve()

    if args.stage14a_output is None:
        stage_dir = (
            root
            / "outputs/final/stage14a_crossfitted_context_utility_trust_gate"
        )
    else:
        stage_dir = (
            args.stage14a_output
            if args.stage14a_output.is_absolute()
            else (
                root
                / args.stage14a_output
            )
        ).resolve()

    pred_path = (
        stage_dir
        / "stage14a_predictions.csv"
    )

    if not pred_path.exists():
        raise FileNotFoundError(
            pred_path
        )

    df = pd.read_csv(
        pred_path
    )

    required = [
        "benchmark",
        "scope",
        "row_index",
        "label",
        "z_d2",
        "z_stage12h",
        "trust_stage14a",
        "z_stage14a",
    ]

    missing = [
        c
        for c in required
        if c not in df.columns
    ]

    if missing:
        raise RuntimeError(
            f"Missing required columns: {missing}"
        )

    for c in [
        "label",
        "z_d2",
        "z_stage12h",
        "trust_stage14a",
        "z_stage14a",
    ]:
        df[
            c
        ] = pd.to_numeric(
            df[
                c
            ],
            errors="raise",
        )

    out_dir = (
        stage_dir
        / "trust_transfer_audit"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 132)
    print(
        "STAGE15A — CONTEXT UTILITY TRUST TRANSFER AUDIT"
    )
    print("=" * 132)
    print(
        f"Source:    {pred_path}"
    )
    print(
        "Training:  NONE"
    )
    print(
        "Selection: NONE"
    )
    print(
        "Bins:      fixed [0,.2,.4,.6,.8,1]"
    )
    print(
        "Purpose:   test whether INTERNAL-learned trust transfers as a utility signal"
    )

    summary_rows = []
    bin_rows = []

    labels = fixed_bin_labels()

    for benchmark in BENCHMARK_ORDER:
        part = df[
            df[
                "benchmark"
            ]
            == benchmark
        ].copy()

        if len(
            part
        ) == 0:
            continue

        y = part[
            "label"
        ].to_numpy(
            np.int64
        )

        z_d2 = part[
            "z_d2"
        ].to_numpy(
            np.float64
        )

        z_bio = part[
            "z_stage12h"
        ].to_numpy(
            np.float64
        )

        trust = part[
            "trust_stage14a"
        ].to_numpy(
            np.float64
        )

        z_14a = part[
            "z_stage14a"
        ].to_numpy(
            np.float64
        )

        gain = (
            bce_from_logit(
                z_d2,
                y,
            )
            - bce_from_logit(
                z_bio,
                y,
            )
        )

        utility_target = (
            gain > 0.0
        ).astype(
            np.int64
        )

        utility_auroc = safe_roc_auc(
            utility_target,
            trust,
        )

        utility_auprc = float(
            average_precision_score(
                utility_target,
                trust,
            )
        )

        utility_brier = float(
            brier_score_loss(
                utility_target,
                trust,
            )
        )

        spearman_gain = safe_spearman(
            trust,
            gain,
        )

        bio_profile = decision_profile(
            y,
            z_d2,
            z_bio,
        )

        stage14a_profile = (
            decision_profile(
                y,
                z_d2,
                z_14a,
            )
        )

        bins = assign_fixed_bin(
            trust
        )

        benchmark_bin_rows = []

        for bin_idx in range(
            len(
                labels
            )
        ):
            mask = (
                bins
                == bin_idx
            )

            n = int(
                mask.sum()
            )

            if n == 0:
                row = {
                    "benchmark": benchmark,
                    "bin_index": bin_idx,
                    "trust_bin": labels[
                        bin_idx
                    ],
                    "n": 0,
                    "mean_trust": float(
                        "nan"
                    ),
                    "helpful_fraction": float(
                        "nan"
                    ),
                    "mean_utility_gain": float(
                        "nan"
                    ),
                    "stage12h_rescued": 0,
                    "stage12h_harmed": 0,
                    "stage12h_net_rescued": 0,
                    "stage14a_rescued": 0,
                    "stage14a_harmed": 0,
                    "stage14a_net_rescued": 0,
                }
            else:
                bio_bin = decision_profile(
                    y[
                        mask
                    ],
                    z_d2[
                        mask
                    ],
                    z_bio[
                        mask
                    ],
                )

                gate_bin = decision_profile(
                    y[
                        mask
                    ],
                    z_d2[
                        mask
                    ],
                    z_14a[
                        mask
                    ],
                )

                row = {
                    "benchmark": benchmark,
                    "bin_index": bin_idx,
                    "trust_bin": labels[
                        bin_idx
                    ],
                    "n": n,
                    "mean_trust": float(
                        np.mean(
                            trust[
                                mask
                            ]
                        )
                    ),
                    "helpful_fraction": float(
                        np.mean(
                            utility_target[
                                mask
                            ]
                        )
                    ),
                    "mean_utility_gain": float(
                        np.mean(
                            gain[
                                mask
                            ]
                        )
                    ),
                    "stage12h_rescued": (
                        bio_bin[
                            "rescued"
                        ]
                    ),
                    "stage12h_harmed": (
                        bio_bin[
                            "harmed"
                        ]
                    ),
                    "stage12h_net_rescued": (
                        bio_bin[
                            "net_rescued"
                        ]
                    ),
                    "stage14a_rescued": (
                        gate_bin[
                            "rescued"
                        ]
                    ),
                    "stage14a_harmed": (
                        gate_bin[
                            "harmed"
                        ]
                    ),
                    "stage14a_net_rescued": (
                        gate_bin[
                            "net_rescued"
                        ]
                    ),
                }

            bin_rows.append(
                row
            )

            benchmark_bin_rows.append(
                row
            )

        benchmark_bin_df = pd.DataFrame(
            benchmark_bin_rows
        )

        monotonicity = (
            monotonic_helpfulness_score(
                benchmark_bin_df
            )
        )

        summary_rows.append({
            "benchmark": benchmark,
            "scope": str(
                part[
                    "scope"
                ].iloc[
                    0
                ]
            ),
            "n": int(
                len(
                    part
                )
            ),
            "helpful_fraction": float(
                np.mean(
                    utility_target
                )
            ),
            "mean_utility_gain": float(
                np.mean(
                    gain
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
            "utility_auroc": (
                utility_auroc
            ),
            "utility_auprc": (
                utility_auprc
            ),
            "utility_brier": (
                utility_brier
            ),
            "spearman_trust_vs_gain": (
                spearman_gain
            ),
            "bin_helpfulness_monotonicity": (
                monotonicity
            ),
            "stage12h_rescued": (
                bio_profile[
                    "rescued"
                ]
            ),
            "stage12h_harmed": (
                bio_profile[
                    "harmed"
                ]
            ),
            "stage12h_net_rescued": (
                bio_profile[
                    "net_rescued"
                ]
            ),
            "stage14a_rescued": (
                stage14a_profile[
                    "rescued"
                ]
            ),
            "stage14a_harmed": (
                stage14a_profile[
                    "harmed"
                ]
            ),
            "stage14a_net_rescued": (
                stage14a_profile[
                    "net_rescued"
                ]
            ),
        })

    summary_df = pd.DataFrame(
        summary_rows
    )

    bin_df = pd.DataFrame(
        bin_rows
    )

    summary_df.to_csv(
        out_dir
        / "utility_transfer_summary.csv",
        index=False,
    )

    bin_df.to_csv(
        out_dir
        / "trust_fixed_bin_profile.csv",
        index=False,
    )

    print(
        "\n[1] UTILITY TRANSFER SUMMARY"
    )

    print(
        summary_df[
            [
                "benchmark",
                "n",
                "helpful_fraction",
                "mean_utility_gain",
                "trust_mean",
                "utility_auroc",
                "utility_auprc",
                "utility_brier",
                "spearman_trust_vs_gain",
                "bin_helpfulness_monotonicity",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n[2] RESCUE / HARM BEFORE AND AFTER TRUST INTERVENTION"
    )

    print(
        summary_df[
            [
                "benchmark",
                "stage12h_rescued",
                "stage12h_harmed",
                "stage12h_net_rescued",
                "stage14a_rescued",
                "stage14a_harmed",
                "stage14a_net_rescued",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n[3] FIXED TRUST-BIN PROFILE"
    )

    print(
        bin_df[
            [
                "benchmark",
                "trust_bin",
                "n",
                "mean_trust",
                "helpful_fraction",
                "mean_utility_gain",
                "stage12h_net_rescued",
                "stage14a_net_rescued",
            ]
        ].to_string(
            index=False
        )
    )

    lookup = {
        row[
            "benchmark"
        ]: row
        for row
        in summary_rows
    }

    diagnostic = {
        "internal_utility_learnable": None,
        "five_transfer": None,
        "drgn_transfer": None,
        "recommended_action": None,
    }

    if "internal" in lookup:
        diagnostic[
            "internal_utility_learnable"
        ] = bool(
            lookup[
                "internal"
            ][
                "utility_auroc"
            ]
            > 0.60
        )

    if "five" in lookup:
        diagnostic[
            "five_transfer"
        ] = bool(
            lookup[
                "five"
            ][
                "utility_auroc"
            ]
            > 0.55
            and lookup[
                "five"
            ][
                "spearman_trust_vs_gain"
            ]
            > 0.0
        )

    if "drgn" in lookup:
        diagnostic[
            "drgn_transfer"
        ] = bool(
            lookup[
                "drgn"
            ][
                "utility_auroc"
            ]
            > 0.55
            and lookup[
                "drgn"
            ][
                "spearman_trust_vs_gain"
            ]
            > 0.0
        )

    if (
        diagnostic[
            "internal_utility_learnable"
        ]
        and diagnostic[
            "drgn_transfer"
        ] is False
    ):
        diagnostic[
            "recommended_action"
        ] = (
            "STOP utility-gate micro-tuning: utility is learnable internally "
            "but does not transfer reliably to DRGN. Move to context-stratified "
            "analysis / untouched validation rather than DRGN-driven gate tuning."
        )
    elif (
        diagnostic[
            "internal_utility_learnable"
        ]
        and diagnostic[
            "drgn_transfer"
        ]
    ):
        diagnostic[
            "recommended_action"
        ] = (
            "Trust ranking shows cross-domain signal. Analyze calibration "
            "mismatch before considering any single predeclared INTERNAL-only "
            "calibration step; do not tune on DRGN."
        )
    else:
        diagnostic[
            "recommended_action"
        ] = (
            "STOP utility-gate line: current reliability features do not show "
            "sufficiently learnable utility."
        )

    summary = {
        "stage": (
            "15A"
        ),
        "experiment": (
            "Context Utility Trust Transfer Audit"
        ),
        "training": False,
        "selection": False,
        "external_labels_role": (
            "evaluation only"
        ),
        "utility_definition": (
            "BCE(D2Deep)-BCE(Stage12H); helpful iff >0"
        ),
        "trust_bins": (
            fixed_bin_labels()
        ),
        "diagnostic_rule_note": (
            "0.60/0.55 rules are audit interpretation guards declared in this "
            "script; they do not alter predictions or select a model."
        ),
        "diagnostic": (
            diagnostic
        ),
        "output_dir": str(
            out_dir
        ),
    }

    (
        out_dir
        / "stage15a_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        "\n[4] AUDIT CONCLUSION"
    )

    print(
        json.dumps(
            diagnostic,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(
        "\nOutput:",
        out_dir,
    )


if __name__ == "__main__":
    main()
