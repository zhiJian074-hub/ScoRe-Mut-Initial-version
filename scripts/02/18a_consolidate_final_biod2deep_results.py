#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage18A — Final BioD2Deep Results Consolidation
================================================

Purpose
-------
Consolidate the entire BioD2Deep development evidence into frozen,
paper-facing tables and figures.

NO training.
NO model modification.
NO external tuning.
NO checkpoint selection.

The script writes:
    outputs/final/stage18a_final_biod2deep_consolidation/
        final_primary_delta_table.csv
        original_vs_stage12h_improvement.csv
        mechanism_evidence_summary.csv
        utility_transfer_summary.csv
        model_role_status.csv
        final_consolidation_summary.json
        FINAL_RESULTS_SUMMARY.md

and publication-facing SVG figures into:
    svg/
        final_primary_delta_comparison.svg
        final_original_to_stage12h_improvement.svg
        final_rescue_harm_profile.svg
        final_utility_transfer.svg

Scientific framing
------------------
D2Deep remains the frozen baseline.

Original BioD2Deep:
    first biological-context correction system.

Stage12H:
    current best/frozen development candidate.

Stage14A:
    selective-intervention diagnostic model, NOT final model.

Stage15A:
    utility-transfer audit.

Stage16A:
    context-stratified mechanism/generalization analysis.

Primary metrics remain:
    AUROC / AUPRC / F1 / MCC

Extended/mechanism metrics supplement but never replace the primary metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PRIMARY_METRICS = [
    "AUROC",
    "AUPRC",
    "F1",
    "MCC",
]

BENCHMARK_ORDER = [
    "Internal canonical",
    "Five-Gene unseen",
    "DRGN mutation-unseen",
]

MODEL_ORDER = [
    "Original BioD2Deep",
    "Stage12H",
    "Stage14A",
]


# ---------------------------------------------------------------------
# Frozen project records.
#
# These are the project-level results already established before Stage18.
# They are not re-estimated or tuned here.
# ---------------------------------------------------------------------

PRIMARY_DELTA_RECORDS = [
    # Original BioD2Deep
    {
        "model": "Original BioD2Deep",
        "benchmark": "Internal canonical",
        "AUROC": +0.005600,
        "AUPRC": +0.003000,
        "F1": +0.015700,
        "MCC": +0.002900,
        "role": "original biological-context baseline",
    },
    {
        "model": "Original BioD2Deep",
        "benchmark": "Five-Gene unseen",
        "AUROC": +0.000200,
        "AUPRC": +0.000100,
        "F1": +0.014600,
        "MCC": +0.016600,
        "role": "original biological-context baseline",
    },
    {
        "model": "Original BioD2Deep",
        "benchmark": "DRGN mutation-unseen",
        "AUROC": -0.001150,
        "AUPRC": -0.000900,
        "F1": +0.017470,
        "MCC": +0.009840,
        "role": "original biological-context baseline",
    },

    # Stage12H
    {
        "model": "Stage12H",
        "benchmark": "Internal canonical",
        "AUROC": +0.006424,
        "AUPRC": +0.002749,
        "F1": +0.020472,
        "MCC": +0.004505,
        "role": "current best / development-frozen candidate",
    },
    {
        "model": "Stage12H",
        "benchmark": "Five-Gene unseen",
        "AUROC": -0.000095,
        "AUPRC": +0.000103,
        "F1": +0.016508,
        "MCC": +0.017149,
        "role": "current best / development-frozen candidate",
    },
    {
        "model": "Stage12H",
        "benchmark": "DRGN mutation-unseen",
        "AUROC": -0.001045,
        "AUPRC": +0.000331,
        "F1": +0.020545,
        "MCC": +0.010773,
        "role": "current best / development-frozen candidate",
    },

    # Stage14A diagnostic
    {
        "model": "Stage14A",
        "benchmark": "Internal canonical",
        "AUROC": +0.004740,
        "AUPRC": +0.002699,
        "F1": +0.011943,
        "MCC": +0.003655,
        "role": "selective-intervention diagnostic only",
    },
    {
        "model": "Stage14A",
        "benchmark": "Five-Gene unseen",
        "AUROC": +0.001812,
        "AUPRC": +0.000190,
        "F1": +0.009792,
        "MCC": +0.001640,
        "role": "selective-intervention diagnostic only",
    },
    {
        "model": "Stage14A",
        "benchmark": "DRGN mutation-unseen",
        "AUROC": -0.000801,
        "AUPRC": -0.000014,
        "F1": +0.013744,
        "MCC": +0.007864,
        "role": "selective-intervention diagnostic only",
    },
]


MECHANISM_RECORDS = [
    {
        "benchmark": "Internal canonical",
        "rescued": 9,
        "harmed": 6,
        "net_rescued": 3,
        "correction_precision": 0.600000,
        "rank_rescued_pairs": 3698,
        "rank_harmed_pairs": 3002,
        "net_pair_gain": 696,
        "bce_benefit": +0.007073,
        "brier_benefit": +0.003493,
        "ece10_benefit": +0.016168,
        "aurc_benefit": +0.006656,
    },
    {
        "benchmark": "Five-Gene unseen",
        "rescued": 13,
        "harmed": 1,
        "net_rescued": 12,
        "correction_precision": 0.928571,
        "rank_rescued_pairs": 46,
        "rank_harmed_pairs": 47,
        "net_pair_gain": -1,
        "bce_benefit": +0.030431,
        "brier_benefit": +0.012880,
        "ece10_benefit": -0.026485,
        "aurc_benefit": +0.013014,
    },
    {
        "benchmark": "DRGN mutation-unseen",
        "rescued": 43,
        "harmed": 43,
        "net_rescued": 0,
        "correction_precision": 0.500000,
        "rank_rescued_pairs": 5473,
        "rank_harmed_pairs": 6190,
        "net_pair_gain": -717,
        "bce_benefit": -0.014202,
        "brier_benefit": -0.004275,
        "ece10_benefit": -0.004154,
        "aurc_benefit": -0.004156,
    },
]


UTILITY_TRANSFER_RECORDS = [
    {
        "benchmark": "Internal canonical",
        "utility_auroc": 0.712778,
        "utility_auprc": 0.670269,
        "trust_gain_spearman": +0.111554,
        "bin_helpfulness_monotonicity": +0.9,
        "interpretation": "utility learnable internally",
    },
    {
        "benchmark": "Five-Gene unseen",
        "utility_auroc": 0.854159,
        "utility_auprc": 0.948711,
        "trust_gain_spearman": +0.178452,
        "bin_helpfulness_monotonicity": +0.9,
        "interpretation": "strong utility transfer",
    },
    {
        "benchmark": "DRGN mutation-unseen",
        "utility_auroc": 0.538622,
        "utility_auprc": 0.529344,
        "trust_gain_spearman": -0.230595,
        "bin_helpfulness_monotonicity": -0.1,
        "interpretation": "utility transfer failure / domain shift",
    },
]


MODEL_STATUS_RECORDS = [
    {
        "stage": "Original BioD2Deep",
        "role": "Original biological-context baseline",
        "status": "FREEZE",
        "final_model": False,
        "reason": (
            "Establishes the first biological-context correction benefit."
        ),
    },
    {
        "stage": "Stage12H",
        "role": "Current best BioD2Deep development candidate",
        "status": "DEVELOPMENT_FROZEN",
        "final_model": True,
        "reason": (
            "Best overall balance across Internal, Five-Gene and DRGN; "
            "strongest decision rescue while preserving positive AUPRC/F1/MCC "
            "on DRGN."
        ),
    },
    {
        "stage": "Stage14A",
        "role": "Selective Context Intervention diagnostic",
        "status": "REJECT_AS_FINAL / FREEZE_DIAGNOSTIC",
        "final_model": False,
        "reason": (
            "Five-Gene reaches 4/4 positive, but DRGN ranking still fails and "
            "decision-rescue strength is reduced."
        ),
    },
    {
        "stage": "Stage15A",
        "role": "Trust-transfer audit",
        "status": "PASS / FREEZE_DIAGNOSTIC",
        "final_model": False,
        "reason": (
            "Shows strong utility transfer to Five-Gene but failure on DRGN."
        ),
    },
    {
        "stage": "Stage16A",
        "role": "Context-stratified generalization analysis",
        "status": "PASS / FREEZE_MECHANISM",
        "final_model": False,
        "reason": (
            "Shows biological-context heterogeneity but no universal "
            "Internal-supported rule justifying another structural revision."
        ),
    },
    {
        "stage": "Stage17A",
        "role": "Development freeze",
        "status": "PASS / FROZEN",
        "final_model": False,
        "reason": (
            "Locks Stage12H artifacts before any optional untouched validation."
        ),
    },
]


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )

    return ap.parse_args()


def all_positive(row):
    return all(
        float(
            row[
                m
            ]
        ) > 0.0
        for m in PRIMARY_METRICS
    )


def fmt_signed(x):
    return f"{float(x):+.6f}"


def maybe_copy_stage16_summary(
    root: Path,
    out_dir: Path,
):
    path = (
        root
        / "outputs/final/stage16a_context_stratified_generalization/"
          "context_benefit_heterogeneity_summary.csv"
    )

    if not path.exists():
        return None

    df = pd.read_csv(
        path
    )

    dest = (
        out_dir
        / "stage16_context_benefit_heterogeneity_summary.csv"
    )

    df.to_csv(
        dest,
        index=False,
    )

    return {
        "source": str(
            path
        ),
        "rows": int(
            len(
                df
            )
        ),
        "copied_to": str(
            dest
        ),
    }


def make_primary_delta_figure(
    primary_df,
    svg_path,
):
    plot_df = (
        primary_df.loc[
            primary_df[
                "model"
            ].isin(
                [
                    "Original BioD2Deep",
                    "Stage12H",
                ]
            )
        ]
        .copy()
    )

    x_labels = []

    values_original = []
    values_stage12h = []

    for benchmark in BENCHMARK_ORDER:
        for metric in PRIMARY_METRICS:
            x_labels.append(
                f"{benchmark}\n{metric}"
            )

            r0 = plot_df.loc[
                (
                    plot_df[
                        "benchmark"
                    ]
                    == benchmark
                )
                & (
                    plot_df[
                        "model"
                    ]
                    == "Original BioD2Deep"
                ),
                metric,
            ]

            r1 = plot_df.loc[
                (
                    plot_df[
                        "benchmark"
                    ]
                    == benchmark
                )
                & (
                    plot_df[
                        "model"
                    ]
                    == "Stage12H"
                ),
                metric,
            ]

            values_original.append(
                float(
                    r0.iloc[
                        0
                    ]
                )
            )

            values_stage12h.append(
                float(
                    r1.iloc[
                        0
                    ]
                )
            )

    x = np.arange(
        len(
            x_labels
        )
    )

    width = 0.38

    fig, ax = plt.subplots(
        figsize=(
            15,
            6.5,
        )
    )

    ax.bar(
        x - width / 2,
        values_original,
        width,
        label="Original BioD2Deep",
    )

    ax.bar(
        x + width / 2,
        values_stage12h,
        width,
        label="Stage12H",
    )

    ax.axhline(
        0.0,
        linewidth=1.0,
    )

    ax.set_ylabel(
        "Delta vs D2Deep"
    )

    ax.set_title(
        "BioD2Deep primary-metric advantages over D2Deep"
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        x_labels,
        rotation=45,
        ha="right",
    )

    ax.legend(
        frameon=False
    )

    fig.tight_layout()

    fig.savefig(
        svg_path,
        format="svg",
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


def make_improvement_figure(
    improvement_df,
    svg_path,
):
    x_labels = []

    values = []

    for benchmark in BENCHMARK_ORDER:
        part = improvement_df.loc[
            improvement_df[
                "benchmark"
            ]
            == benchmark
        ]

        for metric in PRIMARY_METRICS:
            x_labels.append(
                f"{benchmark}\n{metric}"
            )

            values.append(
                float(
                    part[
                        f"improvement_{metric}"
                    ].iloc[
                        0
                    ]
                )
            )

    x = np.arange(
        len(
            x_labels
        )
    )

    fig, ax = plt.subplots(
        figsize=(
            15,
            6.0,
        )
    )

    ax.bar(
        x,
        values,
    )

    ax.axhline(
        0.0,
        linewidth=1.0,
    )

    ax.set_ylabel(
        "Stage12H delta - Original BioD2Deep delta"
    )

    ax.set_title(
        "Improvement from Original BioD2Deep to Stage12H"
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        x_labels,
        rotation=45,
        ha="right",
    )

    fig.tight_layout()

    fig.savefig(
        svg_path,
        format="svg",
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


def make_rescue_harm_figure(
    mechanism_df,
    svg_path,
):
    x = np.arange(
        len(
            mechanism_df
        )
    )

    width = 0.34

    fig, ax = plt.subplots(
        figsize=(
            9,
            5.5,
        )
    )

    ax.bar(
        x - width / 2,
        mechanism_df[
            "rescued"
        ].to_numpy(),
        width,
        label="Rescued",
    )

    ax.bar(
        x + width / 2,
        mechanism_df[
            "harmed"
        ].to_numpy(),
        width,
        label="Harmed",
    )

    ax.set_ylabel(
        "Mutation decisions"
    )

    ax.set_title(
        "BioD2Deep decision correction profile"
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        mechanism_df[
            "benchmark"
        ].tolist(),
    )

    ax.legend(
        frameon=False
    )

    fig.tight_layout()

    fig.savefig(
        svg_path,
        format="svg",
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


def make_utility_transfer_figure(
    utility_df,
    svg_path,
):
    x = np.arange(
        len(
            utility_df
        )
    )

    width = 0.34

    fig, ax = plt.subplots(
        figsize=(
            9,
            5.5,
        )
    )

    ax.bar(
        x - width / 2,
        utility_df[
            "utility_auroc"
        ].to_numpy(),
        width,
        label="Utility AUROC",
    )

    ax.bar(
        x + width / 2,
        utility_df[
            "utility_auprc"
        ].to_numpy(),
        width,
        label="Utility AUPRC",
    )

    ax.axhline(
        0.5,
        linewidth=1.0,
        linestyle="--",
    )

    ax.set_ylim(
        0.0,
        1.0,
    )

    ax.set_ylabel(
        "Score"
    )

    ax.set_title(
        "Cross-domain correction-utility transfer"
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        utility_df[
            "benchmark"
        ].tolist(),
    )

    ax.legend(
        frameon=False
    )

    fig.tight_layout()

    fig.savefig(
        svg_path,
        format="svg",
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


def main():
    args = parse_args()

    root = (
        args.project_root
        .resolve()
    )

    out_dir = (
        root
        / "outputs/final/stage18a_final_biod2deep_consolidation"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    svg_dir = (
        root
        / "svg"
    )

    svg_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 138)
    print(
        "STAGE18A — FINAL BIOD2DEEP RESULTS CONSOLIDATION"
    )
    print("=" * 138)
    print(
        f"Project root: {root}"
    )
    print(
        "Training:     NONE"
    )
    print(
        "Model change: NONE"
    )
    print(
        "Final candidate: Stage12H"
    )
    print(
        "Purpose:      paper-facing consolidation of frozen evidence"
    )

    primary_df = pd.DataFrame(
        PRIMARY_DELTA_RECORDS
    )

    primary_df[
        "hard_4core_pass"
    ] = primary_df.apply(
        all_positive,
        axis=1,
    )

    primary_df.to_csv(
        out_dir
        / "final_primary_delta_table.csv",
        index=False,
    )

    original = (
        primary_df.loc[
            primary_df[
                "model"
            ]
            == "Original BioD2Deep"
        ]
        .set_index(
            "benchmark"
        )
    )

    current = (
        primary_df.loc[
            primary_df[
                "model"
            ]
            == "Stage12H"
        ]
        .set_index(
            "benchmark"
        )
    )

    improvement_rows = []

    for benchmark in BENCHMARK_ORDER:
        row = {
            "benchmark": (
                benchmark
            )
        }

        for metric in PRIMARY_METRICS:
            old_value = float(
                original.loc[
                    benchmark,
                    metric,
                ]
            )

            new_value = float(
                current.loc[
                    benchmark,
                    metric,
                ]
            )

            row[
                f"original_{metric}"
            ] = (
                old_value
            )

            row[
                f"stage12h_{metric}"
            ] = (
                new_value
            )

            row[
                f"improvement_{metric}"
            ] = (
                new_value
                - old_value
            )

        improvement_rows.append(
            row
        )

    improvement_df = pd.DataFrame(
        improvement_rows
    )

    improvement_df.to_csv(
        out_dir
        / "original_vs_stage12h_improvement.csv",
        index=False,
    )

    mechanism_df = pd.DataFrame(
        MECHANISM_RECORDS
    )

    mechanism_df.to_csv(
        out_dir
        / "mechanism_evidence_summary.csv",
        index=False,
    )

    utility_df = pd.DataFrame(
        UTILITY_TRANSFER_RECORDS
    )

    utility_df.to_csv(
        out_dir
        / "utility_transfer_summary.csv",
        index=False,
    )

    status_df = pd.DataFrame(
        MODEL_STATUS_RECORDS
    )

    status_df.to_csv(
        out_dir
        / "model_role_status.csv",
        index=False,
    )

    stage16_info = maybe_copy_stage16_summary(
        root,
        out_dir,
    )

    make_primary_delta_figure(
        primary_df,
        svg_dir
        / "final_primary_delta_comparison.svg",
    )

    make_improvement_figure(
        improvement_df,
        svg_dir
        / "final_original_to_stage12h_improvement.svg",
    )

    make_rescue_harm_figure(
        mechanism_df,
        svg_dir
        / "final_rescue_harm_profile.svg",
    )

    make_utility_transfer_figure(
        utility_df,
        svg_dir
        / "final_utility_transfer.svg",
    )

    stage12h_rows = (
        primary_df.loc[
            primary_df[
                "model"
            ]
            == "Stage12H"
        ]
        .copy()
    )

    benchmark_pass = {
        row[
            "benchmark"
        ]: bool(
            row[
                "hard_4core_pass"
            ]
        )
        for _, row
        in stage12h_rows.iterrows()
    }

    full_hard_pass = bool(
        all(
            benchmark_pass.values()
        )
    )

    summary = {
        "stage": (
            "18A"
        ),
        "experiment": (
            "Final BioD2Deep Results Consolidation"
        ),
        "training": False,
        "model_modification": False,
        "frozen_final_development_candidate": (
            "Stage12H"
        ),
        "primary_metrics": (
            PRIMARY_METRICS
        ),
        "benchmark_pass_stage12h": (
            benchmark_pass
        ),
        "strict_4x3_hard_target_pass": (
            full_hard_pass
        ),
        "final_model_role": (
            "Stage12H is retained because it gives the best overall balance "
            "and strongest decision rescue. It is development-frozen even "
            "though the strict 4x3 hard target is not fully met."
        ),
        "utility_gate_conclusion": (
            "STOP. Utility is learnable internally and transfers strongly "
            "to Five-Gene, but correction-utility mapping shifts on DRGN."
        ),
        "context_stratification_conclusion": (
            "BioD2Deep benefit is context-dependent, but no universal "
            "Internal-supported scalar context rule justifies another "
            "structural revision."
        ),
        "paper_story": (
            "D2Deep captures global mutation-induced evolutionary/epistatic "
            "perturbation. BioD2Deep complements it with explicit "
            "physicochemical, local evolutionary, structural, residue/region "
            "context and performs bounded context-dependent mutation "
            "correction. The main advantage is selective decision rescue "
            "rather than uniform global ranking improvement."
        ),
        "stage16_summary_copy": (
            stage16_info
        ),
        "figures": [
            str(
                svg_dir
                / "final_primary_delta_comparison.svg"
            ),
            str(
                svg_dir
                / "final_original_to_stage12h_improvement.svg"
            ),
            str(
                svg_dir
                / "final_rescue_harm_profile.svg"
            ),
            str(
                svg_dir
                / "final_utility_transfer.svg"
            ),
        ],
    }

    (
        out_dir
        / "final_consolidation_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------------------
    # Paper-facing markdown summary
    # -----------------------------------------------------------------
    md = []

    md.append(
        "# BioD2Deep Final Development Consolidation"
    )
    md.append("")
    md.append(
        "## 1. Final model decision"
    )
    md.append("")
    md.append(
        "**Frozen development candidate: Stage12H**"
    )
    md.append("")
    md.append(
        "Stage12H is retained as the final development candidate because it "
        "provides the strongest overall balance across Internal canonical, "
        "Five-Gene unseen-mutation and DRGN mutation-unseen evaluation."
    )
    md.append("")
    md.append(
        "The strict 4-metric × 3-benchmark hard target is **not fully met**: "
        "Five-Gene AUROC and DRGN AUROC remain slightly below D2Deep."
    )
    md.append("")
    md.append(
        "## 2. Primary delta vs D2Deep"
    )
    md.append("")
    md.append(
        "| Model | Benchmark | ΔAUROC | ΔAUPRC | ΔF1 | ΔMCC | 4-core |"
    )
    md.append(
        "|---|---|---:|---:|---:|---:|---|"
    )

    for _, row in primary_df.iterrows():
        md.append(
            "| "
            + str(
                row[
                    "model"
                ]
            )
            + " | "
            + str(
                row[
                    "benchmark"
                ]
            )
            + " | "
            + fmt_signed(
                row[
                    "AUROC"
                ]
            )
            + " | "
            + fmt_signed(
                row[
                    "AUPRC"
                ]
            )
            + " | "
            + fmt_signed(
                row[
                    "F1"
                ]
            )
            + " | "
            + fmt_signed(
                row[
                    "MCC"
                ]
            )
            + " | "
            + (
                "PASS"
                if bool(
                    row[
                        "hard_4core_pass"
                    ]
                )
                else "FAIL"
            )
            + " |"
        )

    md.append("")
    md.append(
        "## 3. Original BioD2Deep → Stage12H"
    )
    md.append("")
    md.append(
        "| Benchmark | AUROC gain | AUPRC gain | F1 gain | MCC gain |"
    )
    md.append(
        "|---|---:|---:|---:|---:|"
    )

    for _, row in improvement_df.iterrows():
        md.append(
            "| "
            + row[
                "benchmark"
            ]
            + " | "
            + fmt_signed(
                row[
                    "improvement_AUROC"
                ]
            )
            + " | "
            + fmt_signed(
                row[
                    "improvement_AUPRC"
                ]
            )
            + " | "
            + fmt_signed(
                row[
                    "improvement_F1"
                ]
            )
            + " | "
            + fmt_signed(
                row[
                    "improvement_MCC"
                ]
            )
            + " |"
        )

    md.append("")
    md.append(
        "## 4. Decision-correction evidence"
    )
    md.append("")
    md.append(
        "| Benchmark | Rescue | Harm | Net | Correction precision |"
    )
    md.append(
        "|---|---:|---:|---:|---:|"
    )

    for _, row in mechanism_df.iterrows():
        md.append(
            f"| {row['benchmark']} | "
            f"{int(row['rescued'])} | "
            f"{int(row['harmed'])} | "
            f"{int(row['net_rescued']):+d} | "
            f"{float(row['correction_precision']):.4f} |"
        )

    md.append("")
    md.append(
        "## 5. Utility-transfer evidence"
    )
    md.append("")
    md.append(
        "| Benchmark | Utility AUROC | Utility AUPRC | Trust–gain Spearman | Interpretation |"
    )
    md.append(
        "|---|---:|---:|---:|---|"
    )

    for _, row in utility_df.iterrows():
        md.append(
            f"| {row['benchmark']} | "
            f"{float(row['utility_auroc']):.6f} | "
            f"{float(row['utility_auprc']):.6f} | "
            f"{float(row['trust_gain_spearman']):+.6f} | "
            f"{row['interpretation']} |"
        )

    md.append("")
    md.append(
        "## 6. Final interpretation"
    )
    md.append("")
    md.append(
        "BioD2Deep should be framed as **selective biological-context "
        "correction**, not as a model that uniformly improves global ranking "
        "for every mutation. D2Deep captures global mutation-induced "
        "evolutionary/epistatic perturbation; BioD2Deep complements it with "
        "explicit physicochemical, local evolutionary, structural and "
        "residue/region context."
    )
    md.append("")
    md.append(
        "Five-Gene demonstrates highly selective correction (13 rescue / 1 "
        "harm), whereas DRGN retains context-correction capability but shows "
        "cross-domain selectivity failure (43 rescue / 43 harm and more rank "
        "harm than rescue). Stage15A further shows that the learned utility "
        "relation transfers strongly to Five-Gene but not to DRGN."
    )
    md.append("")
    md.append(
        "Stage16A confirms that biological-context benefit is heterogeneous "
        "and domain-dependent. No single Internal-supported context variable "
        "provides a sufficiently universal rule to justify another model "
        "revision."
    )
    md.append("")
    md.append(
        "Therefore Stage12H remains frozen as the final development candidate."
    )

    (
        out_dir
        / "FINAL_RESULTS_SUMMARY.md"
    ).write_text(
        "\n".join(
            md
        ),
        encoding="utf-8",
    )

    print(
        "\n[1] FINAL PRIMARY DELTA TABLE"
    )

    print(
        primary_df[
            [
                "model",
                "benchmark",
                "AUROC",
                "AUPRC",
                "F1",
                "MCC",
                "hard_4core_pass",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n[2] ORIGINAL -> STAGE12H IMPROVEMENT"
    )

    print(
        improvement_df.to_string(
            index=False
        )
    )

    print(
        "\n[3] FINAL MODEL STATUS"
    )

    print(
        f"Stage12H benchmark passes: {benchmark_pass}"
    )

    print(
        f"Strict 4x3 hard target: "
        f"{'PASS' if full_hard_pass else 'NOT FULLY MET'}"
    )

    print(
        "\n[4] OUTPUT"
    )

    print(
        out_dir
    )

    print(
        "\nSVG figures:"
    )

    for path in summary[
        "figures"
    ]:
        print(
            "  ",
            path,
        )

    print(
        "\nSTATUS: FINAL DEVELOPMENT CONSOLIDATION COMPLETE"
    )


if __name__ == "__main__":
    main()
