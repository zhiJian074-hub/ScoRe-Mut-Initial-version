#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Plot three-protocol comparison:
D2Deep vs BioPhys-D2Deep

BioPhys-D2Deep = D2Deep enhanced with the frozen Stable PhysChem module.

Input:
    outputs/final/three_protocol_stable_physchem/
    split42_strength0p2/three_protocol_summary.csv

Output:
    outputs/final/three_protocol_stable_physchem/
    split42_strength0p2/figures/
        Fig_three_protocol_comparison.png
        Fig_three_protocol_comparison.pdf

The style follows the provided reference:
- three vertically stacked panels
- Row-stratified / Mutation-grouped / Canonical-grouped
- grouped bars
- mean ± SD
- value labels above bars
- concise paper-style legend
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "final"
    / "three_protocol_stable_physchem"
    / "split42_strength0p2"
    / "three_protocol_summary.csv"
)

OUTPUT_DIR = INPUT_CSV.parent / "figures"

METHOD_BASE = "D2Deep"
METHOD_NEW = "BioPhys-D2Deep"

# Match the reference figure.
METRICS = ["roc_auc", "pr_auc", "f1", "mcc"]

METRIC_LABELS = {
    "roc_auc": "AUROC",
    "pr_auc": "AUPRC",
    "f1": "F1",
    "mcc": "MCC",
}

PROTOCOLS = [
    ("row_stratified", "Row-stratified"),
    ("mutation_grouped", "Mutation-grouped"),
    ("canonical_grouped", "Canonical-grouped"),
]


def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Cannot find:\n{INPUT_CSV}\n\n"
            "Please run scripts/25b_aggregate_three_protocol_results.py first."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)

    required = {
        "protocol",
        "metric",
        "D2Deep_mean",
        "D2Deep_sd",
        "BioD2Deep_PhysChem_mean",
        "BioD2Deep_PhysChem_sd",
        "mean_delta",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing columns in three_protocol_summary.csv: {sorted(missing)}"
        )

    # ------------------------------------------------------------
    # Figure layout
    # ------------------------------------------------------------
    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(7.2, 8.2),
        sharey=True,
    )

    bar_width = 0.32
    x = np.arange(len(METRICS))

    all_values = []

    # Pre-compute a sensible common y-limit.
    for protocol, _ in PROTOCOLS:
        sub = df[
            (df["protocol"] == protocol)
            & (df["metric"].isin(METRICS))
        ].copy()

        all_values.extend(
            sub["D2Deep_mean"].to_numpy(float).tolist()
        )
        all_values.extend(
            sub["BioD2Deep_PhysChem_mean"].to_numpy(float).tolist()
        )

    ymax = max(all_values) if all_values else 1.0
    y_top = min(1.0, max(0.85, ymax + 0.10))

    # ------------------------------------------------------------
    # Draw each protocol panel
    # ------------------------------------------------------------
    for ax, (protocol, panel_title) in zip(axes, PROTOCOLS):
        sub = df[
            (df["protocol"] == protocol)
            & (df["metric"].isin(METRICS))
        ].copy()

        # Force metric order.
        sub["metric"] = pd.Categorical(
            sub["metric"],
            categories=METRICS,
            ordered=True,
        )
        sub = sub.sort_values("metric").reset_index(drop=True)

        if len(sub) != len(METRICS):
            raise ValueError(
                f"{protocol}: expected {len(METRICS)} metrics, got {len(sub)}"
            )

        base_mean = sub["D2Deep_mean"].to_numpy(float)
        base_sd = sub["D2Deep_sd"].to_numpy(float)

        new_mean = sub["BioD2Deep_PhysChem_mean"].to_numpy(float)
        new_sd = sub["BioD2Deep_PhysChem_sd"].to_numpy(float)

        bars_base = ax.bar(
            x - bar_width / 2,
            base_mean,
            width=bar_width,
            yerr=base_sd,
            capsize=2.5,
            linewidth=0.7,
            edgecolor="black",
            label=METHOD_BASE,
        )

        bars_new = ax.bar(
            x + bar_width / 2,
            new_mean,
            width=bar_width,
            yerr=new_sd,
            capsize=2.5,
            linewidth=0.7,
            edgecolor="black",
            label=METHOD_NEW,
        )

        # Value labels.
        for bars, means, sds in [
            (bars_base, base_mean, base_sd),
            (bars_new, new_mean, new_sd),
        ]:
            for bar, mean, sd in zip(bars, means, sds):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    mean + sd + 0.012,
                    f"{mean:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax.set_title(
            panel_title,
            fontsize=10,
            pad=5,
        )

        ax.set_xticks(x)
        ax.set_xticklabels(
            [METRIC_LABELS[m] for m in METRICS],
            fontsize=9,
        )

        ax.set_ylabel(
            "Score",
            fontsize=9,
        )

        ax.set_ylim(
            0.30,
            y_top,
        )

        ax.grid(
            axis="y",
            linestyle="--",
            linewidth=0.6,
            alpha=0.35,
        )

        ax.set_axisbelow(True)

        # Thin spines for paper style.
        for spine in ax.spines.values():
            spine.set_linewidth(0.7)

        ax.tick_params(
            axis="y",
            labelsize=8,
        )

    # ------------------------------------------------------------
    # Figure title / panel label / legend
    # ------------------------------------------------------------
    fig.text(
        0.04,
        0.985,
        "a",
        fontsize=15,
        fontweight="bold",
        va="top",
    )

    fig.text(
        0.09,
        0.983,
        "Overall performance comparison",
        fontsize=11,
        fontweight="bold",
        va="top",
    )

    handles, labels = axes[-1].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=True,
        bbox_to_anchor=(0.5, 0.015),
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0.04, 0.07, 0.99, 0.955],
        h_pad=1.0,
    )

    png_path = OUTPUT_DIR / "Fig_three_protocol_comparison.png"
    pdf_path = OUTPUT_DIR / "Fig_three_protocol_comparison.pdf"

    fig.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("=" * 90)
    print("THREE-PROTOCOL FIGURE GENERATED")
    print("=" * 90)
    print(f"Method name:   {METHOD_NEW}")
    print(f"Input:         {INPUT_CSV}")
    print(f"PNG:           {png_path}")
    print(f"PDF:           {pdf_path}")
    print("=" * 90)


if __name__ == "__main__":
    main()
