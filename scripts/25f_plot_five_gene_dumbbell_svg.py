#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
25f_plot_five_gene_dumbbell_svg.py

Purpose
-------
Create a publication-style NON-BAR comparison figure for the five-gene
downstream benchmark.

Comparison:
    D2Deep
    BioPhys-D2Deep  (= D2Deep + Stable PhysChem)

Visualization:
    - Dumbbell / paired-dot plot
    - One panel each for AUROC, F1, MCC
    - Five genes per panel
    - D2Deep mean shown as a circle
    - BioPhys-D2Deep mean shown as a square
    - BioPhys-D2Deep SD shown as horizontal error bars
    - A connecting line shows the direction and magnitude of change
    - Delta and seed stability are annotated beside each gene

Output:
    pythonProject/svg/five_gene_biophys_d2deep_dumbbell.svg

Run:
    python scripts/25f_plot_five_gene_dumbbell_svg.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. Project paths
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SVG_DIR = PROJECT_ROOT / "svg"
SVG_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_SVG = SVG_DIR / "five_gene_biophys_d2deep_dumbbell.svg"
OUTPUT_CSV = SVG_DIR / "five_gene_biophys_d2deep_plot_source.csv"


# ============================================================
# 2. Final reported results
# ============================================================
records = [
    # Gene, Metric, D2Deep, BioPhys mean, BioPhys SD, Delta, Seeds
    ("AR",    "AUROC", 0.9126, 0.9099, 0.0329, -0.0028, "0/5 ↑"),
    ("AR",    "F1",    0.8894, 0.8955, 0.0294, +0.0061, "3↑ / 2="),
    ("AR",    "MCC",   0.5191, 0.5352, 0.0716, +0.0161, "3↑ / 2="),

    ("BRAF",  "AUROC", 0.9896, 0.9913, 0.0072, +0.0018, "4↑ / 1="),
    ("BRAF",  "F1",    0.9629, 0.9629, 0.0107,  0.0000, "5="),
    ("BRAF",  "MCC",   0.7886, 0.7886, 0.0384,  0.0000, "5="),

    ("CHEK2", "AUROC", 1.0000, 1.0000, 0.0000,  0.0000, "5="),
    ("CHEK2", "F1",    0.4000, 0.5333, 0.2981, +0.1333, "1↑ / 4="),
    ("CHEK2", "MCC",   0.3969, 0.5292, 0.2958, +0.1323, "1↑ / 4="),

    ("PTEN",  "AUROC", 0.9755, 0.9804, 0.0118, +0.0049, "2↑ / 2= / 1↓"),
    ("PTEN",  "F1",    0.8887, 0.9008, 0.0458, +0.0121, "3↑ / 2="),
    ("PTEN",  "MCC",   0.1712, 0.1777, 0.0511, +0.0065, "3↑ / 2="),

    ("TP53",  "AUROC", 0.9589, 0.9565, 0.0094, -0.0024, "1↑ / 4↓"),
    ("TP53",  "F1",    0.8597, 0.8800, 0.0227, +0.0204, "5/5 ↑"),
    ("TP53",  "MCC",   0.7019, 0.7327, 0.0369, +0.0308, "5/5 ↑"),
]

df = pd.DataFrame(
    records,
    columns=[
        "gene",
        "metric",
        "d2deep",
        "biophys_mean",
        "biophys_sd",
        "delta",
        "seeds",
    ],
)

df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")


# ============================================================
# 3. Plot settings
# ============================================================
GENE_ORDER = ["AR", "BRAF", "CHEK2", "PTEN", "TP53"]
METRIC_ORDER = ["AUROC", "F1", "MCC"]

# restrained scientific palette
COLOR_BASE = "#5B8DB8"
COLOR_NEW = "#D86464"
COLOR_LINE_POS = "#777777"
COLOR_LINE_NEG = "#777777"

MARKER_BASE = "o"
MARKER_NEW = "s"


def delta_text(x: float) -> str:
    if abs(x) < 1e-12:
        return "Δ 0"
    return f"Δ {x:+.4f}"


def get_xlim(metric: str, sub: pd.DataFrame):
    """
    Choose panel-specific x-limits so small changes remain visible.
    """
    if metric == "AUROC":
        # AUROC values are all high, so use a focused range.
        return 0.86, 1.035

    if metric == "F1":
        # CHEK2 is much lower than the others.
        return 0.28, 1.03

    if metric == "MCC":
        return 0.05, 0.90

    values = np.concatenate(
        [
            sub["d2deep"].to_numpy(float),
            sub["biophys_mean"].to_numpy(float),
        ]
    )
    lo = max(0.0, values.min() - 0.08)
    hi = min(1.05, values.max() + 0.08)
    return lo, hi


# ============================================================
# 4. Build figure
# ============================================================
fig, axes = plt.subplots(
    1,
    3,
    figsize=(13.4, 5.8),
    sharey=True,
)

y_positions = np.arange(len(GENE_ORDER))

for ax, metric in zip(axes, METRIC_ORDER):

    sub = df[df["metric"] == metric].copy()
    sub["gene"] = pd.Categorical(
        sub["gene"],
        categories=GENE_ORDER,
        ordered=True,
    )
    sub = sub.sort_values("gene").reset_index(drop=True)

    base = sub["d2deep"].to_numpy(float)
    new = sub["biophys_mean"].to_numpy(float)
    sd = sub["biophys_sd"].to_numpy(float)
    delta = sub["delta"].to_numpy(float)
    seeds = sub["seeds"].tolist()

    # --------------------------------------------------------
    # dumbbell connecting lines
    # --------------------------------------------------------
    for i in range(len(sub)):
        ax.plot(
            [base[i], new[i]],
            [y_positions[i], y_positions[i]],
            linewidth=1.35,
            color=COLOR_LINE_POS if delta[i] >= 0 else COLOR_LINE_NEG,
            zorder=1,
        )

    # --------------------------------------------------------
    # D2Deep points
    # --------------------------------------------------------
    ax.scatter(
        base,
        y_positions,
        s=55,
        marker=MARKER_BASE,
        facecolor="white",
        edgecolor=COLOR_BASE,
        linewidth=1.6,
        zorder=3,
        label="D2Deep",
    )

    # --------------------------------------------------------
    # BioPhys-D2Deep mean ± SD
    # --------------------------------------------------------
    ax.errorbar(
        new,
        y_positions,
        xerr=sd,
        fmt=MARKER_NEW,
        markersize=6.4,
        markerfacecolor=COLOR_NEW,
        markeredgecolor=COLOR_NEW,
        ecolor=COLOR_NEW,
        elinewidth=1.1,
        capsize=3,
        capthick=1.0,
        linestyle="none",
        zorder=4,
        label="BioPhys-D2Deep",
    )

    # --------------------------------------------------------
    # annotations: delta + seed stability
    # --------------------------------------------------------
    xlo, xhi = get_xlim(metric, sub)
    ax.set_xlim(xlo, xhi)

    width = xhi - xlo

    for i in range(len(sub)):
        # place annotation on the right side of the farther point
        anchor = max(base[i], new[i] + sd[i])

        x_text = min(
            anchor + 0.022 * width,
            xhi - 0.015 * width,
        )

        # For values near the right boundary, put text just left instead.
        if anchor > xhi - 0.13 * width:
            x_text = min(base[i], new[i] - sd[i]) - 0.025 * width
            ha = "right"
        else:
            ha = "left"

        ax.text(
            x_text,
            y_positions[i] + 0.12,
            delta_text(delta[i]),
            fontsize=8.5,
            va="center",
            ha=ha,
            fontweight="bold" if delta[i] > 0 else "normal",
        )

        ax.text(
            x_text,
            y_positions[i] - 0.12,
            seeds[i],
            fontsize=7.8,
            va="center",
            ha=ha,
        )

    # --------------------------------------------------------
    # axis formatting
    # --------------------------------------------------------
    ax.set_title(
        metric,
        fontsize=12,
        fontweight="bold",
        pad=10,
    )

    ax.set_xlabel(
        "Score",
        fontsize=10,
    )

    ax.grid(
        axis="x",
        linestyle="--",
        linewidth=0.6,
        alpha=0.28,
    )

    ax.set_axisbelow(True)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)

    ax.tick_params(
        axis="x",
        labelsize=8.5,
    )


# ============================================================
# 5. shared y-axis and title
# ============================================================
axes[0].set_yticks(y_positions)
axes[0].set_yticklabels(
    GENE_ORDER,
    fontsize=10,
)

axes[0].invert_yaxis()

fig.text(
    0.03,
    0.97,
    "a",
    fontsize=15,
    fontweight="bold",
    va="top",
)

fig.text(
    0.065,
    0.97,
    "Five-gene downstream performance",
    fontsize=13,
    fontweight="bold",
    va="top",
)

# shared legend
handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=2,
    frameon=False,
    bbox_to_anchor=(0.5, 0.015),
    fontsize=10,
)

# subtle explanatory note
fig.text(
    0.5,
    0.063,
    "Error bars indicate SD across five model runs for BioPhys-D2Deep; "
    "annotations show mean Δ and seed-level stability.",
    ha="center",
    fontsize=8.5,
)

plt.tight_layout(
    rect=[0.045, 0.105, 0.99, 0.935],
    w_pad=2.2,
)

fig.savefig(
    OUTPUT_SVG,
    format="svg",
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# 6. console summary
# ============================================================
print("=" * 100)
print("FIVE-GENE DUMBBELL COMPARISON FIGURE")
print("=" * 100)
print("Comparison:")
print("  D2Deep")
print("  BioPhys-D2Deep")
print()
print(f"Source table: {OUTPUT_CSV}")
print(f"SVG figure : {OUTPUT_SVG}")
print("=" * 100)
