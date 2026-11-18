#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Figure 1 for BioD2Deep paper (Section 3.2)
------------------------------------------------
Creates a publication-style SVG figure with three panels:
A) Overall downstream performance (horizontal dumbbell plot)
B) Overall delta summary (forest/lollipop plot)
C) Seen vs unseen mutation subgroup improvements (paired delta plot)

Output:
    pythonProject/svg/Figure1_BioD2Deep_overall_generalization.svg

Usage (PowerShell):
    python .\scripts\41a_plot_figure1_overall_generalization_svg.py
or  python .\41a_plot_figure1_overall_generalization_svg.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt


# =========================
# Publication-style config
# =========================
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 14,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
    "svg.fonttype": "none",   # keep text editable in Illustrator / Inkscape
})


# =========================
# Data from current Section 3.2 summary
# =========================
# Table 3.2A: overall five-gene downstream performance
OVERALL = [
    {"metric": "AUROC",       "d2": 0.9506, "bio": 0.9553, "delta":  0.0047, "seed": "5/5 better", "higher_better": True},
    {"metric": "AUPRC",       "d2": 0.9870, "bio": 0.9881, "delta":  0.0010, "seed": "5/5 better", "higher_better": True},
    {"metric": "F1",          "d2": 0.8901, "bio": 0.9056, "delta":  0.0155, "seed": "5/5 better", "higher_better": True},
    {"metric": "MCC",         "d2": 0.6435, "bio": 0.6714, "delta":  0.0279, "seed": "5/5 better", "higher_better": True},
    {"metric": "Accuracy",    "d2": 0.8397, "bio": 0.8599, "delta":  0.0202, "seed": "mean +",     "higher_better": True},
    {"metric": "Precision",   "d2": 0.9839, "bio": 0.9824, "delta": -0.0014, "seed": "mean −",     "higher_better": True},
    {"metric": "Recall",      "d2": 0.8138, "bio": 0.8407, "delta":  0.0268, "seed": "5/5 better", "higher_better": True},
    {"metric": "Specificity", "d2": 0.9453, "bio": 0.9385, "delta": -0.0068, "seed": "mean −",     "higher_better": True},
    {"metric": "BCE loss",    "d2": 0.3674, "bio": 0.3417, "delta": -0.0257, "seed": "5/5 better", "higher_better": False},
]

# Table 3.2B: subgroup paired improvements
SUBGROUP = {
    "Seen protein\n+ seen mutation\n(n=133)": {
        "BCE loss": -0.0125,
        "AUROC": 0.0146,
        "AUPRC": 0.0079,
        "F1": 0.0252,
        "MCC": 0.0311,
        "Recall": 0.0450,
    },
    "Seen protein\n+ unseen mutation\n(n=461)": {
        "BCE loss": -0.0295,
        "AUROC": 0.0002,
        "AUPRC": 0.0001,
        "F1": 0.0146,
        "MCC": 0.0166,
        "Recall": 0.0252,
    }
}


# =========================
# Colors
# =========================
C_D2 = "#5B6675"          # muted slate gray
C_BIO = "#1F5A91"         # publication blue
C_LINE = "#BFC7D1"        # light neutral connector
C_POS = "#2E6F95"         # beneficial (primary blue)
C_NEG = "#B25D38"         # adverse / trade-off (muted terra-cotta)
C_SEEN = "#2B6CB0"        # subgroup 1
C_UNSEEN = "#1F7A5A"      # subgroup 2
C_ZERO = "#8A9099"
C_GRID = "#E3E7EC"
C_TEXT = "#20242A"


# =========================
# Helper functions
# =========================
def fmt_delta(v: float) -> str:
    sign = "+" if v > 0 else ""
    return f"{sign}{v:.4f}"


def is_beneficial(metric: str, delta: float) -> bool:
    if metric == "BCE loss":
        return delta < 0
    return delta > 0


def prettify_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#6C737D")
    ax.spines["bottom"].set_color("#6C737D")
    ax.tick_params(colors="#3E4650")


# =========================
# Panel A: Overall performance dumbbell
# =========================
def draw_panel_a(ax):
    # Exclude BCE from absolute plot because lower-is-better metrics are visually confusing on same axis.
    records = [x for x in OVERALL if x["metric"] != "BCE loss"]
    # Put best-known decision metrics nearer top
    order = ["AUPRC", "AUROC", "Recall", "F1", "MCC", "Accuracy", "Precision", "Specificity"]
    records = sorted(records, key=lambda x: order.index(x["metric"]))

    y = np.arange(len(records))[::-1]
    d2_vals = [r["d2"] for r in records]
    bio_vals = [r["bio"] for r in records]

    # connectors
    for yi, a, b in zip(y, d2_vals, bio_vals):
        ax.plot([a, b], [yi, yi], color=C_LINE, lw=1.8, zorder=1, solid_capstyle="round")

    ax.scatter(d2_vals, y, s=48, facecolor="white", edgecolor=C_D2, linewidth=1.2, zorder=3, label="D2Deep")
    ax.scatter(bio_vals, y, s=48, facecolor=C_BIO, edgecolor="white", linewidth=0.6, zorder=4, label="BioD2Deep")

    # annotate delta and seeds on right
    for yi, r in zip(y, records):
        benefit = is_beneficial(r["metric"], r["delta"])
        color = C_POS if benefit else C_NEG
        ax.text(1.012, yi + 0.18, f"Δ {fmt_delta(r['delta'])}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=8.6, color=color, fontweight="semibold")
        ax.text(1.012, yi - 0.18, r["seed"], transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=7.7, color="#5C6672")

    ax.set_yticks(y)
    ax.set_yticklabels([r["metric"] for r in records])
    ax.set_xlim(0.62, 1.01)
    ax.set_xlabel("Score")
    ax.set_title("A  Overall five-gene downstream performance", loc="left", fontweight="bold", pad=8)
    ax.grid(axis="x", color=C_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    prettify_axes(ax)

    leg = ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0)
    for t in leg.get_texts():
        t.set_color(C_TEXT)


# =========================
# Panel B: Delta forest/lollipop
# =========================
def draw_panel_b(ax):
    records = [
        {"metric": "BCE loss",    "delta": -0.0257},
        {"metric": "AUROC",       "delta":  0.0047},
        {"metric": "AUPRC",       "delta":  0.0010},
        {"metric": "F1",          "delta":  0.0155},
        {"metric": "MCC",         "delta":  0.0279},
        {"metric": "Recall",      "delta":  0.0268},
        {"metric": "Accuracy",    "delta":  0.0202},
        {"metric": "Precision",   "delta": -0.0014},
        {"metric": "Specificity", "delta": -0.0068},
    ]
    order = ["BCE loss", "AUROC", "AUPRC", "F1", "MCC", "Recall", "Accuracy", "Precision", "Specificity"]
    records = sorted(records, key=lambda x: order.index(x["metric"]))

    y = np.arange(len(records))[::-1]

    ax.axvline(0, color=C_ZERO, lw=1.0, linestyle=(0, (3, 3)))
    for yi, r in zip(y, records):
        benefit = is_beneficial(r["metric"], r["delta"])
        color = C_POS if benefit else C_NEG
        ax.plot([0, r["delta"]], [yi, yi], color=color, lw=2.0, solid_capstyle="round")
        ax.scatter([r["delta"]], [yi], s=52, color=color, edgecolor="white", linewidth=0.7, zorder=3)
        ax.text(r["delta"] + (0.0015 if r["delta"] >= 0 else -0.0015), yi,
                fmt_delta(r["delta"]),
                ha="left" if r["delta"] >= 0 else "right",
                va="center", fontsize=8.4, color=color, fontweight="semibold")

    ax.set_yticks(y)
    ax.set_yticklabels([r["metric"] for r in records])
    ax.set_xlim(-0.0325, 0.0325)
    ax.set_xlabel("Δ (BioD2Deep − D2Deep)")
    ax.set_title("B  Effect size summary", loc="left", fontweight="bold", pad=8)
    ax.grid(axis="x", color=C_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    prettify_axes(ax)

    ax.text(0.01, -0.18,
            "Positive values are better for AUROC/AUPRC/F1/MCC/Accuracy/Precision/Recall/Specificity;\n"
            "negative values are better for BCE loss.",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.0, color="#5C6672")


# =========================
# Panel C: Seen vs unseen subgroup improvements
# =========================
def draw_panel_c(ax):
    metrics = ["BCE loss", "AUROC", "AUPRC", "F1", "MCC", "Recall"]
    y = np.arange(len(metrics))[::-1]

    seen = [SUBGROUP["Seen protein\n+ seen mutation\n(n=133)"][m] for m in metrics]
    unseen = [SUBGROUP["Seen protein\n+ unseen mutation\n(n=461)"][m] for m in metrics]

    ax.axvline(0, color=C_ZERO, lw=1.0, linestyle=(0, (3, 3)))

    for yi, a, b in zip(y, seen, unseen):
        ax.plot([a, b], [yi, yi], color=C_LINE, lw=1.8, zorder=1)

    ax.scatter(seen, y, s=50, facecolor="white", edgecolor=C_SEEN, linewidth=1.2, zorder=3,
               label="Seen protein + seen mutation (n=133)")
    ax.scatter(unseen, y, s=50, facecolor=C_UNSEEN, edgecolor="white", linewidth=0.7, zorder=4,
               label="Seen protein + unseen mutation (n=461)")

    for yi, a, b, m in zip(y, seen, unseen, metrics):
        ax.text(a, yi + 0.22, fmt_delta(a), ha="center", va="bottom", fontsize=7.7, color=C_SEEN)
        ax.text(b, yi - 0.22, fmt_delta(b), ha="center", va="top", fontsize=7.7, color=C_UNSEEN)

    ax.set_yticks(y)
    ax.set_yticklabels(metrics)
    ax.set_xlim(-0.035, 0.05)
    ax.set_xlabel("Paired improvement Δ")
    ax.set_title("C  Generalization subgroup improvements", loc="left", fontweight="bold", pad=8)
    ax.grid(axis="x", color=C_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    prettify_axes(ax)

    leg = ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.02), borderaxespad=0.0)
    for t in leg.get_texts():
        t.set_color(C_TEXT)


# =========================
# Build figure
# =========================
def resolve_output_dir() -> Path:
    """
    Resolve the intended project svg directory robustly.

    Expected user layouts:
    1) pythonProject/scripts/this_script.py  -> pythonProject/svg
    2) pythonProject/this_script.py          -> pythonProject/svg
    3) fallback: current working directory / svg
    """
    script_path = Path(__file__).resolve()
    parent = script_path.parent

    if parent.name.lower() == "scripts":
        return parent.parent / "svg"
    if parent.name.lower() == "pythonproject":
        return parent / "svg"

    cwd = Path.cwd()
    if cwd.name.lower() == "pythonproject":
        return cwd / "svg"
    if (cwd / "scripts").exists():
        return cwd / "svg"

    return cwd / "svg"


def main():
    out_dir = resolve_output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "Figure1_BioD2Deep_overall_generalization.svg"

    fig = plt.figure(figsize=(12.6, 8.4), dpi=300)
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1.08, 1.0],
        height_ratios=[1.0, 0.95],
        hspace=0.36,
        wspace=0.32
    )

    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    draw_panel_a(ax_a)
    draw_panel_b(ax_b)
    draw_panel_c(ax_c)

    fig.suptitle(
        "BioD2Deep improves overall downstream performance and subgroup generalization\n"
        "on the five-gene ClinVar benchmark",
        y=1.02,
        fontweight="bold",
        color=C_TEXT,
    )

    fig.text(
        0.01, 0.01,
        "Figure style: non-bar publication figure. Data were taken from the current Section 3.2 summary tables.\n"
        "Panel A shows absolute performance; Panel B summarizes global effect sizes; Panel C compares seen vs unseen mutation subsets.",
        ha="left", va="bottom", fontsize=8.2, color="#5C6672"
    )

    fig.savefig(out_path, format="svg")
    plt.close(fig)

    print("=" * 120)
    print("FIGURE 1 SVG GENERATED")
    print("=" * 120)
    print(f"Saved to: {out_path}")
    print()
    print("PowerShell:")
    print(r"python .\scripts\41a_plot_figure1_overall_generalization_svg.py")
    print("or")
    print(r"python .\41a_plot_figure1_overall_generalization_svg.py")


if __name__ == "__main__":
    main()