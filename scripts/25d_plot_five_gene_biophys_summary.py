#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Five-gene external benchmark summary figure
D2Deep vs BioPhys-D2Deep (Stable PhysChem)

This script generates a publication-style figure from the gene-level
summary values you already reported.

Recommended model name:
    BioPhys-D2Deep
= D2Deep enhanced with stable physicochemical correction.

Outputs:
    five_gene_biophys_d2deep_summary.png
    five_gene_biophys_d2deep_summary.pdf
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1) Hard-coded summary table from your reported results
# ============================================================
records = [
    # gene, metric, d2deep, biophys_mean, biophys_sd, delta, seeds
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

df = pd.DataFrame(records, columns=[
    "gene", "metric", "d2deep", "biophys_mean", "biophys_sd", "delta", "seeds"
])

GENES = ["AR", "BRAF", "CHEK2", "PTEN", "TP53"]
METRICS = ["AUROC", "F1", "MCC"]

# ============================================================
# 2) Optional export of the summary table
# ============================================================
outdir = Path("outputs/final/five_gene_biophys_summary")
outdir.mkdir(parents=True, exist_ok=True)
df.to_csv(outdir / "five_gene_metric_summary.csv", index=False, encoding="utf-8-sig")

# ============================================================
# 3) Plotting
# ============================================================
fig, axes = plt.subplots(3, 1, figsize=(8.2, 10.2), sharex=True)
bar_width = 0.34
x = np.arange(len(GENES))

def delta_text(v):
    if abs(v) < 1e-10:
        return "0"
    return f"{v:+.4f}"

for ax, metric in zip(axes, METRICS):
    sub = df[df["metric"] == metric].copy()
    sub["gene"] = pd.Categorical(sub["gene"], categories=GENES, ordered=True)
    sub = sub.sort_values("gene")

    base = sub["d2deep"].to_numpy(float)
    new = sub["biophys_mean"].to_numpy(float)
    sd = sub["biophys_sd"].to_numpy(float)
    delta = sub["delta"].to_numpy(float)
    seeds = sub["seeds"].tolist()

    bars1 = ax.bar(
        x - bar_width/2,
        base,
        width=bar_width,
        edgecolor="black",
        linewidth=0.7,
        label="D2Deep" if metric == METRICS[0] else None
    )

    bars2 = ax.bar(
        x + bar_width/2,
        new,
        width=bar_width,
        yerr=sd,
        capsize=3,
        edgecolor="black",
        linewidth=0.7,
        label="BioPhys-D2Deep" if metric == METRICS[0] else None
    )

    # numeric labels
    for b in bars1:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width()/2, h + 0.012,
            f"{h:.4f}",
            ha="center", va="bottom", fontsize=8
        )

    for b, s in zip(bars2, sd):
        h = b.get_height()
        label = f"{h:.4f}" if s == 0 else f"{h:.4f}±{s:.4f}"
        ax.text(
            b.get_x() + b.get_width()/2, h + s + 0.012,
            label,
            ha="center", va="bottom", fontsize=8
        )

    # delta + seed stability annotations
    for i, (d, s) in enumerate(zip(delta, seeds)):
        top = max(base[i], new[i] + sd[i])
        color = "darkgreen" if d > 0 else ("firebrick" if d < 0 else "black")
        ax.text(
            i, top + 0.07,
            f"Δ {delta_text(d)}",
            ha="center", va="bottom", fontsize=8.5, color=color, fontweight="bold"
        )
        ax.text(
            i, top + 0.035,
            s,
            ha="center", va="bottom", fontsize=8, color="dimgray"
        )

    ax.set_ylabel(metric, fontsize=10)
    ax.set_ylim(0.0, 1.22 if metric != "MCC" else 1.08)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

axes[-1].set_xticks(x)
axes[-1].set_xticklabels(GENES, fontsize=10)
axes[-1].set_xlabel("Five-gene downstream development benchmark", fontsize=11)

fig.text(0.06, 0.982, "b", fontsize=15, fontweight="bold", va="top")
fig.text(0.10, 0.982, "Gene-level external performance comparison", fontsize=12, fontweight="bold", va="top")

fig.legend(
    loc="lower center",
    ncol=2,
    frameon=True,
    bbox_to_anchor=(0.5, 0.015),
    fontsize=9
)

fig.tight_layout(rect=[0.04, 0.06, 0.99, 0.965], h_pad=1.2)

png_path = outdir / "five_gene_biophys_d2deep_summary.png"
pdf_path = outdir / "five_gene_biophys_d2deep_summary.pdf"

fig.savefig(png_path, dpi=600, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")
plt.close(fig)

print("=" * 100)
print("FIVE-GENE GENE-LEVEL SUMMARY FIGURE GENERATED")
print("=" * 100)
print("Method name:")
print("  BioPhys-D2Deep")
print("Output directory:")
print(f"  {outdir}")
print("Generated files:")
print(f"  {png_path}")
print(f"  {pdf_path}")
print(f"  {outdir / 'five_gene_metric_summary.csv'}")
print("=" * 100)

# ============================================================
# 4) Also print a nicely formatted table for quick copy
# ============================================================
print("\nFORMATTED TABLE")
print("-" * 100)
pretty = df.copy()
pretty["D2Deep"] = pretty["d2deep"].map(lambda v: f"{v:.4f}")
pretty["BioPhys-D2Deep"] = pretty.apply(
    lambda r: f"{r['biophys_mean']:.4f}" if r["biophys_sd"] == 0 else f"{r['biophys_mean']:.4f} ± {r['biophys_sd']:.4f}",
    axis=1
)
pretty["Δ"] = pretty["delta"].map(delta_text)
pretty = pretty[["gene", "metric", "D2Deep", "BioPhys-D2Deep", "Δ", "seeds"]]
print(pretty.to_string(index=False))
