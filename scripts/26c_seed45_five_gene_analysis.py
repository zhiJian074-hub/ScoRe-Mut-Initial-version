#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Experiment 3 — Seed45 five-gene evaluation and display.

Fixed:
    mutation_grouped split42 model45
    final Stable PhysChem strength = 0.2

Reads the already generated Step23D seed45 prediction file, reconstructs
the FINAL BioPhys-D2Deep probability at strength=0.2, then computes:
    AR / BRAF / CHEK2 / PTEN / TP53
    AUROC / F1 / MCC

No seed annotations and no bar chart.

Outputs:
    CSV result table
    five-panel paired-dot SVG in pythonProject/svg/

Run:
    python scripts/26c_seed45_five_gene_analysis.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, f1_score, matthews_corrcoef

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TAG = "mutation_grouped_split42_model45"
STRENGTH = 0.2
THRESHOLD = 0.5

PRED_PATH = (
    PROJECT_ROOT / "outputs" / "downstream" / "five_gene_clinvar"
    / "physchem_v3a" / TAG / "paired_predictions_all594.csv"
)

OUT_DIR = PROJECT_ROOT / "outputs" / "final" / "seed45" / "experiment3_five_gene"
SVG_DIR = PROJECT_ROOT / "svg"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SVG_DIR.mkdir(parents=True, exist_ok=True)

GENE_ORDER = ["AR", "BRAF", "CHEK2", "PTEN", "TP53"]
METRICS = ["AUROC", "F1", "MCC"]


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


def metric_values(y, p):
    pred = (p >= THRESHOLD).astype(int)
    return {
        "AUROC": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan,
        "F1": float(f1_score(y, pred, zero_division=0)),
        "MCC": float(matthews_corrcoef(y, pred)),
    }


if not PRED_PATH.exists():
    raise FileNotFoundError(
        f"{PRED_PATH}\nRun scripts/23d_evaluate_physchem_v3a_five_gene.py "
        f"--protocol mutation_grouped --split-seed 42 --model-seed 45 first."
    )

df = pd.read_csv(PRED_PATH)

required = [
    "source_gene", "binary_label", "d2deep_probability",
    "delta_logit_physchem"
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

y_all = pd.to_numeric(df["binary_label"], errors="raise").to_numpy(int)
base_all = pd.to_numeric(df["d2deep_probability"], errors="raise").to_numpy(float)

# Step23D stored delta_logit_physchem at max_delta=0.5.
delta_05 = pd.to_numeric(df["delta_logit_physchem"], errors="raise").to_numpy(float)
tanh_raw = np.clip(delta_05 / 0.5, -1, 1)
final_all = sigmoid(logit(base_all) + STRENGTH * tanh_raw)

df = df.copy()
df["BioPhys_probability_strength0p2"] = final_all

rows = []
for gene in GENE_ORDER:
    mask = df["source_gene"].astype(str).eq(gene).to_numpy()
    if not mask.any():
        continue

    y = y_all[mask]
    b = base_all[mask]
    n = final_all[mask]

    bm = metric_values(y, b)
    nm = metric_values(y, n)

    for metric in METRICS:
        rows.append({
            "gene": gene,
            "n": int(mask.sum()),
            "label0": int((y == 0).sum()),
            "label1": int((y == 1).sum()),
            "metric": metric,
            "D2Deep": bm[metric],
            "BioPhys-D2Deep": nm[metric],
            "delta": nm[metric] - bm[metric],
        })

result = pd.DataFrame(rows)
result.to_csv(OUT_DIR / "five_gene_seed45_final_strength0p2.csv", index=False)
df.to_csv(OUT_DIR / "five_gene_seed45_predictions_strength0p2.csv", index=False)

# ------------------------------------------------------------
# Five explicit gene panels; no pooled result, no seed display.
# ------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.5))
axes = axes.flatten()

for ax, gene in zip(axes, GENE_ORDER):
    sub = result[result["gene"] == gene].copy()
    sub["metric"] = pd.Categorical(sub["metric"], categories=METRICS, ordered=True)
    sub = sub.sort_values("metric")

    y_pos = np.arange(len(METRICS))
    b = sub["D2Deep"].to_numpy(float)
    n = sub["BioPhys-D2Deep"].to_numpy(float)

    for i in range(len(METRICS)):
        ax.plot([b[i], n[i]], [y_pos[i], y_pos[i]], linewidth=1.2)

    ax.scatter(b, y_pos, marker="o", facecolors="none", s=58, label="D2Deep")
    ax.scatter(n, y_pos, marker="s", s=48, label="BioPhys-D2Deep")

    for i, (_, r) in enumerate(sub.iterrows()):
        ax.text(
            max(r["D2Deep"], r["BioPhys-D2Deep"]) + 0.02,
            i,
            f"Δ {r['delta']:+.4f}",
            fontsize=8.5,
            va="center",
        )

    ax.set_title(f"{gene}  (n={int(sub.iloc[0]['n'])})", fontsize=11, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(METRICS)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Score")
    ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# Hide unused sixth panel.
for ax in axes[len(GENE_ORDER):]:
    ax.axis("off")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
fig.suptitle("Five-gene downstream performance", fontsize=13, y=0.98)
fig.tight_layout(rect=[0.03, 0.07, 0.98, 0.95], h_pad=1.5, w_pad=1.3)

svg_path = SVG_DIR / "experiment3_seed45_five_gene.svg"
fig.savefig(svg_path, format="svg", bbox_inches="tight")
plt.close(fig)

print("=" * 110)
print("EXPERIMENT 3 — SEED45 FIVE-GENE FINAL RESULT")
print("=" * 110)
print(result.to_string(index=False))
print(f"\nCSV: {OUT_DIR / 'five_gene_seed45_final_strength0p2.csv'}")
print(f"SVG: {svg_path}")
print("=" * 110)
