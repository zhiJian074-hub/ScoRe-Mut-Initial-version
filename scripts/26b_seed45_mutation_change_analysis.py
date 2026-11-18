#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Experiment 2 — Seed45 mutation prediction-change analysis.

Fixed:
    protocol = mutation_grouped
    split_seed = 42
    model_seed = 45
    Stable PhysChem strength = 0.2
    threshold = 0.5

Outputs:
    - all changed mutations
    - rescued mutations
    - harmed mutations
    - transition counts
    - SVG probability-shift figure

Run:
    python scripts/26b_seed45_mutation_change_analysis.py
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "mutation_grouped"
SPLIT_SEED = 42
MODEL_SEED = 45
STRENGTH = 0.2
THRESHOLD = 0.5

TAG = f"{PROTOCOL}_split{SPLIT_SEED}_model{MODEL_SEED}"

PRED_PATH = (
    PROJECT_ROOT / "outputs" / "training_v3"
    / "physchem_linear_residual" / TAG
    / "validation_predictions.csv"
)
POOL_PATH = (
    PROJECT_ROOT / "data" / "processed" / "training"
    / "d2deep_training_pool_2200.csv"
)

OUT_DIR = PROJECT_ROOT / "outputs" / "final" / "seed45" / "experiment2_mutation_changes"
SVG_DIR = PROJECT_ROOT / "svg"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SVG_DIR.mkdir(parents=True, exist_ok=True)


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


def transition(y, b, n):
    if y == 1 and b == 0 and n == 1:
        return "FN→TP rescue"
    if y == 0 and b == 1 and n == 0:
        return "FP→TN rescue"
    if y == 1 and b == 1 and n == 0:
        return "TP→FN harmed"
    if y == 0 and b == 0 and n == 1:
        return "TN→FP harmed"
    return "unchanged"


if not PRED_PATH.exists():
    raise FileNotFoundError(
        f"{PRED_PATH}\nRun experiment 1 / Step23C for mutation_grouped seed45 first."
    )
if not POOL_PATH.exists():
    raise FileNotFoundError(POOL_PATH)

pred = pd.read_csv(PRED_PATH)
pool = pd.read_csv(POOL_PATH)

required = ["training_row_index", "d2deep_row_id", "label", "base_probability", "raw_delta"]
missing = [c for c in required if c not in pred.columns]
if missing:
    raise ValueError(f"Missing columns in validation_predictions.csv: {missing}")

base_p = pd.to_numeric(pred["base_probability"], errors="raise").to_numpy(float)
raw_delta = pd.to_numeric(pred["raw_delta"], errors="raise").to_numpy(float)
y = pd.to_numeric(pred["label"], errors="raise").to_numpy(int)

final_p = sigmoid(logit(base_p) + STRENGTH * np.tanh(raw_delta))
base_pred = (base_p >= THRESHOLD).astype(int)
final_pred = (final_p >= THRESHOLD).astype(int)

work = pred[["training_row_index", "d2deep_row_id", "label"]].copy()
work["D2Deep_probability"] = base_p
work["BioPhys_probability"] = final_p
work["probability_delta"] = final_p - base_p
work["D2Deep_prediction"] = base_pred
work["BioPhys_prediction"] = final_pred
work["transition"] = [
    transition(int(yy), int(bb), int(nn))
    for yy, bb, nn in zip(y, base_pred, final_pred)
]

meta_cols = [
    c for c in [
        "d2deep_row_id", "mutation_key", "uniprot", "uni_canonical",
        "AA_orig", "position", "AA_targ", "label"
    ] if c in pool.columns
]
meta = pool[meta_cols].drop_duplicates("d2deep_row_id")
work = work.merge(meta, on="d2deep_row_id", how="left", suffixes=("", "_meta"))

changed = work[work["transition"] != "unchanged"].copy()
rescued = changed[changed["transition"].str.contains("rescue")].copy()
harmed = changed[changed["transition"].str.contains("harmed")].copy()

counts = (
    work["transition"]
    .value_counts()
    .rename_axis("transition")
    .reset_index(name="count")
)

work.to_csv(OUT_DIR / "all_validation_predictions_seed45.csv", index=False)
changed.to_csv(OUT_DIR / "changed_mutations_seed45.csv", index=False)
rescued.to_csv(OUT_DIR / "rescued_mutations_seed45.csv", index=False)
harmed.to_csv(OUT_DIR / "harmed_mutations_seed45.csv", index=False)
counts.to_csv(OUT_DIR / "transition_counts_seed45.csv", index=False)

summary = {
    "protocol": PROTOCOL,
    "split_seed": SPLIT_SEED,
    "model_seed": MODEL_SEED,
    "strength": STRENGTH,
    "validation_rows": int(len(work)),
    "changed_mutations": int(len(changed)),
    "rescued_mutations": int(len(rescued)),
    "harmed_mutations": int(len(harmed)),
    "unique_proteins_changed": int(
        changed["uni_canonical"].nunique()
        if "uni_canonical" in changed.columns else changed["uniprot"].nunique()
    ),
    "transition_counts": dict(zip(counts["transition"], counts["count"].astype(int))),
}
(OUT_DIR / "summary_seed45.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

# SVG: only changed mutations, probability shift.
plot_df = changed.copy().reset_index(drop=True)
if len(plot_df):
    plot_df = plot_df.sort_values(
        ["transition", "D2Deep_probability"]
    ).reset_index(drop=True)

    y_pos = np.arange(len(plot_df))
    fig_h = max(4.0, 0.30 * len(plot_df) + 1.8)
    fig, ax = plt.subplots(figsize=(9.2, fig_h))

    for i, r in plot_df.iterrows():
        ax.plot(
            [r["D2Deep_probability"], r["BioPhys_probability"]],
            [i, i],
            linewidth=1.0,
        )

    ax.scatter(
        plot_df["D2Deep_probability"],
        y_pos,
        marker="o",
        facecolors="none",
        s=45,
        label="D2Deep",
    )
    ax.scatter(
        plot_df["BioPhys_probability"],
        y_pos,
        marker="s",
        s=42,
        label="BioPhys-D2Deep",
    )
    ax.axvline(0.5, linestyle="--", linewidth=1.0)

    labels = []
    for _, r in plot_df.iterrows():
        mut = r.get("mutation_key", "")
        protein = r.get("uni_canonical", r.get("uniprot", ""))
        labels.append(f"{protein} {mut}  |  {r['transition']}")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Predicted deleterious probability")
    ax.set_title("Mutation-level prediction changes")
    ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    svg_path = SVG_DIR / "experiment2_seed45_mutation_changes.svg"
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    plt.close(fig)
else:
    svg_path = None

print("=" * 110)
print("EXPERIMENT 2 — SEED45 MUTATION CHANGES")
print("=" * 110)
print(counts.to_string(index=False))
print("\nSUMMARY")
for k, v in summary.items():
    if k != "transition_counts":
        print(f"{k:28s}: {v}")

print("\nRESCUED MUTATIONS")
show = [c for c in [
    "mutation_key", "uniprot", "uni_canonical", "label",
    "D2Deep_probability", "BioPhys_probability",
    "probability_delta", "transition"
] if c in rescued.columns]
print(rescued[show].to_string(index=False) if len(rescued) else "None")

print(f"\nChanged CSV: {OUT_DIR / 'changed_mutations_seed45.csv'}")
print(f"Rescued CSV: {OUT_DIR / 'rescued_mutations_seed45.csv'}")
print(f"Harmed CSV : {OUT_DIR / 'harmed_mutations_seed45.csv'}")
if svg_path:
    print(f"SVG        : {svg_path}")
print("=" * 110)
