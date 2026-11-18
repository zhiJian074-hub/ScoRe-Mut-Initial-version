#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Experiment 1 — Seed45 three-protocol evaluation.

Fixed development setting:
    split_seed = 42
    model_seed = 45
    Stable PhysChem strength = 0.2

Protocols:
    1) row_stratified
    2) mutation_grouped
    3) canonical_grouped

The script:
    A. runs missing D2Deep baseline training;
    B. runs missing PhysChem V3A training;
    C. reconstructs the FINAL BioPhys-D2Deep probability at strength=0.2;
    D. exports one clean result table;
    E. draws a non-bar paired-dot figure to pythonProject/svg/.

Existing completed runs are reused automatically.

Run:
    python scripts/26a_run_seed45_three_protocol.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

SPLIT_SEED = 42
MODEL_SEED = 45
STRENGTH = 0.2
THRESHOLD = 0.5

PROTOCOLS = [
    ("row_stratified", "Row-stratified"),
    ("mutation_grouped", "Mutation-grouped"),
    ("canonical_grouped", "Canonical-grouped"),
]
METRICS = ["AUROC", "AUPRC", "F1", "MCC"]

OUT_DIR = PROJECT_ROOT / "outputs" / "final" / "seed45" / "experiment1_three_protocol"
SVG_DIR = PROJECT_ROOT / "svg"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SVG_DIR.mkdir(parents=True, exist_ok=True)


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


def compute_metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= THRESHOLD).astype(int)
    return {
        "AUROC": float(roc_auc_score(y, p)),
        "AUPRC": float(average_precision_score(y, p)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "MCC": float(matthews_corrcoef(y, pred)),
    }


def run(cmd):
    print("\n" + "=" * 110)
    print("RUN:", " ".join(map(str, cmd)))
    print("=" * 110)
    subprocess.run([str(x) for x in cmd], cwd=str(PROJECT_ROOT), check=True)


def ensure_training(protocol):
    tag = f"{protocol}_split{SPLIT_SEED}_model{MODEL_SEED}"

    base_dir = (
        PROJECT_ROOT / "outputs" / "training_v2"
        / "original_d2deep" / tag
    )
    phys_dir = (
        PROJECT_ROOT / "outputs" / "training_v3"
        / "physchem_linear_residual" / tag
    )

    if not (base_dir / "best_model.pt").exists():
        run([
            sys.executable,
            SCRIPTS_DIR / "17a_train_original_d2deep_v2.py",
            "--protocol", protocol,
            "--split-seed", SPLIT_SEED,
            "--model-seed", MODEL_SEED,
        ])
    else:
        print(f"[REUSE] D2Deep: {tag}")

    if not (phys_dir / "validation_predictions.csv").exists():
        run([
            sys.executable,
            SCRIPTS_DIR / "23c_train_physchem_linear_residual_v3.py",
            "--protocol", protocol,
            "--split-seed", SPLIT_SEED,
            "--model-seed", MODEL_SEED,
        ])
    else:
        print(f"[REUSE] PhysChem V3A: {tag}")

    return phys_dir / "validation_predictions.csv"


rows = []

for protocol, display_name in PROTOCOLS:
    pred_path = ensure_training(protocol)
    df = pd.read_csv(pred_path)

    required = ["label", "base_probability", "raw_delta"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{pred_path} missing columns: {missing}")

    y = pd.to_numeric(df["label"], errors="raise").to_numpy(int)
    base_p = pd.to_numeric(df["base_probability"], errors="raise").to_numpy(float)
    raw_delta = pd.to_numeric(df["raw_delta"], errors="raise").to_numpy(float)

    final_p = sigmoid(logit(base_p) + STRENGTH * np.tanh(raw_delta))

    base_metrics = compute_metrics(y, base_p)
    new_metrics = compute_metrics(y, final_p)

    for metric in METRICS:
        rows.append({
            "protocol": protocol,
            "protocol_display": display_name,
            "metric": metric,
            "D2Deep": base_metrics[metric],
            "BioPhys-D2Deep": new_metrics[metric],
            "delta": new_metrics[metric] - base_metrics[metric],
            "split_seed": SPLIT_SEED,
            "model_seed": MODEL_SEED,
            "strength": STRENGTH,
        })

result = pd.DataFrame(rows)
result.to_csv(OUT_DIR / "experiment1_three_protocol_seed45.csv", index=False)

# ------------------------------------------------------------
# SVG paired-dot plot: three panels, no bar chart.
# ------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(8.2, 8.4))

for ax, (_, display_name) in zip(axes, PROTOCOLS):
    sub = result[result["protocol_display"] == display_name].copy()
    sub["metric"] = pd.Categorical(sub["metric"], categories=METRICS, ordered=True)
    sub = sub.sort_values("metric")

    y_pos = np.arange(len(METRICS))
    b = sub["D2Deep"].to_numpy(float)
    n = sub["BioPhys-D2Deep"].to_numpy(float)

    for i in range(len(METRICS)):
        ax.plot([b[i], n[i]], [y_pos[i], y_pos[i]], linewidth=1.2)

    ax.scatter(b, y_pos, marker="o", facecolors="none", s=55, label="D2Deep")
    ax.scatter(n, y_pos, marker="s", s=48, label="BioPhys-D2Deep")

    for i, (_, r) in enumerate(sub.iterrows()):
        ax.text(
            max(r["D2Deep"], r["BioPhys-D2Deep"]) + 0.01,
            y_pos[i],
            f"Δ {r['delta']:+.4f}",
            va="center",
            fontsize=8.5,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(METRICS)
    ax.invert_yaxis()
    ax.set_xlim(0.30, 0.84)
    ax.set_xlabel("Score")
    ax.set_title(display_name, fontsize=11)
    ax.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
fig.suptitle("Three-protocol performance comparison", fontsize=13, y=0.985)
fig.tight_layout(rect=[0.04, 0.06, 0.98, 0.96], h_pad=1.2)

svg_path = SVG_DIR / "experiment1_seed45_three_protocol.svg"
fig.savefig(svg_path, format="svg", bbox_inches="tight")
plt.close(fig)

print("\n" + "=" * 110)
print("EXPERIMENT 1 — SEED45 THREE-PROTOCOL RESULT")
print("=" * 110)
print(result.to_string(index=False))
print(f"\nCSV: {OUT_DIR / 'experiment1_three_protocol_seed45.csv'}")
print(f"SVG: {svg_path}")
print("=" * 110)
