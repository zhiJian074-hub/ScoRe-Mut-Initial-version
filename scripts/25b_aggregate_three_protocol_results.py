#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 25B — Aggregate final Stable PhysChem V3 results across three protocols.

Frozen Stable PhysChem rule
---------------------------
    final_logit = D2Deep_logit + 0.2 * tanh(raw_delta)

This script performs NO training and NO strength selection.

It reads Step 23C validation predictions for:
- row_stratified
- mutation_grouped
- canonical_grouped

and model seeds:
- 42, 43, 44, 45, 46

Outputs
-------
outputs/final/three_protocol_stable_physchem/
split42_strength0p2/

    three_protocol_per_seed.csv
    three_protocol_summary.csv
    three_protocol_readable.csv
    row_stratified_table.csv
    mutation_grouped_table.csv
    canonical_grouped_table.csv

Run
---
python scripts/25b_aggregate_three_protocol_results.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)


PROTOCOLS = [
    "row_stratified",
    "mutation_grouped",
    "canonical_grouped",
]

METRICS = [
    "roc_auc",
    "pr_auc",
    "f1",
    "recall",
    "specificity",
    "mcc",
]

THRESHOLD = 0.5


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument(
        "--model-seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44, 45, 46],
    )
    p.add_argument("--strength", type=float, default=0.20)

    return p.parse_args()


def logit_from_prob(p):
    p = np.asarray(p, dtype=float)
    eps = 1e-7
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-x))


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(specificity),
        "mcc": float(matthews_corrcoef(y, pred)),
    }


def stable_physchem_probability(base_p, raw_delta, strength):
    return sigmoid(
        logit_from_prob(base_p)
        + float(strength) * np.tanh(raw_delta)
    )


def mean_sd_str(mean, sd):
    return f"{mean:.4f} ± {sd:.4f}"


def stability_str(delta):
    up = int((delta > 1e-12).sum())
    eq = int(np.isclose(delta, 0.0, atol=1e-12).sum())
    down = int((delta < -1e-12).sum())

    parts = []
    if up:
        parts.append(f"{up}↑")
    if eq:
        parts.append(f"{eq}=")
    if down:
        parts.append(f"{down}↓")

    return " / ".join(parts)


def main():
    args = parse_args()
    root = args.project_root.resolve()

    per_seed_rows = []

    for protocol in PROTOCOLS:
        reference_idx = None
        reference_y = None

        for seed in args.model_seeds:
            tag = (
                f"{protocol}"
                f"_split{args.split_seed}"
                f"_model{seed}"
            )

            path = (
                root
                / "outputs"
                / "training_v3"
                / "physchem_linear_residual"
                / tag
                / "validation_predictions.csv"
            )

            if not path.exists():
                raise FileNotFoundError(
                    f"Missing {path}\n"
                    f"Run Step 25A first."
                )

            df = pd.read_csv(path).sort_values(
                "training_row_index"
            ).reset_index(drop=True)

            required = [
                "training_row_index",
                "label",
                "base_probability",
                "raw_delta",
            ]
            missing = [c for c in required if c not in df.columns]
            if missing:
                raise ValueError(
                    f"{path} missing columns: {missing}"
                )

            idx = pd.to_numeric(
                df["training_row_index"],
                errors="raise",
            ).to_numpy(dtype=int)

            y = pd.to_numeric(
                df["label"],
                errors="raise",
            ).to_numpy(dtype=int)

            base_p = pd.to_numeric(
                df["base_probability"],
                errors="raise",
            ).to_numpy(dtype=float)

            raw_delta = pd.to_numeric(
                df["raw_delta"],
                errors="raise",
            ).to_numpy(dtype=float)

            phys_p = stable_physchem_probability(
                base_p,
                raw_delta,
                args.strength,
            )

            if reference_idx is None:
                reference_idx = idx
                reference_y = y
            else:
                if not np.array_equal(reference_idx, idx):
                    raise AssertionError(
                        f"{protocol}: validation rows differ across model seeds."
                    )
                if not np.array_equal(reference_y, y):
                    raise AssertionError(
                        f"{protocol}: labels differ across model seeds."
                    )

            bm = metrics(y, base_p)
            pm = metrics(y, phys_p)

            for metric in METRICS:
                per_seed_rows.append(
                    {
                        "protocol": protocol,
                        "model_seed": int(seed),
                        "metric": metric,
                        "D2Deep": bm[metric],
                        "BioD2Deep_PhysChem": pm[metric],
                        "delta": pm[metric] - bm[metric],
                    }
                )

    per_seed = pd.DataFrame(per_seed_rows)

    summary_rows = []

    for (protocol, metric), g in per_seed.groupby(
        ["protocol", "metric"],
        sort=False,
    ):
        b = g["D2Deep"].to_numpy(float)
        p = g["BioD2Deep_PhysChem"].to_numpy(float)
        d = g["delta"].to_numpy(float)

        summary_rows.append(
            {
                "protocol": protocol,
                "metric": metric,
                "D2Deep_mean": float(b.mean()),
                "D2Deep_sd": float(b.std(ddof=1)),
                "BioD2Deep_PhysChem_mean": float(p.mean()),
                "BioD2Deep_PhysChem_sd": float(p.std(ddof=1)),
                "mean_delta": float(d.mean()),
                "delta_sd": float(d.std(ddof=1)),
                "n_improved": int((d > 1e-12).sum()),
                "n_equal": int(np.isclose(d, 0, atol=1e-12).sum()),
                "n_worse": int((d < -1e-12).sum()),
                "seed_stability": stability_str(d),
            }
        )

    summary = pd.DataFrame(summary_rows)

    readable_rows = []

    for _, r in summary.iterrows():
        readable_rows.append(
            {
                "Protocol": r["protocol"],
                "Metric": r["metric"],
                "D2Deep": mean_sd_str(
                    r["D2Deep_mean"],
                    r["D2Deep_sd"],
                ),
                "BioD2Deep-PhysChem": mean_sd_str(
                    r["BioD2Deep_PhysChem_mean"],
                    r["BioD2Deep_PhysChem_sd"],
                ),
                "Mean Delta": f"{r['mean_delta']:+.4f}",
                "Seed stability": r["seed_stability"],
            }
        )

    readable = pd.DataFrame(readable_rows)

    outdir = (
        root
        / "outputs"
        / "final"
        / "three_protocol_stable_physchem"
        / (
            f"split{args.split_seed}"
            f"_strength{str(args.strength).replace('.', 'p')}"
        )
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    per_seed.to_csv(
        outdir / "three_protocol_per_seed.csv",
        index=False,
    )

    summary.to_csv(
        outdir / "three_protocol_summary.csv",
        index=False,
    )

    readable.to_csv(
        outdir / "three_protocol_readable.csv",
        index=False,
    )

    for protocol in PROTOCOLS:
        readable[
            readable["Protocol"] == protocol
        ].to_csv(
            outdir / f"{protocol}_table.csv",
            index=False,
        )

    print("=" * 130)
    print("STEP 25B — FINAL THREE-PROTOCOL STABLE PHYSCHEM SUMMARY")
    print("=" * 130)
    print(f"Split seed:                  {args.split_seed}")
    print(f"Model seeds:                 {args.model_seeds}")
    print(f"Frozen correction strength:  {args.strength}")
    print()

    for protocol in PROTOCOLS:
        print("-" * 130)
        print(protocol.upper())
        print(
            readable[
                readable["Protocol"] == protocol
            ].to_string(index=False)
        )

    print("-" * 130)
    print(f"Outputs: {outdir}")
    print()
    print("PLEASE SEND BACK THE THREE TABLES ABOVE.")
    print("Then make the final three-level publication figure.")
    print("=" * 130)


if __name__ == "__main__":
    main()
