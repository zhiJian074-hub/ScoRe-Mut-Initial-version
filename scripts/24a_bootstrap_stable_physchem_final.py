#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 24A — Final Stable PhysChem V3 statistics and table preparation.

Frozen method
-------------
Stable PhysChem V3:
    final_logit = D2Deep_logit + 0.2 * tanh(w^T x_phys + b)

The correction strength 0.2 is fixed before this step.

This script:
1) reconstructs Stable PhysChem V3 predictions for seeds 42-46;
2) summarizes D2Deep and Stable PhysChem V3 as mean ± SD across model seeds;
3) computes paired bootstrap 95% CIs for the MEAN metric difference across seeds;
4) prepares publication-ready pooled and per-gene CSV tables.

No model training, threshold tuning, calibration, or strength search is performed.

Bootstrap design
----------------
For each bootstrap replicate:
- resample mutation rows with replacement;
- use the SAME sampled row indices for D2Deep and Stable PhysChem;
- compute each seed's metric difference;
- average that difference across seeds.

This preserves the paired comparison and separates sample uncertainty from
model-seed variation (reported separately as mean ± SD).

Run
---
python scripts/24a_bootstrap_stable_physchem_final.py

Outputs
-------
outputs/final/physchem_stable_v3/
split42_strength0p2/

    final_pooled_table.csv
    final_per_gene_table.csv
    bootstrap_delta_ci.csv
    final_table_readable.csv
    final_summary.json
"""

from __future__ import annotations

import argparse
import json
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
    p.add_argument(
        "--protocol",
        default="mutation_grouped",
        choices=["row_stratified", "mutation_grouped", "canonical_grouped"],
    )
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument(
        "--model-seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44, 45, 46],
    )
    p.add_argument("--strength", type=float, default=0.20)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=20260821)
    return p.parse_args()


def logit_from_prob(p):
    p = np.asarray(p, dtype=float)
    eps = 1e-7
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-x))


def compute_metric(y, p, metric):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= THRESHOLD).astype(int)

    if metric == "roc_auc":
        if len(np.unique(y)) < 2:
            return np.nan
        return float(roc_auc_score(y, p))

    if metric == "pr_auc":
        if (y == 1).sum() == 0:
            return np.nan
        return float(average_precision_score(y, p))

    if metric == "f1":
        return float(f1_score(y, pred, zero_division=0))

    if metric == "recall":
        return float(recall_score(y, pred, zero_division=0))

    if metric == "specificity":
        tn, fp, _, _ = confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel()
        return float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan

    if metric == "mcc":
        return float(matthews_corrcoef(y, pred))

    raise KeyError(metric)


def reconstruct_internal(root, tag, strength):
    path = (
        root
        / "outputs"
        / "training_v3"
        / "physchem_linear_residual"
        / tag
        / "validation_predictions.csv"
    )
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path).sort_values(
        "training_row_index"
    ).reset_index(drop=True)

    y = pd.to_numeric(df["label"], errors="raise").to_numpy(int)
    base_p = pd.to_numeric(
        df["base_probability"], errors="raise"
    ).to_numpy(float)
    raw_delta = pd.to_numeric(
        df["raw_delta"], errors="raise"
    ).to_numpy(float)

    final_p = sigmoid(
        logit_from_prob(base_p)
        + float(strength) * np.tanh(raw_delta)
    )

    ids = pd.to_numeric(
        df["training_row_index"], errors="raise"
    ).to_numpy(int)

    return ids, y, base_p, final_p


def reconstruct_external(root, tag, strength):
    path = (
        root
        / "outputs"
        / "downstream"
        / "five_gene_clinvar"
        / "physchem_v3a"
        / tag
        / "paired_predictions_all594.csv"
    )
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path).reset_index(drop=True)

    y = pd.to_numeric(
        df["binary_label"], errors="raise"
    ).to_numpy(int)

    base_p = pd.to_numeric(
        df["d2deep_probability"], errors="raise"
    ).to_numpy(float)

    # Step23D stored delta_logit at max_delta = 0.5.
    delta_at_05 = pd.to_numeric(
        df["delta_logit_physchem"], errors="raise"
    ).to_numpy(float)

    tanh_raw = np.clip(
        delta_at_05 / 0.5,
        -1.0,
        1.0,
    )

    final_p = sigmoid(
        logit_from_prob(base_p)
        + float(strength) * tanh_raw
    )

    keys = df["mutation_key"].astype(str).to_numpy()
    genes = df["source_gene"].astype(str).to_numpy()

    return keys, genes, y, base_p, final_p


def summarize_across_seeds(scope, seed_records):
    rows = []

    for metric in METRICS:
        base_vals = []
        phys_vals = []

        for rec in seed_records:
            y = rec["y"]
            base_vals.append(
                compute_metric(y, rec["base_p"], metric)
            )
            phys_vals.append(
                compute_metric(y, rec["phys_p"], metric)
            )

        base_vals = np.asarray(base_vals, dtype=float)
        phys_vals = np.asarray(phys_vals, dtype=float)
        delta = phys_vals - base_vals

        rows.append(
            {
                "scope": scope,
                "metric": metric,
                "D2Deep_mean": float(np.nanmean(base_vals)),
                "D2Deep_sd": float(np.nanstd(base_vals, ddof=1)),
                "StablePhysChem_mean": float(np.nanmean(phys_vals)),
                "StablePhysChem_sd": float(np.nanstd(phys_vals, ddof=1)),
                "delta_mean": float(np.nanmean(delta)),
                "delta_sd": float(np.nanstd(delta, ddof=1)),
                "n_improved": int(np.nansum(delta > 0)),
                "n_equal": int(np.nansum(np.isclose(delta, 0, atol=1e-12))),
                "n_worse": int(np.nansum(delta < 0)),
            }
        )

    return pd.DataFrame(rows)


def paired_bootstrap_mean_delta(
    y,
    base_matrix,
    phys_matrix,
    metric,
    n_boot,
    rng,
):
    """
    y:            (N,)
    base_matrix:  (S, N)
    phys_matrix:  (S, N)
    """
    n = len(y)
    deltas = []

    for _ in range(n_boot):
        idx = rng.integers(
            0, n, size=n, endpoint=False
        )

        seed_deltas = []

        for s in range(base_matrix.shape[0]):
            b = compute_metric(
                y[idx],
                base_matrix[s, idx],
                metric,
            )
            p = compute_metric(
                y[idx],
                phys_matrix[s, idx],
                metric,
            )

            if np.isfinite(b) and np.isfinite(p):
                seed_deltas.append(p - b)

        if seed_deltas:
            deltas.append(float(np.mean(seed_deltas)))

    arr = np.asarray(deltas, dtype=float)

    return {
        "bootstrap_replicates_valid": int(len(arr)),
        "delta_bootstrap_mean": float(np.mean(arr)),
        "ci95_low": float(np.quantile(arr, 0.025)),
        "ci95_high": float(np.quantile(arr, 0.975)),
        "prob_delta_gt0": float(np.mean(arr > 0)),
    }


def fmt_mean_sd(mean, sd):
    return f"{mean:.4f} ± {sd:.4f}"


def main():
    args = parse_args()
    root = args.project_root.resolve()

    internal_records = []
    external_records = []

    ref_internal_ids = None
    ref_internal_y = None
    ref_external_keys = None
    ref_external_genes = None
    ref_external_y = None

    for seed in args.model_seeds:
        tag = (
            f"{args.protocol}"
            f"_split{args.split_seed}"
            f"_model{seed}"
        )

        ids, y_i, b_i, p_i = reconstruct_internal(
            root, tag, args.strength
        )

        keys, genes, y_e, b_e, p_e = reconstruct_external(
            root, tag, args.strength
        )

        if ref_internal_ids is None:
            ref_internal_ids = ids
            ref_internal_y = y_i
        else:
            if not np.array_equal(ref_internal_ids, ids):
                raise AssertionError(
                    f"Internal row order mismatch at seed {seed}"
                )
            if not np.array_equal(ref_internal_y, y_i):
                raise AssertionError(
                    f"Internal labels mismatch at seed {seed}"
                )

        if ref_external_keys is None:
            ref_external_keys = keys
            ref_external_genes = genes
            ref_external_y = y_e
        else:
            if not np.array_equal(ref_external_keys, keys):
                raise AssertionError(
                    f"External mutation order mismatch at seed {seed}"
                )
            if not np.array_equal(ref_external_genes, genes):
                raise AssertionError(
                    f"External gene order mismatch at seed {seed}"
                )
            if not np.array_equal(ref_external_y, y_e):
                raise AssertionError(
                    f"External labels mismatch at seed {seed}"
                )

        internal_records.append(
            {
                "seed": seed,
                "y": y_i,
                "base_p": b_i,
                "phys_p": p_i,
            }
        )

        external_records.append(
            {
                "seed": seed,
                "y": y_e,
                "base_p": b_e,
                "phys_p": p_e,
            }
        )

    # ------------------------------------------------------------
    # Mean ± SD
    # ------------------------------------------------------------
    internal_summary = summarize_across_seeds(
        "Internal mutation-grouped validation",
        internal_records,
    )

    external_summary = summarize_across_seeds(
        "Five-gene downstream development",
        external_records,
    )

    pooled = pd.concat(
        [internal_summary, external_summary],
        ignore_index=True,
    )

    # ------------------------------------------------------------
    # Paired bootstrap CI for mean delta
    # ------------------------------------------------------------
    rng = np.random.default_rng(
        args.bootstrap_seed
    )

    bootstrap_rows = []

    for scope, y, records in [
        (
            "Internal mutation-grouped validation",
            ref_internal_y,
            internal_records,
        ),
        (
            "Five-gene downstream development",
            ref_external_y,
            external_records,
        ),
    ]:
        base_matrix = np.vstack(
            [r["base_p"] for r in records]
        )
        phys_matrix = np.vstack(
            [r["phys_p"] for r in records]
        )

        for metric in METRICS:
            stats = paired_bootstrap_mean_delta(
                y,
                base_matrix,
                phys_matrix,
                metric,
                args.bootstrap,
                rng,
            )

            bootstrap_rows.append(
                {
                    "scope": scope,
                    "metric": metric,
                    **stats,
                }
            )

    bootstrap_df = pd.DataFrame(
        bootstrap_rows
    )

    final_pooled = pooled.merge(
        bootstrap_df[
            [
                "scope",
                "metric",
                "ci95_low",
                "ci95_high",
                "prob_delta_gt0",
            ]
        ],
        on=["scope", "metric"],
        how="left",
        validate="one_to_one",
    )

    # ------------------------------------------------------------
    # Per-gene table across seeds
    # ------------------------------------------------------------
    per_gene_rows = []

    for gene in pd.unique(ref_external_genes):
        mask = ref_external_genes == gene
        y_gene = ref_external_y[mask]

        for metric in ["roc_auc", "f1", "mcc"]:
            bvals = []
            pvals = []

            for rec in external_records:
                bvals.append(
                    compute_metric(
                        y_gene,
                        rec["base_p"][mask],
                        metric,
                    )
                )
                pvals.append(
                    compute_metric(
                        y_gene,
                        rec["phys_p"][mask],
                        metric,
                    )
                )

            bvals = np.asarray(bvals, dtype=float)
            pvals = np.asarray(pvals, dtype=float)
            delta = pvals - bvals

            per_gene_rows.append(
                {
                    "gene": gene,
                    "n": int(mask.sum()),
                    "label0": int((y_gene == 0).sum()),
                    "label1": int((y_gene == 1).sum()),
                    "metric": metric,
                    "D2Deep_mean": float(np.nanmean(bvals)),
                    "D2Deep_sd": float(np.nanstd(bvals, ddof=1)),
                    "StablePhysChem_mean": float(np.nanmean(pvals)),
                    "StablePhysChem_sd": float(np.nanstd(pvals, ddof=1)),
                    "delta_mean": float(np.nanmean(delta)),
                    "delta_sd": float(np.nanstd(delta, ddof=1)),
                    "n_improved": int(np.nansum(delta > 0)),
                    "n_equal": int(
                        np.nansum(np.isclose(delta, 0, atol=1e-12))
                    ),
                    "n_worse": int(np.nansum(delta < 0)),
                }
            )

    per_gene = pd.DataFrame(
        per_gene_rows
    )

    # ------------------------------------------------------------
    # Human-readable final table
    # ------------------------------------------------------------
    readable_rows = []

    display_metrics = [
        "roc_auc",
        "pr_auc",
        "f1",
        "recall",
        "mcc",
    ]

    for _, r in final_pooled[
        final_pooled["metric"].isin(display_metrics)
    ].iterrows():
        readable_rows.append(
            {
                "Dataset": r["scope"],
                "Metric": r["metric"],
                "D2Deep": fmt_mean_sd(
                    r["D2Deep_mean"],
                    r["D2Deep_sd"],
                ),
                "D2Deep + Stable PhysChem": fmt_mean_sd(
                    r["StablePhysChem_mean"],
                    r["StablePhysChem_sd"],
                ),
                "Mean Delta": f"{r['delta_mean']:+.4f}",
                "95% CI of Delta": (
                    f"[{r['ci95_low']:+.4f}, "
                    f"{r['ci95_high']:+.4f}]"
                ),
                "Seeds improved": (
                    f"{int(r['n_improved'])}/"
                    f"{len(args.model_seeds)}"
                ),
            }
        )

    readable = pd.DataFrame(
        readable_rows
    )

    # ------------------------------------------------------------
    # Save
    # ------------------------------------------------------------
    outdir = (
        root
        / "outputs"
        / "final"
        / "physchem_stable_v3"
        / (
            f"split{args.split_seed}"
            f"_strength{str(args.strength).replace('.', 'p')}"
        )
    )
    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    final_pooled.to_csv(
        outdir / "final_pooled_table.csv",
        index=False,
    )

    per_gene.to_csv(
        outdir / "final_per_gene_table.csv",
        index=False,
    )

    bootstrap_df.to_csv(
        outdir / "bootstrap_delta_ci.csv",
        index=False,
    )

    readable.to_csv(
        outdir / "final_table_readable.csv",
        index=False,
    )

    summary = {
        "method": "Stable PhysChem V3",
        "formula": (
            "final_logit = D2Deep_logit "
            "+ 0.2 * tanh(w^T x_phys + b)"
        ),
        "physchem_dim": 15,
        "trainable_physchem_parameters": 16,
        "protocol": args.protocol,
        "split_seed": int(args.split_seed),
        "model_seeds": [int(x) for x in args.model_seeds],
        "strength": float(args.strength),
        "bootstrap_replicates": int(args.bootstrap),
        "final_pooled_table": final_pooled.to_dict(
            orient="records"
        ),
        "final_per_gene_table": per_gene.to_dict(
            orient="records"
        ),
    }

    (
        outdir / "final_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------
    # Console
    # ------------------------------------------------------------
    print("=" * 130)
    print("STEP 24A — FINAL STABLE PHYSCHEM V3 RESULTS")
    print("=" * 130)
    print(
        readable.to_string(index=False)
    )
    print("-" * 130)
    print("PER-GENE AUROC / F1 / MCC")
    print(
        per_gene[
            [
                "gene",
                "metric",
                "D2Deep_mean",
                "StablePhysChem_mean",
                "delta_mean",
                "n_improved",
                "n_equal",
                "n_worse",
            ]
        ].to_string(index=False)
    )
    print("-" * 130)
    print(f"Outputs: {outdir}")
    print("=" * 130)


if __name__ == "__main__":
    main()
