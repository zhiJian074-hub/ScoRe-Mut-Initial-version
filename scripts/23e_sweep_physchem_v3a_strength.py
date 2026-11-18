#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 23E — PhysChem V3A correction-strength sweep.

Purpose
-------
Test whether the remaining five-gene AUROC/AUPRC drop is mainly caused by
the MAGNITUDE of the PhysChem correction rather than the PhysChem direction.

Important:
- No retraining.
- No threshold tuning.
- D2Deep checkpoint and PhysChem linear weights stay frozen.
- Only the bounded correction scale is varied.

We evaluate the same candidate strengths on:
  1) internal mutation-grouped validation
  2) five-gene downstream development benchmark

Default strengths:
  0.10, 0.20, 0.30, 0.40, 0.50

This is development-model selection. The five-gene set is therefore NOT an
untouched final test after this step.

Recommended decision rule:
Choose a strength only if it:
  - keeps internal AUROC/AUPRC above D2Deep,
  - improves five-gene F1 and MCC,
  - and minimizes / removes pooled AUROC loss.

Run
---
python scripts/23e_sweep_physchem_v3a_strength.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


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
    p.add_argument("--model-seed", type=int, default=42)
    p.add_argument(
        "--strengths",
        type=float,
        nargs="+",
        default=[0.10, 0.20, 0.30, 0.40, 0.50],
    )

    return p.parse_args()


def logit_from_prob(p):
    p = np.asarray(p, dtype=float)
    eps = 1e-7
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-x))


def compute_metrics(y_true, probs):
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    pred = (probs >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        pred,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    roc_auc = (
        float(roc_auc_score(y_true, probs))
        if len(np.unique(y_true)) == 2
        else None
    )

    pr_auc = (
        float(average_precision_score(y_true, probs))
        if (y_true == 1).sum() > 0
        else None
    )

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, pred)
        ),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(
            precision_score(y_true, pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, pred, zero_division=0)
        ),
        "specificity": (
            float(specificity)
            if np.isfinite(specificity)
            else None
        ),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def add_rows(
    rows,
    scope,
    strength,
    metrics,
    base_metrics,
):
    row = {
        "scope": scope,
        "strength": float(strength),
    }

    for metric in [
        "roc_auc",
        "pr_auc",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "precision",
        "recall",
        "specificity",
        "mcc",
    ]:
        row[metric] = metrics[metric]

        b = base_metrics[metric]

        if (
            metrics[metric] is not None
            and b is not None
        ):
            row[f"delta_{metric}"] = (
                metrics[metric] - b
            )
        else:
            row[f"delta_{metric}"] = np.nan

    row.update(
        {
            "tn": metrics["tn"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "tp": metrics["tp"],
        }
    )

    rows.append(row)


def main():
    args = parse_args()
    root = args.project_root.resolve()

    tag = (
        f"{args.protocol}"
        f"_split{args.split_seed}"
        f"_model{args.model_seed}"
    )

    v3_dir = (
        root
        / "outputs"
        / "training_v3"
        / "physchem_linear_residual"
        / tag
    )

    internal_pred_path = (
        v3_dir
        / "validation_predictions.csv"
    )

    downstream_dir = (
        root
        / "outputs"
        / "downstream"
        / "five_gene_clinvar"
        / "physchem_v3a"
        / tag
    )

    downstream_pred_path = (
        downstream_dir
        / "paired_predictions_all594.csv"
    )

    outdir = (
        root
        / "outputs"
        / "development"
        / "physchem_v3a_strength_sweep"
        / tag
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for p in [
        internal_pred_path,
        downstream_pred_path,
    ]:
        if not p.exists():
            raise FileNotFoundError(p)

    # -------------------------------------------------------------
    # Internal validation
    # -------------------------------------------------------------
    internal = pd.read_csv(
        internal_pred_path
    )

    required_internal = [
        "label",
        "base_probability",
        "raw_delta",
    ]

    missing = [
        c for c in required_internal
        if c not in internal.columns
    ]

    if missing:
        raise ValueError(
            f"Internal validation file missing: {missing}"
        )

    y_int = pd.to_numeric(
        internal["label"],
        errors="raise",
    ).to_numpy(dtype=int)

    base_prob_int = pd.to_numeric(
        internal["base_probability"],
        errors="raise",
    ).to_numpy(float)

    raw_delta_int = pd.to_numeric(
        internal["raw_delta"],
        errors="raise",
    ).to_numpy(float)

    base_logit_int = logit_from_prob(
        base_prob_int
    )

    base_int_metrics = compute_metrics(
        y_int,
        base_prob_int,
    )

    # -------------------------------------------------------------
    # Five-gene development benchmark
    # -------------------------------------------------------------
    external = pd.read_csv(
        downstream_pred_path
    )

    required_external = [
        "binary_label",
        "d2deep_probability",
        "delta_logit_physchem",
    ]

    missing = [
        c for c in required_external
        if c not in external.columns
    ]

    if missing:
        raise ValueError(
            f"Five-gene file missing: {missing}"
        )

    y_ext = pd.to_numeric(
        external["binary_label"],
        errors="raise",
    ).to_numpy(dtype=int)

    base_prob_ext = pd.to_numeric(
        external["d2deep_probability"],
        errors="raise",
    ).to_numpy(float)

    # Step23D stored delta at max_delta=0.5.
    # Recover tanh(raw_delta) directly:
    stored_delta = pd.to_numeric(
        external["delta_logit_physchem"],
        errors="raise",
    ).to_numpy(float)

    stored_max_delta = 0.5
    tanh_raw_ext = (
        stored_delta / stored_max_delta
    )

    tanh_raw_ext = np.clip(
        tanh_raw_ext,
        -1.0,
        1.0,
    )

    base_logit_ext = logit_from_prob(
        base_prob_ext
    )

    base_ext_metrics = compute_metrics(
        y_ext,
        base_prob_ext,
    )

    # -------------------------------------------------------------
    # Strength sweep
    # -------------------------------------------------------------
    rows = []
    gene_rows = []

    for strength in args.strengths:
        # Internal
        delta_int = (
            float(strength)
            * np.tanh(
                raw_delta_int
            )
        )

        prob_int = sigmoid(
            base_logit_int
            + delta_int
        )

        m_int = compute_metrics(
            y_int,
            prob_int,
        )

        add_rows(
            rows,
            "internal_validation",
            strength,
            m_int,
            base_int_metrics,
        )

        # Five-gene pooled
        delta_ext = (
            float(strength)
            * tanh_raw_ext
        )

        prob_ext = sigmoid(
            base_logit_ext
            + delta_ext
        )

        m_ext = compute_metrics(
            y_ext,
            prob_ext,
        )

        add_rows(
            rows,
            "five_gene_pooled",
            strength,
            m_ext,
            base_ext_metrics,
        )

        # Per-gene
        if "source_gene" in external.columns:
            for gene, g in external.groupby(
                "source_gene",
                sort=False,
            ):
                idx = g.index.to_numpy()

                b_gene = compute_metrics(
                    y_ext[idx],
                    base_prob_ext[idx],
                )

                v_gene = compute_metrics(
                    y_ext[idx],
                    prob_ext[idx],
                )

                row = {
                    "gene": gene,
                    "strength": float(strength),
                    "n": int(len(idx)),
                    "label0": int(
                        (y_ext[idx] == 0).sum()
                    ),
                    "label1": int(
                        (y_ext[idx] == 1).sum()
                    ),
                }

                for metric in [
                    "roc_auc",
                    "pr_auc",
                    "f1",
                    "mcc",
                    "recall",
                    "specificity",
                ]:
                    row[f"D2Deep_{metric}"] = (
                        b_gene[metric]
                    )
                    row[f"V3A_{metric}"] = (
                        v_gene[metric]
                    )

                    if (
                        b_gene[metric] is not None
                        and v_gene[metric] is not None
                    ):
                        row[f"delta_{metric}"] = (
                            v_gene[metric]
                            - b_gene[metric]
                        )
                    else:
                        row[f"delta_{metric}"] = np.nan

                gene_rows.append(row)

    result = pd.DataFrame(rows)
    gene_result = pd.DataFrame(gene_rows)

    result.to_csv(
        outdir
        / "strength_sweep_pooled.csv",
        index=False,
    )

    gene_result.to_csv(
        outdir
        / "strength_sweep_per_gene.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Compact candidate comparison
    # -------------------------------------------------------------
    display_cols = [
        "scope",
        "strength",
        "delta_roc_auc",
        "delta_pr_auc",
        "delta_f1",
        "delta_mcc",
        "delta_recall",
        "delta_specificity",
        "tn",
        "fp",
        "fn",
        "tp",
    ]

    compact = result[
        display_cols
    ].copy()

    compact.to_csv(
        outdir
        / "strength_sweep_compact.csv",
        index=False,
    )

    # Helpful, transparent flags. Do NOT auto-select a winner.
    pooled = result[
        result["scope"] == "five_gene_pooled"
    ].copy()

    internal_rows = result[
        result["scope"] == "internal_validation"
    ].copy()

    merged = pooled.merge(
        internal_rows,
        on="strength",
        suffixes=("_external", "_internal"),
    )

    merged[
        "internal_ranking_improves"
    ] = (
        (merged["delta_roc_auc_internal"] > 0)
        & (merged["delta_pr_auc_internal"] > 0)
    )

    merged[
        "external_threshold_metrics_improve"
    ] = (
        (merged["delta_f1_external"] > 0)
        & (merged["delta_mcc_external"] > 0)
    )

    merged[
        "external_auc_noninferior_within_0p001"
    ] = (
        merged["delta_roc_auc_external"]
        >= -0.001
    )

    merged.to_csv(
        outdir
        / "strength_candidate_flags.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Console
    # -------------------------------------------------------------
    print("=" * 132)
    print(
        "STEP 23E — PHYSCHEM V3A CORRECTION-STRENGTH SWEEP"
    )
    print("=" * 132)
    print(
        "No retraining. Frozen D2Deep and frozen PhysChem direction."
    )
    print(
        "Only max |delta logit| is varied."
    )
    print("-" * 132)

    print(
        "INTERNAL MUTATION-GROUPED VALIDATION"
    )
    print(
        result[
            result["scope"] == "internal_validation"
        ][
            [
                "strength",
                "roc_auc",
                "delta_roc_auc",
                "pr_auc",
                "delta_pr_auc",
                "f1",
                "delta_f1",
                "mcc",
                "delta_mcc",
            ]
        ].to_string(
            index=False
        )
    )

    print("-" * 132)
    print(
        "FIVE-GENE POOLED DEVELOPMENT BENCHMARK"
    )
    print(
        result[
            result["scope"] == "five_gene_pooled"
        ][
            [
                "strength",
                "roc_auc",
                "delta_roc_auc",
                "pr_auc",
                "delta_pr_auc",
                "f1",
                "delta_f1",
                "mcc",
                "delta_mcc",
                "recall",
                "delta_recall",
                "specificity",
                "delta_specificity",
            ]
        ].to_string(
            index=False
        )
    )

    print("-" * 132)
    print(
        "CANDIDATE FLAGS"
    )
    print(
        merged[
            [
                "strength",
                "internal_ranking_improves",
                "external_threshold_metrics_improve",
                "external_auc_noninferior_within_0p001",
            ]
        ].to_string(
            index=False
        )
    )

    print("-" * 132)
    print(f"Outputs: {outdir}")
    print("")
    print("PLEASE SEND BACK:")
    print("  1) INTERNAL MUTATION-GROUPED VALIDATION table")
    print("  2) FIVE-GENE POOLED DEVELOPMENT BENCHMARK table")
    print("  3) CANDIDATE FLAGS")
    print("")
    print(
        "Then we can choose a conservative correction strength "
        "before building the final table/figure."
    )
    print("=" * 132)


if __name__ == "__main__":
    main()
