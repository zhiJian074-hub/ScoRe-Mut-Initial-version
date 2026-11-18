#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 23F — Aggregate the FIXED Stable PhysChem V3 strength across model seeds.

The correction strength is frozen at 0.20 after Step 23E.
This script does NOT search or select a strength.

Expected seeds:
    42, 43, 44, 45, 46

For each seed, Step 23C / 23D / 23E should already have been run, with
Step 23E including:
    --strengths 0.2

Outputs:
    outputs/development/physchem_stable_v3_multiseed/
      split42_strength0p2/
        per_seed_pooled.csv
        multiseed_summary.csv
        per_gene_per_seed.csv
        per_gene_multiseed_summary.csv
        stable_v3_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = [
    "roc_auc",
    "pr_auc",
    "accuracy",
    "balanced_accuracy",
    "f1",
    "precision",
    "recall",
    "specificity",
    "mcc",
]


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
        type=int,
        nargs="+",
        default=[42, 43, 44, 45, 46],
    )
    p.add_argument("--strength", type=float, default=0.20)
    p.add_argument(
        "--protocol",
        default="mutation_grouped",
        choices=["row_stratified", "mutation_grouped", "canonical_grouped"],
    )
    return p.parse_args()


def fmt_strength(x: float):
    return str(x).replace(".", "p")


def main():
    args = parse_args()
    root = args.project_root.resolve()

    pooled_rows = []
    gene_tables = []

    for seed in args.model_seeds:
        tag = (
            f"{args.protocol}"
            f"_split{args.split_seed}"
            f"_model{seed}"
        )

        sweep_dir = (
            root
            / "outputs"
            / "development"
            / "physchem_v3a_strength_sweep"
            / tag
        )

        pooled_path = sweep_dir / "strength_sweep_pooled.csv"
        gene_path = sweep_dir / "strength_sweep_per_gene.csv"

        for p in [pooled_path, gene_path]:
            if not p.exists():
                raise FileNotFoundError(
                    f"Missing seed {seed} output: {p}\n"
                    f"Run Step 23E for model seed {seed} with --strengths {args.strength}"
                )

        pooled = pd.read_csv(pooled_path)

        chosen = pooled[
            np.isclose(
                pd.to_numeric(pooled["strength"], errors="raise"),
                args.strength,
                atol=1e-12,
            )
        ].copy()

        if set(chosen["scope"]) != {
            "internal_validation",
            "five_gene_pooled",
        }:
            raise ValueError(
                f"Seed {seed}: expected internal_validation and five_gene_pooled "
                f"rows at strength {args.strength}."
            )

        for _, r in chosen.iterrows():
            rec = {
                "model_seed": int(seed),
                "scope": str(r["scope"]),
                "strength": float(args.strength),
            }

            for m in METRICS:
                rec[m] = r.get(m, np.nan)
                rec[f"delta_{m}"] = r.get(f"delta_{m}", np.nan)

            for c in ["tn", "fp", "fn", "tp"]:
                rec[c] = r.get(c, np.nan)

            pooled_rows.append(rec)

        gene = pd.read_csv(gene_path)
        gene = gene[
            np.isclose(
                pd.to_numeric(gene["strength"], errors="raise"),
                args.strength,
                atol=1e-12,
            )
        ].copy()

        gene["model_seed"] = int(seed)
        gene_tables.append(gene)

    pooled_all = pd.DataFrame(pooled_rows)

    outdir = (
        root
        / "outputs"
        / "development"
        / "physchem_stable_v3_multiseed"
        / (
            f"split{args.split_seed}"
            f"_strength{fmt_strength(args.strength)}"
        )
    )
    outdir.mkdir(parents=True, exist_ok=True)

    pooled_all.to_csv(
        outdir / "per_seed_pooled.csv",
        index=False,
    )

    # ------------------------------------------------------------
    # Mean ± SD and win counts across seeds
    # ------------------------------------------------------------
    summary_rows = []

    for scope, g in pooled_all.groupby("scope", sort=False):
        for metric in METRICS:
            values = pd.to_numeric(g[metric], errors="coerce")
            deltas = pd.to_numeric(g[f"delta_{metric}"], errors="coerce")

            summary_rows.append(
                {
                    "scope": scope,
                    "metric": metric,
                    "n_seeds": int(values.notna().sum()),
                    "value_mean": float(values.mean()),
                    "value_sd": float(values.std(ddof=1)),
                    "delta_mean": float(deltas.mean()),
                    "delta_sd": float(deltas.std(ddof=1)),
                    "n_improved": int((deltas > 0).sum()),
                    "n_equal": int(np.isclose(deltas, 0, atol=1e-12).sum()),
                    "n_worse": int((deltas < 0).sum()),
                }
            )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        outdir / "multiseed_summary.csv",
        index=False,
    )

    # ------------------------------------------------------------
    # Per-gene multi-seed summary
    # ------------------------------------------------------------
    genes_all = pd.concat(gene_tables, ignore_index=True)
    genes_all.to_csv(
        outdir / "per_gene_per_seed.csv",
        index=False,
    )

    gene_summary_rows = []

    gene_metrics = [
        "roc_auc",
        "pr_auc",
        "f1",
        "mcc",
        "recall",
        "specificity",
    ]

    for gene, g in genes_all.groupby("gene", sort=False):
        for metric in gene_metrics:
            dcol = f"delta_{metric}"
            if dcol not in g.columns:
                continue

            deltas = pd.to_numeric(g[dcol], errors="coerce")
            vcol = f"V3A_{metric}"
            bcol = f"D2Deep_{metric}"

            v = pd.to_numeric(g[vcol], errors="coerce")
            b = pd.to_numeric(g[bcol], errors="coerce")

            gene_summary_rows.append(
                {
                    "gene": gene,
                    "metric": metric,
                    "n_seeds": int(deltas.notna().sum()),
                    "D2Deep_mean": float(b.mean()),
                    "StableV3_mean": float(v.mean()),
                    "StableV3_sd": float(v.std(ddof=1)),
                    "delta_mean": float(deltas.mean()),
                    "delta_sd": float(deltas.std(ddof=1)),
                    "n_improved": int((deltas > 0).sum()),
                    "n_equal": int(np.isclose(deltas, 0, atol=1e-12).sum()),
                    "n_worse": int((deltas < 0).sum()),
                }
            )

    gene_summary = pd.DataFrame(gene_summary_rows)
    gene_summary.to_csv(
        outdir / "per_gene_multiseed_summary.csv",
        index=False,
    )

    compact_metrics = ["roc_auc", "pr_auc", "f1", "mcc", "recall", "specificity"]

    compact = summary[
        summary["metric"].isin(compact_metrics)
    ].copy()

    compact.to_csv(
        outdir / "table_ready_multiseed_compact.csv",
        index=False,
    )

    summary_json = {
        "protocol": args.protocol,
        "split_seed": int(args.split_seed),
        "model_seeds": [int(s) for s in args.model_seeds],
        "frozen_strength": float(args.strength),
        "strength_selected_before_multiseed_aggregation": True,
        "five_gene_role": "downstream development benchmark",
        "pooled_summary": compact.to_dict(orient="records"),
        "per_gene_summary": gene_summary.to_dict(orient="records"),
    }

    (
        outdir / "stable_v3_summary.json"
    ).write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=" * 126)
    print("STEP 23F — STABLE PHYSCHEM V3 MULTI-SEED SUMMARY")
    print("=" * 126)
    print(f"Protocol:                     {args.protocol}")
    print(f"Split seed:                   {args.split_seed}")
    print(f"Model seeds:                  {args.model_seeds}")
    print(f"Frozen correction strength:   {args.strength}")
    print("-" * 126)

    for scope in ["internal_validation", "five_gene_pooled"]:
        print(scope.upper())
        view = compact[compact["scope"] == scope][
            [
                "metric",
                "value_mean",
                "value_sd",
                "delta_mean",
                "delta_sd",
                "n_improved",
                "n_equal",
                "n_worse",
            ]
        ]
        print(view.to_string(index=False))
        print("-" * 126)

    print("PER-GENE AUROC / F1 / MCC")
    gene_view = gene_summary[
        gene_summary["metric"].isin(["roc_auc", "f1", "mcc"])
    ][
        [
            "gene",
            "metric",
            "D2Deep_mean",
            "StableV3_mean",
            "StableV3_sd",
            "delta_mean",
            "n_improved",
            "n_equal",
            "n_worse",
        ]
    ]
    print(gene_view.to_string(index=False))
    print("-" * 126)
    print(f"Outputs: {outdir}")
    print("=" * 126)


if __name__ == "__main__":
    main()
