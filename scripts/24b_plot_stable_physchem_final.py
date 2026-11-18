#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 24B — Publication-ready Stable PhysChem V3 figures.

This script uses ONLY the frozen Stable PhysChem V3 final outputs.
It does not train, tune, recalibrate, or re-select any model.

Main figures produced
---------------------
1) internal_delta_ci
   Mean paired metric improvement with bootstrap 95% CI.

2) five_gene_delta_ci
   Mean paired metric improvement with bootstrap 95% CI.

3) five_gene_f1_dumbbell
   Per-gene D2Deep vs Stable PhysChem F1, mean ± SD across 5 seeds.

4) five_gene_mcc_dumbbell
   Per-gene D2Deep vs Stable PhysChem MCC, mean ± SD across 5 seeds.

5) physchem_coefficients_multiseed
   Stable V3 standardized linear PhysChem coefficients, mean ± SD
   across model seeds 42-46.

The old V2 / single-seed performance figures should not be used as the
primary final evidence. These figures are generated from the final Stable V3.

Run
---
python scripts/24b_plot_stable_physchem_final.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DISPLAY_METRICS = {
    "roc_auc": "AUROC",
    "pr_auc": "AUPRC",
    "f1": "F1",
    "recall": "Recall",
    "mcc": "MCC",
}

GENE_ORDER = ["AR", "BRAF", "CHEK2", "PTEN", "TP53"]

FEATURE_LABELS = {
    "WT_steric_parameter": "WT steric",
    "MUT_steric_parameter": "MUT steric",
    "DELTA_steric_parameter": "Δ steric",
    "WT_polarizability": "WT polarizability",
    "MUT_polarizability": "MUT polarizability",
    "DELTA_polarizability": "Δ polarizability",
    "WT_volume": "WT volume",
    "MUT_volume": "MUT volume",
    "DELTA_volume": "Δ volume",
    "WT_hydrophobicity": "WT hydrophobicity",
    "MUT_hydrophobicity": "MUT hydrophobicity",
    "DELTA_hydrophobicity": "Δ hydrophobicity",
    "WT_isoelectric_pt": "WT pI",
    "MUT_isoelectric_pt": "MUT pI",
    "DELTA_isoelectric_pt": "Δ pI",
}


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
    p.add_argument("--dpi", type=int, default=300)

    return p.parse_args()


def save_both(fig, outbase: Path, dpi: int):
    fig.tight_layout()
    fig.savefig(
        outbase.with_suffix(".png"),
        dpi=dpi,
        bbox_inches="tight",
    )
    fig.savefig(
        outbase.with_suffix(".pdf"),
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_delta_ci(
    table: pd.DataFrame,
    scope: str,
    title: str,
    outfile: Path,
    dpi: int,
):
    df = table[
        (table["scope"] == scope)
        & table["metric"].isin(DISPLAY_METRICS.keys())
    ].copy()

    order = list(DISPLAY_METRICS.keys())
    df["metric"] = pd.Categorical(
        df["metric"],
        categories=order,
        ordered=True,
    )
    df = df.sort_values("metric")

    y = np.arange(len(df))
    x = df["delta_mean"].to_numpy(float)
    low = df["ci95_low"].to_numpy(float)
    high = df["ci95_high"].to_numpy(float)

    xerr = np.vstack(
        [
            x - low,
            high - x,
        ]
    )

    fig, ax = plt.subplots(figsize=(6.6, 4.4))

    ax.errorbar(
        x,
        y,
        xerr=xerr,
        fmt="o",
        capsize=3,
        linewidth=1.1,
        markersize=5,
    )

    ax.axvline(
        0.0,
        linewidth=0.9,
        linestyle="--",
    )

    ax.set_yticks(y)
    ax.set_yticklabels(
        [DISPLAY_METRICS[str(m)] for m in df["metric"]]
    )
    ax.set_xlabel("Mean paired improvement (Stable PhysChem − D2Deep)")
    ax.set_title(title)
    ax.invert_yaxis()

    for yi, mean, lo, hi in zip(y, x, low, high):
        ax.text(
            hi + 0.0005,
            yi,
            f"{mean:+.4f}",
            va="center",
            fontsize=8,
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_both(fig, outfile, dpi)


def plot_gene_dumbbell(
    per_gene: pd.DataFrame,
    metric: str,
    title: str,
    outfile: Path,
    dpi: int,
):
    df = per_gene[
        per_gene["metric"] == metric
    ].copy()

    df["gene"] = pd.Categorical(
        df["gene"],
        categories=GENE_ORDER,
        ordered=True,
    )
    df = df.sort_values("gene")

    y = np.arange(len(df))

    base = df["D2Deep_mean"].to_numpy(float)
    base_sd = df["D2Deep_sd"].to_numpy(float)

    phys = df["StablePhysChem_mean"].to_numpy(float)
    phys_sd = df["StablePhysChem_sd"].to_numpy(float)

    fig, ax = plt.subplots(figsize=(7.0, 4.6))

    for yi, b, p in zip(y, base, phys):
        ax.plot(
            [b, p],
            [yi, yi],
            linewidth=1.1,
        )

    ax.errorbar(
        base,
        y,
        xerr=base_sd,
        fmt="o",
        capsize=2.5,
        label="D2Deep",
        markersize=5,
    )

    ax.errorbar(
        phys,
        y,
        xerr=phys_sd,
        fmt="s",
        capsize=2.5,
        label="D2Deep + Stable PhysChem",
        markersize=5,
    )

    labels = []
    for _, r in df.iterrows():
        labels.append(
            f"{r['gene']} (n={int(r['n'])})"
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.set_xlabel(DISPLAY_METRICS.get(metric, metric.upper()))
    ax.set_title(title)
    ax.legend(
        frameon=False,
        loc="best",
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_both(fig, outfile, dpi)


def aggregate_coefficients(
    root: Path,
    split_seed: int,
    model_seeds,
):
    all_rows = []

    for seed in model_seeds:
        tag = (
            f"mutation_grouped"
            f"_split{split_seed}"
            f"_model{seed}"
        )

        path = (
            root
            / "outputs"
            / "training_v3"
            / "physchem_linear_residual"
            / tag
            / "physchem_coefficients.csv"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path).copy()
        df["model_seed"] = seed
        all_rows.append(df)

    all_df = pd.concat(
        all_rows,
        ignore_index=True,
    )

    summary = (
        all_df.groupby("feature", as_index=False)
        .agg(
            weight_mean=("standardized_linear_weight", "mean"),
            weight_sd=("standardized_linear_weight", "std"),
        )
    )

    summary["abs_weight_mean"] = summary["weight_mean"].abs()
    summary = summary.sort_values(
        "abs_weight_mean",
        ascending=True,
    ).reset_index(drop=True)

    return all_df, summary


def plot_coefficients(
    summary: pd.DataFrame,
    outfile: Path,
    dpi: int,
):
    y = np.arange(len(summary))

    mean = summary["weight_mean"].to_numpy(float)
    sd = summary["weight_sd"].to_numpy(float)

    labels = [
        FEATURE_LABELS.get(f, f)
        for f in summary["feature"]
    ]

    fig, ax = plt.subplots(figsize=(7.0, 6.6))

    ax.barh(
        y,
        mean,
        xerr=sd,
        capsize=2.5,
    )

    ax.axvline(
        0.0,
        linewidth=0.9,
        linestyle="--",
    )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)

    ax.set_xlabel(
        "Standardized PhysChem coefficient (mean ± SD across 5 seeds)"
    )
    ax.set_title(
        "Stable PhysChem V3 feature coefficients"
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_both(fig, outfile, dpi)


def main():
    args = parse_args()
    root = args.project_root.resolve()

    strength_tag = str(args.strength).replace(".", "p")

    final_dir = (
        root
        / "outputs"
        / "final"
        / "physchem_stable_v3"
        / f"split{args.split_seed}_strength{strength_tag}"
    )

    pooled_path = final_dir / "final_pooled_table.csv"
    gene_path = final_dir / "final_per_gene_table.csv"

    for p in [pooled_path, gene_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    pooled = pd.read_csv(pooled_path)
    per_gene = pd.read_csv(gene_path)

    figdir = final_dir / "figures"
    figdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    source_dir = final_dir / "figure_source_data"
    source_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------
    # 1. Internal delta CI
    # -------------------------------------------------------------
    plot_delta_ci(
        pooled,
        "Internal mutation-grouped validation",
        "Internal validation: Stable PhysChem effect",
        figdir / "Fig_PhysChem_Internal_DeltaCI",
        args.dpi,
    )

    # -------------------------------------------------------------
    # 2. Five-gene delta CI
    # -------------------------------------------------------------
    plot_delta_ci(
        pooled,
        "Five-gene downstream development",
        "Five-gene downstream: Stable PhysChem effect",
        figdir / "Fig_PhysChem_FiveGene_DeltaCI",
        args.dpi,
    )

    # -------------------------------------------------------------
    # 3. Per-gene F1
    # -------------------------------------------------------------
    plot_gene_dumbbell(
        per_gene,
        "f1",
        "Five-gene downstream F1",
        figdir / "Fig_PhysChem_PerGene_F1",
        args.dpi,
    )

    # -------------------------------------------------------------
    # 4. Per-gene MCC
    # -------------------------------------------------------------
    plot_gene_dumbbell(
        per_gene,
        "mcc",
        "Five-gene downstream MCC",
        figdir / "Fig_PhysChem_PerGene_MCC",
        args.dpi,
    )

    # -------------------------------------------------------------
    # 5. Final Stable V3 coefficients
    # -------------------------------------------------------------
    coef_all, coef_summary = aggregate_coefficients(
        root,
        args.split_seed,
        args.model_seeds,
    )

    coef_all.to_csv(
        source_dir / "physchem_coefficients_all_seeds.csv",
        index=False,
    )

    coef_summary.to_csv(
        source_dir / "physchem_coefficients_multiseed_summary.csv",
        index=False,
    )

    plot_coefficients(
        coef_summary,
        figdir / "Fig_PhysChem_Coefficients",
        args.dpi,
    )

    pooled.to_csv(
        source_dir / "pooled_final_source.csv",
        index=False,
    )

    per_gene.to_csv(
        source_dir / "per_gene_final_source.csv",
        index=False,
    )

    print("=" * 112)
    print("STEP 24B — FINAL STABLE PHYSCHEM V3 FIGURES")
    print("=" * 112)
    print("Generated:")
    print("  Fig_PhysChem_Internal_DeltaCI.png/.pdf")
    print("  Fig_PhysChem_FiveGene_DeltaCI.png/.pdf")
    print("  Fig_PhysChem_PerGene_F1.png/.pdf")
    print("  Fig_PhysChem_PerGene_MCC.png/.pdf")
    print("  Fig_PhysChem_Coefficients.png/.pdf")
    print("-" * 112)
    print(f"Figures:      {figdir}")
    print(f"Source data:  {source_dir}")
    print("=" * 112)


if __name__ == "__main__":
    main()
