#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 23B — PhysChem domain-shift audit.

Goal
----
Diagnose WHY the compact 15D physicochemical descriptor improves D2Deep
under internal validation but does not transfer cleanly to the five-gene
ClinVar external benchmark.

This is a diagnostic-only step:
- NO training
- NO checkpoint selection
- NO threshold tuning
- NO external calibration

We compare:

    D2Deep eligible training pool (6608 mutations)
                        vs
    Five-gene ClinVar external set (594 mutations)

Important methodological detail
-------------------------------
For empirical frequency/distribution comparisons, we use the full 6608-row
eligible D2Deep source/training pool.

For OOD z-scores, we use the EXACT scaler fitted on the mutation-grouped
training split in Step 17B. Therefore the z-score diagnostics are directly
anchored to the representation actually seen by the frozen PhysChem model.

We additionally compare class-conditional distributions:
    label=0 training vs label=0 external
    label=1 training vs label=1 external

This helps distinguish:
    label/prevalence shift
from
    physicochemical covariate/conditional shift.

Inputs
------
data/processed/training/d2deep_training_pool_2200.csv
data/interim/physicochemical/training_physicochemical_v2.csv

outputs/training_v2/physchem_gated/
mutation_grouped_split42_model42/
physicochemical_scaler.json

outputs/external/five_gene_clinvar/physchem_gated/
mutation_grouped_split42_model42/
external_physchem_15d_raw_and_z.csv

outputs/external/five_gene_clinvar/physchem_gated/
mutation_grouped_split42_model42/
paired_original_vs_physchem.csv

Outputs
-------
outputs/diagnostics/physchem_domain_shift/
mutation_grouped_split42_model42/

    feature_shift_pooled.csv
    feature_shift_label0.csv
    feature_shift_label1.csv
    amino_acid_distribution_shift.csv
    substitution_pair_shift.csv
    external_row_ood_scores.csv
    external_gene_ood_summary.csv
    transition_ood_summary.csv
    physchem_domain_shift_summary.json

Run
---
python scripts/23b_audit_physchem_domain_shift.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance


DEFAULT_PHYS_COLUMNS = [
    "WT_steric_parameter",
    "MUT_steric_parameter",
    "DELTA_steric_parameter",
    "WT_polarizability",
    "MUT_polarizability",
    "DELTA_polarizability",
    "WT_volume",
    "MUT_volume",
    "DELTA_volume",
    "WT_hydrophobicity",
    "MUT_hydrophobicity",
    "DELTA_hydrophobicity",
    "WT_isoelectric_pt",
    "MUT_isoelectric_pt",
    "DELTA_isoelectric_pt",
]

AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")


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

    return p.parse_args()


def safe_numeric(df: pd.DataFrame, cols):
    out = df.copy()
    for c in cols:
        out[c] = pd.to_numeric(out[c], errors="raise")
    return out


def load_training_physchem(
    train_pool_path: Path,
    phys_path: Path,
    phys_cols,
) -> pd.DataFrame:
    train = pd.read_csv(train_pool_path)

    # If Step 06 preserved the 15 features already, use them directly.
    if all(c in train.columns for c in phys_cols):
        return train

    phys = pd.read_csv(phys_path)

    if not all(c in phys.columns for c in phys_cols):
        missing = [c for c in phys_cols if c not in phys.columns]
        raise ValueError(
            "Training physicochemical table is missing columns: "
            f"{missing}"
        )

    # Row identity is the safest merge because duplicate mutation keys exist.
    if (
        "d2deep_row_id" in train.columns
        and "d2deep_row_id" in phys.columns
    ):
        keep = ["d2deep_row_id"] + list(phys_cols)
        merged = train.merge(
            phys[keep],
            on="d2deep_row_id",
            how="left",
            validate="one_to_one",
        )
    else:
        raise ValueError(
            "Training pool does not already contain PhysChem columns and "
            "d2deep_row_id is unavailable for a safe row-level merge."
        )

    if merged[list(phys_cols)].isna().any().any():
        nbad = int(merged[list(phys_cols)].isna().any(axis=1).sum())
        raise ValueError(
            f"{nbad} training rows have missing PhysChem after merge."
        )

    return merged


def z_transform(x: np.ndarray, mean: np.ndarray, scale: np.ndarray):
    scale_safe = scale.copy()
    scale_safe[np.abs(scale_safe) < 1e-12] = 1.0
    return (x - mean) / scale_safe


def feature_shift_table(
    train_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    phys_cols,
    mean,
    scale,
    scope: str,
):
    rows = []

    for j, c in enumerate(phys_cols):
        tr = pd.to_numeric(train_df[c], errors="coerce").dropna().to_numpy(float)
        ex = pd.to_numeric(ext_df[c], errors="coerce").dropna().to_numpy(float)

        if len(tr) == 0 or len(ex) == 0:
            continue

        tr_z = (tr - mean[j]) / (scale[j] if abs(scale[j]) >= 1e-12 else 1.0)
        ex_z = (ex - mean[j]) / (scale[j] if abs(scale[j]) >= 1e-12 else 1.0)

        tr_std = float(np.std(tr, ddof=1)) if len(tr) > 1 else np.nan

        standardized_mean_difference = (
            float((np.mean(ex) - np.mean(tr)) / tr_std)
            if np.isfinite(tr_std) and tr_std > 1e-12
            else np.nan
        )

        ks = ks_2samp(tr, ex, alternative="two-sided", method="auto")

        rows.append(
            {
                "scope": scope,
                "feature": c,
                "n_train": int(len(tr)),
                "n_external": int(len(ex)),
                "train_mean": float(np.mean(tr)),
                "train_std": float(np.std(tr, ddof=1)) if len(tr) > 1 else np.nan,
                "external_mean": float(np.mean(ex)),
                "external_std": float(np.std(ex, ddof=1)) if len(ex) > 1 else np.nan,
                "standardized_mean_difference": standardized_mean_difference,
                "ks_statistic": float(ks.statistic),
                "ks_pvalue": float(ks.pvalue),
                "wasserstein_raw": float(wasserstein_distance(tr, ex)),
                "wasserstein_training_scaler_units": float(
                    wasserstein_distance(tr_z, ex_z)
                ),
                "train_abs_z_gt2_fraction": float(np.mean(np.abs(tr_z) > 2)),
                "external_abs_z_gt2_fraction": float(np.mean(np.abs(ex_z) > 2)),
                "train_abs_z_gt3_fraction": float(np.mean(np.abs(tr_z) > 3)),
                "external_abs_z_gt3_fraction": float(np.mean(np.abs(ex_z) > 3)),
                "external_max_abs_z": float(np.max(np.abs(ex_z))),
            }
        )

    out = pd.DataFrame(rows)

    if len(out):
        out["abs_standardized_mean_difference"] = (
            out["standardized_mean_difference"].abs()
        )
        out = out.sort_values(
            ["ks_statistic", "abs_standardized_mean_difference"],
            ascending=[False, False],
        ).reset_index(drop=True)

    return out


def categorical_distribution_metrics(train_values, ext_values, categories=None):
    tr = pd.Series(train_values).astype(str)
    ex = pd.Series(ext_values).astype(str)

    if categories is None:
        categories = sorted(set(tr) | set(ex))

    tr_counts = tr.value_counts()
    ex_counts = ex.value_counts()

    p = np.asarray([tr_counts.get(k, 0) for k in categories], dtype=float)
    q = np.asarray([ex_counts.get(k, 0) for k in categories], dtype=float)

    p = p / p.sum()
    q = q / q.sum()

    tv = 0.5 * np.abs(p - q).sum()
    js = float(jensenshannon(p, q, base=2.0) ** 2)

    return {
        "total_variation_distance": float(tv),
        "jensen_shannon_divergence_bits": js,
        "categories": categories,
        "train_prob": p,
        "external_prob": q,
    }


def aa_shift_rows(train_df, ext_df, column, scope):
    metrics = categorical_distribution_metrics(
        train_df[column],
        ext_df[column],
        categories=AA_ORDER,
    )

    rows = []
    for aa, p, q in zip(
        metrics["categories"],
        metrics["train_prob"],
        metrics["external_prob"],
    ):
        rows.append(
            {
                "scope": scope,
                "field": column,
                "category": aa,
                "train_fraction": float(p),
                "external_fraction": float(q),
                "delta_external_minus_train": float(q - p),
                "total_variation_distance": metrics["total_variation_distance"],
                "jensen_shannon_divergence_bits": metrics[
                    "jensen_shannon_divergence_bits"
                ],
            }
        )
    return rows


def substitution_shift(train_df, ext_df, scope):
    train_pair = (
        train_df["AA_orig"].astype(str).str.upper()
        + ">"
        + train_df["AA_targ"].astype(str).str.upper()
    )
    ext_pair = (
        ext_df["AA_orig"].astype(str).str.upper()
        + ">"
        + ext_df["AA_targ"].astype(str).str.upper()
    )

    categories = sorted(set(train_pair) | set(ext_pair))
    metrics = categorical_distribution_metrics(
        train_pair,
        ext_pair,
        categories=categories,
    )

    train_set = set(train_pair)
    unseen_mask = ~ext_pair.isin(train_set)

    train_counts = train_pair.value_counts()
    ext_counts = ext_pair.value_counts()

    rows = []
    for cat, p, q in zip(
        metrics["categories"],
        metrics["train_prob"],
        metrics["external_prob"],
    ):
        rows.append(
            {
                "scope": scope,
                "substitution": cat,
                "train_count": int(train_counts.get(cat, 0)),
                "external_count": int(ext_counts.get(cat, 0)),
                "train_fraction": float(p),
                "external_fraction": float(q),
                "delta_external_minus_train": float(q - p),
                "external_unseen_in_train": bool(cat not in train_set),
                "total_variation_distance": metrics[
                    "total_variation_distance"
                ],
                "jensen_shannon_divergence_bits": metrics[
                    "jensen_shannon_divergence_bits"
                ],
            }
        )

    summary = {
        "scope": scope,
        "train_unique_substitution_pairs": int(train_pair.nunique()),
        "external_unique_substitution_pairs": int(ext_pair.nunique()),
        "external_rows_with_unseen_pair": int(unseen_mask.sum()),
        "external_unseen_pair_fraction": float(unseen_mask.mean()),
        "total_variation_distance": metrics["total_variation_distance"],
        "jensen_shannon_divergence_bits": metrics[
            "jensen_shannon_divergence_bits"
        ],
    }

    out = pd.DataFrame(rows).sort_values(
        "external_count",
        ascending=False,
    ).reset_index(drop=True)

    return out, summary


def build_row_ood(ext_df, phys_cols, mean, scale):
    raw = ext_df[list(phys_cols)].to_numpy(float)
    z = z_transform(raw, mean, scale)

    out = ext_df.copy()

    out["physchem_max_abs_z"] = np.max(np.abs(z), axis=1)
    out["physchem_mean_abs_z"] = np.mean(np.abs(z), axis=1)
    out["physchem_l2_z"] = np.sqrt(np.sum(z ** 2, axis=1))
    out["physchem_n_abs_z_gt2"] = np.sum(np.abs(z) > 2, axis=1)
    out["physchem_n_abs_z_gt3"] = np.sum(np.abs(z) > 3, axis=1)
    out["physchem_any_abs_z_gt2"] = (np.abs(z) > 2).any(axis=1)
    out["physchem_any_abs_z_gt3"] = (np.abs(z) > 3).any(axis=1)

    for j, c in enumerate(phys_cols):
        out[f"Z_{c}"] = z[:, j]

    return out


def summary_stats(series):
    x = pd.to_numeric(series, errors="coerce").dropna().to_numpy(float)
    if len(x) == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "p90": None,
            "max": None,
        }

    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "p90": float(np.quantile(x, 0.90)),
        "max": float(np.max(x)),
    }


def main():
    args = parse_args()
    root = args.project_root.resolve()

    tag = (
        f"{args.protocol}"
        f"_split{args.split_seed}"
        f"_model{args.model_seed}"
    )

    train_pool_path = (
        root
        / "data"
        / "processed"
        / "training"
        / "d2deep_training_pool_2200.csv"
    )

    train_phys_path = (
        root
        / "data"
        / "interim"
        / "physicochemical"
        / "training_physicochemical_v2.csv"
    )

    scaler_path = (
        root
        / "outputs"
        / "training_v2"
        / "physchem_gated"
        / tag
        / "physicochemical_scaler.json"
    )

    external_phys_path = (
        root
        / "outputs"
        / "external"
        / "five_gene_clinvar"
        / "physchem_gated"
        / tag
        / "external_physchem_15d_raw_and_z.csv"
    )

    paired_path = (
        root
        / "outputs"
        / "external"
        / "five_gene_clinvar"
        / "physchem_gated"
        / tag
        / "paired_original_vs_physchem.csv"
    )

    outdir = (
        root
        / "outputs"
        / "diagnostics"
        / "physchem_domain_shift"
        / tag
    )
    outdir.mkdir(parents=True, exist_ok=True)

    for p in [
        train_pool_path,
        train_phys_path,
        scaler_path,
        external_phys_path,
        paired_path,
    ]:
        if not p.exists():
            raise FileNotFoundError(p)

    scaler = json.loads(
        scaler_path.read_text(encoding="utf-8")
    )

    phys_cols = scaler.get("columns", DEFAULT_PHYS_COLUMNS)

    if len(phys_cols) != 15:
        raise ValueError(
            f"Expected 15 PhysChem columns, got {len(phys_cols)}"
        )

    mean = np.asarray(scaler["mean"], dtype=float)
    scale = np.asarray(scaler["scale"], dtype=float)

    if mean.shape != (15,) or scale.shape != (15,):
        raise ValueError(
            f"Scaler shapes must be (15,), got {mean.shape}, {scale.shape}"
        )

    train = load_training_physchem(
        train_pool_path,
        train_phys_path,
        phys_cols,
    )

    ext = pd.read_csv(external_phys_path)

    train = safe_numeric(train, phys_cols)
    ext = safe_numeric(ext, phys_cols)

    for df_name, df in [("training", train), ("external", ext)]:
        for c in ["AA_orig", "AA_targ", "label" if df_name == "training" else "binary_label"]:
            if c not in df.columns:
                raise ValueError(f"{df_name} is missing required column {c}")

    train["label"] = pd.to_numeric(train["label"], errors="raise").astype(int)
    ext["binary_label"] = pd.to_numeric(
        ext["binary_label"], errors="raise"
    ).astype(int)

    if len(train) != 6608:
        print(f"WARNING: expected 6608 eligible training rows, got {len(train)}")
    if len(ext) != 594:
        print(f"WARNING: expected 594 external rows, got {len(ext)}")

    # ---------------------------------------------------------------
    # 1) Pooled and class-conditional continuous feature shift
    # ---------------------------------------------------------------
    pooled = feature_shift_table(
        train,
        ext,
        phys_cols,
        mean,
        scale,
        scope="pooled",
    )
    pooled.to_csv(
        outdir / "feature_shift_pooled.csv",
        index=False,
    )

    shift_by_label = {}

    for label in [0, 1]:
        tr_l = train.loc[train["label"] == label].copy()
        ex_l = ext.loc[ext["binary_label"] == label].copy()

        tab = feature_shift_table(
            tr_l,
            ex_l,
            phys_cols,
            mean,
            scale,
            scope=f"label{label}",
        )

        tab.to_csv(
            outdir / f"feature_shift_label{label}.csv",
            index=False,
        )
        shift_by_label[label] = tab

    # ---------------------------------------------------------------
    # 2) WT/MUT amino-acid and substitution-pair shifts
    # ---------------------------------------------------------------
    aa_rows = []
    subst_tables = []
    subst_summaries = {}

    scopes = [
        ("pooled", train, ext),
        (
            "label0",
            train.loc[train["label"] == 0],
            ext.loc[ext["binary_label"] == 0],
        ),
        (
            "label1",
            train.loc[train["label"] == 1],
            ext.loc[ext["binary_label"] == 1],
        ),
    ]

    for scope, tr_s, ex_s in scopes:
        for field in ["AA_orig", "AA_targ"]:
            aa_rows.extend(
                aa_shift_rows(
                    tr_s,
                    ex_s,
                    field,
                    scope,
                )
            )

        subst_tab, subst_summary = substitution_shift(
            tr_s,
            ex_s,
            scope,
        )
        subst_tables.append(subst_tab)
        subst_summaries[scope] = subst_summary

    aa_shift = pd.DataFrame(aa_rows)
    aa_shift.to_csv(
        outdir / "amino_acid_distribution_shift.csv",
        index=False,
    )

    substitution_shift_df = pd.concat(
        subst_tables,
        ignore_index=True,
    )
    substitution_shift_df.to_csv(
        outdir / "substitution_pair_shift.csv",
        index=False,
    )

    # ---------------------------------------------------------------
    # 3) External row-level OOD score under the EXACT frozen scaler
    # ---------------------------------------------------------------
    ext_ood = build_row_ood(
        ext,
        phys_cols,
        mean,
        scale,
    )

    ext_ood.to_csv(
        outdir / "external_row_ood_scores.csv",
        index=False,
    )

    gene_rows = []
    if "source_gene" in ext_ood.columns:
        for gene, g in ext_ood.groupby("source_gene", sort=False):
            gene_rows.append(
                {
                    "gene": gene,
                    "n": int(len(g)),
                    "label0": int((g["binary_label"] == 0).sum()),
                    "label1": int((g["binary_label"] == 1).sum()),
                    "mean_max_abs_z": float(g["physchem_max_abs_z"].mean()),
                    "median_max_abs_z": float(g["physchem_max_abs_z"].median()),
                    "p90_max_abs_z": float(
                        g["physchem_max_abs_z"].quantile(0.90)
                    ),
                    "fraction_any_abs_z_gt2": float(
                        g["physchem_any_abs_z_gt2"].mean()
                    ),
                    "fraction_any_abs_z_gt3": float(
                        g["physchem_any_abs_z_gt3"].mean()
                    ),
                    "mean_n_abs_z_gt2": float(
                        g["physchem_n_abs_z_gt2"].mean()
                    ),
                    "mean_l2_z": float(
                        g["physchem_l2_z"].mean()
                    ),
                }
            )

    gene_summary = pd.DataFrame(gene_rows)
    gene_summary.to_csv(
        outdir / "external_gene_ood_summary.csv",
        index=False,
    )

    # ---------------------------------------------------------------
    # 4) Does PhysChem failure correlate with PhysChem OOD?
    # ---------------------------------------------------------------
    paired = pd.read_csv(paired_path)

    if "mutation_key" not in paired.columns or "mutation_key" not in ext_ood.columns:
        raise ValueError("mutation_key missing for paired OOD merge.")

    ood_keep = [
        "mutation_key",
        "physchem_max_abs_z",
        "physchem_mean_abs_z",
        "physchem_l2_z",
        "physchem_n_abs_z_gt2",
        "physchem_n_abs_z_gt3",
        "physchem_any_abs_z_gt2",
        "physchem_any_abs_z_gt3",
    ]

    paired_ood = paired.merge(
        ext_ood[ood_keep],
        on="mutation_key",
        how="left",
        validate="one_to_one",
    )

    transition_rows = []

    if "prediction_transition" in paired_ood.columns:
        for transition, g in paired_ood.groupby(
            "prediction_transition",
            sort=False,
        ):
            transition_rows.append(
                {
                    "prediction_transition": transition,
                    "n": int(len(g)),
                    "mean_max_abs_z": float(
                        g["physchem_max_abs_z"].mean()
                    ),
                    "median_max_abs_z": float(
                        g["physchem_max_abs_z"].median()
                    ),
                    "fraction_any_abs_z_gt2": float(
                        g["physchem_any_abs_z_gt2"].mean()
                    ),
                    "fraction_any_abs_z_gt3": float(
                        g["physchem_any_abs_z_gt3"].mean()
                    ),
                    "mean_l2_z": float(
                        g["physchem_l2_z"].mean()
                    ),
                }
            )

    transition_summary = pd.DataFrame(transition_rows)
    transition_summary.to_csv(
        outdir / "transition_ood_summary.csv",
        index=False,
    )

    # ---------------------------------------------------------------
    # 5) Compact scientific summary
    # ---------------------------------------------------------------
    train_prev = float(train["label"].mean())
    ext_prev = float(ext["binary_label"].mean())

    pooled_top = (
        pooled[
            [
                "feature",
                "ks_statistic",
                "standardized_mean_difference",
                "wasserstein_training_scaler_units",
                "external_abs_z_gt2_fraction",
                "external_abs_z_gt3_fraction",
                "external_max_abs_z",
            ]
        ]
        .head(8)
        .to_dict(orient="records")
    )

    label_top = {}
    for label in [0, 1]:
        tab = shift_by_label[label]
        label_top[str(label)] = (
            tab[
                [
                    "feature",
                    "ks_statistic",
                    "standardized_mean_difference",
                    "wasserstein_training_scaler_units",
                    "external_abs_z_gt2_fraction",
                    "external_abs_z_gt3_fraction",
                ]
            ]
            .head(8)
            .to_dict(orient="records")
        )

    external_ood_summary = {
        "n": int(len(ext_ood)),
        "mean_max_abs_z": float(ext_ood["physchem_max_abs_z"].mean()),
        "median_max_abs_z": float(ext_ood["physchem_max_abs_z"].median()),
        "p90_max_abs_z": float(
            ext_ood["physchem_max_abs_z"].quantile(0.90)
        ),
        "max_max_abs_z": float(ext_ood["physchem_max_abs_z"].max()),
        "fraction_any_abs_z_gt2": float(
            ext_ood["physchem_any_abs_z_gt2"].mean()
        ),
        "fraction_any_abs_z_gt3": float(
            ext_ood["physchem_any_abs_z_gt3"].mean()
        ),
        "mean_n_abs_z_gt2": float(
            ext_ood["physchem_n_abs_z_gt2"].mean()
        ),
        "mean_n_abs_z_gt3": float(
            ext_ood["physchem_n_abs_z_gt3"].mean()
        ),
    }

    summary = {
        "protocol": args.protocol,
        "split_seed": int(args.split_seed),
        "model_seed": int(args.model_seed),
        "training_rows": int(len(train)),
        "external_rows": int(len(ext)),
        "training_positive_prevalence": train_prev,
        "external_positive_prevalence": ext_prev,
        "positive_prevalence_shift_external_minus_training": float(
            ext_prev - train_prev
        ),
        "scaler_source": str(scaler_path),
        "scaler_fit_rows": scaler.get("fit_rows"),
        "physchem_feature_count": len(phys_cols),
        "physchem_columns": list(phys_cols),
        "pooled_top_shifted_features_by_ks": pooled_top,
        "class_conditional_top_shifted_features_by_ks": label_top,
        "substitution_pair_shift": subst_summaries,
        "external_ood_summary": external_ood_summary,
        "gene_ood_summary": gene_summary.to_dict(orient="records"),
        "transition_ood_summary": transition_summary.to_dict(
            orient="records"
        ),
    }

    with open(
        outdir / "physchem_domain_shift_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # ---------------------------------------------------------------
    # Console
    # ---------------------------------------------------------------
    print("=" * 118)
    print("STEP 23B — PHYSCHEM DOMAIN-SHIFT AUDIT")
    print("=" * 118)
    print(f"Training eligible mutations:            {len(train)}")
    print(f"Five-gene external mutations:           {len(ext)}")
    print(
        f"Training positive prevalence:           {train_prev:.6f}"
    )
    print(
        f"External positive prevalence:           {ext_prev:.6f}"
    )
    print(
        f"Prevalence shift (external-train):      {ext_prev-train_prev:+.6f}"
    )
    print(
        f"Frozen scaler fit rows:                 {scaler.get('fit_rows')}"
    )

    print("-" * 118)
    print("TOP POOLED PHYSCHEM SHIFTS — ranked by KS statistic")
    print(
        pooled[
            [
                "feature",
                "ks_statistic",
                "standardized_mean_difference",
                "wasserstein_training_scaler_units",
                "external_abs_z_gt2_fraction",
                "external_abs_z_gt3_fraction",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )

    print("-" * 118)
    print("CLASS-CONDITIONAL TOP SHIFTS")

    for label in [0, 1]:
        print(f"\nLABEL = {label}")
        print(
            shift_by_label[label][
                [
                    "feature",
                    "ks_statistic",
                    "standardized_mean_difference",
                    "wasserstein_training_scaler_units",
                    "external_abs_z_gt2_fraction",
                    "external_abs_z_gt3_fraction",
                ]
            ]
            .head(6)
            .to_string(index=False)
        )

    print("-" * 118)
    print("CATEGORICAL / SUBSTITUTION SHIFT")

    for scope in ["pooled", "label0", "label1"]:
        s = subst_summaries[scope]
        print(
            f"{scope:8s} | "
            f"train pairs={s['train_unique_substitution_pairs']:3d} | "
            f"external pairs={s['external_unique_substitution_pairs']:3d} | "
            f"unseen external rows={s['external_rows_with_unseen_pair']:3d} "
            f"({s['external_unseen_pair_fraction']:.4f}) | "
            f"TV={s['total_variation_distance']:.4f} | "
            f"JS={s['jensen_shannon_divergence_bits']:.4f}"
        )

    print("-" * 118)
    print("EXTERNAL ROW-LEVEL OOD UNDER FROZEN TRAINING SCALER")
    for k, v in external_ood_summary.items():
        print(f"{k:38s}: {v}")

    if len(gene_summary):
        print("-" * 118)
        print("PER-GENE OOD SUMMARY")
        print(gene_summary.to_string(index=False))

    if len(transition_summary):
        print("-" * 118)
        print("OOD BY PHYSCHEM PREDICTION TRANSITION")
        print(transition_summary.to_string(index=False))

    print("-" * 118)
    print(f"Outputs: {outdir}")
    print("")
    print("PLEASE SEND BACK:")
    print("  1) TOP POOLED PHYSCHEM SHIFTS")
    print("  2) CLASS-CONDITIONAL TOP SHIFTS")
    print("  3) CATEGORICAL / SUBSTITUTION SHIFT")
    print("  4) EXTERNAL ROW-LEVEL OOD")
    print("  5) OOD BY PHYSCHEM PREDICTION TRANSITION")
    print("")
    print("Then we decide whether PhysChem V3 should mainly address:")
    print("  A) domain/covariate shift,")
    print("  B) over-capacity / unstable fusion,")
    print("  or C) both.")
    print("=" * 118)


if __name__ == "__main__":
    main()
