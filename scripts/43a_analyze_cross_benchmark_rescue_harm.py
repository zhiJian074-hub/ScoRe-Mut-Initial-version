#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 43A — Cross-Benchmark Rescue/Harm Context Analysis
========================================================

Goal
----
Explain WHY BioD2Deep helps on some external mutations but harms others,
using an apples-to-apples comparison under the SAME frozen training protocol:

    canonical_grouped / split_seed=42 / model_seeds=42..46

Primary comparison
------------------
Five-gene ClinVar:
    seen-protein + unseen-mutation, N=461

DRGN:
    seen-protein + unseen-mutation, N=1662

The script does NOT train or tune a model. It:
1) re-runs the already validated Stage40D frozen pipeline on the five-gene
   benchmark using canonical_grouped checkpoints;
2) loads Stage42A canonical_grouped DRGN predictions;
3) reconstructs rescue/harm transitions;
4) compares D2Deep uncertainty, residual corrections, gates, and raw
   biological context between beneficial and harmful corrections;
5) ranks candidate variables for the next Reliability-Aware SafeGate.

Outputs
-------
outputs/final/stage43a_cross_benchmark_context_analysis/
    five_gene_canonical_per_seed_predictions.csv
    five_gene_canonical_metrics.csv
    drgn_canonical_per_seed_predictions_with_context.csv
    combined_unseen_per_seed_transitions.csv
    transition_summary.csv
    mutation_level_summary.csv
    numeric_context_transition_summary.csv
    context_effect_sizes.csv
    mutation_level_context_effect_sizes.csv
    categorical_context_enrichment.csv
    gate_candidate_features.csv
    gate_candidate_features_seedlevel_sensitivity.csv
    top_five_gene_rescued_unseen.csv
    top_drgn_harmed_unseen.csv
    stage43a_summary.json

SVG
---
svg/
    stage43a_net_rescue_by_benchmark.svg
    stage43a_gate_candidate_effect_sizes.svg
    stage43a_uncertainty_by_transition.svg

Run
---
python scripts/43a_analyze_cross_benchmark_rescue_harm.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt


# =============================================================================
# Frozen contract
# =============================================================================

PROTOCOL = "canonical_grouped"
SPLIT_SEED = 42
MODEL_SEEDS = [42, 43, 44, 45, 46]
THRESHOLD = 0.5
EXPECTED_FIVE_GENE = 594
EXPECTED_FIVE_GENE_UNSEEN = 461
EXPECTED_DRGN = 2578
EXPECTED_DRGN_UNSEEN = 1662

STATIC_CONTEXT_FIELDS = [
    "gemme_variant_score",
    "gemme_mean",
    "local_confidence",
    "burial_weight",
    "plddt",
    "variant_class",
    "residue_class",
    "gemme_segment_mean",
    "gemme_segment_state",
    "plddt_segment_mean",
    "plddt_segment_state",
]

DYNAMIC_CONTEXT_FIELDS = [
    "r_phys",
    "r_evo",
    "r_struct",
    "delta_core",
    "r_core",
    "delta_semantic",
    "gate_evolution_semantics",
    "gate_regional_context",
    "expert_evolution_semantics",
    "expert_regional_context",
]

DERIVED_NUMERIC_FIELDS = [
    "d2deep_probability",
    "d2deep_uncertainty",
    "d2deep_margin_to_threshold",
    "abs_d2deep_logit",
    "delta_probability",
    "delta_logit",
    "abs_delta_logit",
    "directional_probability_correction",
    "directional_logit_correction",
    "context_total",
    "abs_context_total",
    "gate_entropy",
    "expert_disagreement",
]

NUMERIC_CONTEXT_FIELDS = [
    "gemme_variant_score",
    "gemme_mean",
    "local_confidence",
    "burial_weight",
    "plddt",
    "gemme_segment_mean",
    "plddt_segment_mean",
    *DYNAMIC_CONTEXT_FIELDS,
    *DERIVED_NUMERIC_FIELDS,
]

CATEGORICAL_CONTEXT_FIELDS = [
    "variant_class",
    "residue_class",
    "gemme_segment_state",
    "plddt_segment_state",
]


# =============================================================================
# CLI / imports
# =============================================================================

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )
    ap.add_argument(
        "--reconstruction-tolerance",
        type=float,
        default=2e-5,
    )
    ap.add_argument(
        "--top-k",
        type=int,
        default=20,
    )
    return ap.parse_args()


def import_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def require_columns(df: pd.DataFrame, columns: Iterable[str], name: str):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")


# =============================================================================
# Transition / derived features
# =============================================================================

def transition_label(row) -> str:
    y = int(row["binary_label"])
    d = int(row["d2deep_prediction"])
    b = int(row["biod2deep_prediction"])

    if d == b:
        return "unchanged_correct" if d == y else "unchanged_wrong"
    if y == 1 and d == 0 and b == 1:
        return "FN_to_TP"
    if y == 0 and d == 1 and b == 0:
        return "FP_to_TN"
    if y == 1 and d == 1 and b == 0:
        return "TP_to_FN"
    if y == 0 and d == 0 and b == 1:
        return "TN_to_FP"
    return "other_transition"


def enrich_transition_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["transition"] = out.apply(transition_label, axis=1)

    y = pd.to_numeric(out["binary_label"], errors="raise").to_numpy(int)
    truth_direction = 2 * y - 1

    z_d = pd.to_numeric(out["d2deep_logit"], errors="raise").to_numpy(float)
    z_b = pd.to_numeric(out["biod2deep_logit"], errors="raise").to_numpy(float)
    p_d = pd.to_numeric(out["d2deep_probability"], errors="raise").to_numpy(float)
    p_b = pd.to_numeric(out["biod2deep_probability"], errors="raise").to_numpy(float)

    out["delta_logit"] = z_b - z_d
    out["abs_delta_logit"] = np.abs(z_b - z_d)
    out["directional_logit_correction"] = truth_direction * (z_b - z_d)
    out["directional_probability_correction"] = truth_direction * (p_b - p_d)

    # Normalized uncertainty: 1 at p=0.5, 0 at p=0 or 1.
    out["d2deep_uncertainty"] = 4.0 * p_d * (1.0 - p_d)
    out["d2deep_margin_to_threshold"] = np.abs(p_d - 0.5)
    out["abs_d2deep_logit"] = np.abs(z_d)

    r_core = pd.to_numeric(out["r_core"], errors="coerce").to_numpy(float)
    dsem = pd.to_numeric(out["delta_semantic"], errors="coerce").to_numpy(float)
    out["context_total"] = r_core + dsem
    out["abs_context_total"] = np.abs(r_core + dsem)

    ge = pd.to_numeric(
        out["gate_evolution_semantics"], errors="coerce"
    ).to_numpy(float)
    gr = pd.to_numeric(
        out["gate_regional_context"], errors="coerce"
    ).to_numpy(float)

    # 2-way normalized entropy in [0, 1].
    eps = 1e-12
    ge_c = np.clip(ge, eps, 1.0)
    gr_c = np.clip(gr, eps, 1.0)
    entropy = -(ge_c * np.log(ge_c) + gr_c * np.log(gr_c)) / math.log(2.0)
    out["gate_entropy"] = entropy

    ee = pd.to_numeric(
        out["expert_evolution_semantics"], errors="coerce"
    ).to_numpy(float)
    er = pd.to_numeric(
        out["expert_regional_context"], errors="coerce"
    ).to_numpy(float)
    out["expert_disagreement"] = np.abs(ee - er)

    out["benefit_state"] = np.where(
        out["transition"].isin(["FN_to_TP", "FP_to_TN"]),
        "beneficial",
        np.where(
            out["transition"].isin(["TP_to_FN", "TN_to_FP"]),
            "harmful",
            "unchanged",
        ),
    )

    return out


# =============================================================================
# Five-gene canonical frozen inference
# =============================================================================

def run_five_gene_canonical(
    *,
    root: Path,
    reference,
    device: torch.device,
    batch_size: int,
    tolerance: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run exact Stage40D pipeline with canonical_grouped checkpoints."""

    reference.PROTOCOL = PROTOCOL

    training_pool_path = (
        root / "data/processed/training/d2deep_training_pool_2200.csv"
    )
    training_feature_path = (
        root / "data/features/d2deep/d2deep_official_2200.npz"
    )
    split_path = (
        root / "data/processed/splits"
        / f"d2deep_split_indices_seed{SPLIT_SEED}.npz"
    )
    prosite_path = (
        root / "data/raw/prositehunter/labeled_features_meiler2001new.csv"
    )

    for path in [
        training_pool_path,
        training_feature_path,
        split_path,
        prosite_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    training_pool = pd.read_csv(training_pool_path).reset_index(drop=True)
    d = np.load(training_feature_path, allow_pickle=False)
    X_training = d["X"].astype(np.float32)
    y_training = d["y"].astype(np.int64)

    if X_training.shape != (len(training_pool), reference.D2DEEP_DIM):
        raise RuntimeError(
            f"Training shape mismatch: X={X_training.shape}, "
            f"pool={len(training_pool)}"
        )

    splits = np.load(split_path, allow_pickle=False)
    train_idx = splits["canonical_train_idx"].astype(np.int64)
    val_idx = splits["canonical_val_idx"].astype(np.int64)

    if len(train_idx) != 5946 or len(val_idx) != 662:
        raise RuntimeError(
            f"Canonical split expected 5946/662, got "
            f"{len(train_idx)}/{len(val_idx)}"
        )

    (
        X_external,
        external_df,
        _,
        _,
    ) = reference.load_external_inputs(root)

    if len(external_df) != EXPECTED_FIVE_GENE:
        raise RuntimeError(
            f"Five-gene expected {EXPECTED_FIVE_GENE}, got {len(external_df)}"
        )

    y_external = pd.to_numeric(
        external_df["binary_label"], errors="raise"
    ).to_numpy(np.int64)

    prosite_table = reference.load_prositehunter_table(prosite_path)
    external_phys_raw = reference.build_physchem_raw(external_df, prosite_table)

    meta_cols = [
        c
        for c in [
            "source_gene",
            "uniprot",
            "AA_orig",
            "position",
            "AA_targ",
            "binary_label",
            "mutation_key",
            "generalization_membership",
            *STATIC_CONTEXT_FIELDS,
        ]
        if c in external_df.columns
    ]

    prediction_frames: List[pd.DataFrame] = []
    metric_rows: List[dict] = []
    reconstruction_rows: List[dict] = []

    scopes = reference.evaluation_scopes(external_df)

    for seed in MODEL_SEEDS:
        print(f"[Five-gene canonical] seed={seed}")
        result = reference.compute_frozen_pipeline(
            seed=seed,
            root=root,
            training_pool=training_pool,
            X_training=X_training,
            y_training=y_training,
            train_idx=train_idx,
            val_idx=val_idx,
            X_external=X_external,
            external_df=external_df,
            external_phys_raw=external_phys_raw,
            device=device,
            batch_size=batch_size,
            tolerance=tolerance,
        )

        rec = dict(result["reconstruction"])
        rec["dataset"] = "five_gene"
        rec["protocol"] = PROTOCOL
        reconstruction_rows.append(rec)

        d2_pred = (result["p_d2"] >= THRESHOLD).astype(int)
        bio_pred = (result["p_final"] >= THRESHOLD).astype(int)
        d2_correct = d2_pred == y_external
        bio_correct = bio_pred == y_external

        pred = external_df[meta_cols].copy()
        pred.insert(0, "dataset", "five_gene")
        pred.insert(1, "protocol", PROTOCOL)
        pred.insert(2, "seed", seed)

        pred["d2deep_logit"] = result["z_d2"]
        pred["d2deep_probability"] = result["p_d2"]
        pred["d2deep_prediction"] = d2_pred
        pred["biod2deep_logit"] = result["z_final"]
        pred["biod2deep_probability"] = result["p_final"]
        pred["biod2deep_prediction"] = bio_pred
        pred["delta_probability"] = result["p_final"] - result["p_d2"]
        pred["d2deep_correct"] = d2_correct.astype(int)
        pred["biod2deep_correct"] = bio_correct.astype(int)
        pred["rescued"] = (~d2_correct & bio_correct).astype(int)
        pred["harmed"] = (d2_correct & ~bio_correct).astype(int)

        pred["r_phys"] = result["r_phys"]
        pred["r_evo"] = result["r_evo"]
        pred["r_struct"] = result["r_struct"]
        pred["delta_core"] = result["delta_core"]
        pred["r_core"] = result["r_core"]
        pred["delta_semantic"] = result["delta_semantic"]
        pred["gate_evolution_semantics"] = result["gate_evolution"]
        pred["gate_regional_context"] = result["gate_region"]
        pred["expert_evolution_semantics"] = result["expert_evolution"]
        pred["expert_regional_context"] = result["expert_region"]

        prediction_frames.append(pred)

        # Metrics for all Stage40D scopes under canonical checkpoints.
        for scope_name, mask in scopes.items():
            if not np.any(mask):
                continue
            d2m = reference.compute_metrics(
                y_external[mask], result["p_d2"][mask], z=result["z_d2"][mask]
            )
            biom = reference.compute_metrics(
                y_external[mask], result["p_final"][mask], z=result["z_final"][mask]
            )
            row = {
                "dataset": "five_gene",
                "protocol": PROTOCOL,
                "seed": seed,
                "scope": scope_name,
                "n": int(np.sum(mask)),
            }
            for metric in [
                "bce_loss",
                "roc_auc",
                "pr_auc",
                "f1",
                "mcc",
                "accuracy",
                "precision",
                "recall",
                "specificity",
            ]:
                row[f"d2deep_{metric}"] = d2m.get(metric, np.nan)
                row[f"biod2deep_{metric}"] = biom.get(metric, np.nan)
                row[f"delta_{metric}"] = biom.get(metric, np.nan) - d2m.get(metric, np.nan)
            metric_rows.append(row)

    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    reconstruction = pd.DataFrame(reconstruction_rows)

    # Scope contract.
    unseen = predictions[
        predictions["generalization_membership"].astype(str)
        == "seen_protein_unseen_mutation"
    ]
    per_seed_n = unseen.groupby("seed")["mutation_key"].nunique()
    if not (per_seed_n == EXPECTED_FIVE_GENE_UNSEEN).all():
        raise RuntimeError(
            "Five-gene canonical unseen contract failed:\n"
            + per_seed_n.to_string()
        )

    return predictions, metrics, reconstruction


# =============================================================================
# DRGN canonical predictions + static context
# =============================================================================

def load_drgn_canonical(root: Path) -> pd.DataFrame:
    pred_path = (
        root
        / "outputs/final/drgn_biod2deep/three_protocol_multiseed"
        / "canonical_grouped/per_seed_predictions.csv"
    )
    context_path = (
        root
        / "data/features/biod2deep/external/drgn"
        / "drgn_biod2deep_strict_master.csv"
    )

    for path in [pred_path, context_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    pred = pd.read_csv(pred_path).reset_index(drop=True)
    context = pd.read_csv(context_path).reset_index(drop=True)

    require_columns(
        pred,
        [
            "protocol",
            "seed",
            "feature_row",
            "mutation_key",
            "binary_label",
            "generalization_membership",
            "d2deep_logit",
            "d2deep_probability",
            "d2deep_prediction",
            "biod2deep_logit",
            "biod2deep_probability",
            "biod2deep_prediction",
            *DYNAMIC_CONTEXT_FIELDS,
        ],
        "DRGN canonical predictions",
    )
    require_columns(
        context,
        ["feature_row", "mutation_key", *STATIC_CONTEXT_FIELDS],
        "DRGN strict master",
    )

    if set(pred["protocol"].astype(str).unique()) != {PROTOCOL}:
        raise RuntimeError(
            f"DRGN prediction protocol mismatch: {pred['protocol'].unique()}"
        )

    seeds = sorted(pd.to_numeric(pred["seed"], errors="raise").astype(int).unique())
    if seeds != MODEL_SEEDS:
        raise RuntimeError(f"Expected DRGN seeds {MODEL_SEEDS}, got {seeds}")

    counts = pred.groupby("seed")["feature_row"].nunique()
    if not (counts == EXPECTED_DRGN).all():
        raise RuntimeError(f"DRGN per-seed row contract failed:\n{counts}")

    context_keep = ["feature_row", "mutation_key", *STATIC_CONTEXT_FIELDS]
    context_unique = context[context_keep].drop_duplicates("feature_row")
    if len(context_unique) != EXPECTED_DRGN:
        raise RuntimeError(
            f"Expected {EXPECTED_DRGN} strict context rows, got {len(context_unique)}"
        )

    merged = pred.merge(
        context_unique,
        on=["feature_row"],
        how="left",
        validate="many_to_one",
        suffixes=("", "_ctx"),
    )

    if "mutation_key_ctx" in merged.columns:
        mismatch = (
            merged["mutation_key"].astype(str)
            != merged["mutation_key_ctx"].astype(str)
        )
        if mismatch.any():
            raise RuntimeError(
                f"DRGN mutation-key mismatch after context merge: {int(mismatch.sum())}"
            )
        merged = merged.drop(columns=["mutation_key_ctx"])

    merged.insert(0, "dataset", "drgn")

    unseen = merged[
        merged["generalization_membership"].astype(str)
        == "seen_protein_unseen_mutation"
    ]
    per_seed_n = unseen.groupby("seed")["feature_row"].nunique()
    if not (per_seed_n == EXPECTED_DRGN_UNSEEN).all():
        raise RuntimeError(
            "DRGN unseen contract failed:\n" + per_seed_n.to_string()
        )

    return merged


# =============================================================================
# Summaries / effect sizes
# =============================================================================

def focus_unseen(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        df["generalization_membership"].astype(str)
        == "seen_protein_unseen_mutation"
    ].copy()


def summarize_transitions(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, seed), sub in df.groupby(["dataset", "seed"], sort=False):
        counts = sub["transition"].value_counts()
        rescued = int(sub["rescued"].sum())
        harmed = int(sub["harmed"].sum())
        rows.append(
            {
                "dataset": dataset,
                "seed": int(seed),
                "n": int(len(sub)),
                "rescued": rescued,
                "harmed": harmed,
                "net_rescue": rescued - harmed,
                "FN_to_TP": int(counts.get("FN_to_TP", 0)),
                "FP_to_TN": int(counts.get("FP_to_TN", 0)),
                "TP_to_FN": int(counts.get("TP_to_FN", 0)),
                "TN_to_FP": int(counts.get("TN_to_FP", 0)),
            }
        )
    return pd.DataFrame(rows)


def summarize_numeric_by_transition(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    numeric_cols = [c for c in NUMERIC_CONTEXT_FIELDS if c in df.columns]
    interesting = ["FN_to_TP", "FP_to_TN", "TP_to_FN", "TN_to_FP"]

    for (dataset, transition), sub in df[df["transition"].isin(interesting)].groupby(
        ["dataset", "transition"], sort=False
    ):
        for feature in numeric_cols:
            x = pd.to_numeric(sub[feature], errors="coerce").to_numpy(float)
            x = x[np.isfinite(x)]
            if len(x) == 0:
                continue
            rows.append(
                {
                    "dataset": dataset,
                    "transition": transition,
                    "feature": feature,
                    "n": int(len(x)),
                    "mean": float(np.mean(x)),
                    "sd": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan,
                    "median": float(np.median(x)),
                    "q25": float(np.quantile(x, 0.25)),
                    "q75": float(np.quantile(x, 0.75)),
                }
            )
    return pd.DataFrame(rows)


def standardized_mean_difference(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    va = np.var(a, ddof=1)
    vb = np.var(b, ddof=1)
    pooled_var = ((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2)
    if not np.isfinite(pooled_var) or pooled_var <= 1e-15:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / np.sqrt(pooled_var))


def effect_size_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Positive SMD always means group_A > group_B.

    Key comparisons:
      1) within five-gene: FN->TP vs TN->FP
      2) within DRGN:      FN->TP vs TN->FP
      3) cross-benchmark:  five-gene FN->TP vs DRGN TN->FP
      4) cross-benchmark:  five-gene beneficial vs DRGN harmful
    """

    comparisons = [
        (
            "five_gene_FN_to_TP_vs_TN_to_FP",
            (df["dataset"] == "five_gene") & (df["transition"] == "FN_to_TP"),
            (df["dataset"] == "five_gene") & (df["transition"] == "TN_to_FP"),
        ),
        (
            "drgn_FN_to_TP_vs_TN_to_FP",
            (df["dataset"] == "drgn") & (df["transition"] == "FN_to_TP"),
            (df["dataset"] == "drgn") & (df["transition"] == "TN_to_FP"),
        ),
        (
            "five_gene_FN_to_TP_vs_drgn_TN_to_FP",
            (df["dataset"] == "five_gene") & (df["transition"] == "FN_to_TP"),
            (df["dataset"] == "drgn") & (df["transition"] == "TN_to_FP"),
        ),
        (
            "five_gene_beneficial_vs_drgn_harmful",
            (df["dataset"] == "five_gene") & (df["benefit_state"] == "beneficial"),
            (df["dataset"] == "drgn") & (df["benefit_state"] == "harmful"),
        ),
    ]

    rows = []
    numeric_cols = [c for c in NUMERIC_CONTEXT_FIELDS if c in df.columns]

    for name, mask_a, mask_b in comparisons:
        a_df = df[mask_a]
        b_df = df[mask_b]
        for feature in numeric_cols:
            a = pd.to_numeric(a_df[feature], errors="coerce").to_numpy(float)
            b = pd.to_numeric(b_df[feature], errors="coerce").to_numpy(float)
            a = a[np.isfinite(a)]
            b = b[np.isfinite(b)]
            if len(a) == 0 or len(b) == 0:
                continue
            rows.append(
                {
                    "comparison": name,
                    "feature": feature,
                    "n_a": int(len(a)),
                    "n_b": int(len(b)),
                    "mean_a": float(np.mean(a)),
                    "mean_b": float(np.mean(b)),
                    "median_a": float(np.median(a)),
                    "median_b": float(np.median(b)),
                    "mean_difference_a_minus_b": float(np.mean(a) - np.mean(b)),
                    "smd_a_minus_b": standardized_mean_difference(a, b),
                }
            )

    return pd.DataFrame(rows)


def categorical_enrichment(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    focus_groups = [
        ("five_gene_FN_to_TP", (df["dataset"] == "five_gene") & (df["transition"] == "FN_to_TP")),
        ("five_gene_TN_to_FP", (df["dataset"] == "five_gene") & (df["transition"] == "TN_to_FP")),
        ("drgn_FN_to_TP", (df["dataset"] == "drgn") & (df["transition"] == "FN_to_TP")),
        ("drgn_TN_to_FP", (df["dataset"] == "drgn") & (df["transition"] == "TN_to_FP")),
    ]

    for group_name, mask in focus_groups:
        sub = df[mask]
        for feature in [c for c in CATEGORICAL_CONTEXT_FIELDS if c in df.columns]:
            raw = sub[feature].astype("string").fillna("__MISSING__").astype(str)
            counts = raw.value_counts(dropna=False)
            denom = max(int(len(raw)), 1)
            for category, n in counts.items():
                rows.append(
                    {
                        "group": group_name,
                        "feature": feature,
                        "category": category,
                        "n": int(n),
                        "group_n": int(len(raw)),
                        "proportion": float(n / denom),
                    }
                )
    return pd.DataFrame(rows)


def build_gate_candidate_ranking(effect_sizes: pd.DataFrame) -> pd.DataFrame:
    """
    Rank candidate SafeGate inputs without fitting anything on DRGN.

    This is descriptive only. We favor features that separate helpful vs harmful
    corrections in BOTH:
      - DRGN internal transition contrast (FN->TP vs TN->FP)
      - cross-benchmark contrast (FiveGene FN->TP vs DRGN TN->FP)
    """
    drgn_name = "drgn_FN_to_TP_vs_TN_to_FP"
    cross_name = "five_gene_FN_to_TP_vs_drgn_TN_to_FP"

    a = effect_sizes[effect_sizes["comparison"] == drgn_name][
        ["feature", "smd_a_minus_b", "mean_a", "mean_b"]
    ].rename(
        columns={
            "smd_a_minus_b": "drgn_rescue_vs_harm_smd",
            "mean_a": "drgn_FN_to_TP_mean",
            "mean_b": "drgn_TN_to_FP_mean",
        }
    )

    b = effect_sizes[effect_sizes["comparison"] == cross_name][
        ["feature", "smd_a_minus_b", "mean_a", "mean_b"]
    ].rename(
        columns={
            "smd_a_minus_b": "cross_benchmark_smd",
            "mean_a": "five_gene_FN_to_TP_mean",
            "mean_b": "drgn_TN_to_FP_mean_cross",
        }
    )

    merged = a.merge(b, on="feature", how="outer")
    merged["abs_drgn_smd"] = merged["drgn_rescue_vs_harm_smd"].abs()
    merged["abs_cross_smd"] = merged["cross_benchmark_smd"].abs()
    merged["robust_separation_score"] = merged[["abs_drgn_smd", "abs_cross_smd"]].min(axis=1)
    merged["mean_abs_separation"] = merged[["abs_drgn_smd", "abs_cross_smd"]].mean(axis=1)

    # Avoid selecting label-derived directional fields as future Gate INPUTS.
    label_derived = {
        "directional_probability_correction",
        "directional_logit_correction",
    }
    merged["eligible_gate_input"] = (~merged["feature"].isin(label_derived)).astype(int)

    merged = merged.sort_values(
        ["eligible_gate_input", "robust_separation_score", "mean_abs_separation"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    return merged


# =============================================================================
# Mutation-level aggregation / top cases
# =============================================================================

def role_from_counts(row) -> str:
    rescued = int(row["rescued_seed_count"])
    harmed = int(row["harmed_seed_count"])
    if rescued == 5 and harmed == 0:
        return "consistently_rescued_5of5"
    if rescued >= 3 and rescued > harmed:
        return "majority_rescued"
    if harmed == 5 and rescued == 0:
        return "consistently_harmed_5of5"
    if harmed >= 3 and harmed > rescued:
        return "majority_harmed"
    if rescued > 0 and harmed == 0:
        return "occasionally_rescued"
    if harmed > 0 and rescued == 0:
        return "occasionally_harmed"
    if rescued > 0 and harmed > 0:
        return "seed_dependent_switch"
    return "no_threshold_change"


def mutation_level_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate the 5 seed-level decisions to one row per mutation.

    IMPORTANT:
    Some metadata columns (for example ``source_gene`` / ``uniprot`` /
    ``generalization_membership``) can legitimately be missing for one benchmark.
    Pandas ``groupby`` drops NA keys by default; using those metadata fields as
    grouping keys could therefore silently remove all rows from one or both
    datasets.  We explicitly keep NA groups and classify rescue roles with
    vectorised logic so that an empty/partial group can never turn ``apply`` into
    a multi-column DataFrame.
    """
    identity_candidates = [
        "dataset",
        "source_gene",
        "feature_row",
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
        "binary_label",
        "mutation_key",
        "generalization_membership",
    ]
    identity_cols = [c for c in identity_candidates if c in df.columns]
    if not identity_cols:
        raise RuntimeError("No mutation identity columns are available for aggregation.")

    agg = {
        "d2deep_probability_mean": ("d2deep_probability", "mean"),
        "biod2deep_probability_mean": ("biod2deep_probability", "mean"),
        "delta_probability_mean": ("delta_probability", "mean"),
        "delta_logit_mean": ("delta_logit", "mean"),
        "abs_delta_logit_mean": ("abs_delta_logit", "mean"),
        "d2deep_uncertainty_mean": ("d2deep_uncertainty", "mean"),
        "rescued_seed_count": ("rescued", "sum"),
        "harmed_seed_count": ("harmed", "sum"),
        "fn_to_tp_seed_count": ("transition", lambda s: int((s == "FN_to_TP").sum())),
        "fp_to_tn_seed_count": ("transition", lambda s: int((s == "FP_to_TN").sum())),
        "tp_to_fn_seed_count": ("transition", lambda s: int((s == "TP_to_FN").sum())),
        "tn_to_fp_seed_count": ("transition", lambda s: int((s == "TN_to_FP").sum())),
    }

    for feature in [c for c in DYNAMIC_CONTEXT_FIELDS if c in df.columns]:
        agg[f"{feature}_mean"] = (feature, "mean")

    # Seed-varying derived quantities are also aggregated at the mutation level.
    for feature in [c for c in DERIVED_NUMERIC_FIELDS if c in df.columns]:
        key = f"{feature}_mean"
        if key not in agg:
            agg[key] = (feature, "mean")

    # CRITICAL FIX: keep NA-valued metadata keys instead of silently dropping rows.
    out = (
        df.groupby(
            identity_cols,
            as_index=False,
            sort=False,
            dropna=False,
        )
        .agg(**agg)
    )

    if out.empty:
        raise RuntimeError(
            "Mutation-level aggregation produced 0 rows. "
            "Check identity columns / benchmark alignment before continuing."
        )

    out["net_rescue_seed_count"] = (
        out["rescued_seed_count"] - out["harmed_seed_count"]
    )

    # Robust vectorised replacement for DataFrame.apply(role_from_counts, axis=1).
    rescued = out["rescued_seed_count"].astype(int).to_numpy()
    harmed = out["harmed_seed_count"].astype(int).to_numpy()

    conditions = [
        (rescued == 5) & (harmed == 0),
        (rescued >= 3) & (rescued > harmed),
        (harmed == 5) & (rescued == 0),
        (harmed >= 3) & (harmed > rescued),
        (rescued > 0) & (harmed == 0),
        (harmed > 0) & (rescued == 0),
        (rescued > 0) & (harmed > 0),
    ]
    choices = [
        "consistently_rescued_5of5",
        "majority_rescued",
        "consistently_harmed_5of5",
        "majority_harmed",
        "occasionally_rescued",
        "occasionally_harmed",
        "seed_dependent_switch",
    ]
    out["rescue_role"] = np.select(
        conditions,
        choices,
        default="no_threshold_change",
    )

    static_cols = [c for c in STATIC_CONTEXT_FIELDS if c in df.columns]
    if static_cols:
        static = (
            df[identity_cols + static_cols]
            .drop_duplicates(identity_cols)
        )
        out = out.merge(
            static,
            on=identity_cols,
            how="left",
            validate="one_to_one",
        )

    return out



def mutation_level_effect_sizes(mut_df: pd.DataFrame) -> pd.DataFrame:
    """Unique-mutation effect sizes to avoid treating five seed decisions as independent samples."""

    feature_map = {}
    for feature in NUMERIC_CONTEXT_FIELDS:
        if feature in mut_df.columns:
            feature_map[feature] = feature
        elif f"{feature}_mean" in mut_df.columns:
            feature_map[feature] = f"{feature}_mean"

    rescue_dom = (
        (mut_df["rescued_seed_count"] > 0)
        & (mut_df["rescued_seed_count"] > mut_df["harmed_seed_count"])
    )
    harm_dom = (
        (mut_df["harmed_seed_count"] > 0)
        & (mut_df["harmed_seed_count"] > mut_df["rescued_seed_count"])
    )

    comparisons = [
        (
            "five_gene_rescue_dominant_vs_harm_dominant",
            (mut_df["dataset"] == "five_gene") & rescue_dom,
            (mut_df["dataset"] == "five_gene") & harm_dom,
        ),
        (
            "drgn_rescue_dominant_vs_harm_dominant",
            (mut_df["dataset"] == "drgn") & rescue_dom,
            (mut_df["dataset"] == "drgn") & harm_dom,
        ),
        (
            "five_gene_rescue_dominant_vs_drgn_harm_dominant",
            (mut_df["dataset"] == "five_gene") & rescue_dom,
            (mut_df["dataset"] == "drgn") & harm_dom,
        ),
    ]

    rows = []
    for name, mask_a, mask_b in comparisons:
        a_df = mut_df[mask_a]
        b_df = mut_df[mask_b]
        for feature, col in feature_map.items():
            a = pd.to_numeric(a_df[col], errors="coerce").to_numpy(float)
            b = pd.to_numeric(b_df[col], errors="coerce").to_numpy(float)
            a = a[np.isfinite(a)]
            b = b[np.isfinite(b)]
            if len(a) == 0 or len(b) == 0:
                continue
            rows.append(
                {
                    "comparison": name,
                    "feature": feature,
                    "source_column": col,
                    "n_a_unique_mutations": int(len(a)),
                    "n_b_unique_mutations": int(len(b)),
                    "mean_a": float(np.mean(a)),
                    "mean_b": float(np.mean(b)),
                    "median_a": float(np.median(a)),
                    "median_b": float(np.median(b)),
                    "mean_difference_a_minus_b": float(np.mean(a) - np.mean(b)),
                    "smd_a_minus_b": standardized_mean_difference(a, b),
                }
            )

    return pd.DataFrame(rows)


def build_mutation_level_gate_ranking(effect_sizes: pd.DataFrame) -> pd.DataFrame:
    drgn_name = "drgn_rescue_dominant_vs_harm_dominant"
    cross_name = "five_gene_rescue_dominant_vs_drgn_harm_dominant"

    a = effect_sizes[effect_sizes["comparison"] == drgn_name][
        ["feature", "smd_a_minus_b", "mean_a", "mean_b"]
    ].rename(
        columns={
            "smd_a_minus_b": "drgn_rescue_vs_harm_smd",
            "mean_a": "drgn_rescue_mean",
            "mean_b": "drgn_harm_mean",
        }
    )
    b = effect_sizes[effect_sizes["comparison"] == cross_name][
        ["feature", "smd_a_minus_b", "mean_a", "mean_b"]
    ].rename(
        columns={
            "smd_a_minus_b": "cross_benchmark_smd",
            "mean_a": "five_gene_rescue_mean",
            "mean_b": "drgn_harm_mean_cross",
        }
    )

    merged = a.merge(b, on="feature", how="outer")
    merged["abs_drgn_smd"] = merged["drgn_rescue_vs_harm_smd"].abs()
    merged["abs_cross_smd"] = merged["cross_benchmark_smd"].abs()
    merged["robust_separation_score"] = merged[["abs_drgn_smd", "abs_cross_smd"]].min(axis=1)
    merged["mean_abs_separation"] = merged[["abs_drgn_smd", "abs_cross_smd"]].mean(axis=1)

    label_derived = {
        "directional_probability_correction",
        "directional_logit_correction",
    }
    merged["eligible_gate_input"] = (~merged["feature"].isin(label_derived)).astype(int)
    return merged.sort_values(
        ["eligible_gate_input", "robust_separation_score", "mean_abs_separation"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


# =============================================================================
# Plots
# =============================================================================

def plot_net_rescue(transition_summary: pd.DataFrame, path: Path):
    agg = (
        transition_summary.groupby("dataset", as_index=False)
        .agg(
            net_rescue_mean=("net_rescue", "mean"),
            net_rescue_sd=("net_rescue", "std"),
        )
    )
    labels = agg["dataset"].tolist()
    y = np.arange(len(labels))
    means = agg["net_rescue_mean"].to_numpy(float)
    sds = agg["net_rescue_sd"].fillna(0).to_numpy(float)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.axvline(0, linewidth=1.0)
    ax.errorbar(means, y, xerr=sds, fmt="o", capsize=4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Net rescue per seed (rescued - harmed)")
    ax.set_title("Canonical-grouped unseen-mutation net rescue")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_gate_candidates(gate_df: pd.DataFrame, path: Path, top_k: int):
    sub = gate_df[gate_df["eligible_gate_input"] == 1].head(top_k).copy()
    if sub.empty:
        return
    sub = sub.sort_values("robust_separation_score")
    y = np.arange(len(sub))

    fig, ax = plt.subplots(figsize=(9.5, max(5.0, 0.35 * len(sub))))
    ax.axvline(0, linewidth=1.0)
    ax.scatter(sub["drgn_rescue_vs_harm_smd"], y, marker="o", label="DRGN FN→TP vs TN→FP")
    ax.scatter(sub["cross_benchmark_smd"], y, marker="s", label="Five-gene FN→TP vs DRGN TN→FP")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["feature"])
    ax.set_xlabel("Standardized mean difference (group A - group B)")
    ax.set_title("Candidate variables for reliability-aware gating")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_uncertainty(df: pd.DataFrame, path: Path):
    order = ["FN_to_TP", "TN_to_FP", "FP_to_TN", "TP_to_FN"]
    rows = []
    for dataset in ["five_gene", "drgn"]:
        for transition in order:
            x = pd.to_numeric(
                df[(df["dataset"] == dataset) & (df["transition"] == transition)]["d2deep_uncertainty"],
                errors="coerce",
            ).dropna()
            if len(x) == 0:
                continue
            rows.append(
                {
                    "label": f"{dataset}\n{transition}",
                    "mean": float(x.mean()),
                    "sd": float(x.std()),
                }
            )
    if not rows:
        return
    plot_df = pd.DataFrame(rows)
    y = np.arange(len(plot_df))

    fig, ax = plt.subplots(figsize=(8.5, max(5.2, 0.45 * len(plot_df))))
    ax.errorbar(
        plot_df["mean"],
        y,
        xerr=plot_df["sd"].fillna(0),
        fmt="o",
        capsize=3,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["label"])
    ax.set_xlabel("D2Deep uncertainty 4p(1-p)")
    ax.set_title("D2Deep uncertainty in rescue/harm transitions")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()
    root = args.project_root.resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    reference_path = root / "scripts/40d_evaluate_final_five_gene_multiseed.py"
    if not reference_path.exists():
        raise FileNotFoundError(reference_path)

    reference = import_module_from_path("stage40d_reference", reference_path)

    out_dir = root / "outputs/final/stage43a_cross_benchmark_context_analysis"
    svg_dir = root / "svg"
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 150)
    print("STAGE 43A — CROSS-BENCHMARK RESCUE/HARM CONTEXT ANALYSIS")
    print("=" * 150)
    print(f"Device:        {device}")
    print(f"Protocol:      {PROTOCOL}")
    print(f"Split seed:    {SPLIT_SEED}")
    print(f"Model seeds:   {MODEL_SEEDS}")
    print("Primary scopes: Five-gene unseen=461; DRGN unseen=1662")
    print("Policy: descriptive analysis only; no external training/tuning.")

    # -------------------------------------------------------------------------
    # 1) Same-protocol five-gene inference
    # -------------------------------------------------------------------------
    print("\n[1/8] FIVE-GENE CANONICAL FROZEN INFERENCE")
    five_pred, five_metrics, five_reconstruction = run_five_gene_canonical(
        root=root,
        reference=reference,
        device=device,
        batch_size=args.batch_size,
        tolerance=args.reconstruction_tolerance,
    )

    five_pred.to_csv(
        out_dir / "five_gene_canonical_per_seed_predictions.csv", index=False
    )
    five_metrics.to_csv(out_dir / "five_gene_canonical_metrics.csv", index=False)
    five_reconstruction.to_csv(
        out_dir / "five_gene_canonical_reconstruction_qc.csv", index=False
    )

    # -------------------------------------------------------------------------
    # 2) DRGN canonical predictions from Stage42A + strict static context
    # -------------------------------------------------------------------------
    print("\n[2/8] LOAD DRGN CANONICAL PREDICTIONS")
    drgn_pred = load_drgn_canonical(root)
    drgn_pred.to_csv(
        out_dir / "drgn_canonical_per_seed_predictions_with_context.csv", index=False
    )

    # -------------------------------------------------------------------------
    # 3) Transition derivation
    # -------------------------------------------------------------------------
    print("\n[3/8] BUILD UNSEEN-MUTATION TRANSITIONS")
    five_pred = enrich_transition_features(five_pred)
    drgn_pred = enrich_transition_features(drgn_pred)

    five_unseen = focus_unseen(five_pred)
    drgn_unseen = focus_unseen(drgn_pred)

    if len(five_unseen) != EXPECTED_FIVE_GENE_UNSEEN * len(MODEL_SEEDS):
        raise RuntimeError(f"Unexpected five-gene unseen seed rows: {len(five_unseen)}")
    if len(drgn_unseen) != EXPECTED_DRGN_UNSEEN * len(MODEL_SEEDS):
        raise RuntimeError(f"Unexpected DRGN unseen seed rows: {len(drgn_unseen)}")

    combined = pd.concat([five_unseen, drgn_unseen], ignore_index=True, sort=False)
    combined.to_csv(out_dir / "combined_unseen_per_seed_transitions.csv", index=False)

    # -------------------------------------------------------------------------
    # 4) Transition counts / mutation-level summary
    # -------------------------------------------------------------------------
    print("\n[4/8] TRANSITION + MUTATION-LEVEL SUMMARIES")
    trans_summary = summarize_transitions(combined)
    trans_summary.to_csv(out_dir / "transition_summary.csv", index=False)

    mut_summary = mutation_level_summary(combined)

    # Mutation-level QC: each benchmark should collapse 5 seed rows to exactly
    # one row per unseen mutation.  This catches accidental NA-key loss or
    # duplicate identity construction immediately.
    mutation_counts = (
        mut_summary["dataset"]
        .value_counts(dropna=False)
        .to_dict()
    )
    print(f"Mutation-level rows by dataset: {mutation_counts}")
    if int(mutation_counts.get("five_gene", 0)) != EXPECTED_FIVE_GENE_UNSEEN:
        raise RuntimeError(
            "Five-gene mutation-level row count mismatch: "
            f"expected {EXPECTED_FIVE_GENE_UNSEEN}, got "
            f"{mutation_counts.get('five_gene', 0)}"
        )
    if int(mutation_counts.get("drgn", 0)) != EXPECTED_DRGN_UNSEEN:
        raise RuntimeError(
            "DRGN mutation-level row count mismatch: "
            f"expected {EXPECTED_DRGN_UNSEEN}, got "
            f"{mutation_counts.get('drgn', 0)}"
        )

    mut_summary.to_csv(out_dir / "mutation_level_summary.csv", index=False)

    # -------------------------------------------------------------------------
    # 5) Context summaries / effect sizes
    # -------------------------------------------------------------------------
    print("\n[5/8] NUMERIC + CATEGORICAL CONTEXT CONTRASTS")
    numeric_summary = summarize_numeric_by_transition(combined)
    numeric_summary.to_csv(
        out_dir / "numeric_context_transition_summary.csv", index=False
    )

    effects = effect_size_rows(combined)
    effects.to_csv(out_dir / "context_effect_sizes.csv", index=False)

    mutation_effects = mutation_level_effect_sizes(mut_summary)
    mutation_effects.to_csv(
        out_dir / "mutation_level_context_effect_sizes.csv", index=False
    )

    cat = categorical_enrichment(combined)
    cat.to_csv(out_dir / "categorical_context_enrichment.csv", index=False)

    # -------------------------------------------------------------------------
    # 6) Gate candidate variables
    # -------------------------------------------------------------------------
    print("\n[6/8] RANK SAFEGATE CANDIDATE VARIABLES")
    # Primary ranking uses UNIQUE MUTATIONS, not repeated seed-decisions.
    gate_candidates = build_mutation_level_gate_ranking(mutation_effects)
    gate_candidates.to_csv(out_dir / "gate_candidate_features.csv", index=False)

    # Keep the seed-decision ranking as a sensitivity analysis.
    gate_candidates_seedlevel = build_gate_candidate_ranking(effects)
    gate_candidates_seedlevel.to_csv(
        out_dir / "gate_candidate_features_seedlevel_sensitivity.csv", index=False
    )

    # -------------------------------------------------------------------------
    # 7) Top cases
    # -------------------------------------------------------------------------
    print("\n[7/8] TOP RESCUE / HARM CASES")
    five_top = mut_summary[
        (mut_summary["dataset"] == "five_gene")
        & (mut_summary["rescued_seed_count"] > 0)
    ].sort_values(
        ["rescued_seed_count", "net_rescue_seed_count", "delta_probability_mean"],
        ascending=[False, False, False],
    ).head(args.top_k)

    drgn_top = mut_summary[
        (mut_summary["dataset"] == "drgn")
        & (mut_summary["harmed_seed_count"] > 0)
    ].sort_values(
        ["harmed_seed_count", "net_rescue_seed_count", "abs_delta_logit_mean"],
        ascending=[False, True, False],
    ).head(args.top_k)

    five_top.to_csv(out_dir / "top_five_gene_rescued_unseen.csv", index=False)
    drgn_top.to_csv(out_dir / "top_drgn_harmed_unseen.csv", index=False)

    # -------------------------------------------------------------------------
    # 8) Figures / summary
    # -------------------------------------------------------------------------
    print("\n[8/8] FIGURES + SUMMARY")
    plot_net_rescue(
        trans_summary,
        svg_dir / "stage43a_net_rescue_by_benchmark.svg",
    )
    plot_gate_candidates(
        gate_candidates,
        svg_dir / "stage43a_gate_candidate_effect_sizes.svg",
        top_k=min(args.top_k, 16),
    )
    plot_uncertainty(
        combined,
        svg_dir / "stage43a_uncertainty_by_transition.svg",
    )

    # Console headline.
    transition_agg = (
        trans_summary.groupby("dataset", as_index=False)
        .agg(
            rescued_mean=("rescued", "mean"),
            harmed_mean=("harmed", "mean"),
            net_rescue_mean=("net_rescue", "mean"),
            fn_to_tp_mean=("FN_to_TP", "mean"),
            tn_to_fp_mean=("TN_to_FP", "mean"),
        )
    )

    print("\n" + "=" * 150)
    print("STAGE 43A — UNSEEN-MUTATION RESCUE/HARM HEADLINE")
    print("=" * 150)
    print(transition_agg.to_string(index=False))

    print("\nFIVE-GENE CANONICAL UNSEEN — MEAN DELTAS")
    five_unseen_metrics_console = five_metrics[
        five_metrics["scope"] == "unseen_mutation_461"
    ]
    if not five_unseen_metrics_console.empty:
        console_row = {
            metric: float(
                five_unseen_metrics_console[f"delta_{metric}"].mean()
            )
            for metric in [
                "bce_loss", "roc_auc", "pr_auc", "f1", "mcc",
                "accuracy", "precision", "recall", "specificity"
            ]
        }
        print(pd.DataFrame([console_row]).to_string(index=False))

    print("\nTOP SAFEGATE CANDIDATE VARIABLES")
    display_cols = [
        "feature",
        "drgn_rescue_vs_harm_smd",
        "cross_benchmark_smd",
        "robust_separation_score",
        "eligible_gate_input",
    ]
    print(gate_candidates[display_cols].head(15).to_string(index=False))

    # Five-gene canonical unseen metric headline.
    five_unseen_metrics = five_metrics[five_metrics["scope"] == "unseen_mutation_461"]
    metric_headline = {}
    if not five_unseen_metrics.empty:
        for metric in ["roc_auc", "pr_auc", "f1", "mcc", "recall"]:
            metric_headline[f"five_gene_canonical_unseen_delta_{metric}_mean"] = float(
                five_unseen_metrics[f"delta_{metric}"].mean()
            )

    summary = {
        "stage": "43A",
        "status": "COMPLETE",
        "protocol": PROTOCOL,
        "split_seed": SPLIT_SEED,
        "model_seeds": MODEL_SEEDS,
        "five_gene_unseen_mutations": EXPECTED_FIVE_GENE_UNSEEN,
        "drgn_unseen_mutations": EXPECTED_DRGN_UNSEEN,
        "analysis_policy": "descriptive only; no external fitting/tuning",
        "transition_headline": transition_agg.to_dict(orient="records"),
        "five_gene_canonical_metric_headline": metric_headline,
        "top_gate_candidate_features": gate_candidates[
            gate_candidates["eligible_gate_input"] == 1
        ].head(12).to_dict(orient="records"),
        "outputs": {
            "out_dir": str(out_dir),
            "svg_dir": str(svg_dir),
        },
    }

    with open(out_dir / "stage43a_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nSaved outputs:")
    for path in [
        out_dir / "five_gene_canonical_per_seed_predictions.csv",
        out_dir / "five_gene_canonical_metrics.csv",
        out_dir / "drgn_canonical_per_seed_predictions_with_context.csv",
        out_dir / "combined_unseen_per_seed_transitions.csv",
        out_dir / "transition_summary.csv",
        out_dir / "mutation_level_summary.csv",
        out_dir / "numeric_context_transition_summary.csv",
        out_dir / "context_effect_sizes.csv",
        out_dir / "mutation_level_context_effect_sizes.csv",
        out_dir / "categorical_context_enrichment.csv",
        out_dir / "gate_candidate_features.csv",
        out_dir / "gate_candidate_features_seedlevel_sensitivity.csv",
        out_dir / "top_five_gene_rescued_unseen.csv",
        out_dir / "top_drgn_harmed_unseen.csv",
        out_dir / "stage43a_summary.json",
        svg_dir / "stage43a_net_rescue_by_benchmark.svg",
        svg_dir / "stage43a_gate_candidate_effect_sizes.svg",
        svg_dir / "stage43a_uncertainty_by_transition.svg",
    ]:
        print(path)

    print("=" * 150)
    print("STAGE 43A: COMPLETE")
    print("=" * 150)


if __name__ == "__main__":
    main()
