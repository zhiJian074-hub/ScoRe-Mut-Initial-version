#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
41y_run_drgn_final_multiseed.py

Stage 41Y — Final DRGN Multi-Seed Frozen BioD2Deep Evaluation
==============================================================

This DRGN evaluator intentionally REUSES the exact frozen downstream pipeline
already validated by:

    scripts/40d_evaluate_final_five_gene_multiseed.py

It does not re-implement training-time preprocessing or model architecture.
Only the external DRGN input loader, DRGN evaluation scopes, and output paths
are DRGN-specific.

Frozen matched pipeline for each seed s:

    D2Deep_s
      + PhysChem_s
      + LocalEvolution_s
      + StructureV2_s
      + NoPairwiseCore_s
      + CompactTwoExpertAdaptive_s

Final formula:

    r_core = r_phys + r_evo + r_struct + delta_core

    z_final = z_d2deep + 0.2 * tanh(r_core + delta_semantic)

DRGN paired evaluation population:

    Context-ready full        : 2578
    Mutation-unseen           : 1662
    Exact-mutation-seen       :  916

Important scientific interpretation:

- context_ready_full contains exact training-mutation overlap and is therefore
  not described as an untouched independent test.
- mutation_unseen has zero exact mutation overlap and tests
  known-protein / unseen-mutation generalization.
- no context-ready unseen-protein mutations are available in this DRGN subset.

Critical implementation rule:

The 6608-row frozen training pool is used DIRECTLY for all training-time
preprocessing. This is exactly how Stage 37A / Stage 40D were implemented.
The 7510-row enriched master is NOT used to fit external preprocessing.

Also note:

The semantic checkpoint encoder input widths 13 and 18 are NOT the raw group
widths. The expert concatenates a 4D core anchor to each group:

    evolution group  9D + core anchor 4D = encoder input 13D
    regional group  14D + core anchor 4D = encoder input 18D

Run quick smoke test:

    python scripts/41y_run_drgn_final_multiseed.py --model-seeds 45

Run formal five-seed evaluation:

    python scripts/41y_run_drgn_final_multiseed.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch


# =============================================================================
# Frozen DRGN protocol
# =============================================================================

PROTOCOL = "mutation_grouped"
SPLIT_SEED = 42
DEFAULT_SEEDS = [42, 43, 44, 45, 46]

EXPECTED_FULL_DRGN = 3603
EXPECTED_READY = 2578
EXPECTED_UNSEEN = 1662
EXPECTED_SEEN = 916
EXPECTED_READY_PROTEINS = 131
EXPECTED_TRAINING_ROWS = 6608
EXPECTED_TRAIN_ROWS = 5946
EXPECTED_VAL_ROWS = 662

SCOPE_FULL = "context_ready_full_2578"
SCOPE_UNSEEN = "mutation_unseen_1662"
SCOPE_SEEN = "exact_mutation_seen_916"

HEADLINE_SCOPES = [
    SCOPE_FULL,
    SCOPE_UNSEEN,
    SCOPE_SEEN,
]


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )

    ap.add_argument(
        "--model-seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
    )

    ap.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    ap.add_argument(
        "--reconstruction-tolerance",
        type=float,
        default=3e-5,
    )

    return ap.parse_args()


# =============================================================================
# Import the already validated five-gene frozen pipeline
# =============================================================================

def import_stage40d(root: Path):
    source = (
        root
        / "scripts"
        / "40d_evaluate_final_five_gene_multiseed.py"
    )

    if not source.exists():
        raise FileNotFoundError(
            "Stage 40D reference evaluator not found: "
            f"{source}"
        )

    spec = importlib.util.spec_from_file_location(
        "biod2deep_stage40d_reference",
        source,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import Stage 40D reference: {source}"
        )

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    required = [
        "PHYS_COLS",
        "METRICS",
        "CORE_ANCHOR_DIM",
        "STRENGTH",
        "THRESHOLD",
        "get_train_val_indices",
        "compute_frozen_pipeline",
        "compute_metrics",
        "aggregate_absolute",
        "aggregate_deltas",
        "build_win_counts",
        "checkpoint_paths",
        "robust_torch_load",
    ]

    missing = [
        name
        for name in required
        if not hasattr(mod, name)
    ]

    if missing:
        raise RuntimeError(
            "Stage 40D reference interface changed. "
            f"Missing: {missing}"
        )

    if str(mod.PROTOCOL) != PROTOCOL:
        raise RuntimeError(
            f"Reference protocol mismatch: {mod.PROTOCOL}"
        )

    if int(mod.SPLIT_SEED) != SPLIT_SEED:
        raise RuntimeError(
            f"Reference split seed mismatch: {mod.SPLIT_SEED}"
        )

    return mod, source


# =============================================================================
# Small helpers
# =============================================================================

def as_bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)

    return (
        series
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "y"])
    )


def require_columns(
    df: pd.DataFrame,
    columns: List[str],
    name: str,
):
    missing = [
        c
        for c in columns
        if c not in df.columns
    ]

    if missing:
        raise RuntimeError(
            f"{name} missing required columns: {missing}"
        )


def validate_feature_rows(feature_rows: np.ndarray):
    if feature_rows.ndim != 1:
        raise RuntimeError(
            f"feature_rows must be 1D, got {feature_rows.shape}"
        )

    if len(feature_rows) != EXPECTED_READY:
        raise RuntimeError(
            f"Expected {EXPECTED_READY} strict rows, "
            f"got {len(feature_rows)}"
        )

    if len(np.unique(feature_rows)) != EXPECTED_READY:
        raise RuntimeError(
            "Strict DRGN feature_row contains duplicates."
        )

    if feature_rows.min() < 0 or feature_rows.max() >= EXPECTED_FULL_DRGN:
        raise RuntimeError(
            "Strict DRGN feature_row is out of range."
        )


# =============================================================================
# DRGN external loader
# =============================================================================

def load_drgn_inputs(
    root: Path,
    reference,
):
    feature_npz = (
        root
        / "data/features/d2deep/external/drgn_reproduced"
        / "drgn_d2deep_reproduced_2200.npz"
    )

    strict_master_path = (
        root
        / "data/features/biod2deep/external/drgn"
        / "drgn_biod2deep_strict_master.csv"
    )

    benchmark_manifest_path = (
        root
        / "data/interim/drgn_strict_benchmark_audit"
        / "drgn_strict_benchmark_manifest.csv"
    )

    for path in [
        feature_npz,
        strict_master_path,
        benchmark_manifest_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    d = np.load(
        feature_npz,
        allow_pickle=False,
    )

    if "X" not in d.files:
        raise RuntimeError(
            f"{feature_npz} missing X"
        )

    X_all = d["X"].astype(np.float32)

    if X_all.shape != (EXPECTED_FULL_DRGN, 2200):
        raise RuntimeError(
            f"Unexpected full DRGN D2Deep shape: {X_all.shape}"
        )

    strict = (
        pd.read_csv(strict_master_path)
        .reset_index(drop=True)
    )

    benchmark = (
        pd.read_csv(benchmark_manifest_path)
        .reset_index(drop=True)
    )

    if len(strict) != EXPECTED_READY:
        raise RuntimeError(
            f"Strict master expected {EXPECTED_READY}, "
            f"got {len(strict)}"
        )

    if len(benchmark) != EXPECTED_FULL_DRGN:
        raise RuntimeError(
            f"Benchmark manifest expected {EXPECTED_FULL_DRGN}, "
            f"got {len(benchmark)}"
        )

    require_columns(
        strict,
        [
            "feature_row",
            "source_row",
            "mutation_key",
            "uniprot",
            "AA_orig",
            "position",
            "AA_targ",
            "label",
            *reference.PHYS_COLS,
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
        ],
        "DRGN strict master",
    )

    require_columns(
        benchmark,
        [
            "feature_row",
            "source_row",
            "label",
            "exact_mutation_overlap",
            "strict_eval_group",
        ],
        "DRGN benchmark manifest",
    )

    # Exact Stage41N order is feature_row 0..3602.
    feature_rows = pd.to_numeric(
        strict["feature_row"],
        errors="raise",
    ).to_numpy(np.int64)

    validate_feature_rows(feature_rows)

    X_external = X_all[feature_rows]

    if not np.isfinite(X_external).all():
        raise RuntimeError(
            "Selected DRGN D2Deep features contain NaN/Inf."
        )

    benchmark_indexed = benchmark.set_index(
        "feature_row",
        drop=False,
    )

    if benchmark_indexed.index.duplicated().any():
        raise RuntimeError(
            "Benchmark manifest feature_row is not unique."
        )

    selected_benchmark = (
        benchmark_indexed
        .loc[feature_rows]
        .reset_index(drop=True)
    )

    # Strong row/label alignment.
    strict_source = pd.to_numeric(
        strict["source_row"],
        errors="raise",
    ).to_numpy(np.int64)

    bench_source = pd.to_numeric(
        selected_benchmark["source_row"],
        errors="raise",
    ).to_numpy(np.int64)

    if not np.array_equal(strict_source, bench_source):
        raise RuntimeError(
            "Strict master / benchmark source_row mismatch."
        )

    y = pd.to_numeric(
        strict["label"],
        errors="raise",
    ).to_numpy(np.int64)

    y_bench = pd.to_numeric(
        selected_benchmark["label"],
        errors="raise",
    ).to_numpy(np.int64)

    if not np.array_equal(y, y_bench):
        raise RuntimeError(
            "Strict master / benchmark label mismatch."
        )

    # If Stage41N NPZ contains y / row_ids, verify them too.
    if "y" in d.files:
        y_npz = d["y"].astype(np.int64)[feature_rows]
        if not np.array_equal(y, y_npz):
            raise RuntimeError(
                "Strict labels differ from Stage41N NPZ labels."
            )

    if "row_ids" in d.files:
        source_npz = d["row_ids"].astype(np.int64)[feature_rows]
        if not np.array_equal(strict_source, source_npz):
            raise RuntimeError(
                "Strict source_row differs from Stage41N NPZ row_ids."
            )

    exact_seen = as_bool_series(
        selected_benchmark["exact_mutation_overlap"]
    ).to_numpy(dtype=bool)

    n_seen = int(exact_seen.sum())
    n_unseen = int((~exact_seen).sum())

    if n_seen != EXPECTED_SEEN:
        raise RuntimeError(
            f"Expected exact-seen={EXPECTED_SEEN}, got {n_seen}"
        )

    if n_unseen != EXPECTED_UNSEEN:
        raise RuntimeError(
            f"Expected mutation-unseen={EXPECTED_UNSEEN}, got {n_unseen}"
        )

    external_df = strict.copy()

    # Stage40D pipeline expects binary_label naming.
    external_df["binary_label"] = y

    external_df["exact_mutation_overlap"] = exact_seen

    external_df["strict_eval_group"] = (
        selected_benchmark["strict_eval_group"]
        .astype(str)
        .to_numpy()
    )

    # Keep the old Stage40D membership semantics for traceability.
    external_df["generalization_membership"] = np.where(
        exact_seen,
        "seen_protein_seen_mutation",
        "seen_protein_unseen_mutation",
    )

    # Stage41P already created the exact raw PhysChem15 in frozen order.
    external_phys_raw = (
        external_df[reference.PHYS_COLS]
        .apply(pd.to_numeric, errors="raise")
        .to_numpy(np.float64)
    )

    if external_phys_raw.shape != (EXPECTED_READY, 15):
        raise RuntimeError(
            f"DRGN PhysChem shape mismatch: {external_phys_raw.shape}"
        )

    if not np.isfinite(external_phys_raw).all():
        raise RuntimeError(
            "DRGN PhysChem contains NaN/Inf."
        )

    if external_df["uniprot"].nunique() != EXPECTED_READY_PROTEINS:
        raise RuntimeError(
            "Unexpected strict-ready protein count: "
            f"{external_df['uniprot'].nunique()}"
        )

    return {
        "X_external": X_external,
        "external_df": external_df,
        "external_phys_raw": external_phys_raw,
        "feature_npz": feature_npz,
        "strict_master": strict_master_path,
        "benchmark_manifest": benchmark_manifest_path,
    }


# =============================================================================
# DRGN evaluation scopes
# =============================================================================

def evaluation_scopes(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    exact = as_bool_series(
        df["exact_mutation_overlap"]
    ).to_numpy(dtype=bool)

    scopes = {
        SCOPE_FULL: np.ones(
            len(df),
            dtype=bool,
        ),
        SCOPE_UNSEEN: ~exact,
        SCOPE_SEEN: exact,
    }

    expected = {
        SCOPE_FULL: EXPECTED_READY,
        SCOPE_UNSEEN: EXPECTED_UNSEEN,
        SCOPE_SEEN: EXPECTED_SEEN,
    }

    for name, mask in scopes.items():
        n = int(mask.sum())
        if n != expected[name]:
            raise RuntimeError(
                f"Scope {name}: expected {expected[name]}, got {n}"
            )

    return scopes


# =============================================================================
# Paired metrics / rescue analysis
# =============================================================================

def metric_rows_for_seed(
    *,
    reference,
    seed: int,
    y: np.ndarray,
    z_d2: np.ndarray,
    p_d2: np.ndarray,
    z_final: np.ndarray,
    p_final: np.ndarray,
    scopes: Dict[str, np.ndarray],
):
    metric_rows = []
    delta_rows = []

    for scope_name, mask in scopes.items():
        d2 = reference.compute_metrics(
            y[mask],
            p_d2[mask],
            z=z_d2[mask],
        )

        bio = reference.compute_metrics(
            y[mask],
            p_final[mask],
            z=z_final[mask],
        )

        metric_rows.append({
            "seed": int(seed),
            "scope": scope_name,
            "model": "D2Deep",
            **d2,
        })

        metric_rows.append({
            "seed": int(seed),
            "scope": scope_name,
            "model": "BioD2Deep_Compact",
            **bio,
        })

        delta = {
            "seed": int(seed),
            "scope": scope_name,
            "n": int(mask.sum()),
            "label0": int((y[mask] == 0).sum()),
            "label1": int((y[mask] == 1).sum()),
        }

        for metric in reference.METRICS:
            delta[f"delta_{metric}"] = (
                bio[metric] - d2[metric]
            )

        delta_rows.append(delta)

    return metric_rows, delta_rows


def rescue_rows_for_seed(
    *,
    seed: int,
    y: np.ndarray,
    p_d2: np.ndarray,
    p_bio: np.ndarray,
    scopes: Dict[str, np.ndarray],
    threshold: float,
):
    d2_pred = (p_d2 >= threshold).astype(int)
    bio_pred = (p_bio >= threshold).astype(int)

    rows = []

    for scope_name, mask in scopes.items():
        yy = y[mask]
        d2 = d2_pred[mask]
        bio = bio_pred[mask]

        d2_correct = d2 == yy
        bio_correct = bio == yy

        rescued = (~d2_correct) & bio_correct
        harmed = d2_correct & (~bio_correct)

        fn_to_tp = (
            (yy == 1)
            & (d2 == 0)
            & (bio == 1)
        )

        fp_to_tn = (
            (yy == 0)
            & (d2 == 1)
            & (bio == 0)
        )

        tp_to_fn = (
            (yy == 1)
            & (d2 == 1)
            & (bio == 0)
        )

        tn_to_fp = (
            (yy == 0)
            & (d2 == 0)
            & (bio == 1)
        )

        rows.append({
            "seed": int(seed),
            "scope": scope_name,
            "n": int(mask.sum()),
            "rescued": int(rescued.sum()),
            "harmed": int(harmed.sum()),
            "net_rescue": int(rescued.sum() - harmed.sum()),
            "fn_to_tp": int(fn_to_tp.sum()),
            "fp_to_tn": int(fp_to_tn.sum()),
            "tp_to_fn": int(tp_to_fn.sum()),
            "tn_to_fp": int(tn_to_fp.sum()),
        })

    return rows


def aggregate_rescue(rescue_df: pd.DataFrame) -> pd.DataFrame:
    value_cols = [
        "rescued",
        "harmed",
        "net_rescue",
        "fn_to_tp",
        "fp_to_tn",
        "tp_to_fn",
        "tn_to_fp",
    ]

    rows = []

    for scope, sub in rescue_df.groupby(
        "scope",
        sort=False,
    ):
        row = {
            "scope": scope,
            "n_seeds": int(sub["seed"].nunique()),
            "n": int(sub["n"].iloc[0]),
        }

        for col in value_cols:
            x = pd.to_numeric(
                sub[col],
                errors="raise",
            )
            row[f"{col}_mean"] = float(x.mean())
            row[f"{col}_sd"] = float(x.std(ddof=1))

        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# Semantic/checkpoint contract check
# =============================================================================

def validate_semantic_contract(
    *,
    reference,
    root: Path,
    seed: int,
    result: dict,
    device,
):
    names = result["semantic_feature_names"]

    evo_dim = len(
        names["evolution_semantics"]
    )
    region_dim = len(
        names["regional_context"]
    )

    paths = reference.checkpoint_paths(
        root,
        seed,
    )

    obj = reference.robust_torch_load(
        paths["semantic_ckpt"],
        device,
    )

    state = obj["model_state_dict"]

    evo_input = int(
        state[
            "experts.evolution_semantics.encoder.weight"
        ].shape[1]
    )

    region_input = int(
        state[
            "experts.regional_context.encoder.weight"
        ].shape[1]
    )

    expected_evo_input = (
        int(reference.CORE_ANCHOR_DIM)
        + evo_dim
    )

    expected_region_input = (
        int(reference.CORE_ANCHOR_DIM)
        + region_dim
    )

    if evo_input != expected_evo_input:
        raise RuntimeError(
            "Evolution semantic contract mismatch: "
            f"checkpoint={evo_input}, "
            f"core={reference.CORE_ANCHOR_DIM}, "
            f"group={evo_dim}"
        )

    if region_input != expected_region_input:
        raise RuntimeError(
            "Regional semantic contract mismatch: "
            f"checkpoint={region_input}, "
            f"core={reference.CORE_ANCHOR_DIM}, "
            f"group={region_dim}"
        )

    return {
        "seed": int(seed),
        "core_anchor_dim": int(reference.CORE_ANCHOR_DIM),
        "evolution_group_dim": evo_dim,
        "evolution_checkpoint_input_dim": evo_input,
        "regional_group_dim": region_dim,
        "regional_checkpoint_input_dim": region_input,
        "evolution_feature_names": names[
            "evolution_semantics"
        ],
        "regional_feature_names": names[
            "regional_context"
        ],
    }


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()
    root = args.project_root.resolve()

    reference, reference_source = import_stage40d(
        root
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print()
    print("=" * 180)
    print(
        "STAGE 41Y — FINAL DRGN MULTI-SEED "
        "FROZEN D2DEEP VS BIOD2DEEP"
    )
    print("=" * 180)
    print(f"Device:            {device}")
    print(f"Reference pipeline:{reference_source}")
    print(f"Protocol:          {PROTOCOL}")
    print(f"Split seed:        {SPLIT_SEED}")
    print(f"Model seeds:       {args.model_seeds}")
    print(f"Strength:          {reference.STRENGTH}")
    print(f"Threshold:         {reference.THRESHOLD}")
    print(
        "Implementation: exact Stage40D frozen pipeline; "
        "DRGN loader/scopes only are new."
    )

    # -------------------------------------------------------------------------
    # Frozen training population — use directly, exactly as Stage37A/40D.
    # -------------------------------------------------------------------------

    training_pool_path = (
        root
        / "data/processed/training"
        / "d2deep_training_pool_2200.csv"
    )

    training_feature_path = (
        root
        / "data/features/d2deep"
        / "d2deep_official_2200.npz"
    )

    split_path = (
        root
        / "data/processed/splits"
        / f"d2deep_split_indices_seed{SPLIT_SEED}.npz"
    )

    for path in [
        training_pool_path,
        training_feature_path,
        split_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    training_pool = (
        pd.read_csv(training_pool_path)
        .reset_index(drop=True)
    )

    if len(training_pool) != EXPECTED_TRAINING_ROWS:
        raise RuntimeError(
            f"Frozen training pool expected "
            f"{EXPECTED_TRAINING_ROWS}, got {len(training_pool)}"
        )

    # These exact biological-context columns must already be present because
    # Stage37A trained directly from this frozen pool.
    require_columns(
        training_pool,
        [
            *reference.PHYS_COLS,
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
        ],
        "Frozen 6608 training pool",
    )

    train_npz = np.load(
        training_feature_path,
        allow_pickle=False,
    )

    X_training = train_npz["X"].astype(
        np.float32
    )
    y_training = train_npz["y"].astype(
        np.int64
    )

    if X_training.shape != (
        EXPECTED_TRAINING_ROWS,
        2200,
    ):
        raise RuntimeError(
            f"Training feature shape mismatch: "
            f"{X_training.shape}"
        )

    if len(y_training) != EXPECTED_TRAINING_ROWS:
        raise RuntimeError(
            "Training label length mismatch."
        )

    splits = np.load(
        split_path,
        allow_pickle=False,
    )

    train_idx, val_idx = (
        reference.get_train_val_indices(
            splits
        )
    )

    if len(train_idx) != EXPECTED_TRAIN_ROWS:
        raise RuntimeError(
            f"Frozen train rows expected {EXPECTED_TRAIN_ROWS}, "
            f"got {len(train_idx)}"
        )

    if len(val_idx) != EXPECTED_VAL_ROWS:
        raise RuntimeError(
            f"Frozen val rows expected {EXPECTED_VAL_ROWS}, "
            f"got {len(val_idx)}"
        )

    if len(
        set(train_idx.tolist())
        & set(val_idx.tolist())
    ) != 0:
        raise RuntimeError(
            "Frozen train/val row overlap detected."
        )

    print()
    print("FROZEN TRAINING CONTRACT")
    print("-" * 180)
    print(f"Training pool: {training_pool_path}")
    print(f"Rows:          {len(training_pool)}")
    print(f"Train / val:   {len(train_idx)} / {len(val_idx)}")
    print(
        "Semantic fitting source: frozen 6608 training pool DIRECTLY "
        "(not 7510 enriched master)."
    )

    # -------------------------------------------------------------------------
    # DRGN context-ready external inputs.
    # -------------------------------------------------------------------------

    drgn = load_drgn_inputs(
        root,
        reference,
    )

    X_external = drgn["X_external"]
    external_df = drgn["external_df"]
    external_phys_raw = drgn[
        "external_phys_raw"
    ]

    y_external = pd.to_numeric(
        external_df["binary_label"],
        errors="raise",
    ).to_numpy(np.int64)

    scopes = evaluation_scopes(
        external_df
    )

    print()
    print("DRGN BENCHMARK")
    print("-" * 180)
    print(f"Context-ready rows:     {len(external_df)}")
    print(
        f"Context-ready proteins: "
        f"{external_df['uniprot'].nunique()}"
    )
    print(
        f"Exact mutation seen:    "
        f"{int(external_df['exact_mutation_overlap'].sum())}"
    )
    print(
        f"Mutation unseen:        "
        f"{int((~external_df['exact_mutation_overlap']).sum())}"
    )
    print(
        "Labels:                 "
        f"{pd.Series(y_external).value_counts().sort_index().to_dict()}"
    )

    # -------------------------------------------------------------------------
    # Matched frozen seeds.
    # -------------------------------------------------------------------------

    prediction_frames = []
    metric_rows = []
    delta_rows = []
    rescue_rows = []
    reconstruction_rows = []
    semantic_contract_rows = []

    base_meta_cols = [
        col
        for col in [
            "feature_row",
            "source_row",
            "mutation_key",
            "uniprot",
            "AA_orig",
            "position",
            "AA_targ",
            "binary_label",
            "exact_mutation_overlap",
            "strict_eval_group",
            "generalization_membership",
        ]
        if col in external_df.columns
    ]

    for seed in args.model_seeds:
        print()
        print("#" * 180)
        print(f"FROZEN SEED {seed}")
        print("#" * 180)

        result = reference.compute_frozen_pipeline(
            seed=int(seed),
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
            batch_size=args.batch_size,
            tolerance=args.reconstruction_tolerance,
        )

        reconstruction_rows.append(
            result["reconstruction"]
        )

        semantic_contract = validate_semantic_contract(
            reference=reference,
            root=root,
            seed=int(seed),
            result=result,
            device=device,
        )
        semantic_contract_rows.append(
            semantic_contract
        )

        print(
            "Semantic contract: "
            f"evolution group "
            f"{semantic_contract['evolution_group_dim']}D + "
            f"core {semantic_contract['core_anchor_dim']}D = "
            f"checkpoint input "
            f"{semantic_contract['evolution_checkpoint_input_dim']}D; "
            f"regional group "
            f"{semantic_contract['regional_group_dim']}D + "
            f"core {semantic_contract['core_anchor_dim']}D = "
            f"checkpoint input "
            f"{semantic_contract['regional_checkpoint_input_dim']}D"
        )

        d2_pred = (
            result["p_d2"]
            >= reference.THRESHOLD
        ).astype(int)

        bio_pred = (
            result["p_final"]
            >= reference.THRESHOLD
        ).astype(int)

        d2_correct = d2_pred == y_external
        bio_correct = bio_pred == y_external

        pred_df = external_df[
            base_meta_cols
        ].copy()

        pred_df.insert(
            0,
            "seed",
            int(seed),
        )

        pred_df["d2deep_logit"] = result[
            "z_d2"
        ]
        pred_df["d2deep_probability"] = result[
            "p_d2"
        ]
        pred_df["d2deep_prediction"] = d2_pred

        pred_df["biod2deep_logit"] = result[
            "z_final"
        ]
        pred_df["biod2deep_probability"] = result[
            "p_final"
        ]
        pred_df["biod2deep_prediction"] = bio_pred

        pred_df["delta_probability"] = (
            result["p_final"]
            - result["p_d2"]
        )

        pred_df["d2deep_correct"] = (
            d2_correct.astype(int)
        )
        pred_df["biod2deep_correct"] = (
            bio_correct.astype(int)
        )
        pred_df["rescued"] = (
            (~d2_correct & bio_correct)
            .astype(int)
        )
        pred_df["harmed"] = (
            (d2_correct & ~bio_correct)
            .astype(int)
        )

        pred_df["r_phys"] = result["r_phys"]
        pred_df["r_evo"] = result["r_evo"]
        pred_df["r_struct"] = result["r_struct"]
        pred_df["delta_core"] = result[
            "delta_core"
        ]
        pred_df["r_core"] = result["r_core"]
        pred_df["delta_semantic"] = result[
            "delta_semantic"
        ]
        pred_df["gate_evolution_semantics"] = (
            result["gate_evolution"]
        )
        pred_df["gate_regional_context"] = (
            result["gate_region"]
        )
        pred_df["expert_evolution_semantics"] = (
            result["expert_evolution"]
        )
        pred_df["expert_regional_context"] = (
            result["expert_region"]
        )

        prediction_frames.append(pred_df)

        mr, dr = metric_rows_for_seed(
            reference=reference,
            seed=int(seed),
            y=y_external,
            z_d2=result["z_d2"],
            p_d2=result["p_d2"],
            z_final=result["z_final"],
            p_final=result["p_final"],
            scopes=scopes,
        )

        metric_rows += mr
        delta_rows += dr

        rescue_rows += rescue_rows_for_seed(
            seed=int(seed),
            y=y_external,
            p_d2=result["p_d2"],
            p_bio=result["p_final"],
            scopes=scopes,
            threshold=float(reference.THRESHOLD),
        )

        # Main per-seed headline: mutation-unseen first.
        unseen_mask = scopes[SCOPE_UNSEEN]

        d2_main = reference.compute_metrics(
            y_external[unseen_mask],
            result["p_d2"][unseen_mask],
            z=result["z_d2"][unseen_mask],
        )

        bio_main = reference.compute_metrics(
            y_external[unseen_mask],
            result["p_final"][unseen_mask],
            z=result["z_final"][unseen_mask],
        )

        print(
            f"Seed {seed} | Mutation-unseen N={EXPECTED_UNSEEN} | "
            f"AUROC {d2_main['roc_auc']:.6f} -> "
            f"{bio_main['roc_auc']:.6f} "
            f"(Δ {bio_main['roc_auc'] - d2_main['roc_auc']:+.6f}) | "
            f"AUPRC {d2_main['pr_auc']:.6f} -> "
            f"{bio_main['pr_auc']:.6f} "
            f"(Δ {bio_main['pr_auc'] - d2_main['pr_auc']:+.6f}) | "
            f"F1 {d2_main['f1']:.6f} -> "
            f"{bio_main['f1']:.6f} "
            f"(Δ {bio_main['f1'] - d2_main['f1']:+.6f}) | "
            f"MCC {d2_main['mcc']:.6f} -> "
            f"{bio_main['mcc']:.6f} "
            f"(Δ {bio_main['mcc'] - d2_main['mcc']:+.6f})"
        )

    # -------------------------------------------------------------------------
    # Aggregate.
    # -------------------------------------------------------------------------

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    per_seed_metrics = pd.DataFrame(
        metric_rows
    )

    paired_deltas = pd.DataFrame(
        delta_rows
    )

    reconstruction_qc = pd.DataFrame(
        reconstruction_rows
    )

    semantic_contract_df = pd.DataFrame([
        {
            k: v
            for k, v in row.items()
            if k not in {
                "evolution_feature_names",
                "regional_feature_names",
            }
        }
        for row in semantic_contract_rows
    ])

    rescue_df = pd.DataFrame(
        rescue_rows
    )

    aggregate = reference.aggregate_absolute(
        per_seed_metrics
    )

    delta_aggregate = reference.aggregate_deltas(
        paired_deltas
    )

    win_counts = reference.build_win_counts(
        paired_deltas
    )

    rescue_aggregate = aggregate_rescue(
        rescue_df
    )

    # -------------------------------------------------------------------------
    # Save.
    # -------------------------------------------------------------------------

    out_dir = (
        root
        / "outputs/final/drgn_biod2deep/frozen_multiseed"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    paths = {
        "predictions": out_dir / "per_seed_predictions.csv",
        "per_seed_metrics": out_dir / "per_seed_metrics.csv",
        "paired_deltas": out_dir / "paired_deltas.csv",
        "aggregate_metrics": out_dir / "aggregate_metrics.csv",
        "paired_delta_aggregate": out_dir / "paired_delta_aggregate.csv",
        "win_counts": out_dir / "win_counts.csv",
        "rescue_per_seed": out_dir / "rescue_per_seed.csv",
        "rescue_aggregate": out_dir / "rescue_aggregate.csv",
        "reconstruction_qc": out_dir / "reconstruction_qc.csv",
        "semantic_contract": out_dir / "semantic_contract.csv",
        "semantic_feature_schema": out_dir / "semantic_feature_schema.json",
        "summary": out_dir / "evaluation_summary.json",
    }

    predictions.to_csv(
        paths["predictions"],
        index=False,
    )
    per_seed_metrics.to_csv(
        paths["per_seed_metrics"],
        index=False,
    )
    paired_deltas.to_csv(
        paths["paired_deltas"],
        index=False,
    )
    aggregate.to_csv(
        paths["aggregate_metrics"],
        index=False,
    )
    delta_aggregate.to_csv(
        paths["paired_delta_aggregate"],
        index=False,
    )
    win_counts.to_csv(
        paths["win_counts"],
        index=False,
    )
    rescue_df.to_csv(
        paths["rescue_per_seed"],
        index=False,
    )
    rescue_aggregate.to_csv(
        paths["rescue_aggregate"],
        index=False,
    )
    reconstruction_qc.to_csv(
        paths["reconstruction_qc"],
        index=False,
    )
    semantic_contract_df.to_csv(
        paths["semantic_contract"],
        index=False,
    )

    schema = {
        "core_anchor_dim": int(reference.CORE_ANCHOR_DIM),
        "evolution_semantics": {
            "group_dim": len(
                semantic_contract_rows[0][
                    "evolution_feature_names"
                ]
            ),
            "checkpoint_input_dim": int(
                semantic_contract_rows[0][
                    "evolution_checkpoint_input_dim"
                ]
            ),
            "feature_names": semantic_contract_rows[0][
                "evolution_feature_names"
            ],
        },
        "regional_context": {
            "group_dim": len(
                semantic_contract_rows[0][
                    "regional_feature_names"
                ]
            ),
            "checkpoint_input_dim": int(
                semantic_contract_rows[0][
                    "regional_checkpoint_input_dim"
                ]
            ),
            "feature_names": semantic_contract_rows[0][
                "regional_feature_names"
            ],
        },
    }

    paths["semantic_feature_schema"].write_text(
        json.dumps(
            schema,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = {
        "experiment": (
            "Stage 41Y - DRGN Multi-Seed Frozen "
            "D2Deep vs Compact BioD2Deep"
        ),
        "reference_pipeline": str(
            reference_source
        ),
        "benchmark_role": (
            "context-available paired downstream benchmark; "
            "mutation_unseen is the primary zero-exact-mutation-overlap "
            "generalization subset"
        ),
        "architecture_frozen": True,
        "external_finetuning": False,
        "external_threshold_tuning": False,
        "external_calibration": False,
        "external_checkpoint_selection": False,
        "protocol": PROTOCOL,
        "split_seed": SPLIT_SEED,
        "model_seeds": [
            int(x)
            for x in args.model_seeds
        ],
        "strength": float(reference.STRENGTH),
        "threshold": float(reference.THRESHOLD),
        "n_context_ready": EXPECTED_READY,
        "n_mutation_unseen": EXPECTED_UNSEEN,
        "n_exact_mutation_seen": EXPECTED_SEEN,
        "n_context_ready_proteins": EXPECTED_READY_PROTEINS,
        "training_population": str(
            training_pool_path
        ),
        "training_preprocessing_policy": (
            "fit on frozen mutation_grouped training indices only; "
            "external DRGN transform-only"
        ),
        "drgn_inputs": {
            "d2deep_npz": str(drgn["feature_npz"]),
            "strict_master": str(drgn["strict_master"]),
            "benchmark_manifest": str(drgn["benchmark_manifest"]),
        },
        "reconstruction_qc": reconstruction_qc.to_dict(
            orient="records"
        ),
        "semantic_schema": schema,
        "outputs": {
            key: str(value)
            for key, value in paths.items()
            if key != "summary"
        },
    }

    paths["summary"].write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # Console result blocks.
    # -------------------------------------------------------------------------

    print()
    print("=" * 180)
    print(
        "AGGREGATE MEAN ± SD — DRGN PAIRED SCOPES"
    )
    print("=" * 180)
    print(
        aggregate[
            aggregate["scope"].isin(
                HEADLINE_SCOPES
            )
        ].to_string(index=False)
    )

    print()
    print("=" * 180)
    print(
        "PAIRED DELTA AGGREGATE — BIOD2DEEP MINUS D2DEEP"
    )
    print("=" * 180)
    print(
        delta_aggregate[
            delta_aggregate["scope"].isin(
                HEADLINE_SCOPES
            )
        ].to_string(index=False)
    )

    print()
    print("=" * 180)
    print("WIN COUNTS — CORE METRICS")
    print("=" * 180)

    core_metrics = [
        "bce_loss",
        "roc_auc",
        "pr_auc",
        "f1",
        "mcc",
        "recall",
    ]

    print(
        win_counts[
            win_counts["metric"].isin(
                core_metrics
            )
            & win_counts["scope"].isin(
                HEADLINE_SCOPES
            )
        ].to_string(index=False)
    )

    print()
    print("=" * 180)
    print("RESCUE ANALYSIS")
    print("=" * 180)
    print(
        rescue_aggregate.to_string(
            index=False
        )
    )

    print()
    print("=" * 180)
    print("RECONSTRUCTION QC")
    print("=" * 180)
    print(
        reconstruction_qc.to_string(
            index=False
        )
    )

    print()
    print("=" * 180)
    print("SEMANTIC CONTRACT")
    print("=" * 180)
    print(
        semantic_contract_df.to_string(
            index=False
        )
    )

    print()
    print("SAVED FILES")
    print("-" * 180)
    for path in paths.values():
        print(path)

    print()
    print("=" * 180)
    print("STAGE 41Y: COMPLETE")
    print("=" * 180)


if __name__ == "__main__":
    main()
