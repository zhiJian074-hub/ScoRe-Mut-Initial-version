#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 43D-11B — Mutation-Level ProteoCast Heterogeneity & Local-Contrast Audit

NO TRAINING.
NO MODEL SELECTION.
NO HYPERPARAMETER TUNING.

Parent evidence
---------------
Stage43D-11A rejected the hypothesis that DRGN failure is mainly caused by
cross-protein score comparability.

The new question is mutation-level:

    Which local ProteoCast contexts help a mutation prediction,
    and which contexts systematically create harmful correction?

Primary objects
---------------
Fair five-seed mean-logit arms:

    D2Deep
    PhysChemOnly
    ProteoCastOnly
    CurrentBio
    Stage43D-9A

Per-sample signed utility
-------------------------
For a model correction:

    delta_z = z_model - z_reference

define:

    signed_utility =
        (2*y - 1) * delta_z

Thus:
    signed_utility > 0  -> correction moves toward the true class
    signed_utility < 0  -> correction moves away from the true class

We audit:
    PhysChemOnly - D2Deep
    ProteoCastOnly - D2Deep
    CurrentBio - D2Deep
    Stage43D9A - CurrentBio
    Stage43D9A - D2Deep

Mutation-level ProteoCast descriptors
-------------------------------------
Frozen Stage9A features:
    r_evo
    gemme_variant_score
    gemme_segment_mean
    local_confidence
    r_struct
    plddt_01
    delta_core
    delta_semantic

Derived mutation-relative descriptors:
    gemme_local_contrast =
        gemme_variant_score - gemme_segment_mean

    gemme_local_abs_contrast =
        abs(gemme_local_contrast)

    confidence_weighted_gemme_contrast =
        gemme_local_contrast * clipped(local_confidence)

    context_disagreement =
        abs(r_evo - r_struct)

    core_semantic_disagreement =
        abs(delta_core - delta_semantic)

Source-agreement regimes
------------------------
Using TRUE-LABEL SIGN only for post-hoc diagnosis:

    phys_help_pc_help
    phys_help_pc_harm
    phys_harm_pc_help
    phys_harm_pc_harm

This is NOT used to fit/select any model.

D2Deep confidence bins
----------------------
By abs(z_d2):
    [0,0.25)
    [0.25,0.5)
    [0.5,1.0)
    [1.0,2.0)
    [2.0,+inf)

This checks whether harmful biological correction is concentrated near the
D2Deep decision/ranking boundary.

Feature utility association
---------------------------
For every feature/derived descriptor, report:
    mean in helpful corrections
    mean in harmful corrections
    standardized mean difference
    Spearman correlation with signed utility
    AUROC for distinguishing helpful vs harmful context
        reported as raw AUROC and orientation-free max(AUC,1-AUC)

Important:
    These are diagnostic associations only.
    External labels are not used for fitting or model selection.

Decision rule
-------------
If GEMME local-contrast descriptors are more consistently associated with
beneficial utility than absolute GEMME values across Internal/Five-Gene/DRGN,
the next architecture is:

    Stage43D-11C — Mutation-Relative ProteoCast Representation

using local contrast/reliability features, trained INTERNAL-only, with the
same frozen hard acceptance guardrails.

Run
---
cd D:\\1\\D2Deep-PLUS\\pythonProject

python .\\scripts\\02\\43d11b_audit_mutation_level_proteocast_heterogeneity.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    from scipy.stats import spearmanr
except Exception:
    spearmanr = None

try:
    from sklearn.metrics import roc_auc_score
except Exception:
    roc_auc_score = None


PROTOCOL = "canonical_grouped"
SPLIT_SEED = 42
SEEDS = [42, 43, 44, 45, 46]

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662

STRENGTH = 0.2

MODELS = [
    "D2Deep",
    "PhysChemOnly",
    "ProteoCastOnly",
    "CurrentBio",
    "Stage43D9A",
]

UTILITY_COMPARISONS = [
    (
        "PhysChemOnly_minus_D2Deep",
        "D2Deep",
        "PhysChemOnly",
    ),
    (
        "ProteoCastOnly_minus_D2Deep",
        "D2Deep",
        "ProteoCastOnly",
    ),
    (
        "CurrentBio_minus_D2Deep",
        "D2Deep",
        "CurrentBio",
    ),
    (
        "Stage43D9A_minus_CurrentBio",
        "CurrentBio",
        "Stage43D9A",
    ),
    (
        "Stage43D9A_minus_D2Deep",
        "D2Deep",
        "Stage43D9A",
    ),
]

BASE_FEATURES = [
    "r_evo",
    "gemme_variant_score",
    "gemme_segment_mean",
    "local_confidence",
    "r_struct",
    "plddt_01",
    "delta_core",
    "delta_semantic",
]

D2_BINS = [
    (0.0, 0.25, "[0,0.25)"),
    (0.25, 0.50, "[0.25,0.50)"),
    (0.50, 1.00, "[0.50,1.00)"),
    (1.00, 2.00, "[1.00,2.00)"),
    (2.00, np.inf, "[2.00,+inf)"),
]


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )

    ap.add_argument(
        "--model-seeds",
        nargs="+",
        type=int,
        default=SEEDS,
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


def import_module_from_path(name: str, path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import: {path}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sigmoid_np(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (
        1.0 + np.exp(
            -np.clip(z, -60.0, 60.0)
        )
    )


def safe_numeric_series(df, column):
    if column not in df.columns:
        raise RuntimeError(
            f"Required ProteoCast feature missing: {column}. "
            f"Available columns={list(df.columns)}"
        )

    return pd.to_numeric(
        df[column],
        errors="raise",
    ).to_numpy(np.float64)


def build_mutation_descriptor_frame(raw_frame: pd.DataFrame):
    out = pd.DataFrame(index=np.arange(len(raw_frame)))

    for col in BASE_FEATURES:
        out[col] = safe_numeric_series(
            raw_frame,
            col,
        )

    contrast = (
        out["gemme_variant_score"].to_numpy(np.float64)
        - out["gemme_segment_mean"].to_numpy(np.float64)
    )

    local_conf = out["local_confidence"].to_numpy(np.float64)

    # local_confidence may be probability-like or standardized/raw.
    # For the diagnostic interaction, use a bounded monotone transform so the
    # multiplication remains stable without fitting any external parameter.
    conf01 = 1.0 / (
        1.0 + np.exp(
            -np.clip(local_conf, -20.0, 20.0)
        )
    )

    out["gemme_local_contrast"] = contrast
    out["gemme_local_abs_contrast"] = np.abs(contrast)
    out["confidence_weighted_gemme_contrast"] = contrast * conf01

    out["context_disagreement"] = np.abs(
        out["r_evo"].to_numpy(np.float64)
        - out["r_struct"].to_numpy(np.float64)
    )

    out["core_semantic_disagreement"] = np.abs(
        out["delta_core"].to_numpy(np.float64)
        - out["delta_semantic"].to_numpy(np.float64)
    )

    out["proteocast_context_magnitude"] = np.sqrt(
        np.mean(
            np.square(
                out[BASE_FEATURES].to_numpy(np.float64)
            ),
            axis=1,
        )
    )

    if not np.all(
        np.isfinite(
            out.to_numpy(np.float64)
        )
    ):
        raise RuntimeError(
            "Non-finite mutation descriptor values."
        )

    return out


def construct_arms(
    *,
    stage9a,
    audit,
    mod43b,
    parent_model,
    parent_fallback,
    pc_prep,
    seed,
    benchmark,
    df,
    result,
    device,
    tolerance,
):
    raw, _ = mod43b.build_gate_raw_frame(
        df,
        result,
        plddt_mode=pc_prep["plddt_mode"],
    )

    sources, qc = audit.build_grouped_sources(
        seed=seed,
        benchmark=benchmark,
        result=result,
        raw_frame=raw,
        tolerance=tolerance,
    )

    X_pc = stage9a.transform_pc_features(
        stage9a.extract_pc_feature_frame(raw),
        pc_prep,
    )

    (
        _,
        _,
        z_parent,
        _,
    ) = stage9a.infer_expert(
        model=parent_model,
        identity_fallback=parent_fallback,
        X_pc=X_pc,
        z_d2=result["z_d2"],
        r_phys=sources["r_phys"],
        r_pc_base=sources["r_proteocast"],
        device=device,
    )

    z_d2 = np.asarray(
        result["z_d2"],
        dtype=np.float64,
    )

    r_phys = np.asarray(
        sources["r_phys"],
        dtype=np.float64,
    )

    r_pc = np.asarray(
        sources["r_proteocast"],
        dtype=np.float64,
    )

    arms = {
        "D2Deep": z_d2,
        "PhysChemOnly": (
            z_d2
            + STRENGTH * np.tanh(r_phys)
        ),
        "ProteoCastOnly": (
            z_d2
            + STRENGTH * np.tanh(r_pc)
        ),
        "CurrentBio": np.asarray(
            result["z_final"],
            dtype=np.float64,
        ),
        "Stage43D9A": np.asarray(
            z_parent,
            dtype=np.float64,
        ),
    }

    descriptors = build_mutation_descriptor_frame(
        raw
    )

    return (
        arms,
        descriptors,
        qc,
    )


def standardized_mean_difference(
    helpful: np.ndarray,
    harmful: np.ndarray,
):
    helpful = np.asarray(helpful, dtype=np.float64)
    harmful = np.asarray(harmful, dtype=np.float64)

    if (
        len(helpful) < 2
        or len(harmful) < 2
    ):
        return np.nan

    mean_diff = (
        float(np.mean(helpful))
        - float(np.mean(harmful))
    )

    var_h = float(
        np.var(helpful, ddof=1)
    )

    var_d = float(
        np.var(harmful, ddof=1)
    )

    pooled = np.sqrt(
        max(
            0.0,
            (
                (len(helpful) - 1) * var_h
                + (len(harmful) - 1) * var_d
            )
            / (
                len(helpful)
                + len(harmful)
                - 2
            ),
        )
    )

    if pooled < 1e-12:
        return 0.0

    return mean_diff / pooled


def safe_spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    if (
        len(x) < 3
        or np.std(x) < 1e-12
        or np.std(y) < 1e-12
    ):
        return np.nan

    if spearmanr is None:
        rx = pd.Series(x).rank().to_numpy(np.float64)
        ry = pd.Series(y).rank().to_numpy(np.float64)
        return float(
            np.corrcoef(rx, ry)[0, 1]
        )

    r = spearmanr(
        x,
        y,
        nan_policy="omit",
    ).statistic

    return float(r)


def safe_help_harm_auc(feature, helpful_mask):
    feature = np.asarray(
        feature,
        dtype=np.float64,
    )

    helpful_mask = np.asarray(
        helpful_mask,
        dtype=bool,
    )

    valid = np.isfinite(feature)

    x = feature[valid]
    y = helpful_mask[valid].astype(np.int64)

    if (
        len(np.unique(y)) < 2
        or len(x) < 4
    ):
        return (
            np.nan,
            np.nan,
        )

    if roc_auc_score is None:
        # Mann-Whitney equivalent fallback using ranks.
        ranks = pd.Series(x).rank(
            method="average"
        ).to_numpy(np.float64)

        pos = ranks[y == 1]
        n_pos = len(pos)
        n_neg = int(np.sum(y == 0))

        auc = (
            np.sum(pos)
            - n_pos * (n_pos + 1) / 2.0
        ) / (
            n_pos * n_neg
        )
    else:
        auc = roc_auc_score(
            y,
            x,
        )

    auc = float(auc)

    return (
        auc,
        max(
            auc,
            1.0 - auc,
        ),
    )


def build_utility_rows(
    *,
    benchmark,
    scope,
    y,
    z_lookup,
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    sign = (
        2.0 * y
        - 1.0
    )

    rows = []

    utilities = {}

    for (
        comparison,
        reference_name,
        candidate_name,
    ) in UTILITY_COMPARISONS:
        delta_z = (
            np.asarray(
                z_lookup[candidate_name],
                dtype=np.float64,
            )
            - np.asarray(
                z_lookup[reference_name],
                dtype=np.float64,
            )
        )

        utility = (
            sign
            * delta_z
        )

        utilities[
            comparison
        ] = utility

        rows.append({
            "benchmark": benchmark,
            "scope": scope,
            "comparison": comparison,
            "n": int(
                len(y)
            ),
            "signed_utility_mean": float(
                np.mean(utility)
            ),
            "signed_utility_abs_mean": float(
                np.mean(
                    np.abs(utility)
                )
            ),
            "helpful_fraction": float(
                np.mean(
                    utility > 0.0
                )
            ),
            "harmful_fraction": float(
                np.mean(
                    utility < 0.0
                )
            ),
            "neutral_fraction": float(
                np.mean(
                    utility == 0.0
                )
            ),
            "helpful_utility_mean": (
                float(
                    np.mean(
                        utility[
                            utility > 0.0
                        ]
                    )
                )
                if np.any(
                    utility > 0.0
                )
                else np.nan
            ),
            "harmful_utility_mean": (
                float(
                    np.mean(
                        utility[
                            utility < 0.0
                        ]
                    )
                )
                if np.any(
                    utility < 0.0
                )
                else np.nan
            ),
        })

    return (
        pd.DataFrame(rows),
        utilities,
    )


def build_d2_bin_rows(
    *,
    benchmark,
    scope,
    y,
    z_d2,
    utilities,
):
    abs_z = np.abs(
        np.asarray(
            z_d2,
            dtype=np.float64,
        )
    )

    rows = []

    for comparison, utility in utilities.items():
        for lo, hi, label in D2_BINS:
            mask = (
                abs_z >= lo
            )

            if np.isfinite(hi):
                mask &= (
                    abs_z < hi
                )

            n = int(
                np.sum(mask)
            )

            if n == 0:
                continue

            u = utility[
                mask
            ]

            rows.append({
                "benchmark": benchmark,
                "scope": scope,
                "comparison": comparison,
                "d2_abs_logit_bin": label,
                "n": n,
                "signed_utility_mean": float(
                    np.mean(u)
                ),
                "helpful_fraction": float(
                    np.mean(
                        u > 0.0
                    )
                ),
                "harmful_fraction": float(
                    np.mean(
                        u < 0.0
                    )
                ),
            })

    return pd.DataFrame(
        rows
    )


def build_source_regime_rows(
    *,
    benchmark,
    scope,
    z_lookup,
    y,
    descriptors,
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    sign = (
        2.0 * y
        - 1.0
    )

    phys_utility = (
        sign
        * (
            z_lookup["PhysChemOnly"]
            - z_lookup["D2Deep"]
        )
    )

    pc_utility = (
        sign
        * (
            z_lookup["ProteoCastOnly"]
            - z_lookup["D2Deep"]
        )
    )

    regimes = np.full(
        len(y),
        "neutral",
        dtype=object,
    )

    phys_help = (
        phys_utility > 0.0
    )

    pc_help = (
        pc_utility > 0.0
    )

    phys_harm = (
        phys_utility < 0.0
    )

    pc_harm = (
        pc_utility < 0.0
    )

    regimes[
        phys_help
        & pc_help
    ] = "phys_help_pc_help"

    regimes[
        phys_help
        & pc_harm
    ] = "phys_help_pc_harm"

    regimes[
        phys_harm
        & pc_help
    ] = "phys_harm_pc_help"

    regimes[
        phys_harm
        & pc_harm
    ] = "phys_harm_pc_harm"

    rows = []

    for regime in [
        "phys_help_pc_help",
        "phys_help_pc_harm",
        "phys_harm_pc_help",
        "phys_harm_pc_harm",
        "neutral",
    ]:
        mask = (
            regimes == regime
        )

        n = int(
            np.sum(mask)
        )

        if n == 0:
            continue

        row = {
            "benchmark": benchmark,
            "scope": scope,
            "regime": regime,
            "n": n,
            "fraction": float(
                n / len(y)
            ),
            "d2_abs_logit_mean": float(
                np.mean(
                    np.abs(
                        z_lookup["D2Deep"][
                            mask
                        ]
                    )
                )
            ),
            "phys_signed_utility_mean": float(
                np.mean(
                    phys_utility[
                        mask
                    ]
                )
            ),
            "pc_signed_utility_mean": float(
                np.mean(
                    pc_utility[
                        mask
                    ]
                )
            ),
        }

        for feature in [
            "gemme_local_contrast",
            "gemme_local_abs_contrast",
            "confidence_weighted_gemme_contrast",
            "local_confidence",
            "plddt_01",
            "context_disagreement",
            "core_semantic_disagreement",
        ]:
            row[
                f"{feature}_mean"
            ] = float(
                np.mean(
                    descriptors[
                        feature
                    ].to_numpy(
                        np.float64
                    )[
                        mask
                    ]
                )
            )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def build_feature_association_rows(
    *,
    benchmark,
    scope,
    descriptors,
    utilities,
):
    rows = []

    X = descriptors.copy()

    for comparison, utility in utilities.items():
        utility = np.asarray(
            utility,
            dtype=np.float64,
        )

        informative = (
            utility != 0.0
        )

        helpful_mask = (
            utility > 0.0
        )

        for feature in X.columns:
            values = X[
                feature
            ].to_numpy(
                np.float64
            )

            helpful = values[
                helpful_mask
            ]

            harmful = values[
                utility < 0.0
            ]

            auc_raw, auc_oriented = (
                safe_help_harm_auc(
                    values[
                        informative
                    ],
                    helpful_mask[
                        informative
                    ],
                )
            )

            rows.append({
                "benchmark": benchmark,
                "scope": scope,
                "comparison": comparison,
                "feature": feature,
                "n": int(
                    len(values)
                ),
                "helpful_n": int(
                    len(helpful)
                ),
                "harmful_n": int(
                    len(harmful)
                ),
                "helpful_mean": (
                    float(
                        np.mean(helpful)
                    )
                    if len(helpful)
                    else np.nan
                ),
                "harmful_mean": (
                    float(
                        np.mean(harmful)
                    )
                    if len(harmful)
                    else np.nan
                ),
                "standardized_mean_difference_help_minus_harm": (
                    standardized_mean_difference(
                        helpful,
                        harmful,
                    )
                ),
                "spearman_with_signed_utility": (
                    safe_spearman(
                        values,
                        utility,
                    )
                ),
                "helpful_vs_harmful_auc_raw": (
                    auc_raw
                ),
                "helpful_vs_harmful_auc_oriented": (
                    auc_oriented
                ),
            })

    return pd.DataFrame(
        rows
    )


def main():
    args = parse_args()

    root = args.project_root.resolve()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 188)
    print(
        "STAGE 43D-11B — MUTATION-LEVEL PROTEOCAST HETEROGENEITY & LOCAL-CONTRAST AUDIT"
    )
    print("=" * 188)
    print("Training: NONE")
    print("Selection: NONE")
    print("Hyperparameter tuning: NONE")
    print(f"Device: {device}")
    print(f"Protocol: {PROTOCOL}")
    print(f"Seeds: {args.model_seeds}")

    stage9a_path = (
        root
        / "scripts"
        / "02"
        / "43d9a_train_grouped_proteocast_representation_expert.py"
    )

    stage8a_path = (
        root
        / "scripts"
        / "02"
        / "43d8a_audit_grouped_source_complementarity.py"
    )

    stage7c_path = (
        root
        / "scripts"
        / "02"
        / "43d7c_train_physchem_only_signed_gate.py"
    )

    stage9a = import_module_from_path(
        "stage9a_parent",
        stage9a_path,
    )

    audit = import_module_from_path(
        "stage8a_parent",
        stage8a_path,
    )

    stage7c = import_module_from_path(
        "stage7c_parent",
        stage7c_path,
    )

    mod43b, _ = stage7c.import_stage43b(
        root
    )

    (
        reference,
        helper,
        _,
        _,
    ) = mod43b.import_references(
        root
    )

    reference.PROTOCOL = (
        PROTOCOL
    )

    training_pool = pd.read_csv(
        root
        / "data/processed/training"
        / "d2deep_training_pool_2200.csv"
    ).reset_index(
        drop=True
    )

    if len(training_pool) != EXPECTED_TRAINING_ROWS:
        raise RuntimeError(
            "Training row mismatch."
        )

    d = np.load(
        root
        / "data/features/d2deep"
        / "d2deep_official_2200.npz",
        allow_pickle=False,
    )

    X_training = d[
        "X"
    ].astype(
        np.float32
    )

    y_training = d[
        "y"
    ].astype(
        np.int64
    )

    splits = np.load(
        root
        / "data/processed/splits"
        / "d2deep_split_indices_seed42.npz",
        allow_pickle=False,
    )

    train_idx, val_idx = (
        mod43b.get_canonical_indices(
            splits
        )
    )

    complete_mask = (
        mod43b.complete_context_mask(
            training_pool
        )
    )

    complete_indices = np.where(
        complete_mask
    )[0].astype(
        np.int64
    )

    internal_df_full = (
        training_pool
        .iloc[
            complete_indices
        ]
        .copy()
        .reset_index()
        .rename(
            columns={
                "index":
                "training_row_index"
            }
        )
    )

    internal_global = (
        internal_df_full[
            "training_row_index"
        ]
        .to_numpy(
            np.int64
        )
    )

    internal_val_mask = np.isin(
        internal_global,
        val_idx,
    )

    (
        X_five,
        five_df,
        _,
        _,
    ) = reference.load_external_inputs(
        root
    )

    if len(five_df) != EXPECTED_FIVE:
        raise RuntimeError(
            "Five-Gene row mismatch."
        )

    prosite = (
        reference.load_prositehunter_table(
            root
            / "data/raw/prositehunter"
            / "labeled_features_meiler2001new.csv"
        )
    )

    five_phys_raw = (
        reference.build_physchem_raw(
            five_df,
            prosite,
        )
    )

    y_five = pd.to_numeric(
        five_df[
            "binary_label"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    five_unseen = (
        five_df[
            "generalization_membership"
        ]
        .astype(str)
        .str.strip()
        .eq(
            "seen_protein_unseen_mutation"
        )
        .to_numpy(
            bool
        )
    )

    if int(
        five_unseen.sum()
    ) != EXPECTED_FIVE_UNSEEN:
        raise RuntimeError(
            "Five-Gene unseen mismatch."
        )

    drgn = helper.load_drgn_inputs(
        root,
        reference,
    )

    X_drgn = drgn[
        "X_external"
    ]

    drgn_df = drgn[
        "external_df"
    ]

    drgn_phys_raw = drgn[
        "external_phys_raw"
    ]

    y_drgn = pd.to_numeric(
        drgn_df[
            "binary_label"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    drgn_unseen = (
        helper.evaluation_scopes(
            drgn_df
        )[
            "mutation_unseen_1662"
        ]
    )

    if (
        len(drgn_df)
        != EXPECTED_DRGN_READY
        or int(
            drgn_unseen.sum()
        )
        != EXPECTED_DRGN_UNSEEN
    ):
        raise RuntimeError(
            "DRGN contract mismatch."
        )

    stage9a_root = (
        root
        / "outputs/final"
        / "stage43d9a_grouped_proteocast_representation_expert"
    )

    out_root = (
        root
        / "outputs/final"
        / "stage43d11b_mutation_level_proteocast_heterogeneity"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    ensemble = {
        (
            "internal",
            "canonical_val_context_complete",
        ): {
            "y": y_training[
                internal_global[
                    internal_val_mask
                ]
            ].copy(),
            "logits": {
                m: []
                for m in MODELS
            },
            "descriptors": [],
        },
        (
            "five_gene",
            "unseen_mutation_461",
        ): {
            "y": y_five[
                five_unseen
            ].copy(),
            "logits": {
                m: []
                for m in MODELS
            },
            "descriptors": [],
        },
        (
            "drgn",
            "mutation_unseen_1662",
        ): {
            "y": y_drgn[
                drgn_unseen
            ].copy(),
            "logits": {
                m: []
                for m in MODELS
            },
            "descriptors": [],
        },
    }

    print(
        "\n[1/5] RECONSTRUCT FAIR FIVE-SEED ARMS"
    )

    for seed in [
        int(x)
        for x in args.model_seeds
    ]:
        print(
            "\n"
            + "#" * 188
        )
        print(
            f"SEED {seed}"
        )
        print(
            "#" * 188
        )

        parent_seed_dir = (
            stage9a_root
            / f"seed{seed}"
        )

        config = json.loads(
            (
                parent_seed_dir
                / "selected_config.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        pc_prep = json.loads(
            (
                parent_seed_dir
                / "proteocast_preprocessing.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        parent_fallback = bool(
            config[
                "identity_fallback"
            ]
        )

        parent_model = (
            stage9a.GroupedProteoCastResidualExpert(
                dropout=0.10
            )
            .to(device)
        )

        if not parent_fallback:
            state = torch.load(
                parent_seed_dir
                / "selected_model.pt",
                map_location=device,
            )

            parent_model.load_state_dict(
                state
            )

            parent_model.eval()

        reference.PROTOCOL = (
            PROTOCOL
        )

        # INTERNAL
        internal_phys_raw = (
            training_pool
            .iloc[
                complete_indices
            ][
                reference.PHYS_COLS
            ]
            .apply(
                pd.to_numeric,
                errors="raise",
            )
            .to_numpy(
                np.float64
            )
        )

        result_internal = (
            reference.compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=training_pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=(
                    X_training[
                        complete_indices
                    ]
                ),
                external_df=(
                    internal_df_full
                ),
                external_phys_raw=(
                    internal_phys_raw
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        (
            arms_internal,
            desc_internal,
            qc,
        ) = construct_arms(
            stage9a=stage9a,
            audit=audit,
            mod43b=mod43b,
            parent_model=parent_model,
            parent_fallback=parent_fallback,
            pc_prep=pc_prep,
            seed=seed,
            benchmark="internal",
            df=internal_df_full,
            result=result_internal,
            device=device,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        key = (
            "internal",
            "canonical_val_context_complete",
        )

        for model_name in MODELS:
            ensemble[
                key
            ][
                "logits"
            ][
                model_name
            ].append(
                arms_internal[
                    model_name
                ][
                    internal_val_mask
                ]
            )

        ensemble[
            key
        ][
            "descriptors"
        ].append(
            desc_internal.iloc[
                np.where(
                    internal_val_mask
                )[0]
            ].reset_index(
                drop=True
            )
        )

        # FIVE
        result_five = (
            reference.compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=training_pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=X_five,
                external_df=five_df,
                external_phys_raw=(
                    five_phys_raw
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        (
            arms_five,
            desc_five,
            _,
        ) = construct_arms(
            stage9a=stage9a,
            audit=audit,
            mod43b=mod43b,
            parent_model=parent_model,
            parent_fallback=parent_fallback,
            pc_prep=pc_prep,
            seed=seed,
            benchmark="five_gene",
            df=five_df,
            result=result_five,
            device=device,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        key = (
            "five_gene",
            "unseen_mutation_461",
        )

        for model_name in MODELS:
            ensemble[
                key
            ][
                "logits"
            ][
                model_name
            ].append(
                arms_five[
                    model_name
                ][
                    five_unseen
                ]
            )

        ensemble[
            key
        ][
            "descriptors"
        ].append(
            desc_five.iloc[
                np.where(
                    five_unseen
                )[0]
            ].reset_index(
                drop=True
            )
        )

        # DRGN
        result_drgn = (
            reference.compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=training_pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=X_drgn,
                external_df=drgn_df,
                external_phys_raw=(
                    drgn_phys_raw
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        (
            arms_drgn,
            desc_drgn,
            _,
        ) = construct_arms(
            stage9a=stage9a,
            audit=audit,
            mod43b=mod43b,
            parent_model=parent_model,
            parent_fallback=parent_fallback,
            pc_prep=pc_prep,
            seed=seed,
            benchmark="drgn",
            df=drgn_df,
            result=result_drgn,
            device=device,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        key = (
            "drgn",
            "mutation_unseen_1662",
        )

        for model_name in MODELS:
            ensemble[
                key
            ][
                "logits"
            ][
                model_name
            ].append(
                arms_drgn[
                    model_name
                ][
                    drgn_unseen
                ]
            )

        ensemble[
            key
        ][
            "descriptors"
        ].append(
            desc_drgn.iloc[
                np.where(
                    drgn_unseen
                )[0]
            ].reset_index(
                drop=True
            )
        )

        print(
            "QC PASS | "
            f"source_error="
            f"{qc['source_reconstruction_max_abs_error']:.2e}"
        )

    print(
        "\n[2/5] BUILD FAIR MEAN-LOGIT + MUTATION DESCRIPTORS"
    )

    fair = {}

    for key, payload in ensemble.items():
        fair[
            key
        ] = {
            "y": payload[
                "y"
            ],
            "logits": {},
        }

        for model_name in MODELS:
            fair[
                key
            ][
                "logits"
            ][
                model_name
            ] = np.mean(
                np.stack(
                    payload[
                        "logits"
                    ][
                        model_name
                    ],
                    axis=0,
                ),
                axis=0,
            )

        stacked_desc = np.stack(
            [
                df.to_numpy(
                    np.float64
                )
                for df
                in payload[
                    "descriptors"
                ]
            ],
            axis=0,
        )

        mean_desc = np.mean(
            stacked_desc,
            axis=0,
        )

        fair[
            key
        ][
            "descriptors"
        ] = pd.DataFrame(
            mean_desc,
            columns=payload[
                "descriptors"
            ][
                0
            ].columns,
        )

    utility_tables = []
    d2_bin_tables = []
    regime_tables = []
    association_tables = []

    print(
        "\n[3/5] SIGNED UTILITY + D2 CONFIDENCE"
    )

    for (
        benchmark,
        scope,
    ), payload in fair.items():
        utility_df, utilities = build_utility_rows(
            benchmark=benchmark,
            scope=scope,
            y=payload[
                "y"
            ],
            z_lookup=payload[
                "logits"
            ],
        )

        utility_tables.append(
            utility_df
        )

        d2_bin_tables.append(
            build_d2_bin_rows(
                benchmark=benchmark,
                scope=scope,
                y=payload[
                    "y"
                ],
                z_d2=payload[
                    "logits"
                ][
                    "D2Deep"
                ],
                utilities=utilities,
            )
        )

        regime_tables.append(
            build_source_regime_rows(
                benchmark=benchmark,
                scope=scope,
                z_lookup=payload[
                    "logits"
                ],
                y=payload[
                    "y"
                ],
                descriptors=payload[
                    "descriptors"
                ],
            )
        )

        association_tables.append(
            build_feature_association_rows(
                benchmark=benchmark,
                scope=scope,
                descriptors=payload[
                    "descriptors"
                ],
                utilities=utilities,
            )
        )

    utility_all = pd.concat(
        utility_tables,
        ignore_index=True,
    )

    d2_bins_all = pd.concat(
        d2_bin_tables,
        ignore_index=True,
    )

    regimes_all = pd.concat(
        regime_tables,
        ignore_index=True,
    )

    associations_all = pd.concat(
        association_tables,
        ignore_index=True,
    )

    print(
        "\nDRGN SIGNED CORRECTION UTILITY"
    )

    print(
        utility_all[
            utility_all[
                "benchmark"
            ]
            == "drgn"
        ].to_string(
            index=False
        )
    )

    print(
        "\nDRGN D2DEEP-CONFIDENCE UTILITY"
    )

    print(
        d2_bins_all[
            (
                d2_bins_all[
                    "benchmark"
                ]
                == "drgn"
            )
            & (
                d2_bins_all[
                    "comparison"
                ].isin(
                    [
                        "ProteoCastOnly_minus_D2Deep",
                        "CurrentBio_minus_D2Deep",
                        "Stage43D9A_minus_D2Deep",
                    ]
                )
            )
        ].to_string(
            index=False
        )
    )

    print(
        "\n[4/5] SOURCE REGIME + LOCAL-CONTRAST ASSOCIATION"
    )

    print(
        "\nDRGN PHYS/PCAST SOURCE REGIMES"
    )

    print(
        regimes_all[
            regimes_all[
                "benchmark"
            ]
            == "drgn"
        ].to_string(
            index=False
        )
    )

    drgn_pc_assoc = (
        associations_all[
            (
                associations_all[
                    "benchmark"
                ]
                == "drgn"
            )
            & (
                associations_all[
                    "comparison"
                ]
                == "ProteoCastOnly_minus_D2Deep"
            )
        ]
        .sort_values(
            "helpful_vs_harmful_auc_oriented",
            ascending=False,
        )
    )

    print(
        "\nDRGN PROTEOCAST HELP-vs-HARM ASSOCIATION"
    )

    print(
        drgn_pc_assoc[
            [
                "feature",
                "helpful_mean",
                "harmful_mean",
                "standardized_mean_difference_help_minus_harm",
                "spearman_with_signed_utility",
                "helpful_vs_harmful_auc_raw",
                "helpful_vs_harmful_auc_oriented",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n[5/5] SAVE + VERDICT"
    )

    utility_all.to_csv(
        out_root
        / "signed_correction_utility.csv",
        index=False,
    )

    d2_bins_all.to_csv(
        out_root
        / "d2_confidence_utility.csv",
        index=False,
    )

    regimes_all.to_csv(
        out_root
        / "source_agreement_regimes.csv",
        index=False,
    )

    associations_all.to_csv(
        out_root
        / "feature_utility_association.csv",
        index=False,
    )

    local_features = [
        "gemme_local_contrast",
        "gemme_local_abs_contrast",
        "confidence_weighted_gemme_contrast",
    ]

    absolute_features = [
        "gemme_variant_score",
        "gemme_segment_mean",
    ]

    comparison = (
        "ProteoCastOnly_minus_D2Deep"
    )

    benchmark_scores = []

    for benchmark in [
        "internal",
        "five_gene",
        "drgn",
    ]:
        sub = associations_all[
            (
                associations_all[
                    "benchmark"
                ]
                == benchmark
            )
            & (
                associations_all[
                    "comparison"
                ]
                == comparison
            )
        ]

        local_score = float(
            sub[
                sub[
                    "feature"
                ].isin(
                    local_features
                )
            ][
                "helpful_vs_harmful_auc_oriented"
            ].mean()
        )

        absolute_score = float(
            sub[
                sub[
                    "feature"
                ].isin(
                    absolute_features
                )
            ][
                "helpful_vs_harmful_auc_oriented"
            ].mean()
        )

        benchmark_scores.append({
            "benchmark": benchmark,
            "local_contrast_help_harm_auc_mean": (
                local_score
            ),
            "absolute_gemme_help_harm_auc_mean": (
                absolute_score
            ),
            "local_minus_absolute": (
                local_score
                - absolute_score
            ),
        })

    contrast_summary = pd.DataFrame(
        benchmark_scores
    )

    contrast_summary.to_csv(
        out_root
        / "local_contrast_summary.csv",
        index=False,
    )

    positive_count = int(
        np.sum(
            contrast_summary[
                "local_minus_absolute"
            ]
            > 0.0
        )
    )

    if positive_count >= 2:
        verdict = (
            "MUTATION_RELATIVE_PROTEOCAST_SUPPORTED"
        )

        next_architecture = (
            "Stage43D-11C Mutation-Relative ProteoCast Representation"
        )

        interpretation = (
            "Local mutation-relative GEMME descriptors distinguish helpful "
            "versus harmful ProteoCast corrections at least as consistently "
            "as absolute GEMME values across development settings. The next "
            "model should optimize ProteoCast representation using local "
            "contrast/reliability features, not global protein calibration."
        )

    else:
        verdict = (
            "LOCAL_CONTRAST_NOT_YET_SUPPORTED"
        )

        next_architecture = (
            "Audit residue/region semantic interaction before changing "
            "ProteoCast representation."
        )

        interpretation = (
            "Local GEMME contrast does not consistently outperform absolute "
            "GEMME descriptors in mutation-level utility diagnosis. Do not "
            "promote local-contrast features into the final architecture yet."
        )

    summary = {
        "stage": "43D-11B",
        "experiment": (
            "Mutation-Level ProteoCast Heterogeneity & Local-Contrast Audit"
        ),
        "training": False,
        "selection": False,
        "hyperparameter_tuning": False,
        "parent_evidence": (
            "Stage43D-11A cross-protein comparability hypothesis rejected"
        ),
        "diagnostic_target": (
            "mutation-level helpful/harmful biological context correction"
        ),
        "derived_proteocast_descriptors": [
            "gemme_local_contrast",
            "gemme_local_abs_contrast",
            "confidence_weighted_gemme_contrast",
            "context_disagreement",
            "core_semantic_disagreement",
            "proteocast_context_magnitude",
        ],
        "local_contrast_summary": (
            contrast_summary.to_dict(
                orient="records"
            )
        ),
        "verdict": verdict,
        "interpretation": interpretation,
        "next_architecture": (
            next_architecture
        ),
        "hard_future_guardrail": {
            "drgn_vs_d2deep": (
                "AUROC>=0, AUPRC>=0, F1>0, MCC>0"
            ),
            "internal_vs_stage9a": (
                "all four core metrics must not decrease"
            ),
            "five_gene_vs_stage9a": (
                "all four core metrics must not decrease"
            ),
        },
        "external_labels_usage": (
            "post-hoc mechanism diagnosis only; no fitting or selection"
        ),
    }

    (
        out_root
        / "stage43d11b_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        "\nLOCAL-CONTRAST SUMMARY"
    )

    print(
        contrast_summary.to_string(
            index=False
        )
    )

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(
        "Output:",
        out_root,
    )


if __name__ == "__main__":
    main()
