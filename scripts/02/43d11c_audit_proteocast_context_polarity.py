#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 43D-11C — ProteoCast Context-Polarity & Protein-wise Utility Audit

NO TRAINING.
NO MODEL SELECTION.
NO HYPERPARAMETER TUNING.

Why this audit
--------------
Stage43D-11B showed:

1) DRGN ProteoCast correction has negative mean signed utility.
2) PhysChem and ProteoCast mostly move together rather than simply conflict.
3) GEMME local contrast is helpful on Internal/Five-Gene but near-random on DRGN.

Therefore the next question is NOT:
    "Which single feature should be added?"

It is:
    "Does ProteoCast correction change polarity across domains/classes/proteins,
     or is the global DRGN loss driven by a limited subset of proteins or
     D2Deep error states?"

Fair protocol
-------------
Five frozen Stage43D-9A seeds -> mean-logit ensemble.

Arms:
    D2Deep
    PhysChemOnly
    ProteoCastOnly
    CurrentBio
    Stage43D9A

Corrections:
    PhysChemOnly - D2Deep
    ProteoCastOnly - D2Deep
    CurrentBio - D2Deep
    Stage43D9A - CurrentBio
    Stage43D9A - D2Deep

Context polarity
----------------
For correction residual:

    c(x) = z_candidate - z_reference

Ideal pathogenicity direction:
    y=1 -> c should be positive
    y=0 -> c should be negative

Report:
    mean correction for positive class
    mean correction for negative class
    polarity gap = mean_pos - mean_neg
    correction-only AUROC for predicting y
    signed utility mean
    helpful/harmful fraction

D2Deep error-state audit
------------------------
Using D2Deep threshold z=0:

    TP / TN / FP / FN

For each state, measure:
    correction mean
    signed utility mean
    helpful fraction

This answers whether ProteoCast:
    - mainly rescues D2Deep errors,
    - or mainly damages D2Deep-correct samples.

Protein-wise utility
--------------------
For each protein:
    n
    positive fraction
    signed utility mean
    helpful fraction
    correction polarity gap
    correction-only AUROC (when both classes exist)

Summaries:
    fraction of proteins with positive mean utility
    fraction with correction AUROC > 0.5
    weighted vs unweighted protein utility
    concentration of harmful utility in worst proteins

Decision logic
--------------
A) If ProteoCast polarity gap is positive on Internal/Five-Gene but <=0 on DRGN:
       POLARITY_SHIFT_SUPPORTED
   -> next architecture:
       Protein-group robust / domain-invariant ProteoCast residual learning,
       trained INTERNAL only across protein groups.

B) If DRGN global utility is negative but most proteins are positive:
       HARM_CONCENTRATED_IN_SUBSET
   -> next architecture:
       protein-group worst-case robust ProteoCast learner.

C) If ProteoCast strongly helps D2Deep FN/FP but harms TP/TN:
       ERROR_CONDITIONAL_VALUE_SUPPORTED
   -> next architecture:
       D2Deep-error-risk conditional ProteoCast fusion,
       trained using INTERNAL cross-fitted D2Deep error labels only.

D) Otherwise:
       no structural hypothesis yet -> do not add new features/model.

Hard guardrails remain frozen:
    DRGN vs D2Deep:
        AUROC >= 0
        AUPRC >= 0
        F1 > 0
        MCC > 0

    Internal/Five-Gene vs Stage43D-9A:
        four core metrics cannot decrease.

Run
---
cd D:\\1\\D2Deep-PLUS\\pythonProject

python .\\scripts\\02\\43d11c_audit_proteocast_context_polarity.py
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

CORRECTIONS = [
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

PROTEIN_COLUMN_CANDIDATES = [
    "uni_canonical",
    "canonical",
    "canonical_uniprot",
    "canonical_id",
    "uniprot",
    "uniprot_id",
    "protein_id",
    "protein",
    "UniProt",
    "UniProt_ID",
    "accession",
    "accession_id",
    "entry",
    "gene_uniprot",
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


def import_module_from_path(
    name: str,
    path: Path,
):
    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import: {path}"
        )

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sigmoid_np(z):
    z = np.asarray(
        z,
        dtype=np.float64,
    )

    return (
        1.0
        / (
            1.0
            + np.exp(
                -np.clip(
                    z,
                    -60.0,
                    60.0,
                )
            )
        )
    )


def detect_protein_column(
    df: pd.DataFrame,
    dataset_name: str,
):
    columns = list(
        df.columns
    )

    lower_map = {
        str(c).lower(): c
        for c in columns
    }

    chosen = None

    for candidate in PROTEIN_COLUMN_CANDIDATES:
        if candidate in columns:
            chosen = candidate
            break

        lower = candidate.lower()

        if lower in lower_map:
            chosen = lower_map[
                lower
            ]
            break

    if chosen is None:
        fuzzy = []

        for col in columns:
            name = str(
                col
            ).lower()

            if (
                "uniprot" in name
                or "canonical" in name
                or name == "protein"
                or "protein_id" in name
            ):
                fuzzy.append(
                    col
                )

        if len(
            fuzzy
        ) == 1:
            chosen = fuzzy[
                0
            ]

    if chosen is None:
        raise RuntimeError(
            f"Cannot detect protein column for {dataset_name}. "
            f"Columns={columns}"
        )

    ids = (
        df[
            chosen
        ]
        .astype(str)
        .str.strip()
    )

    if (
        ids.eq("").any()
        or ids.str.lower().eq(
            "nan"
        ).any()
    ):
        raise RuntimeError(
            f"Missing protein IDs in {dataset_name}:{chosen}"
        )

    return (
        chosen,
        ids.to_numpy(
            dtype=object
        ),
    )


def safe_auc(
    y: np.ndarray,
    score: np.ndarray,
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    score = np.asarray(
        score,
        dtype=np.float64,
    )

    if len(
        np.unique(
            y
        )
    ) < 2:
        return np.nan

    if roc_auc_score is not None:
        return float(
            roc_auc_score(
                y,
                score,
            )
        )

    ranks = pd.Series(
        score
    ).rank(
        method="average"
    ).to_numpy(
        np.float64
    )

    pos = (
        y == 1
    )

    n_pos = int(
        np.sum(
            pos
        )
    )

    n_neg = int(
        np.sum(
            ~pos
        )
    )

    return float(
        (
            np.sum(
                ranks[
                    pos
                ]
            )
            - n_pos
            * (
                n_pos
                + 1
            )
            / 2.0
        )
        / (
            n_pos
            * n_neg
        )
    )


def build_arms(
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
        plddt_mode=(
            pc_prep[
                "plddt_mode"
            ]
        ),
    )

    sources, qc = audit.build_grouped_sources(
        seed=seed,
        benchmark=benchmark,
        result=result,
        raw_frame=raw,
        tolerance=tolerance,
    )

    X_pc = stage9a.transform_pc_features(
        stage9a.extract_pc_feature_frame(
            raw
        ),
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
        z_d2=result[
            "z_d2"
        ],
        r_phys=sources[
            "r_phys"
        ],
        r_pc_base=sources[
            "r_proteocast"
        ],
        device=device,
    )

    z_d2 = np.asarray(
        result[
            "z_d2"
        ],
        dtype=np.float64,
    )

    r_phys = np.asarray(
        sources[
            "r_phys"
        ],
        dtype=np.float64,
    )

    r_pc = np.asarray(
        sources[
            "r_proteocast"
        ],
        dtype=np.float64,
    )

    return {
        "D2Deep": z_d2,
        "PhysChemOnly": (
            z_d2
            + STRENGTH
            * np.tanh(
                r_phys
            )
        ),
        "ProteoCastOnly": (
            z_d2
            + STRENGTH
            * np.tanh(
                r_pc
            )
        ),
        "CurrentBio": np.asarray(
            result[
                "z_final"
            ],
            dtype=np.float64,
        ),
        "Stage43D9A": np.asarray(
            z_parent,
            dtype=np.float64,
        ),
        "_qc": qc,
    }


def correction_summary_rows(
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
        2.0
        * y
        - 1.0
    )

    rows = []

    for (
        comparison,
        reference_name,
        candidate_name,
    ) in CORRECTIONS:
        correction = (
            np.asarray(
                z_lookup[
                    candidate_name
                ],
                dtype=np.float64,
            )
            - np.asarray(
                z_lookup[
                    reference_name
                ],
                dtype=np.float64,
            )
        )

        utility = (
            sign
            * correction
        )

        pos = (
            y == 1
        )

        neg = (
            y == 0
        )

        mean_pos = float(
            np.mean(
                correction[
                    pos
                ]
            )
        )

        mean_neg = float(
            np.mean(
                correction[
                    neg
                ]
            )
        )

        auc = safe_auc(
            y,
            correction,
        )

        rows.append({
            "benchmark": benchmark,
            "scope": scope,
            "comparison": comparison,
            "n": int(
                len(
                    y
                )
            ),
            "positive_n": int(
                np.sum(
                    pos
                )
            ),
            "negative_n": int(
                np.sum(
                    neg
                )
            ),
            "correction_mean_positive": (
                mean_pos
            ),
            "correction_mean_negative": (
                mean_neg
            ),
            "polarity_gap_pos_minus_neg": (
                mean_pos
                - mean_neg
            ),
            "correction_only_auc": (
                auc
            ),
            "correction_only_auc_oriented": (
                max(
                    auc,
                    1.0 - auc,
                )
                if np.isfinite(
                    auc
                )
                else np.nan
            ),
            "signed_utility_mean": float(
                np.mean(
                    utility
                )
            ),
            "signed_utility_abs_mean": float(
                np.mean(
                    np.abs(
                        utility
                    )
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
            "positive_class_helpful_fraction": float(
                np.mean(
                    utility[
                        pos
                    ]
                    > 0.0
                )
            ),
            "negative_class_helpful_fraction": float(
                np.mean(
                    utility[
                        neg
                    ]
                    > 0.0
                )
            ),
        })

    return pd.DataFrame(
        rows
    )


def d2_state_rows(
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

    z_d2 = np.asarray(
        z_lookup[
            "D2Deep"
        ],
        dtype=np.float64,
    )

    pred = (
        z_d2 >= 0.0
    ).astype(
        np.int64
    )

    states = np.full(
        len(
            y
        ),
        "",
        dtype=object,
    )

    states[
        (
            y == 1
        )
        & (
            pred == 1
        )
    ] = "TP"

    states[
        (
            y == 0
        )
        & (
            pred == 0
        )
    ] = "TN"

    states[
        (
            y == 0
        )
        & (
            pred == 1
        )
    ] = "FP"

    states[
        (
            y == 1
        )
        & (
            pred == 0
        )
    ] = "FN"

    sign = (
        2.0
        * y
        - 1.0
    )

    rows = []

    for (
        comparison,
        reference_name,
        candidate_name,
    ) in CORRECTIONS:
        correction = (
            z_lookup[
                candidate_name
            ]
            - z_lookup[
                reference_name
            ]
        )

        utility = (
            sign
            * correction
        )

        for state in [
            "TP",
            "TN",
            "FP",
            "FN",
        ]:
            mask = (
                states
                == state
            )

            n = int(
                np.sum(
                    mask
                )
            )

            if n == 0:
                continue

            rows.append({
                "benchmark": benchmark,
                "scope": scope,
                "comparison": comparison,
                "d2_state": state,
                "n": n,
                "fraction": float(
                    n
                    / len(
                        y
                    )
                ),
                "d2_abs_logit_mean": float(
                    np.mean(
                        np.abs(
                            z_d2[
                                mask
                            ]
                        )
                    )
                ),
                "correction_mean": float(
                    np.mean(
                        correction[
                            mask
                        ]
                    )
                ),
                "signed_utility_mean": float(
                    np.mean(
                        utility[
                            mask
                        ]
                    )
                ),
                "helpful_fraction": float(
                    np.mean(
                        utility[
                            mask
                        ]
                        > 0.0
                    )
                ),
                "harmful_fraction": float(
                    np.mean(
                        utility[
                            mask
                        ]
                        < 0.0
                    )
                ),
            })

    return pd.DataFrame(
        rows
    )


def protein_utility_rows(
    *,
    benchmark,
    scope,
    y,
    protein_ids,
    z_lookup,
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    protein_ids = np.asarray(
        protein_ids,
        dtype=object,
    )

    sign = (
        2.0
        * y
        - 1.0
    )

    proteins = np.unique(
        protein_ids
    )

    rows = []

    for (
        comparison,
        reference_name,
        candidate_name,
    ) in CORRECTIONS:
        correction = (
            z_lookup[
                candidate_name
            ]
            - z_lookup[
                reference_name
            ]
        )

        utility = (
            sign
            * correction
        )

        for protein in proteins:
            mask = (
                protein_ids
                == protein
            )

            n = int(
                np.sum(
                    mask
                )
            )

            yy = y[
                mask
            ]

            cc = correction[
                mask
            ]

            uu = utility[
                mask
            ]

            pos = (
                yy == 1
            )

            neg = (
                yy == 0
            )

            if (
                np.any(
                    pos
                )
                and np.any(
                    neg
                )
            ):
                mean_pos = float(
                    np.mean(
                        cc[
                            pos
                        ]
                    )
                )

                mean_neg = float(
                    np.mean(
                        cc[
                            neg
                        ]
                    )
                )

                polarity_gap = (
                    mean_pos
                    - mean_neg
                )

                auc = safe_auc(
                    yy,
                    cc,
                )
            else:
                mean_pos = (
                    float(
                        np.mean(
                            cc[
                                pos
                            ]
                        )
                    )
                    if np.any(
                        pos
                    )
                    else np.nan
                )

                mean_neg = (
                    float(
                        np.mean(
                            cc[
                                neg
                            ]
                        )
                    )
                    if np.any(
                        neg
                    )
                    else np.nan
                )

                polarity_gap = np.nan
                auc = np.nan

            rows.append({
                "benchmark": benchmark,
                "scope": scope,
                "comparison": comparison,
                "protein_id": str(
                    protein
                ),
                "n": n,
                "positive_fraction": float(
                    np.mean(
                        yy == 1
                    )
                ),
                "signed_utility_mean": float(
                    np.mean(
                        uu
                    )
                ),
                "signed_utility_sum": float(
                    np.sum(
                        uu
                    )
                ),
                "helpful_fraction": float(
                    np.mean(
                        uu > 0.0
                    )
                ),
                "harmful_fraction": float(
                    np.mean(
                        uu < 0.0
                    )
                ),
                "correction_mean_positive": (
                    mean_pos
                ),
                "correction_mean_negative": (
                    mean_neg
                ),
                "polarity_gap_pos_minus_neg": (
                    polarity_gap
                ),
                "correction_only_auc": (
                    auc
                ),
            })

    return pd.DataFrame(
        rows
    )


def summarize_protein_utility(
    protein_df: pd.DataFrame,
):
    rows = []

    group_cols = [
        "benchmark",
        "scope",
        "comparison",
    ]

    for keys, sub in protein_df.groupby(
        group_cols,
        sort=False,
    ):
        benchmark, scope, comparison = keys

        util = sub[
            "signed_utility_mean"
        ].to_numpy(
            np.float64
        )

        weights = sub[
            "n"
        ].to_numpy(
            np.float64
        )

        valid_auc = sub[
            "correction_only_auc"
        ].dropna().to_numpy(
            np.float64
        )

        sorted_harm = sub.sort_values(
            "signed_utility_sum",
            ascending=True,
        )

        total_negative_magnitude = float(
            -np.sum(
                np.minimum(
                    sub[
                        "signed_utility_sum"
                    ].to_numpy(
                        np.float64
                    ),
                    0.0,
                )
            )
        )

        worst10_count = max(
            1,
            int(
                np.ceil(
                    0.10
                    * len(
                        sorted_harm
                    )
                )
            ),
        )

        worst10_negative = float(
            -np.sum(
                np.minimum(
                    sorted_harm[
                        "signed_utility_sum"
                    ]
                    .head(
                        worst10_count
                    )
                    .to_numpy(
                        np.float64
                    ),
                    0.0,
                )
            )
        )

        rows.append({
            "benchmark": benchmark,
            "scope": scope,
            "comparison": comparison,
            "protein_count": int(
                len(
                    sub
                )
            ),
            "unweighted_protein_utility_mean": float(
                np.mean(
                    util
                )
            ),
            "weighted_protein_utility_mean": float(
                np.average(
                    util,
                    weights=weights,
                )
            ),
            "fraction_proteins_positive_utility": float(
                np.mean(
                    util > 0.0
                )
            ),
            "fraction_proteins_negative_utility": float(
                np.mean(
                    util < 0.0
                )
            ),
            "protein_utility_q10": float(
                np.quantile(
                    util,
                    0.10,
                )
            ),
            "protein_utility_median": float(
                np.median(
                    util
                )
            ),
            "protein_utility_q90": float(
                np.quantile(
                    util,
                    0.90,
                )
            ),
            "proteins_with_both_classes": int(
                len(
                    valid_auc
                )
            ),
            "fraction_valid_proteins_correction_auc_gt_0p5": (
                float(
                    np.mean(
                        valid_auc > 0.5
                    )
                )
                if len(
                    valid_auc
                )
                else np.nan
            ),
            "worst10pct_share_of_total_negative_utility": (
                worst10_negative
                / total_negative_magnitude
                if total_negative_magnitude
                > 1e-12
                else 0.0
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
        "STAGE 43D-11C — PROTEOCAST CONTEXT-POLARITY & PROTEIN-WISE UTILITY AUDIT"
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

    if len(
        training_pool
    ) != EXPECTED_TRAINING_ROWS:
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

    internal_df = (
        internal_df_full[
            internal_val_mask
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    (
        internal_protein_col,
        internal_protein_ids,
    ) = detect_protein_column(
        internal_df,
        "internal",
    )

    (
        X_five,
        five_df,
        _,
        _,
    ) = reference.load_external_inputs(
        root
    )

    if len(
        five_df
    ) != EXPECTED_FIVE:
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

    (
        five_protein_col,
        five_protein_ids_all,
    ) = detect_protein_column(
        five_df,
        "five_gene",
    )

    five_protein_ids = (
        five_protein_ids_all[
            five_unseen
        ]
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
        len(
            drgn_df
        )
        != EXPECTED_DRGN_READY
        or int(
            drgn_unseen.sum()
        )
        != EXPECTED_DRGN_UNSEEN
    ):
        raise RuntimeError(
            "DRGN contract mismatch."
        )

    (
        drgn_protein_col,
        drgn_protein_ids_all,
    ) = detect_protein_column(
        drgn_df,
        "drgn",
    )

    drgn_protein_ids = (
        drgn_protein_ids_all[
            drgn_unseen
        ]
    )

    stage9a_root = (
        root
        / "outputs/final"
        / "stage43d9a_grouped_proteocast_representation_expert"
    )

    out_root = (
        root
        / "outputs/final"
        / "stage43d11c_proteocast_context_polarity"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "\nPROTEIN COLUMN AUDIT"
    )

    protein_column_audit = pd.DataFrame([
        {
            "benchmark": "internal",
            "column": internal_protein_col,
            "n": int(
                len(
                    internal_protein_ids
                )
            ),
            "protein_count": int(
                len(
                    np.unique(
                        internal_protein_ids
                    )
                )
            ),
        },
        {
            "benchmark": "five_gene",
            "column": five_protein_col,
            "n": int(
                len(
                    five_protein_ids
                )
            ),
            "protein_count": int(
                len(
                    np.unique(
                        five_protein_ids
                    )
                )
            ),
        },
        {
            "benchmark": "drgn",
            "column": drgn_protein_col,
            "n": int(
                len(
                    drgn_protein_ids
                )
            ),
            "protein_count": int(
                len(
                    np.unique(
                        drgn_protein_ids
                    )
                )
            ),
        },
    ])

    print(
        protein_column_audit.to_string(
            index=False
        )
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
            "protein_ids": (
                internal_protein_ids
            ),
            "logits": {
                m: []
                for m in MODELS
            },
        },
        (
            "five_gene",
            "unseen_mutation_461",
        ): {
            "y": y_five[
                five_unseen
            ].copy(),
            "protein_ids": (
                five_protein_ids
            ),
            "logits": {
                m: []
                for m in MODELS
            },
        },
        (
            "drgn",
            "mutation_unseen_1662",
        ): {
            "y": y_drgn[
                drgn_unseen
            ].copy(),
            "protein_ids": (
                drgn_protein_ids
            ),
            "logits": {
                m: []
                for m in MODELS
            },
        },
    }

    print(
        "\n[1/5] RECONSTRUCT FAIR FIVE-SEED FROZEN ARMS"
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

        arms_internal = build_arms(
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

        arms_five = build_arms(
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

        arms_drgn = build_arms(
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

        qc = arms_drgn[
            "_qc"
        ]

        print(
            "QC PASS | "
            f"source_error="
            f"{qc['source_reconstruction_max_abs_error']:.2e}"
        )

    print(
        "\n[2/5] FAIR MEAN-LOGIT"
    )

    fair = {}

    for key, payload in ensemble.items():
        fair[
            key
        ] = {
            "y": payload[
                "y"
            ],
            "protein_ids": (
                payload[
                    "protein_ids"
                ]
            ),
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

    correction_tables = []
    state_tables = []
    protein_tables = []

    print(
        "\n[3/5] CONTEXT POLARITY + D2 ERROR STATES"
    )

    for (
        benchmark,
        scope,
    ), payload in fair.items():
        correction_tables.append(
            correction_summary_rows(
                benchmark=benchmark,
                scope=scope,
                y=payload[
                    "y"
                ],
                z_lookup=payload[
                    "logits"
                ],
            )
        )

        state_tables.append(
            d2_state_rows(
                benchmark=benchmark,
                scope=scope,
                y=payload[
                    "y"
                ],
                z_lookup=payload[
                    "logits"
                ],
            )
        )

        protein_tables.append(
            protein_utility_rows(
                benchmark=benchmark,
                scope=scope,
                y=payload[
                    "y"
                ],
                protein_ids=(
                    payload[
                        "protein_ids"
                    ]
                ),
                z_lookup=payload[
                    "logits"
                ],
            )
        )

    correction_df = pd.concat(
        correction_tables,
        ignore_index=True,
    )

    state_df = pd.concat(
        state_tables,
        ignore_index=True,
    )

    protein_df = pd.concat(
        protein_tables,
        ignore_index=True,
    )

    protein_summary_df = (
        summarize_protein_utility(
            protein_df
        )
    )

    print(
        "\nDRGN CONTEXT POLARITY"
    )

    print(
        correction_df[
            correction_df[
                "benchmark"
            ]
            == "drgn"
        ][
            [
                "comparison",
                "correction_mean_positive",
                "correction_mean_negative",
                "polarity_gap_pos_minus_neg",
                "correction_only_auc",
                "signed_utility_mean",
                "helpful_fraction",
                "positive_class_helpful_fraction",
                "negative_class_helpful_fraction",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\nDRGN D2DEEP ERROR-STATE UTILITY"
    )

    print(
        state_df[
            (
                state_df[
                    "benchmark"
                ]
                == "drgn"
            )
            & (
                state_df[
                    "comparison"
                ].isin(
                    [
                        "PhysChemOnly_minus_D2Deep",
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
        "\n[4/5] PROTEIN-WISE UTILITY"
    )

    print(
        "\nDRGN PROTEIN-WISE SUMMARY"
    )

    print(
        protein_summary_df[
            protein_summary_df[
                "benchmark"
            ]
            == "drgn"
        ].to_string(
            index=False
        )
    )

    print(
        "\n[5/5] SAVE + DECISION"
    )

    protein_column_audit.to_csv(
        out_root
        / "protein_column_audit.csv",
        index=False,
    )

    correction_df.to_csv(
        out_root
        / "context_polarity_summary.csv",
        index=False,
    )

    state_df.to_csv(
        out_root
        / "d2_error_state_utility.csv",
        index=False,
    )

    protein_df.to_csv(
        out_root
        / "per_protein_utility.csv",
        index=False,
    )

    protein_summary_df.to_csv(
        out_root
        / "protein_utility_summary.csv",
        index=False,
    )

    def get_correction_row(
        benchmark,
        comparison,
    ):
        sub = correction_df[
            (
                correction_df[
                    "benchmark"
                ]
                == benchmark
            )
            & (
                correction_df[
                    "comparison"
                ]
                == comparison
            )
        ]

        if len(
            sub
        ) != 1:
            raise RuntimeError(
                f"Cannot resolve correction row: {benchmark}, {comparison}"
            )

        return sub.iloc[
            0
        ]

    pc_internal = get_correction_row(
        "internal",
        "ProteoCastOnly_minus_D2Deep",
    )

    pc_five = get_correction_row(
        "five_gene",
        "ProteoCastOnly_minus_D2Deep",
    )

    pc_drgn = get_correction_row(
        "drgn",
        "ProteoCastOnly_minus_D2Deep",
    )

    polarity_shift = bool(
        float(
            pc_internal[
                "polarity_gap_pos_minus_neg"
            ]
        ) > 0.0
        and float(
            pc_five[
                "polarity_gap_pos_minus_neg"
            ]
        ) > 0.0
        and float(
            pc_drgn[
                "polarity_gap_pos_minus_neg"
            ]
        ) <= 0.0
    )

    drgn_pc_protein = protein_summary_df[
        (
            protein_summary_df[
                "benchmark"
            ]
            == "drgn"
        )
        & (
            protein_summary_df[
                "comparison"
            ]
            == "ProteoCastOnly_minus_D2Deep"
        )
    ]

    if len(
        drgn_pc_protein
    ) != 1:
        raise RuntimeError(
            "Cannot resolve DRGN ProteoCast protein summary."
        )

    drgn_pc_protein = (
        drgn_pc_protein.iloc[
            0
        ]
    )

    positive_protein_fraction = float(
        drgn_pc_protein[
            "fraction_proteins_positive_utility"
        ]
    )

    worst10_share = float(
        drgn_pc_protein[
            "worst10pct_share_of_total_negative_utility"
        ]
    )

    harm_concentrated = bool(
        (
            positive_protein_fraction
            >= 0.60
        )
        and (
            worst10_share
            >= 0.50
        )
    )

    drgn_state_pc = state_df[
        (
            state_df[
                "benchmark"
            ]
            == "drgn"
        )
        & (
            state_df[
                "comparison"
            ]
            == "ProteoCastOnly_minus_D2Deep"
        )
    ]

    state_lookup = {
        row[
            "d2_state"
        ]: row
        for _, row
        in drgn_state_pc.iterrows()
    }

    error_help = np.mean([
        float(
            state_lookup[
                state
            ][
                "signed_utility_mean"
            ]
        )
        for state in [
            "FP",
            "FN",
        ]
        if state in state_lookup
    ])

    correct_help = np.mean([
        float(
            state_lookup[
                state
            ][
                "signed_utility_mean"
            ]
        )
        for state in [
            "TP",
            "TN",
        ]
        if state in state_lookup
    ])

    error_conditional = bool(
        error_help > 0.0
        and correct_help < 0.0
    )

    if polarity_shift:
        verdict = (
            "PROTEOCAST_POLARITY_SHIFT_SUPPORTED"
        )

        next_architecture = (
            "Stage43D-11D Protein-Group Robust ProteoCast Residual Learning"
        )

        interpretation = (
            "ProteoCast correction has positive class polarity on Internal "
            "and Five-Gene but non-positive polarity on DRGN. This is a "
            "domain-dependent correction-direction problem, not a simple "
            "feature-scale problem. The next model should learn ProteoCast "
            "residuals robustly across INTERNAL protein groups."
        )

    elif harm_concentrated:
        verdict = (
            "PROTEOCAST_HARM_CONCENTRATED_IN_PROTEIN_SUBSET"
        )

        next_architecture = (
            "Stage43D-11D Protein-Group Worst-Case Robust ProteoCast"
        )

        interpretation = (
            "Most DRGN proteins benefit from ProteoCast, while a small subset "
            "concentrates the negative utility. Protein-group robust training "
            "is the justified next step."
        )

    elif error_conditional:
        verdict = (
            "D2DEEP_ERROR_CONDITIONAL_PROTEOCAST_VALUE_SUPPORTED"
        )

        next_architecture = (
            "Stage43D-11D Internal Cross-Fitted D2Deep Error-Risk Conditional "
            "ProteoCast Fusion"
        )

        interpretation = (
            "ProteoCast helps D2Deep mistakes but harms D2Deep-correct cases. "
            "The next model should estimate D2Deep error risk using INTERNAL "
            "cross-fitted predictions and use ProteoCast selectively there."
        )

    else:
        verdict = (
            "NO_SINGLE_PROTEOCAST_HETEROGENEITY_MECHANISM_SUPPORTED"
        )

        next_architecture = (
            "Do not train a new ProteoCast module yet; audit label/task "
            "construction differences and threshold calibration."
        )

        interpretation = (
            "The DRGN ProteoCast loss is not explained by a clear polarity "
            "shift, small protein subset, or D2Deep-error-conditional value. "
            "Another architecture would currently be speculative."
        )

    summary = {
        "stage": "43D-11C",
        "experiment": (
            "ProteoCast Context-Polarity & Protein-wise Utility Audit"
        ),
        "training": False,
        "selection": False,
        "hyperparameter_tuning": False,
        "primary_protocol": (
            "five-seed fair mean-logit"
        ),
        "proteocast_polarity": {
            "internal_gap": float(
                pc_internal[
                    "polarity_gap_pos_minus_neg"
                ]
            ),
            "five_gene_gap": float(
                pc_five[
                    "polarity_gap_pos_minus_neg"
                ]
            ),
            "drgn_gap": float(
                pc_drgn[
                    "polarity_gap_pos_minus_neg"
                ]
            ),
        },
        "drgn_protein_utility": {
            "fraction_proteins_positive_utility": (
                positive_protein_fraction
            ),
            "worst10pct_share_of_total_negative_utility": (
                worst10_share
            ),
        },
        "drgn_d2_error_conditional": {
            "mean_error_state_signed_utility": float(
                error_help
            ),
            "mean_correct_state_signed_utility": float(
                correct_help
            ),
        },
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
        / "stage43d11c_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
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
