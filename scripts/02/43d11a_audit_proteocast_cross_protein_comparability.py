#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 43D-11A — ProteoCast Cross-Protein Comparability Audit

NO TRAINING.
NO MODEL SELECTION.
NO HYPERPARAMETER TUNING.

Scientific question
-------------------
Does ProteoCast/BioD2Deep mainly hurt DRGN ranking because biological context
scores are not fully comparable ACROSS proteins, even when they remain useful
WITHIN a protein?

Primary analysis
----------------
Using the fair five-seed mean-logit ensemble, split every positive-negative
ranking pair into:

    1) within-protein pair
    2) cross-protein pair

For:
    PhysChemOnly vs D2Deep
    ProteoCastOnly vs D2Deep
    CurrentBio vs D2Deep
    Stage43D-9A vs D2Deep
    Stage43D-9A vs CurrentBio

Report exact pairwise AUROC contributions:
    rescued
    harmed
    net delta

ProteoCast feature comparability
--------------------------------
For the frozen Stage43D-9A standardized ProteoCast 8D inputs, decompose each
feature variance into:

    within-protein variance
    between-protein variance

and report:
    between_variance_fraction
    mean_abs_protein_mean
    p95_abs_protein_mean

A large between-protein component indicates protein-specific scale/offset.

Bootstrap
---------
Paired bootstrap on the FAIR MEAN-LOGIT ensemble:

    sample-stratified bootstrap
    protein-cluster bootstrap

Metrics:
    AUROC
    AUPRC
    F1
    MCC

Comparisons:
    CurrentBio - D2Deep
    Stage43D-9A - D2Deep

No bootstrap result is used to select a model.

Interpretation rule
-------------------
Strong cross-protein comparability evidence:
    within-protein Stage9A ΔAUROC >= 0
    AND cross-protein Stage9A ΔAUROC < 0

Partial evidence:
    cross-protein Stage9A ΔAUROC is more negative than within-protein.

If supported, the NEXT architecture should be:
    Protein-Relative ProteoCast Calibration

not another gate / global residual strength search.

Run
---
cd D:\\1\\D2Deep-PLUS\\pythonProject

python .\\scripts\\02\\43d11a_audit_proteocast_cross_protein_comparability.py

Outputs
-------
outputs/final/stage43d11a_proteocast_cross_protein_comparability/
    ensemble_metrics.csv
    pair_type_ranking_attribution.csv
    proteocast_variance_decomposition.csv
    bootstrap_delta_ci.csv
    protein_column_audit.csv
    stage43d11a_summary.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


PROTOCOL = "canonical_grouped"
SPLIT_SEED = 42
SEEDS = [42, 43, 44, 45, 46]

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662

STRENGTH = 0.2
BOOTSTRAP_REPS = 2000

MODELS = [
    "D2Deep",
    "PhysChemOnly",
    "ProteoCastOnly",
    "CurrentBio",
    "Stage43D9A",
]

COMPARISONS = [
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
        "Stage43D9A_minus_D2Deep",
        "D2Deep",
        "Stage43D9A",
    ),
    (
        "Stage43D9A_minus_CurrentBio",
        "CurrentBio",
        "Stage43D9A",
    ),
]

PROTEOCAST_FEATURE_NAMES = [
    "r_evo",
    "gemme_variant_score",
    "gemme_segment_mean",
    "local_confidence",
    "r_struct",
    "plddt_01",
    "delta_core",
    "delta_semantic",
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
        "--bootstrap-reps",
        type=int,
        default=BOOTSTRAP_REPS,
    )

    ap.add_argument(
        "--bootstrap-seed",
        type=int,
        default=20260909,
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
            f"Cannot import {path}"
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

    for candidate in PROTEIN_COLUMN_CANDIDATES:
        if candidate in columns:
            col = candidate
            break

        lower = candidate.lower()

        if lower in lower_map:
            col = lower_map[
                lower
            ]
            break
    else:
        fuzzy = []

        for col_name in columns:
            name = str(
                col_name
            ).lower()

            if (
                "uniprot" in name
                or "canonical" in name
                or "protein_id" in name
                or name == "protein"
            ):
                fuzzy.append(
                    col_name
                )

        if len(
            fuzzy
        ) == 1:
            col = fuzzy[
                0
            ]
        else:
            raise RuntimeError(
                f"Cannot uniquely detect protein column for {dataset_name}. "
                f"Candidates found={fuzzy}. Columns={columns}"
            )

    ids = (
        df[
            col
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
            f"Missing protein IDs in {dataset_name} column={col}"
        )

    return (
        col,
        ids.to_numpy(
            dtype=object
        ),
    )


def pair_contribution(
    gap: np.ndarray,
):
    gap = np.asarray(
        gap,
        dtype=np.float64,
    )

    out = np.zeros_like(
        gap,
        dtype=np.float64,
    )

    out[
        gap > 0.0
    ] = 1.0

    out[
        gap == 0.0
    ] = 0.5

    return out


def pair_type_attribution(
    *,
    y: np.ndarray,
    protein_ids: np.ndarray,
    z_reference: np.ndarray,
    z_candidate: np.ndarray,
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    protein_ids = np.asarray(
        protein_ids,
        dtype=object,
    )

    z_reference = np.asarray(
        z_reference,
        dtype=np.float64,
    )

    z_candidate = np.asarray(
        z_candidate,
        dtype=np.float64,
    )

    pos = np.where(
        y == 1
    )[0]

    neg = np.where(
        y == 0
    )[0]

    if (
        len(pos) == 0
        or len(neg) == 0
    ):
        raise RuntimeError(
            "Need both positive and negative samples."
        )

    ref_gap = (
        z_reference[
            pos
        ][:, None]
        - z_reference[
            neg
        ][None, :]
    )

    cand_gap = (
        z_candidate[
            pos
        ][:, None]
        - z_candidate[
            neg
        ][None, :]
    )

    delta = (
        pair_contribution(
            cand_gap
        )
        - pair_contribution(
            ref_gap
        )
    )

    same_protein = (
        protein_ids[
            pos
        ][:, None]
        == protein_ids[
            neg
        ][None, :]
    )

    rows = []

    for pair_type, mask in [
        (
            "within_protein",
            same_protein,
        ),
        (
            "cross_protein",
            ~same_protein,
        ),
        (
            "all_pairs",
            np.ones_like(
                same_protein,
                dtype=bool,
            ),
        ),
    ]:
        n = int(
            np.sum(
                mask
            )
        )

        if n == 0:
            rows.append({
                "pair_type": pair_type,
                "pair_count": 0,
                "delta_auroc": np.nan,
                "rescued_pair_count": 0,
                "harmed_pair_count": 0,
                "rescued_share": np.nan,
                "harmed_share": np.nan,
                "changed_fraction": np.nan,
            })
            continue

        d = delta[
            mask
        ]

        rescued = (
            d > 0.0
        )

        harmed = (
            d < 0.0
        )

        rescued_contribution = float(
            np.sum(
                d[
                    rescued
                ]
            )
        )

        harmed_contribution = float(
            -np.sum(
                d[
                    harmed
                ]
            )
        )

        rows.append({
            "pair_type": pair_type,
            "pair_count": n,
            "delta_auroc": float(
                np.mean(
                    d
                )
            ),
            "rescued_pair_count": int(
                np.sum(
                    rescued
                )
            ),
            "harmed_pair_count": int(
                np.sum(
                    harmed
                )
            ),
            "rescued_share": (
                rescued_contribution
                / n
            ),
            "harmed_share": (
                harmed_contribution
                / n
            ),
            "changed_fraction": float(
                np.mean(
                    d != 0.0
                )
            ),
        })

    return pd.DataFrame(
        rows
    )


def variance_decomposition(
    *,
    X: np.ndarray,
    protein_ids: np.ndarray,
    feature_names: list[str],
):
    X = np.asarray(
        X,
        dtype=np.float64,
    )

    protein_ids = np.asarray(
        protein_ids,
        dtype=object,
    )

    unique_proteins = np.unique(
        protein_ids
    )

    rows = []

    for j, feature in enumerate(
        feature_names
    ):
        x = X[
            :,
            j
        ]

        grand = float(
            np.mean(
                x
            )
        )

        ss_total = float(
            np.sum(
                (
                    x - grand
                )
                ** 2
            )
        )

        ss_between = 0.0
        ss_within = 0.0
        protein_means = []

        for protein in unique_proteins:
            mask = (
                protein_ids
                == protein
            )

            xp = x[
                mask
            ]

            if len(
                xp
            ) == 0:
                continue

            mean_p = float(
                np.mean(
                    xp
                )
            )

            protein_means.append(
                mean_p
            )

            ss_between += (
                len(
                    xp
                )
                * (
                    mean_p
                    - grand
                )
                ** 2
            )

            ss_within += float(
                np.sum(
                    (
                        xp
                        - mean_p
                    )
                    ** 2
                )
            )

        if ss_total <= 1e-15:
            between_fraction = 0.0
            within_fraction = 0.0
        else:
            between_fraction = (
                ss_between
                / ss_total
            )

            within_fraction = (
                ss_within
                / ss_total
            )

        protein_means = np.asarray(
            protein_means,
            dtype=np.float64,
        )

        rows.append({
            "feature": feature,
            "n": int(
                len(
                    x
                )
            ),
            "protein_count": int(
                len(
                    unique_proteins
                )
            ),
            "total_variance": float(
                np.var(
                    x,
                    ddof=0,
                )
            ),
            "between_variance_fraction": float(
                between_fraction
            ),
            "within_variance_fraction": float(
                within_fraction
            ),
            "mean_abs_protein_mean": float(
                np.mean(
                    np.abs(
                        protein_means
                    )
                )
            ),
            "p95_abs_protein_mean": float(
                np.quantile(
                    np.abs(
                        protein_means
                    ),
                    0.95,
                )
            ),
            "global_mean": grand,
            "global_std": float(
                np.std(
                    x,
                    ddof=0,
                )
            ),
        })

    return pd.DataFrame(
        rows
    )


def stratified_bootstrap_indices(
    y: np.ndarray,
    rng: np.random.Generator,
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    pos = np.where(
        y == 1
    )[0]

    neg = np.where(
        y == 0
    )[0]

    pos_sample = rng.choice(
        pos,
        size=len(
            pos
        ),
        replace=True,
    )

    neg_sample = rng.choice(
        neg,
        size=len(
            neg
        ),
        replace=True,
    )

    idx = np.concatenate(
        [
            pos_sample,
            neg_sample,
        ]
    )

    rng.shuffle(
        idx
    )

    return idx


def protein_cluster_bootstrap_indices(
    protein_ids: np.ndarray,
    rng: np.random.Generator,
):
    protein_ids = np.asarray(
        protein_ids,
        dtype=object,
    )

    proteins = np.unique(
        protein_ids
    )

    sampled = rng.choice(
        proteins,
        size=len(
            proteins
        ),
        replace=True,
    )

    pieces = []

    for protein in sampled:
        idx = np.where(
            protein_ids
            == protein
        )[0]

        pieces.append(
            idx
        )

    if not pieces:
        return np.asarray(
            [],
            dtype=np.int64,
        )

    return np.concatenate(
        pieces
    ).astype(
        np.int64
    )


def metric_delta(
    *,
    audit,
    y,
    z_reference,
    z_candidate,
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    ref = audit.safe_metrics(
        y,
        sigmoid_np(
            z_reference
        ),
    )

    cand = audit.safe_metrics(
        y,
        sigmoid_np(
            z_candidate
        ),
    )

    return {
        metric: float(
            cand[
                metric
            ]
            - ref[
                metric
            ]
        )
        for metric in [
            "roc_auc",
            "pr_auc",
            "f1",
            "mcc",
        ]
    }


def bootstrap_delta_ci(
    *,
    audit,
    y: np.ndarray,
    protein_ids: np.ndarray,
    z_reference: np.ndarray,
    z_candidate: np.ndarray,
    reps: int,
    seed: int,
    mode: str,
):
    rng = np.random.default_rng(
        seed
    )

    records = []

    for _ in range(
        reps
    ):
        if mode == "sample_stratified":
            idx = stratified_bootstrap_indices(
                y,
                rng,
            )

        elif mode == "protein_cluster":
            idx = protein_cluster_bootstrap_indices(
                protein_ids,
                rng,
            )

            if len(
                idx
            ) == 0:
                continue

            yy = np.asarray(
                y,
                dtype=np.int64,
            )[
                idx
            ]

            if (
                np.sum(
                    yy == 1
                )
                == 0
                or np.sum(
                    yy == 0
                )
                == 0
            ):
                continue

        else:
            raise ValueError(
                mode
            )

        delta = metric_delta(
            audit=audit,
            y=np.asarray(
                y
            )[
                idx
            ],
            z_reference=np.asarray(
                z_reference
            )[
                idx
            ],
            z_candidate=np.asarray(
                z_candidate
            )[
                idx
            ],
        )

        records.append(
            delta
        )

    if len(
        records
    ) < max(
        100,
        reps // 4,
    ):
        raise RuntimeError(
            f"Too few valid bootstrap replicates for {mode}: {len(records)}"
        )

    df = pd.DataFrame(
        records
    )

    rows = []

    for metric in [
        "roc_auc",
        "pr_auc",
        "f1",
        "mcc",
    ]:
        values = df[
            metric
        ].to_numpy(
            np.float64
        )

        rows.append({
            "bootstrap_mode": mode,
            "metric": metric,
            "valid_reps": int(
                len(
                    values
                )
            ),
            "delta_mean": float(
                np.mean(
                    values
                )
            ),
            "ci_lower_2p5": float(
                np.quantile(
                    values,
                    0.025,
                )
            ),
            "ci_upper_97p5": float(
                np.quantile(
                    values,
                    0.975,
                )
            ),
            "prob_delta_gt_0": float(
                np.mean(
                    values > 0.0
                )
            ),
        })

    return pd.DataFrame(
        rows
    )


def add_ensemble_metric(
    rows,
    *,
    audit,
    benchmark,
    scope,
    model,
    y,
    logits_by_seed,
):
    stack = np.stack(
        [
            np.asarray(
                z,
                dtype=np.float64,
            )
            for z
            in logits_by_seed
        ],
        axis=0,
    )

    z_bar = np.mean(
        stack,
        axis=0,
    )

    p_bar = sigmoid_np(
        z_bar
    )

    m = audit.safe_metrics(
        y,
        p_bar,
    )

    rows.append({
        "benchmark": benchmark,
        "scope": scope,
        "model": model,
        "n": int(
            len(
                y
            )
        ),
        "seed_count": int(
            stack.shape[
                0
            ]
        ),
        "ensemble_protocol": "mean_logit",
        **m,
    })

    return z_bar


def main():
    args = parse_args()

    root = args.project_root.resolve()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 186)
    print(
        "STAGE 43D-11A — PROTEOCAST CROSS-PROTEIN COMPARABILITY AUDIT"
    )
    print("=" * 186)
    print("Training: NONE")
    print("Selection: NONE")
    print("Hyperparameter tuning: NONE")
    print(f"Device: {device}")
    print(f"Protocol: {PROTOCOL}")
    print(f"Seeds: {args.model_seeds}")
    print(
        f"Bootstrap reps: {args.bootstrap_reps}"
    )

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

    five_membership = (
        five_df[
            "generalization_membership"
        ]
        .astype(str)
        .str.strip()
    )

    five_unseen = (
        five_membership
        == "seen_protein_unseen_mutation"
    ).to_numpy(
        bool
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
        five_protein_col,
        five_protein_ids_all,
    ) = detect_protein_column(
        five_df,
        "five_gene",
    )

    (
        drgn_protein_col,
        drgn_protein_ids_all,
    ) = detect_protein_column(
        drgn_df,
        "drgn",
    )

    five_protein_ids = (
        five_protein_ids_all[
            five_unseen
        ]
    )

    drgn_protein_ids = (
        drgn_protein_ids_all[
            drgn_unseen
        ]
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
        "\nPROTEIN COLUMN AUDIT"
    )

    print(
        protein_column_audit.to_string(
            index=False
        )
    )

    stage9a_root = (
        root
        / "outputs/final"
        / "stage43d9a_grouped_proteocast_representation_expert"
    )

    out_root = (
        root
        / "outputs/final"
        / "stage43d11a_proteocast_cross_protein_comparability"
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
            "y": (
                y_training[
                    internal_global[
                        internal_val_mask
                    ]
                ]
            ).copy(),
            "protein_ids": (
                internal_protein_ids
            ),
            "logits": {
                model: []
                for model in MODELS
            },
        },
        (
            "five_gene",
            "unseen_mutation_461",
        ): {
            "y": (
                y_five[
                    five_unseen
                ]
            ).copy(),
            "protein_ids": (
                five_protein_ids
            ),
            "logits": {
                model: []
                for model in MODELS
            },
        },
        (
            "drgn",
            "mutation_unseen_1662",
        ): {
            "y": (
                y_drgn[
                    drgn_unseen
                ]
            ).copy(),
            "protein_ids": (
                drgn_protein_ids
            ),
            "logits": {
                model: []
                for model in MODELS
            },
        },
    }

    variance_rows = []

    print(
        "\n[1/5] RECONSTRUCT FIVE-SEED FROZEN ARMS"
    )

    for seed in [
        int(x)
        for x in args.model_seeds
    ]:
        print(
            "\n"
            + "#" * 186
        )
        print(
            f"SEED {seed}"
        )
        print(
            "#" * 186
        )

        parent_seed_dir = (
            stage9a_root
            / f"seed{seed}"
        )

        parent_config = json.loads(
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
            parent_config[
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

        # --------------------------------------------------------------
        # INTERNAL
        # --------------------------------------------------------------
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
            raw_internal,
            _,
        ) = mod43b.build_gate_raw_frame(
            internal_df_full,
            result_internal,
            plddt_mode=(
                pc_prep[
                    "plddt_mode"
                ]
            ),
        )

        (
            sources_internal,
            qc,
        ) = audit.build_grouped_sources(
            seed=seed,
            benchmark="internal",
            result=result_internal,
            raw_frame=raw_internal,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        X_pc_internal = (
            stage9a.transform_pc_features(
                stage9a.extract_pc_feature_frame(
                    raw_internal
                ),
                pc_prep,
            )
        )

        (
            _,
            _,
            z_parent_internal,
            _,
        ) = stage9a.infer_expert(
            model=parent_model,
            identity_fallback=(
                parent_fallback
            ),
            X_pc=(
                X_pc_internal
            ),
            z_d2=(
                result_internal[
                    "z_d2"
                ]
            ),
            r_phys=(
                sources_internal[
                    "r_phys"
                ]
            ),
            r_pc_base=(
                sources_internal[
                    "r_proteocast"
                ]
            ),
            device=device,
        )

        z_d2_internal = np.asarray(
            result_internal[
                "z_d2"
            ],
            dtype=np.float64,
        )

        r_phys_internal = np.asarray(
            sources_internal[
                "r_phys"
            ],
            dtype=np.float64,
        )

        r_pc_internal = np.asarray(
            sources_internal[
                "r_proteocast"
            ],
            dtype=np.float64,
        )

        arms_internal = {
            "D2Deep": (
                z_d2_internal
            ),
            "PhysChemOnly": (
                z_d2_internal
                + STRENGTH
                * np.tanh(
                    r_phys_internal
                )
            ),
            "ProteoCastOnly": (
                z_d2_internal
                + STRENGTH
                * np.tanh(
                    r_pc_internal
                )
            ),
            "CurrentBio": np.asarray(
                result_internal[
                    "z_final"
                ],
                dtype=np.float64,
            ),
            "Stage43D9A": np.asarray(
                z_parent_internal,
                dtype=np.float64,
            ),
        }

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

        v = variance_decomposition(
            X=(
                X_pc_internal[
                    internal_val_mask
                ]
            ),
            protein_ids=(
                internal_protein_ids
            ),
            feature_names=(
                PROTEOCAST_FEATURE_NAMES
            ),
        )

        v.insert(
            0,
            "seed",
            seed,
        )

        v.insert(
            1,
            "benchmark",
            "internal",
        )

        v.insert(
            2,
            "scope",
            "canonical_val_context_complete",
        )

        variance_rows.append(
            v
        )

        # --------------------------------------------------------------
        # FIVE-GENE
        # --------------------------------------------------------------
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
            raw_five,
            _,
        ) = mod43b.build_gate_raw_frame(
            five_df,
            result_five,
            plddt_mode=(
                pc_prep[
                    "plddt_mode"
                ]
            ),
        )

        (
            sources_five,
            _,
        ) = audit.build_grouped_sources(
            seed=seed,
            benchmark="five_gene",
            result=result_five,
            raw_frame=raw_five,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        X_pc_five = (
            stage9a.transform_pc_features(
                stage9a.extract_pc_feature_frame(
                    raw_five
                ),
                pc_prep,
            )
        )

        (
            _,
            _,
            z_parent_five,
            _,
        ) = stage9a.infer_expert(
            model=parent_model,
            identity_fallback=(
                parent_fallback
            ),
            X_pc=(
                X_pc_five
            ),
            z_d2=(
                result_five[
                    "z_d2"
                ]
            ),
            r_phys=(
                sources_five[
                    "r_phys"
                ]
            ),
            r_pc_base=(
                sources_five[
                    "r_proteocast"
                ]
            ),
            device=device,
        )

        z_d2_five = np.asarray(
            result_five[
                "z_d2"
            ],
            dtype=np.float64,
        )

        r_phys_five = np.asarray(
            sources_five[
                "r_phys"
            ],
            dtype=np.float64,
        )

        r_pc_five = np.asarray(
            sources_five[
                "r_proteocast"
            ],
            dtype=np.float64,
        )

        arms_five = {
            "D2Deep": (
                z_d2_five
            ),
            "PhysChemOnly": (
                z_d2_five
                + STRENGTH
                * np.tanh(
                    r_phys_five
                )
            ),
            "ProteoCastOnly": (
                z_d2_five
                + STRENGTH
                * np.tanh(
                    r_pc_five
                )
            ),
            "CurrentBio": np.asarray(
                result_five[
                    "z_final"
                ],
                dtype=np.float64,
            ),
            "Stage43D9A": np.asarray(
                z_parent_five,
                dtype=np.float64,
            ),
        }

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

        v = variance_decomposition(
            X=(
                X_pc_five[
                    five_unseen
                ]
            ),
            protein_ids=(
                five_protein_ids
            ),
            feature_names=(
                PROTEOCAST_FEATURE_NAMES
            ),
        )

        v.insert(
            0,
            "seed",
            seed,
        )

        v.insert(
            1,
            "benchmark",
            "five_gene",
        )

        v.insert(
            2,
            "scope",
            "unseen_mutation_461",
        )

        variance_rows.append(
            v
        )

        # --------------------------------------------------------------
        # DRGN
        # --------------------------------------------------------------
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
            raw_drgn,
            _,
        ) = mod43b.build_gate_raw_frame(
            drgn_df,
            result_drgn,
            plddt_mode=(
                pc_prep[
                    "plddt_mode"
                ]
            ),
        )

        (
            sources_drgn,
            _,
        ) = audit.build_grouped_sources(
            seed=seed,
            benchmark="drgn",
            result=result_drgn,
            raw_frame=raw_drgn,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        X_pc_drgn = (
            stage9a.transform_pc_features(
                stage9a.extract_pc_feature_frame(
                    raw_drgn
                ),
                pc_prep,
            )
        )

        (
            _,
            _,
            z_parent_drgn,
            _,
        ) = stage9a.infer_expert(
            model=parent_model,
            identity_fallback=(
                parent_fallback
            ),
            X_pc=(
                X_pc_drgn
            ),
            z_d2=(
                result_drgn[
                    "z_d2"
                ]
            ),
            r_phys=(
                sources_drgn[
                    "r_phys"
                ]
            ),
            r_pc_base=(
                sources_drgn[
                    "r_proteocast"
                ]
            ),
            device=device,
        )

        z_d2_drgn = np.asarray(
            result_drgn[
                "z_d2"
            ],
            dtype=np.float64,
        )

        r_phys_drgn = np.asarray(
            sources_drgn[
                "r_phys"
            ],
            dtype=np.float64,
        )

        r_pc_drgn = np.asarray(
            sources_drgn[
                "r_proteocast"
            ],
            dtype=np.float64,
        )

        arms_drgn = {
            "D2Deep": (
                z_d2_drgn
            ),
            "PhysChemOnly": (
                z_d2_drgn
                + STRENGTH
                * np.tanh(
                    r_phys_drgn
                )
            ),
            "ProteoCastOnly": (
                z_d2_drgn
                + STRENGTH
                * np.tanh(
                    r_pc_drgn
                )
            ),
            "CurrentBio": np.asarray(
                result_drgn[
                    "z_final"
                ],
                dtype=np.float64,
            ),
            "Stage43D9A": np.asarray(
                z_parent_drgn,
                dtype=np.float64,
            ),
        }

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

        v = variance_decomposition(
            X=(
                X_pc_drgn[
                    drgn_unseen
                ]
            ),
            protein_ids=(
                drgn_protein_ids
            ),
            feature_names=(
                PROTEOCAST_FEATURE_NAMES
            ),
        )

        v.insert(
            0,
            "seed",
            seed,
        )

        v.insert(
            1,
            "benchmark",
            "drgn",
        )

        v.insert(
            2,
            "scope",
            "mutation_unseen_1662",
        )

        variance_rows.append(
            v
        )

        print(
            "QC PASS | "
            f"source_error="
            f"{qc['source_reconstruction_max_abs_error']:.2e}"
        )

    print(
        "\n[2/5] FAIR MEAN-LOGIT ENSEMBLE"
    )

    ensemble_metric_rows = []
    ensemble_logits = {}

    for (
        benchmark,
        scope,
    ), payload in ensemble.items():
        ensemble_logits[
            (
                benchmark,
                scope,
            )
        ] = {}

        for model_name in MODELS:
            z_bar = add_ensemble_metric(
                ensemble_metric_rows,
                audit=audit,
                benchmark=benchmark,
                scope=scope,
                model=model_name,
                y=payload[
                    "y"
                ],
                logits_by_seed=(
                    payload[
                        "logits"
                    ][
                        model_name
                    ]
                ),
            )

            ensemble_logits[
                (
                    benchmark,
                    scope,
                )
            ][
                model_name
            ] = z_bar

    ensemble_metric_df = pd.DataFrame(
        ensemble_metric_rows
    )

    print(
        ensemble_metric_df[
            [
                "benchmark",
                "scope",
                "model",
                "roc_auc",
                "pr_auc",
                "f1",
                "mcc",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n[3/5] WITHIN-PROTEIN vs CROSS-PROTEIN RANKING"
    )

    pair_rows = []

    for (
        benchmark,
        scope,
    ), payload in ensemble.items():
        y = payload[
            "y"
        ]

        protein_ids = payload[
            "protein_ids"
        ]

        z_lookup = ensemble_logits[
            (
                benchmark,
                scope,
            )
        ]

        for (
            comparison,
            reference_name,
            candidate_name,
        ) in COMPARISONS:
            part = pair_type_attribution(
                y=y,
                protein_ids=(
                    protein_ids
                ),
                z_reference=(
                    z_lookup[
                        reference_name
                    ]
                ),
                z_candidate=(
                    z_lookup[
                        candidate_name
                    ]
                ),
            )

            part.insert(
                0,
                "benchmark",
                benchmark,
            )

            part.insert(
                1,
                "scope",
                scope,
            )

            part.insert(
                2,
                "comparison",
                comparison,
            )

            pair_rows.append(
                part
            )

    pair_df = pd.concat(
        pair_rows,
        ignore_index=True,
    )

    drgn_pair_head = pair_df[
        (
            pair_df[
                "benchmark"
            ]
            == "drgn"
        )
        & (
            pair_df[
                "comparison"
            ].isin(
                [
                    "ProteoCastOnly_minus_D2Deep",
                    "CurrentBio_minus_D2Deep",
                    "Stage43D9A_minus_D2Deep",
                    "Stage43D9A_minus_CurrentBio",
                ]
            )
        )
    ][
        [
            "comparison",
            "pair_type",
            "pair_count",
            "delta_auroc",
            "rescued_pair_count",
            "harmed_pair_count",
            "changed_fraction",
        ]
    ]

    print(
        "\nDRGN PAIR-TYPE ATTRIBUTION"
    )

    print(
        drgn_pair_head.to_string(
            index=False
        )
    )

    print(
        "\n[4/5] PROTEOCAST VARIANCE + BOOTSTRAP"
    )

    variance_df = pd.concat(
        variance_rows,
        ignore_index=True,
    )

    variance_aggregate = (
        variance_df
        .groupby(
            [
                "benchmark",
                "scope",
                "feature",
            ],
            as_index=False,
        )
        .agg(
            seed_count=(
                "seed",
                "nunique",
            ),
            protein_count=(
                "protein_count",
                "first",
            ),
            between_variance_fraction=(
                "between_variance_fraction",
                "mean",
            ),
            within_variance_fraction=(
                "within_variance_fraction",
                "mean",
            ),
            mean_abs_protein_mean=(
                "mean_abs_protein_mean",
                "mean",
            ),
            p95_abs_protein_mean=(
                "p95_abs_protein_mean",
                "mean",
            ),
        )
    )

    print(
        "\nDRGN PROTEOCAST BETWEEN-PROTEIN VARIANCE"
    )

    print(
        variance_aggregate[
            variance_aggregate[
                "benchmark"
            ]
            == "drgn"
        ].sort_values(
            "between_variance_fraction",
            ascending=False,
        ).to_string(
            index=False
        )
    )

    bootstrap_rows = []

    for (
        benchmark,
        scope,
    ) in [
        (
            "five_gene",
            "unseen_mutation_461",
        ),
        (
            "drgn",
            "mutation_unseen_1662",
        ),
    ]:
        payload = ensemble[
            (
                benchmark,
                scope,
            )
        ]

        z_lookup = ensemble_logits[
            (
                benchmark,
                scope,
            )
        ]

        for (
            comparison,
            reference_name,
            candidate_name,
        ) in [
            (
                "CurrentBio_minus_D2Deep",
                "D2Deep",
                "CurrentBio",
            ),
            (
                "Stage43D9A_minus_D2Deep",
                "D2Deep",
                "Stage43D9A",
            ),
        ]:
            for mode_offset, mode in enumerate(
                [
                    "sample_stratified",
                    "protein_cluster",
                ]
            ):
                boot = bootstrap_delta_ci(
                    audit=audit,
                    y=payload[
                        "y"
                    ],
                    protein_ids=(
                        payload[
                            "protein_ids"
                        ]
                    ),
                    z_reference=(
                        z_lookup[
                            reference_name
                        ]
                    ),
                    z_candidate=(
                        z_lookup[
                            candidate_name
                        ]
                    ),
                    reps=(
                        args.bootstrap_reps
                    ),
                    seed=(
                        args.bootstrap_seed
                        + mode_offset
                        + (
                            100
                            if benchmark
                            == "drgn"
                            else 0
                        )
                        + (
                            1000
                            if candidate_name
                            == "Stage43D9A"
                            else 0
                        )
                    ),
                    mode=mode,
                )

                boot.insert(
                    0,
                    "benchmark",
                    benchmark,
                )

                boot.insert(
                    1,
                    "scope",
                    scope,
                )

                boot.insert(
                    2,
                    "comparison",
                    comparison,
                )

                bootstrap_rows.append(
                    boot
                )

    bootstrap_df = pd.concat(
        bootstrap_rows,
        ignore_index=True,
    )

    print(
        "\nDRGN BOOTSTRAP DELTA CI"
    )

    print(
        bootstrap_df[
            bootstrap_df[
                "benchmark"
            ]
            == "drgn"
        ].to_string(
            index=False
        )
    )

    print(
        "\n[5/5] SAVE + VERDICT"
    )

    protein_column_audit.to_csv(
        out_root
        / "protein_column_audit.csv",
        index=False,
    )

    ensemble_metric_df.to_csv(
        out_root
        / "ensemble_metrics.csv",
        index=False,
    )

    pair_df.to_csv(
        out_root
        / "pair_type_ranking_attribution.csv",
        index=False,
    )

    variance_aggregate.to_csv(
        out_root
        / "proteocast_variance_decomposition.csv",
        index=False,
    )

    bootstrap_df.to_csv(
        out_root
        / "bootstrap_delta_ci.csv",
        index=False,
    )

    drgn_9a = pair_df[
        (
            pair_df[
                "benchmark"
            ]
            == "drgn"
        )
        & (
            pair_df[
                "scope"
            ]
            == "mutation_unseen_1662"
        )
        & (
            pair_df[
                "comparison"
            ]
            == "Stage43D9A_minus_D2Deep"
        )
    ]

    within_row = drgn_9a[
        drgn_9a[
            "pair_type"
        ]
        == "within_protein"
    ]

    cross_row = drgn_9a[
        drgn_9a[
            "pair_type"
        ]
        == "cross_protein"
    ]

    if (
        len(
            within_row
        )
        != 1
        or len(
            cross_row
        )
        != 1
    ):
        raise RuntimeError(
            "Cannot resolve DRGN within/cross rows."
        )

    within_delta = float(
        within_row.iloc[
            0
        ][
            "delta_auroc"
        ]
    )

    cross_delta = float(
        cross_row.iloc[
            0
        ][
            "delta_auroc"
        ]
    )

    if (
        within_delta >= 0.0
        and cross_delta < 0.0
    ):
        verdict = (
            "CROSS_PROTEIN_COMPARABILITY_STRONGLY_SUPPORTED"
        )

        next_architecture = (
            "Protein-Relative ProteoCast Calibration"
        )

        interpretation = (
            "Stage43D-9A preserves/improves within-protein ranking but "
            "degrades cross-protein ranking on DRGN. This directly supports "
            "protein-specific calibration of ProteoCast context before fusion."
        )

    elif (
        cross_delta
        < within_delta
    ):
        verdict = (
            "CROSS_PROTEIN_COMPARABILITY_PARTIALLY_SUPPORTED"
        )

        next_architecture = (
            "Protein-Relative ProteoCast Calibration, with internal-only "
            "regularization preserving global D2Deep comparability"
        )

        interpretation = (
            "Both pair types may contain ranking loss, but cross-protein "
            "pairs are worse. Protein-relative calibration is justified, "
            "but it should preserve D2Deep global ordering rather than fully "
            "replace absolute ProteoCast context."
        )

    else:
        verdict = (
            "CROSS_PROTEIN_COMPARABILITY_NOT_SUPPORTED"
        )

        next_architecture = (
            "Do not introduce protein-relative calibration yet; audit "
            "mutation-level context heterogeneity instead."
        )

        interpretation = (
            "Cross-protein pairs are not worse than within-protein pairs. "
            "The current evidence does not support protein-scale mismatch as "
            "the main DRGN ranking mechanism."
        )

    drgn_variance = variance_aggregate[
        variance_aggregate[
            "benchmark"
        ]
        == "drgn"
    ].sort_values(
        "between_variance_fraction",
        ascending=False,
    )

    top_shift_features = (
        drgn_variance[
            [
                "feature",
                "between_variance_fraction",
            ]
        ]
        .head(
            4
        )
        .to_dict(
            orient="records"
        )
    )

    summary = {
        "stage": "43D-11A",
        "experiment": (
            "ProteoCast Cross-Protein Comparability Audit"
        ),
        "training": False,
        "selection": False,
        "hyperparameter_tuning": False,
        "primary_protocol": (
            "five-seed fair mean-logit"
        ),
        "drgn_stage9a_within_protein_delta_auroc": (
            within_delta
        ),
        "drgn_stage9a_cross_protein_delta_auroc": (
            cross_delta
        ),
        "top_between_protein_shift_features": (
            top_shift_features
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
            "post-hoc audit and bootstrap only; no fitting or selection"
        ),
    }

    (
        out_root
        / "stage43d11a_summary.json"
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
