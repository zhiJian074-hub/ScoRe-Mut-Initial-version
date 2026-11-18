#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage16A — Context-Stratified Generalization Analysis
=====================================================

Purpose
-------
This stage DOES NOT train or modify BioD2Deep.

It asks:

    In which biological-context regimes does the frozen Stage12H BioD2Deep
    consistently outperform D2Deep?

This is the next step after Stage15A showed:
    - correction utility is learnable on INTERNAL,
    - transfers strongly to Five-Gene,
    - but does not transfer reliably to DRGN.

Scientific rule
---------------
Context strata are defined WITHOUT external labels.

Continuous stratum cut points are fit ONLY from INTERNAL-TRAIN context rows,
then frozen and applied unchanged to:

    INTERNAL canonical validation
    Five-Gene unseen mutation
    DRGN mutation-unseen

Primary continuous context axes
-------------------------------
All are transformed so "higher" has a consistent interpretation:

    evo_constraint
        = - GEMME variant score
        Higher -> stronger deleterious evolutionary constraint.

    regional_evo_constraint
        = - GEMME segment mean
        Higher -> stronger regional evolutionary constraint.

    local_confidence
        Higher -> stronger local evolutionary/context confidence.

    structure_confidence
        = pLDDT_01
        Higher -> more reliable structure context.

Each continuous axis uses INTERNAL-TRAIN tertiles:
    Low / Mid / High

No external quantile fitting.
No label-driven threshold.
No cherry-picked subgroup.

Optional categorical context axes
---------------------------------
If present in the established raw context frame, the script also reports
ALL categories for:
    variant_class
    residue_class
    gemme_segment_state
    plddt_segment_state

No category is omitted because its result is unfavorable.

Model predictions
-----------------
Uses the frozen five-seed Stage12H mean-logit predictions:

    D2Deep:
        mean_s z_D2[s]

    BioD2Deep:
        mean_s z_Stage12H[s]

Primary subgroup metrics:
    AUROC / AUPRC / F1 / MCC

Mechanism metrics:
    rescue
    harm
    net rescue
    correction precision
    rank rescued pairs
    rank harmed pairs
    net pair rescue

Important
---------
This is an ANALYSIS stage.

External subgroup labels may be used to EVALUATE subgroup behavior, but the
result must NOT be used to fit a DRGN-specific gate, threshold, or model.

Recommended run
---------------
cd D:\\1\\D2Deep-PLUS\\pythonProject

python .\\scripts\\02\\16a_analyze_context_stratified_generalization.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)


PROTOCOL = "canonical_grouped"

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_VAL_ROWS = 662
EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662

CORE_METRICS = [
    "roc_auc",
    "pr_auc",
    "f1",
    "mcc",
]

CONTINUOUS_CONTEXTS = {
    "evo_constraint": {
        "source": "gemme_variant_score",
        "sign": -1.0,
        "interpretation": (
            "Higher = stronger mutation-level evolutionary constraint"
        ),
    },
    "regional_evo_constraint": {
        "source": "gemme_segment_mean",
        "sign": -1.0,
        "interpretation": (
            "Higher = stronger regional evolutionary constraint"
        ),
    },
    "local_confidence": {
        "source": "local_confidence",
        "sign": 1.0,
        "interpretation": (
            "Higher = stronger local context confidence"
        ),
    },
    "structure_confidence": {
        "source": "plddt_01",
        "sign": 1.0,
        "interpretation": (
            "Higher = higher structural confidence"
        ),
    },
}

CATEGORICAL_CONTEXT_CANDIDATES = [
    "variant_class",
    "residue_class",
    "gemme_segment_state",
    "plddt_segment_state",
]


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )

    ap.add_argument(
        "--source-stage",
        type=Path,
        default=None,
        help=(
            "Frozen Stage12H output directory. Defaults to "
            "outputs/final/stage12h_decision_preserving_intraside_rank_refiner"
        ),
    )

    ap.add_argument(
        "--reference-seed",
        type=int,
        default=42,
        help=(
            "Seed used only to reconstruct the established raw context frame. "
            "Stage12H predictions themselves are five-seed mean-logit."
        ),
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


def import_module(name, path):
    path = Path(path)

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


def sigmoid(z):
    z = np.asarray(
        z,
        dtype=np.float64,
    )

    return 1.0 / (
        1.0
        + np.exp(
            -np.clip(
                z,
                -60.0,
                60.0,
            )
        )
    )


def safe_div(num, den):
    if den == 0:
        return float("nan")

    return float(
        num / den
    )


def safe_roc_auc(y, score):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    if (
        len(y) == 0
        or len(
            np.unique(
                y
            )
        ) < 2
    ):
        return float("nan")

    return float(
        roc_auc_score(
            y,
            score,
        )
    )


def safe_pr_auc(y, score):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    if (
        len(y) == 0
        or np.sum(
            y == 1
        ) == 0
    ):
        return float("nan")

    return float(
        average_precision_score(
            y,
            score,
        )
    )


def metrics_from_logits(y, z):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    z = np.asarray(
        z,
        dtype=np.float64,
    )

    p = sigmoid(
        z
    )

    pred = (
        z >= 0.0
    ).astype(
        np.int64
    )

    return {
        "roc_auc": safe_roc_auc(
            y,
            p,
        ),
        "pr_auc": safe_pr_auc(
            y,
            p,
        ),
        "f1": float(
            f1_score(
                y,
                pred,
                zero_division=0,
            )
        ) if len(y) > 0 else float("nan"),
        "mcc": float(
            matthews_corrcoef(
                y,
                pred,
            )
        ) if (
            len(y) > 0
            and len(
                np.unique(
                    y
                )
            ) > 1
            and len(
                np.unique(
                    pred
                )
            ) > 1
        ) else float("nan"),
    }


def metric_deltas(bio, d2):
    return {
        m: float(
            bio[
                m
            ]
            - d2[
                m
            ]
        )
        if (
            np.isfinite(
                bio[
                    m
                ]
            )
            and np.isfinite(
                d2[
                    m
                ]
            )
        )
        else float("nan")
        for m in CORE_METRICS
    }


def decision_profile(y, z_d2, z_bio):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    d2 = (
        np.asarray(
            z_d2,
            dtype=np.float64,
        )
        >= 0.0
    ).astype(
        np.int64
    )

    bio = (
        np.asarray(
            z_bio,
            dtype=np.float64,
        )
        >= 0.0
    ).astype(
        np.int64
    )

    d2_ok = (
        d2 == y
    )

    bio_ok = (
        bio == y
    )

    changed = (
        d2 != bio
    )

    rescued = (
        (~d2_ok)
        & bio_ok
    )

    harmed = (
        d2_ok
        & (~bio_ok)
    )

    changed_n = int(
        changed.sum()
    )

    rescued_n = int(
        rescued.sum()
    )

    harmed_n = int(
        harmed.sum()
    )

    return {
        "decision_changes": changed_n,
        "rescued": rescued_n,
        "harmed": harmed_n,
        "net_rescued": int(
            rescued_n
            - harmed_n
        ),
        "correction_precision": (
            safe_div(
                rescued_n,
                changed_n,
            )
        ),
    }


def pairwise_profile(y, z_d2, z_bio):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    pos = (
        y == 1
    )

    neg = (
        y == 0
    )

    if (
        np.sum(
            pos
        ) == 0
        or np.sum(
            neg
        ) == 0
    ):
        return {
            "rank_rescued_pairs": 0,
            "rank_harmed_pairs": 0,
            "net_pair_rescue": 0,
        }

    d2_gap = (
        np.asarray(
            z_d2,
            dtype=np.float64,
        )[
            pos
        ][
            :,
            None
        ]
        - np.asarray(
            z_d2,
            dtype=np.float64,
        )[
            neg
        ][
            None,
            :
        ]
    )

    bio_gap = (
        np.asarray(
            z_bio,
            dtype=np.float64,
        )[
            pos
        ][
            :,
            None
        ]
        - np.asarray(
            z_bio,
            dtype=np.float64,
        )[
            neg
        ][
            None,
            :
        ]
    )

    d2_good = (
        d2_gap > 0.0
    )

    bio_good = (
        bio_gap > 0.0
    )

    rescued = (
        (~d2_good)
        & bio_good
    )

    harmed = (
        d2_good
        & (~bio_good)
    )

    rescued_n = int(
        rescued.sum()
    )

    harmed_n = int(
        harmed.sum()
    )

    return {
        "rank_rescued_pairs": rescued_n,
        "rank_harmed_pairs": harmed_n,
        "net_pair_rescue": int(
            rescued_n
            - harmed_n
        ),
    }


def detect_stage12h_key(npz, scope):
    preferred = (
        f"{scope}_z_stage12h"
    )

    if preferred in npz.files:
        return preferred

    prefix = (
        f"{scope}_z_"
    )

    ignore = {
        f"{scope}_z_d2",
        f"{scope}_z_current",
    }

    candidates = [
        k
        for k in npz.files
        if k.startswith(
            prefix
        )
        and k not in ignore
    ]

    if len(
        candidates
    ) != 1:
        raise RuntimeError(
            f"Cannot uniquely detect Stage12H key for {scope}: {candidates}"
        )

    return candidates[
        0
    ]


def load_mean_logit_predictions(
    source_stage,
):
    seed_dirs = []

    for p in source_stage.glob(
        "seed*"
    ):
        pred = (
            p
            / "selected_predictions.npz"
        )

        if (
            p.is_dir()
            and pred.exists()
        ):
            try:
                seed = int(
                    p.name.replace(
                        "seed",
                        "",
                    )
                )
            except ValueError:
                continue

            seed_dirs.append(
                (
                    seed,
                    p,
                )
            )

    seed_dirs.sort(
        key=lambda x: x[
            0
        ]
    )

    if len(
        seed_dirs
    ) < 2:
        raise RuntimeError(
            f"Need multiple Stage12H seeds under {source_stage}"
        )

    store = {
        scope: {
            "y": None,
            "d2": [],
            "bio": [],
        }
        for scope in [
            "internal",
            "five",
            "drgn",
        ]
    }

    for seed, seed_dir in seed_dirs:
        d = np.load(
            seed_dir
            / "selected_predictions.npz",
            allow_pickle=False,
        )

        for scope in store:
            y = d[
                f"{scope}_y"
            ].astype(
                np.int64
            )

            z_d2 = d[
                f"{scope}_z_d2"
            ].astype(
                np.float64
            )

            bio_key = detect_stage12h_key(
                d,
                scope,
            )

            z_bio = d[
                bio_key
            ].astype(
                np.float64
            )

            if store[
                scope
            ][
                "y"
            ] is None:
                store[
                    scope
                ][
                    "y"
                ] = y
            elif not np.array_equal(
                store[
                    scope
                ][
                    "y"
                ],
                y,
            ):
                raise RuntimeError(
                    f"Label mismatch across seeds for {scope}"
                )

            store[
                scope
            ][
                "d2"
            ].append(
                z_d2
            )

            store[
                scope
            ][
                "bio"
            ].append(
                z_bio
            )

    for scope in store:
        store[
            scope
        ][
            "z_d2"
        ] = np.mean(
            np.stack(
                store[
                    scope
                ][
                    "d2"
                ],
                axis=0,
            ),
            axis=0,
        )

        store[
            scope
        ][
            "z_bio"
        ] = np.mean(
            np.stack(
                store[
                    scope
                ][
                    "bio"
                ],
                axis=0,
            ),
            axis=0,
        )

    return (
        [
            s
            for s, _
            in seed_dirs
        ],
        store,
    )


def build_context_raw(
    *,
    root,
    reference_seed,
    batch_size,
    tolerance,
):
    """
    Reconstruct the established raw biological-context frames by reusing
    the frozen project pipeline.

    The reference seed is used ONLY for raw context reconstruction.
    Final evaluation uses five-seed Stage12H mean-logit predictions.
    """
    stage7c = import_module(
        "stage16_stage7c",
        root
        / "scripts/02/43d7c_train_physchem_only_signed_gate.py",
    )

    audit = import_module(
        "stage16_stage8a",
        root
        / "scripts/02/43d8a_audit_grouped_source_complementarity.py",
    )

    stage12h = import_module(
        "stage16_stage12h",
        root
        / "scripts/02/12h_train_decision_preserving_intraside_rank_refiner.py",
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

    pool = pd.read_csv(
        root
        / "data/processed/training/d2deep_training_pool_2200.csv"
    ).reset_index(
        drop=True
    )

    if len(
        pool
    ) != EXPECTED_TRAINING_ROWS:
        raise RuntimeError(
            "Training row mismatch."
        )

    d = np.load(
        root
        / "data/features/d2deep/d2deep_official_2200.npz",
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
        / "data/processed/splits/d2deep_split_indices_seed42.npz",
        allow_pickle=False,
    )

    train_idx, val_idx = (
        mod43b.get_canonical_indices(
            splits
        )
    )

    if len(
        val_idx
    ) != EXPECTED_VAL_ROWS:
        raise RuntimeError(
            "Canonical validation contract mismatch."
        )

    complete_mask = (
        mod43b.complete_context_mask(
            pool
        )
    )

    complete_idx = np.where(
        complete_mask
    )[0].astype(
        np.int64
    )

    internal_df = (
        pool
        .iloc[
            complete_idx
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
            / "data/raw/prositehunter/labeled_features_meiler2001new.csv"
        )
    )

    five_phys = (
        reference.build_physchem_raw(
            five_df,
            prosite,
        )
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

    drgn_phys = drgn[
        "external_phys_raw"
    ]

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

    stage9a_root = (
        root
        / "outputs/final/stage43d9a_grouped_proteocast_representation_expert"
    )

    pc_prep = json.loads(
        (
            stage9a_root
            / f"seed{reference_seed}"
            / "proteocast_preprocessing.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    plddt_mode = (
        pc_prep[
            "plddt_mode"
        ]
    )

    # Internal complete-context raw frame.
    internal_phys = (
        pool
        .iloc[
            complete_idx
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
            seed=reference_seed,
            root=root,
            training_pool=pool,
            X_training=X_training,
            y_training=y_training,
            train_idx=train_idx,
            val_idx=val_idx,
            X_external=(
                X_training[
                    complete_idx
                ]
            ),
            external_df=(
                internal_df
            ),
            external_phys_raw=(
                internal_phys
            ),
            device=(
                "cuda"
                if __import__(
                    "torch"
                ).cuda.is_available()
                else "cpu"
            ),
            batch_size=batch_size,
            tolerance=tolerance,
        )
    )

    frozen_internal = (
        stage12h.prepare_currentbio_dataset(
            seed=reference_seed,
            benchmark="internal",
            df=internal_df,
            result=result_internal,
            plddt_mode=plddt_mode,
            audit=audit,
            mod43b=mod43b,
            tolerance=tolerance,
        )
    )

    # Five-Gene raw frame.
    result_five = (
        reference.compute_frozen_pipeline(
            seed=reference_seed,
            root=root,
            training_pool=pool,
            X_training=X_training,
            y_training=y_training,
            train_idx=train_idx,
            val_idx=val_idx,
            X_external=X_five,
            external_df=five_df,
            external_phys_raw=five_phys,
            device=(
                "cuda"
                if __import__(
                    "torch"
                ).cuda.is_available()
                else "cpu"
            ),
            batch_size=batch_size,
            tolerance=tolerance,
        )
    )

    frozen_five = (
        stage12h.prepare_currentbio_dataset(
            seed=reference_seed,
            benchmark="five_gene",
            df=five_df,
            result=result_five,
            plddt_mode=plddt_mode,
            audit=audit,
            mod43b=mod43b,
            tolerance=tolerance,
        )
    )

    # DRGN raw frame.
    result_drgn = (
        reference.compute_frozen_pipeline(
            seed=reference_seed,
            root=root,
            training_pool=pool,
            X_training=X_training,
            y_training=y_training,
            train_idx=train_idx,
            val_idx=val_idx,
            X_external=X_drgn,
            external_df=drgn_df,
            external_phys_raw=drgn_phys,
            device=(
                "cuda"
                if __import__(
                    "torch"
                ).cuda.is_available()
                else "cpu"
            ),
            batch_size=batch_size,
            tolerance=tolerance,
        )
    )

    frozen_drgn = (
        stage12h.prepare_currentbio_dataset(
            seed=reference_seed,
            benchmark="drgn",
            df=drgn_df,
            result=result_drgn,
            plddt_mode=plddt_mode,
            audit=audit,
            mod43b=mod43b,
            tolerance=tolerance,
        )
    )

    internal_raw = (
        frozen_internal[
            "raw"
        ].copy()
    )

    internal_raw[
        "training_row_index"
    ] = (
        internal_df[
            "training_row_index"
        ].to_numpy(
            np.int64
        )
    )

    return {
        "internal_raw": internal_raw,
        "internal_global_indices": (
            internal_df[
                "training_row_index"
            ].to_numpy(
                np.int64
            )
        ),
        "train_idx": np.asarray(
            train_idx,
            dtype=np.int64,
        ),
        "val_idx": np.asarray(
            val_idx,
            dtype=np.int64,
        ),
        "five_raw": (
            frozen_five[
                "raw"
            ].copy()
        ),
        "five_unseen": (
            five_unseen
        ),
        "drgn_raw": (
            frozen_drgn[
                "raw"
            ].copy()
        ),
        "drgn_unseen": (
            drgn_unseen
        ),
        "available_internal_columns": list(
            internal_raw.columns
        ),
    }


def numeric_column(
    df,
    column,
):
    if column not in df.columns:
        raise KeyError(
            column
        )

    arr = pd.to_numeric(
        df[
            column
        ],
        errors="coerce",
    ).to_numpy(
        np.float64
    )

    return arr


def derive_continuous_contexts(
    raw,
):
    out = {}

    for name, spec in CONTINUOUS_CONTEXTS.items():
        source = spec[
            "source"
        ]

        if source not in raw.columns:
            continue

        arr = numeric_column(
            raw,
            source,
        )

        out[
            name
        ] = (
            spec[
                "sign"
            ]
            * arr
        )

    return out


def fit_tertile_cutpoints(
    values,
):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    valid = np.isfinite(
        values
    )

    x = values[
        valid
    ]

    if len(
        x
    ) < 3:
        return None

    q1, q2 = np.quantile(
        x,
        [
            1.0 / 3.0,
            2.0 / 3.0,
        ],
    )

    if not (
        np.isfinite(
            q1
        )
        and np.isfinite(
            q2
        )
    ):
        return None

    return (
        float(
            q1
        ),
        float(
            q2
        ),
    )


def apply_tertiles(
    values,
    cutpoints,
):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    out = np.full(
        len(
            values
        ),
        "Missing",
        dtype=object,
    )

    valid = np.isfinite(
        values
    )

    q1, q2 = cutpoints

    low = (
        valid
        & (
            values
            <= q1
        )
    )

    mid = (
        valid
        & (
            values
            > q1
        )
        & (
            values
            <= q2
        )
    )

    high = (
        valid
        & (
            values
            > q2
        )
    )

    out[
        low
    ] = (
        "Low"
    )

    out[
        mid
    ] = (
        "Mid"
    )

    out[
        high
    ] = (
        "High"
    )

    return out


def align_internal_context_to_val(
    raw,
    val_idx,
):
    position = {
        int(
            g
        ): i
        for i, g
        in enumerate(
            np.asarray(
                val_idx,
                dtype=np.int64,
            )
        )
    }

    rows = []
    positions = []

    for i, g in enumerate(
        raw[
            "training_row_index"
        ].to_numpy(
            np.int64
        )
    ):
        if int(
            g
        ) in position:
            rows.append(
                i
            )

            positions.append(
                position[
                    int(
                        g
                    )
                ]
            )

    rows = np.asarray(
        rows,
        dtype=np.int64,
    )

    positions = np.asarray(
        positions,
        dtype=np.int64,
    )

    order = np.argsort(
        positions
    )

    return (
        raw.iloc[
            rows[
                order
            ]
        ].reset_index(
            drop=True
        ),
        positions[
            order
        ],
    )


def evaluate_stratum(
    *,
    benchmark,
    scope,
    context_axis,
    stratum,
    mask,
    y,
    z_d2,
    z_bio,
):
    mask = np.asarray(
        mask,
        dtype=bool,
    )

    y_s = np.asarray(
        y,
        dtype=np.int64,
    )[
        mask
    ]

    d2_s = np.asarray(
        z_d2,
        dtype=np.float64,
    )[
        mask
    ]

    bio_s = np.asarray(
        z_bio,
        dtype=np.float64,
    )[
        mask
    ]

    n = int(
        len(
            y_s
        )
    )

    positives = int(
        np.sum(
            y_s == 1
        )
    )

    negatives = int(
        np.sum(
            y_s == 0
        )
    )

    if n == 0:
        return {
            "benchmark": benchmark,
            "scope": scope,
            "context_axis": context_axis,
            "stratum": stratum,
            "n": 0,
            "positives": 0,
            "negatives": 0,
            **{
                f"d2_{m}": float(
                    "nan"
                )
                for m in CORE_METRICS
            },
            **{
                f"bio_{m}": float(
                    "nan"
                )
                for m in CORE_METRICS
            },
            **{
                f"delta_{m}": float(
                    "nan"
                )
                for m in CORE_METRICS
            },
            "decision_changes": 0,
            "rescued": 0,
            "harmed": 0,
            "net_rescued": 0,
            "correction_precision": float(
                "nan"
            ),
            "rank_rescued_pairs": 0,
            "rank_harmed_pairs": 0,
            "net_pair_rescue": 0,
        }

    d2m = metrics_from_logits(
        y_s,
        d2_s,
    )

    biom = metrics_from_logits(
        y_s,
        bio_s,
    )

    delta = metric_deltas(
        biom,
        d2m,
    )

    decision = decision_profile(
        y_s,
        d2_s,
        bio_s,
    )

    pair = pairwise_profile(
        y_s,
        d2_s,
        bio_s,
    )

    return {
        "benchmark": benchmark,
        "scope": scope,
        "context_axis": context_axis,
        "stratum": stratum,
        "n": n,
        "positives": positives,
        "negatives": negatives,
        **{
            f"d2_{m}": (
                d2m[
                    m
                ]
            )
            for m in CORE_METRICS
        },
        **{
            f"bio_{m}": (
                biom[
                    m
                ]
            )
            for m in CORE_METRICS
        },
        **{
            f"delta_{m}": (
                delta[
                    m
                ]
            )
            for m in CORE_METRICS
        },
        **decision,
        **pair,
    }


def finite_range(values):
    arr = np.asarray(
        values,
        dtype=np.float64,
    )

    arr = arr[
        np.isfinite(
            arr
        )
    ]

    if len(
        arr
    ) == 0:
        return float(
            "nan"
        )

    return float(
        np.max(
            arr
        )
        - np.min(
            arr
        )
    )


def safe_spearman_ordinal(
    strata_df,
    metric,
):
    order_map = {
        "Low": 0,
        "Mid": 1,
        "High": 2,
    }

    part = strata_df[
        strata_df[
            "stratum"
        ].isin(
            order_map
        )
    ].copy()

    part[
        "order"
    ] = part[
        "stratum"
    ].map(
        order_map
    )

    part = part[
        np.isfinite(
            pd.to_numeric(
                part[
                    metric
                ],
                errors="coerce",
            )
        )
    ]

    if len(
        part
    ) < 2:
        return float(
            "nan"
        )

    return float(
        part[
            "order"
        ].corr(
            part[
                metric
            ],
            method="spearman",
        )
    )


def main():
    args = parse_args()

    root = (
        args.project_root
        .resolve()
    )

    if args.source_stage is None:
        source_stage = (
            root
            / "outputs/final/stage12h_decision_preserving_intraside_rank_refiner"
        )
    else:
        source_stage = (
            args.source_stage
            if args.source_stage.is_absolute()
            else (
                root
                / args.source_stage
            )
        ).resolve()

    if not source_stage.exists():
        raise FileNotFoundError(
            source_stage
        )

    out_dir = (
        root
        / "outputs/final/stage16a_context_stratified_generalization"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 152)
    print(
        "STAGE16A — CONTEXT-STRATIFIED GENERALIZATION ANALYSIS"
    )
    print("=" * 152)
    print(
        f"Source model:     {source_stage}"
    )
    print(
        f"Reference seed:   {args.reference_seed} (raw context reconstruction only)"
    )
    print(
        "Predictions:      frozen Stage12H five-seed mean-logit"
    )
    print(
        "Continuous bins:  INTERNAL-TRAIN tertiles only"
    )
    print(
        "External fitting: NONE"
    )
    print(
        "Training:         NONE"
    )
    print(
        "Selection:        NONE"
    )

    seeds, pred = (
        load_mean_logit_predictions(
            source_stage
        )
    )

    print(
        f"Source seeds:     {seeds}"
    )

    print(
        "\n[1/6] RECONSTRUCT ESTABLISHED BIOLOGICAL CONTEXT"
    )

    context = build_context_raw(
        root=root,
        reference_seed=(
            args.reference_seed
        ),
        batch_size=(
            args.batch_size
        ),
        tolerance=(
            args.reconstruction_tolerance
        ),
    )

    internal_raw = context[
        "internal_raw"
    ]

    train_idx = context[
        "train_idx"
    ]

    val_idx = context[
        "val_idx"
    ]

    internal_train_mask = np.isin(
        internal_raw[
            "training_row_index"
        ].to_numpy(
            np.int64
        ),
        train_idx,
    )

    (
        internal_val_raw,
        internal_val_positions,
    ) = align_internal_context_to_val(
        internal_raw,
        val_idx,
    )

    if len(
        internal_val_positions
    ) == 0:
        raise RuntimeError(
            "No context-complete canonical validation rows."
        )

    five_raw = (
        context[
            "five_raw"
        ]
        .loc[
            context[
                "five_unseen"
            ]
        ]
        .reset_index(
            drop=True
        )
    )

    drgn_raw = (
        context[
            "drgn_raw"
        ]
        .loc[
            context[
                "drgn_unseen"
            ]
        ]
        .reset_index(
            drop=True
        )
    )

    # Align evaluation predictions.
    eval_bundle = {
        "internal": {
            "scope": "canonical_context_available",
            "raw": (
                internal_val_raw
            ),
            "y": (
                pred[
                    "internal"
                ][
                    "y"
                ][
                    internal_val_positions
                ]
            ),
            "z_d2": (
                pred[
                    "internal"
                ][
                    "z_d2"
                ][
                    internal_val_positions
                ]
            ),
            "z_bio": (
                pred[
                    "internal"
                ][
                    "z_bio"
                ][
                    internal_val_positions
                ]
            ),
            "coverage_numerator": int(
                len(
                    internal_val_positions
                )
            ),
            "coverage_denominator": int(
                len(
                    pred[
                        "internal"
                    ][
                        "y"
                    ]
                )
            ),
        },
        "five": {
            "scope": "unseen_mutation_461",
            "raw": (
                five_raw
            ),
            "y": (
                pred[
                    "five"
                ][
                    "y"
                ]
            ),
            "z_d2": (
                pred[
                    "five"
                ][
                    "z_d2"
                ]
            ),
            "z_bio": (
                pred[
                    "five"
                ][
                    "z_bio"
                ]
            ),
            "coverage_numerator": int(
                len(
                    five_raw
                )
            ),
            "coverage_denominator": int(
                len(
                    pred[
                        "five"
                    ][
                        "y"
                    ]
                )
            ),
        },
        "drgn": {
            "scope": "mutation_unseen_1662",
            "raw": (
                drgn_raw
            ),
            "y": (
                pred[
                    "drgn"
                ][
                    "y"
                ]
            ),
            "z_d2": (
                pred[
                    "drgn"
                ][
                    "z_d2"
                ]
            ),
            "z_bio": (
                pred[
                    "drgn"
                ][
                    "z_bio"
                ]
            ),
            "coverage_numerator": int(
                len(
                    drgn_raw
                )
            ),
            "coverage_denominator": int(
                len(
                    pred[
                        "drgn"
                    ][
                        "y"
                    ]
                )
            ),
        },
    }

    for benchmark, payload in eval_bundle.items():
        n = len(
            payload[
                "raw"
            ]
        )

        if not (
            n
            == len(
                payload[
                    "y"
                ]
            )
            == len(
                payload[
                    "z_d2"
                ]
            )
            == len(
                payload[
                    "z_bio"
                ]
            )
        ):
            raise RuntimeError(
                f"Alignment mismatch for {benchmark}: "
                f"raw={n}, y={len(payload['y'])}, "
                f"d2={len(payload['z_d2'])}, bio={len(payload['z_bio'])}"
            )

    print(
        "Coverage:"
    )

    for benchmark, payload in eval_bundle.items():
        print(
            f"  {benchmark:8s}: "
            f"{payload['coverage_numerator']}/"
            f"{payload['coverage_denominator']}"
        )

    print(
        "\n[2/6] FIT INTERNAL-TRAIN CONTEXT TERTILES"
    )

    internal_train_raw = (
        internal_raw
        .loc[
            internal_train_mask
        ]
        .reset_index(
            drop=True
        )
    )

    train_context = derive_continuous_contexts(
        internal_train_raw
    )

    cutpoints = {}

    for axis, spec in CONTINUOUS_CONTEXTS.items():
        if axis not in train_context:
            print(
                f"  SKIP {axis}: source column '{spec['source']}' unavailable"
            )
            continue

        cp = fit_tertile_cutpoints(
            train_context[
                axis
            ]
        )

        if cp is None:
            print(
                f"  SKIP {axis}: insufficient finite INTERNAL-TRAIN values"
            )
            continue

        cutpoints[
            axis
        ] = cp

        print(
            f"  {axis:26s}: "
            f"Low<= {cp[0]:.6f} | Mid<= {cp[1]:.6f} | High> {cp[1]:.6f}"
        )

    if not cutpoints:
        raise RuntimeError(
            "No continuous context strata could be constructed."
        )

    (
        out_dir
        / "context_tertile_cutpoints.json"
    ).write_text(
        json.dumps(
            {
                axis: {
                    "q33": cp[
                        0
                    ],
                    "q67": cp[
                        1
                    ],
                    "source": (
                        CONTINUOUS_CONTEXTS[
                            axis
                        ][
                            "source"
                        ]
                    ),
                    "interpretation": (
                        CONTINUOUS_CONTEXTS[
                            axis
                        ][
                            "interpretation"
                        ]
                    ),
                }
                for axis, cp
                in cutpoints.items()
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        "\n[3/6] CONTINUOUS CONTEXT STRATIFIED EVALUATION"
    )

    rows = []

    for benchmark, payload in eval_bundle.items():
        raw = payload[
            "raw"
        ]

        derived = derive_continuous_contexts(
            raw
        )

        for axis, cp in cutpoints.items():
            if axis not in derived:
                continue

            strata = apply_tertiles(
                derived[
                    axis
                ],
                cp,
            )

            for stratum in [
                "Low",
                "Mid",
                "High",
                "Missing",
            ]:
                mask = (
                    strata
                    == stratum
                )

                if (
                    stratum
                    == "Missing"
                    and int(
                        np.sum(
                            mask
                        )
                    ) == 0
                ):
                    continue

                row = evaluate_stratum(
                    benchmark=benchmark,
                    scope=payload[
                        "scope"
                    ],
                    context_axis=axis,
                    stratum=stratum,
                    mask=mask,
                    y=payload[
                        "y"
                    ],
                    z_d2=payload[
                        "z_d2"
                    ],
                    z_bio=payload[
                        "z_bio"
                    ],
                )

                rows.append(
                    row
                )

                print(
                    f"{benchmark:8s} | "
                    f"{axis:26s} | "
                    f"{stratum:7s} | "
                    f"n={row['n']:4d} | "
                    f"ΔAUROC={row['delta_roc_auc']:+.5f} | "
                    f"ΔAUPRC={row['delta_pr_auc']:+.5f} | "
                    f"ΔF1={row['delta_f1']:+.5f} | "
                    f"ΔMCC={row['delta_mcc']:+.5f} | "
                    f"NetRescue={row['net_rescued']:+d}"
                )

    strata_df = pd.DataFrame(
        rows
    )

    strata_df.to_csv(
        out_dir
        / "continuous_context_stratified_metrics.csv",
        index=False,
    )

    print(
        "\n[4/6] OPTIONAL CATEGORICAL CONTEXT STRATA"
    )

    categorical_rows = []

    available_categorical = [
        c
        for c in CATEGORICAL_CONTEXT_CANDIDATES
        if c in internal_raw.columns
    ]

    if not available_categorical:
        print(
            "No predefined categorical context columns found in the established raw frame."
        )
    else:
        print(
            "Available categorical axes:",
            available_categorical,
        )

        for benchmark, payload in eval_bundle.items():
            raw = payload[
                "raw"
            ]

            for axis in available_categorical:
                if axis not in raw.columns:
                    continue

                values = (
                    raw[
                        axis
                    ]
                    .astype(str)
                    .fillna(
                        "Missing"
                    )
                    .to_numpy()
                )

                # Report ALL observed categories. No favorable-category filtering.
                categories = sorted(
                    pd.Series(
                        values
                    ).drop_duplicates().tolist()
                )

                for category in categories:
                    mask = (
                        values
                        == category
                    )

                    row = evaluate_stratum(
                        benchmark=benchmark,
                        scope=payload[
                            "scope"
                        ],
                        context_axis=axis,
                        stratum=str(
                            category
                        ),
                        mask=mask,
                        y=payload[
                            "y"
                        ],
                        z_d2=payload[
                            "z_d2"
                        ],
                        z_bio=payload[
                            "z_bio"
                        ],
                    )

                    categorical_rows.append(
                        row
                    )

        pd.DataFrame(
            categorical_rows
        ).to_csv(
            out_dir
            / "categorical_context_stratified_metrics.csv",
            index=False,
        )

    print(
        "\n[5/6] CONTEXT-BENEFIT HETEROGENEITY SUMMARY"
    )

    summary_rows = []

    for benchmark in [
        "internal",
        "five",
        "drgn",
    ]:
        for axis in cutpoints:
            part = strata_df[
                (
                    strata_df[
                        "benchmark"
                    ]
                    == benchmark
                )
                & (
                    strata_df[
                        "context_axis"
                    ]
                    == axis
                )
                & (
                    strata_df[
                        "stratum"
                    ].isin(
                        [
                            "Low",
                            "Mid",
                            "High",
                        ]
                    )
                )
            ].copy()

            if len(
                part
            ) == 0:
                continue

            summary_rows.append({
                "benchmark": benchmark,
                "context_axis": axis,
                "n_strata": int(
                    len(
                        part
                    )
                ),
                "delta_auroc_range": finite_range(
                    part[
                        "delta_roc_auc"
                    ]
                ),
                "delta_auprc_range": finite_range(
                    part[
                        "delta_pr_auc"
                    ]
                ),
                "delta_f1_range": finite_range(
                    part[
                        "delta_f1"
                    ]
                ),
                "delta_mcc_range": finite_range(
                    part[
                        "delta_mcc"
                    ]
                ),
                "spearman_strength_vs_delta_auroc": (
                    safe_spearman_ordinal(
                        part,
                        "delta_roc_auc",
                    )
                ),
                "spearman_strength_vs_delta_auprc": (
                    safe_spearman_ordinal(
                        part,
                        "delta_pr_auc",
                    )
                ),
                "spearman_strength_vs_delta_f1": (
                    safe_spearman_ordinal(
                        part,
                        "delta_f1",
                    )
                ),
                "spearman_strength_vs_delta_mcc": (
                    safe_spearman_ordinal(
                        part,
                        "delta_mcc",
                    )
                ),
                "low_net_rescue": int(
                    part.loc[
                        part[
                            "stratum"
                        ]
                        == "Low",
                        "net_rescued",
                    ].iloc[
                        0
                    ]
                )
                if np.any(
                    part[
                        "stratum"
                    ]
                    == "Low"
                )
                else None,
                "mid_net_rescue": int(
                    part.loc[
                        part[
                            "stratum"
                        ]
                        == "Mid",
                        "net_rescued",
                    ].iloc[
                        0
                    ]
                )
                if np.any(
                    part[
                        "stratum"
                    ]
                    == "Mid"
                )
                else None,
                "high_net_rescue": int(
                    part.loc[
                        part[
                            "stratum"
                        ]
                        == "High",
                        "net_rescued",
                    ].iloc[
                        0
                    ]
                )
                if np.any(
                    part[
                        "stratum"
                    ]
                    == "High"
                )
                else None,
            })

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_df.to_csv(
        out_dir
        / "context_benefit_heterogeneity_summary.csv",
        index=False,
    )

    if len(
        summary_df
    ) > 0:
        print(
            summary_df[
                [
                    "benchmark",
                    "context_axis",
                    "delta_auroc_range",
                    "delta_auprc_range",
                    "delta_f1_range",
                    "delta_mcc_range",
                    "spearman_strength_vs_delta_auroc",
                    "spearman_strength_vs_delta_f1",
                    "high_net_rescue",
                ]
            ].to_string(
                index=False
            )
        )

    print(
        "\n[6/6] SAVE STAGE SUMMARY"
    )

    coverage = {
        benchmark: {
            "context_available": int(
                payload[
                    "coverage_numerator"
                ]
            ),
            "evaluation_total": int(
                payload[
                    "coverage_denominator"
                ]
            ),
            "coverage_fraction": float(
                payload[
                    "coverage_numerator"
                ]
                / payload[
                    "coverage_denominator"
                ]
            ),
        }
        for benchmark, payload
        in eval_bundle.items()
    }

    stage_summary = {
        "stage": (
            "16A"
        ),
        "experiment": (
            "Context-Stratified Generalization Analysis"
        ),
        "training": False,
        "model_selection": False,
        "source_model": str(
            source_stage
        ),
        "source_seeds": seeds,
        "stratification_rule": (
            "Continuous Low/Mid/High thresholds are INTERNAL-TRAIN tertiles "
            "and are frozen before Internal-val/Five-Gene/DRGN evaluation."
        ),
        "continuous_contexts": (
            CONTINUOUS_CONTEXTS
        ),
        "categorical_context_candidates": (
            CATEGORICAL_CONTEXT_CANDIDATES
        ),
        "available_categorical_contexts": (
            available_categorical
        ),
        "coverage": (
            coverage
        ),
        "primary_metrics": (
            CORE_METRICS
        ),
        "mechanism_metrics": [
            "rescued",
            "harmed",
            "net_rescued",
            "correction_precision",
            "rank_rescued_pairs",
            "rank_harmed_pairs",
            "net_pair_rescue",
        ],
        "scientific_guardrail": (
            "Report all predefined strata. External subgroup results are "
            "mechanism/generalization evidence and must not be used to tune "
            "a DRGN-specific model, threshold, or gate."
        ),
        "next_decision_rule": (
            "Use Stage16A to characterize where context is reliable. "
            "Do not create another model unless a new mechanism can be "
            "predeclared from INTERNAL-only evidence. Otherwise freeze "
            "Stage12H and proceed to untouched validation."
        ),
        "output_dir": str(
            out_dir
        ),
    }

    (
        out_dir
        / "stage16a_summary.json"
    ).write_text(
        json.dumps(
            stage_summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            stage_summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(
        "\nOutput:",
        out_dir,
    )


if __name__ == "__main__":
    main()
