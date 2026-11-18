#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 43D-11G — Intrinsic ProteoCast Reliability Regime Audit

NO TRAINING.
NO MODEL SELECTION.
NO HYPERPARAMETER TUNING.
NO EXTERNAL THRESHOLD FITTING.

Why this stage
--------------
Stage43D-11F showed that removing the part of ProteoCast linearly predictable
from D2Deep + PhysChem does NOT restore DRGN transfer. The remaining question is
whether ProteoCast is reliable only under certain intrinsic biological-quality
regimes.

This audit uses ONLY class-independent ProteoCast reliability/context signals
to define regimes:

Primary continuous reliability signals:
    local_confidence
    plddt_01

Secondary context signal:
    gemme_local_abs_contrast
        = abs(gemme_variant_score - gemme_segment_mean)

Optional native categorical regimes (if present):
    gemme_segment_state
    plddt_segment_state
    variant_class
    residue_class

Regime thresholds
-----------------
For each model seed, thresholds are fitted on INTERNAL canonical TRAIN
context-complete rows only, WITHOUT labels:

    low  : x < Q33_train
    mid  : Q33_train <= x < Q67_train
    high : x >= Q67_train

Joint intrinsic reliability:
    high_high = local_confidence >= Q67_train
                AND plddt_01 >= Q67_train

    low_low   = local_confidence < Q33_train
                AND plddt_01 < Q33_train

No threshold is chosen using Five-Gene or DRGN labels.

Utility
-------
For a correction candidate-reference:

    signed_utility = (2*y - 1) * (z_candidate - z_reference)

Primary corrections:
    ProteoCastOnly - D2Deep
    CurrentBio     - D2Deep
    Stage43D9A     - D2Deep

Interpretation
--------------
Strong intrinsic-reliability support requires, under the pre-specified
train-only joint high_high / low_low rule:

1) Internal:
       high_high utility > low_low utility
2) Five-Gene:
       high_high utility > low_low utility
3) DRGN:
       high_high utility > low_low utility
       AND high_high mean utility > 0

If supported:
    next architecture =
        Reliability-Aware ProteoCast
    where intrinsic confidence modulates ProteoCast representation using only
    rules/features learned from INTERNAL data.

If not supported:
    do NOT tune confidence thresholds on DRGN.
    The next investigation should move away from scalar reliability weighting.

Run
---
cd D:\\1\\D2Deep-PLUS\\pythonProject
python .\\scripts\\02\\43d11g_audit_intrinsic_proteocast_reliability.py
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
SEEDS = [42, 43, 44, 45, 46]
STRENGTH = 0.2

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662

PRIMARY_CONTINUOUS = [
    "local_confidence",
    "plddt_01",
]

OPTIONAL_CATEGORICAL = [
    "gemme_segment_state",
    "plddt_segment_state",
    "variant_class",
    "residue_class",
]

MODELS = [
    "D2Deep",
    "ProteoCastOnly",
    "CurrentBio",
    "Stage43D9A",
]

CORRECTIONS = [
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


def import_module(name: str, path: Path):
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


def numeric_column(
    df: pd.DataFrame,
    name: str,
):
    if name not in df.columns:
        raise RuntimeError(
            f"Required column missing: {name}. "
            f"Available={list(df.columns)}"
        )

    x = pd.to_numeric(
        df[name],
        errors="raise",
    ).to_numpy(
        np.float64
    )

    if not np.all(
        np.isfinite(x)
    ):
        raise RuntimeError(
            f"Non-finite values in {name}"
        )

    return x


def build_reliability_frame(
    raw: pd.DataFrame,
):
    out = pd.DataFrame(
        index=np.arange(
            len(raw)
        )
    )

    for name in PRIMARY_CONTINUOUS:
        out[name] = numeric_column(
            raw,
            name,
        )

    gemme_variant = numeric_column(
        raw,
        "gemme_variant_score",
    )

    gemme_segment = numeric_column(
        raw,
        "gemme_segment_mean",
    )

    out[
        "gemme_local_abs_contrast"
    ] = np.abs(
        gemme_variant
        - gemme_segment
    )

    for name in OPTIONAL_CATEGORICAL:
        if name in raw.columns:
            out[
                name
            ] = (
                raw[
                    name
                ]
                .astype(str)
                .str.strip()
                .replace(
                    {
                        "": "MISSING",
                        "nan": "MISSING",
                        "None": "MISSING",
                    }
                )
                .to_numpy(
                    dtype=object
                )
            )

    return out


def fit_train_thresholds(
    reliability: pd.DataFrame,
    train_mask: np.ndarray,
):
    train_mask = np.asarray(
        train_mask,
        dtype=bool,
    )

    thresholds = {}

    for name in (
        PRIMARY_CONTINUOUS
        + [
            "gemme_local_abs_contrast"
        ]
    ):
        x = pd.to_numeric(
            reliability[
                name
            ],
            errors="raise",
        ).to_numpy(
            np.float64
        )

        xt = x[
            train_mask
        ]

        thresholds[
            name
        ] = {
            "q33": float(
                np.quantile(
                    xt,
                    1.0 / 3.0,
                )
            ),
            "q67": float(
                np.quantile(
                    xt,
                    2.0 / 3.0,
                )
            ),
            "train_mean": float(
                np.mean(
                    xt
                )
            ),
            "train_std": float(
                np.std(
                    xt,
                    ddof=0,
                )
            ),
        }

    return thresholds


def assign_tertile(
    x: np.ndarray,
    q33: float,
    q67: float,
):
    x = np.asarray(
        x,
        dtype=np.float64,
    )

    out = np.full(
        len(x),
        "mid",
        dtype=object,
    )

    out[
        x < q33
    ] = "low"

    out[
        x >= q67
    ] = "high"

    return out


def build_regime_assignments(
    reliability: pd.DataFrame,
    thresholds: dict,
):
    regimes = {}

    for name in (
        PRIMARY_CONTINUOUS
        + [
            "gemme_local_abs_contrast"
        ]
    ):
        x = pd.to_numeric(
            reliability[
                name
            ],
            errors="raise",
        ).to_numpy(
            np.float64
        )

        regimes[
            name
        ] = assign_tertile(
            x,
            thresholds[
                name
            ][
                "q33"
            ],
            thresholds[
                name
            ][
                "q67"
            ],
        )

    lc = pd.to_numeric(
        reliability[
            "local_confidence"
        ],
        errors="raise",
    ).to_numpy(
        np.float64
    )

    pl = pd.to_numeric(
        reliability[
            "plddt_01"
        ],
        errors="raise",
    ).to_numpy(
        np.float64
    )

    joint = np.full(
        len(
            reliability
        ),
        "mixed",
        dtype=object,
    )

    high_high = (
        (
            lc
            >= thresholds[
                "local_confidence"
            ][
                "q67"
            ]
        )
        & (
            pl
            >= thresholds[
                "plddt_01"
            ][
                "q67"
            ]
        )
    )

    low_low = (
        (
            lc
            < thresholds[
                "local_confidence"
            ][
                "q33"
            ]
        )
        & (
            pl
            < thresholds[
                "plddt_01"
            ][
                "q33"
            ]
        )
    )

    joint[
        high_high
    ] = "high_high"

    joint[
        low_low
    ] = "low_low"

    regimes[
        "joint_confidence_plddt"
    ] = joint

    return regimes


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
    raw, _ = (
        mod43b.build_gate_raw_frame(
            df,
            result,
            plddt_mode=(
                pc_prep[
                    "plddt_mode"
                ]
            ),
        )
    )

    sources, qc = (
        audit.build_grouped_sources(
            seed=seed,
            benchmark=benchmark,
            result=result,
            raw_frame=raw,
            tolerance=tolerance,
        )
    )

    X_pc = (
        stage9a.transform_pc_features(
            stage9a.extract_pc_feature_frame(
                raw
            ),
            pc_prep,
        )
    )

    (
        _,
        _,
        z_9a,
        _,
    ) = stage9a.infer_expert(
        model=parent_model,
        identity_fallback=(
            parent_fallback
        ),
        X_pc=(
            X_pc
        ),
        z_d2=(
            result[
                "z_d2"
            ]
        ),
        r_phys=(
            sources[
                "r_phys"
            ]
        ),
        r_pc_base=(
            sources[
                "r_proteocast"
            ]
        ),
        device=device,
    )

    z_d2 = np.asarray(
        result[
            "z_d2"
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
        "D2Deep": (
            z_d2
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
            z_9a,
            dtype=np.float64,
        ),
        "_raw": (
            raw
        ),
        "_reliability": (
            build_reliability_frame(
                raw
            )
        ),
        "_qc": (
            qc
        ),
    }


def utility_rows_for_regime(
    *,
    seed,
    benchmark,
    scope,
    y,
    z_lookup,
    regime_name,
    assignments,
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    assignments = np.asarray(
        assignments,
        dtype=object,
    )

    rows = []

    sign = (
        2.0
        * y
        - 1.0
    )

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

        for level in pd.unique(
            assignments
        ):
            mask = (
                assignments
                == level
            )

            n = int(
                np.sum(
                    mask
                )
            )

            if n == 0:
                continue

            yy = y[
                mask
            ]

            uu = utility[
                mask
            ]

            rows.append({
                "seed": int(
                    seed
                ),
                "benchmark": benchmark,
                "scope": scope,
                "comparison": (
                    comparison
                ),
                "regime": (
                    regime_name
                ),
                "level": str(
                    level
                ),
                "n": (
                    n
                ),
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
                "signed_utility_abs_mean": float(
                    np.mean(
                        np.abs(
                            uu
                        )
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
                "correction_mean": float(
                    np.mean(
                        correction[
                            mask
                        ]
                    )
                ),
            })

    return rows


def categorical_utility_rows(
    *,
    seed,
    benchmark,
    scope,
    y,
    z_lookup,
    reliability,
):
    rows = []

    for name in OPTIONAL_CATEGORICAL:
        if name not in reliability.columns:
            continue

        values = (
            reliability[
                name
            ]
            .astype(str)
            .to_numpy(
                dtype=object
            )
        )

        value_counts = (
            pd.Series(
                values
            )
            .value_counts()
        )

        # Avoid noisy one-off categories in printed/saved mechanistic summaries.
        eligible = set(
            value_counts[
                value_counts >= 10
            ].index.tolist()
        )

        assignments = np.asarray(
            [
                v
                if v in eligible
                else "OTHER_RARE"
                for v in values
            ],
            dtype=object,
        )

        rows.extend(
            utility_rows_for_regime(
                seed=seed,
                benchmark=benchmark,
                scope=scope,
                y=y,
                z_lookup=z_lookup,
                regime_name=name,
                assignments=(
                    assignments
                ),
            )
        )

    return rows


def aggregate_regime_rows(
    df: pd.DataFrame,
):
    if len(
        df
    ) == 0:
        return pd.DataFrame()

    return (
        df
        .groupby(
            [
                "benchmark",
                "scope",
                "comparison",
                "regime",
                "level",
            ],
            as_index=False,
        )
        .agg(
            seed_count=(
                "seed",
                "nunique",
            ),
            n_mean=(
                "n",
                "mean",
            ),
            positive_fraction=(
                "positive_fraction",
                "mean",
            ),
            signed_utility_mean=(
                "signed_utility_mean",
                "mean",
            ),
            signed_utility_sd_across_seeds=(
                "signed_utility_mean",
                "std",
            ),
            helpful_fraction=(
                "helpful_fraction",
                "mean",
            ),
            harmful_fraction=(
                "harmful_fraction",
                "mean",
            ),
            correction_mean=(
                "correction_mean",
                "mean",
            ),
        )
    )


def get_joint_utility(
    aggregate_df,
    *,
    benchmark,
    comparison,
    level,
):
    sub = aggregate_df[
        (
            aggregate_df[
                "benchmark"
            ]
            == benchmark
        )
        & (
            aggregate_df[
                "comparison"
            ]
            == comparison
        )
        & (
            aggregate_df[
                "regime"
            ]
            == "joint_confidence_plddt"
        )
        & (
            aggregate_df[
                "level"
            ]
            == level
        )
    ]

    if len(
        sub
    ) != 1:
        return np.nan

    return float(
        sub.iloc[
            0
        ][
            "signed_utility_mean"
        ]
    )


def main():
    args = parse_args()

    root = args.project_root.resolve()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 184)
    print(
        "STAGE 43D-11G — INTRINSIC PROTEOCAST RELIABILITY REGIME AUDIT"
    )
    print("=" * 184)
    print("Training: NONE")
    print("Selection: NONE")
    print("Hyperparameter tuning: NONE")
    print("External threshold fitting: NONE")
    print(f"Device: {device}")
    print(f"Protocol: {PROTOCOL}")
    print(f"Seeds: {args.model_seeds}")
    print(
        "Primary thresholds: INTERNAL TRAIN Q33/Q67 of local_confidence and plddt_01"
    )

    stage9a = import_module(
        "stage9a",
        root
        / "scripts/02/43d9a_train_grouped_proteocast_representation_expert.py",
    )

    audit = import_module(
        "stage8a",
        root
        / "scripts/02/43d8a_audit_grouped_source_complementarity.py",
    )

    stage7c = import_module(
        "stage7c",
        root
        / "scripts/02/43d7c_train_physchem_only_signed_gate.py",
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

    internal_global = (
        internal_df[
            "training_row_index"
        ]
        .to_numpy(
            np.int64
        )
    )

    local_train = np.isin(
        internal_global,
        train_idx,
    )

    local_val = np.isin(
        internal_global,
        val_idx,
    )

    y_internal = (
        y_training[
            internal_global
        ]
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

    drgn_phys = drgn[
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

    stage9a_root = (
        root
        / "outputs/final/stage43d9a_grouped_proteocast_representation_expert"
    )

    out_root = (
        root
        / "outputs/final/stage43d11g_intrinsic_proteocast_reliability"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    threshold_rows = []
    continuous_rows = []
    categorical_rows = []

    print(
        "\n[1/5] FIVE-SEED TRAIN-ONLY RELIABILITY THRESHOLDS"
    )

    for seed in [
        int(
            x
        )
        for x in args.model_seeds
    ]:
        print(
            "\n"
            + "#" * 184
        )

        print(
            f"SEED {seed}"
        )

        print(
            "#" * 184
        )

        parent_dir = (
            stage9a_root
            / f"seed{seed}"
        )

        cfg = json.loads(
            (
                parent_dir
                / "selected_config.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        pc_prep = json.loads(
            (
                parent_dir
                / "proteocast_preprocessing.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        parent_fallback = bool(
            cfg[
                "identity_fallback"
            ]
        )

        parent_model = (
            stage9a.GroupedProteoCastResidualExpert(
                dropout=0.10
            )
            .to(
                device
            )
        )

        if not parent_fallback:
            state = torch.load(
                parent_dir
                / "selected_model.pt",
                map_location=device,
            )

            parent_model.load_state_dict(
                state
            )

            parent_model.eval()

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
                seed=seed,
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
                device=device,
                batch_size=(
                    args.batch_size
                ),
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        arms_internal = (
            build_arms(
                stage9a=stage9a,
                audit=audit,
                mod43b=mod43b,
                parent_model=(
                    parent_model
                ),
                parent_fallback=(
                    parent_fallback
                ),
                pc_prep=(
                    pc_prep
                ),
                seed=seed,
                benchmark="internal",
                df=internal_df,
                result=result_internal,
                device=device,
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        thresholds = (
            fit_train_thresholds(
                arms_internal[
                    "_reliability"
                ],
                local_train,
            )
        )

        for name, cfg_threshold in thresholds.items():
            threshold_rows.append({
                "seed": (
                    seed
                ),
                "feature": (
                    name
                ),
                **cfg_threshold,
            })

        internal_regimes = (
            build_regime_assignments(
                arms_internal[
                    "_reliability"
                ],
                thresholds,
            )
        )

        z_internal_scope = {
            model: (
                arms_internal[
                    model
                ][
                    local_val
                ]
            )
            for model in MODELS
        }

        y_internal_scope = (
            y_internal[
                local_val
            ]
        )

        for regime_name, assignments in internal_regimes.items():
            continuous_rows.extend(
                utility_rows_for_regime(
                    seed=seed,
                    benchmark="internal",
                    scope=(
                        "canonical_val_context_complete"
                    ),
                    y=(
                        y_internal_scope
                    ),
                    z_lookup=(
                        z_internal_scope
                    ),
                    regime_name=(
                        regime_name
                    ),
                    assignments=(
                        assignments[
                            local_val
                        ]
                    ),
                )
            )

        categorical_rows.extend(
            categorical_utility_rows(
                seed=seed,
                benchmark="internal",
                scope=(
                    "canonical_val_context_complete"
                ),
                y=(
                    y_internal_scope
                ),
                z_lookup=(
                    z_internal_scope
                ),
                reliability=(
                    arms_internal[
                        "_reliability"
                    ].iloc[
                        np.where(
                            local_val
                        )[0]
                    ].reset_index(
                        drop=True
                    )
                ),
            )
        )

        def run_external(
            *,
            benchmark,
            scope,
            X_external,
            external_df,
            external_phys_raw,
            y_external,
            mask,
        ):
            result = (
                reference.compute_frozen_pipeline(
                    seed=seed,
                    root=root,
                    training_pool=(
                        pool
                    ),
                    X_training=(
                        X_training
                    ),
                    y_training=(
                        y_training
                    ),
                    train_idx=(
                        train_idx
                    ),
                    val_idx=(
                        val_idx
                    ),
                    X_external=(
                        X_external
                    ),
                    external_df=(
                        external_df
                    ),
                    external_phys_raw=(
                        external_phys_raw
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

            arms = (
                build_arms(
                    stage9a=stage9a,
                    audit=audit,
                    mod43b=mod43b,
                    parent_model=(
                        parent_model
                    ),
                    parent_fallback=(
                        parent_fallback
                    ),
                    pc_prep=(
                        pc_prep
                    ),
                    seed=seed,
                    benchmark=(
                        benchmark
                    ),
                    df=(
                        external_df
                    ),
                    result=(
                        result
                    ),
                    device=device,
                    tolerance=(
                        args.reconstruction_tolerance
                    ),
                )
            )

            regimes = (
                build_regime_assignments(
                    arms[
                        "_reliability"
                    ],
                    thresholds,
                )
            )

            y_scope = np.asarray(
                y_external,
                dtype=np.int64,
            )[
                mask
            ]

            z_scope = {
                model: (
                    arms[
                        model
                    ][
                        mask
                    ]
                )
                for model in MODELS
            }

            for regime_name, assignments in regimes.items():
                continuous_rows.extend(
                    utility_rows_for_regime(
                        seed=seed,
                        benchmark=(
                            benchmark
                        ),
                        scope=(
                            scope
                        ),
                        y=(
                            y_scope
                        ),
                        z_lookup=(
                            z_scope
                        ),
                        regime_name=(
                            regime_name
                        ),
                        assignments=(
                            assignments[
                                mask
                            ]
                        ),
                    )
                )

            categorical_rows.extend(
                categorical_utility_rows(
                    seed=seed,
                    benchmark=(
                        benchmark
                    ),
                    scope=(
                        scope
                    ),
                    y=(
                        y_scope
                    ),
                    z_lookup=(
                        z_scope
                    ),
                    reliability=(
                        arms[
                            "_reliability"
                        ].iloc[
                            np.where(
                                mask
                            )[0]
                        ].reset_index(
                            drop=True
                        )
                    ),
                )
            )

        run_external(
            benchmark="five_gene",
            scope="unseen_mutation_461",
            X_external=(
                X_five
            ),
            external_df=(
                five_df
            ),
            external_phys_raw=(
                five_phys
            ),
            y_external=(
                y_five
            ),
            mask=(
                five_unseen
            ),
        )

        run_external(
            benchmark="drgn",
            scope="mutation_unseen_1662",
            X_external=(
                X_drgn
            ),
            external_df=(
                drgn_df
            ),
            external_phys_raw=(
                drgn_phys
            ),
            y_external=(
                y_drgn
            ),
            mask=(
                drgn_unseen
            ),
        )

        qc = arms_internal[
            "_qc"
        ]

        print(
            "QC PASS | "
            f"source={qc['source_reconstruction_max_abs_error']:.2e} | "
            f"LC Q33/Q67={thresholds['local_confidence']['q33']:.4f}/"
            f"{thresholds['local_confidence']['q67']:.4f} | "
            f"pLDDT Q33/Q67={thresholds['plddt_01']['q33']:.4f}/"
            f"{thresholds['plddt_01']['q67']:.4f}"
        )

    print(
        "\n[2/5] CONTINUOUS RELIABILITY REGIMES"
    )

    continuous_df = pd.DataFrame(
        continuous_rows
    )

    continuous_summary = (
        aggregate_regime_rows(
            continuous_df
        )
    )

    drgn_pc = continuous_summary[
        (
            continuous_summary[
                "benchmark"
            ]
            == "drgn"
        )
        & (
            continuous_summary[
                "comparison"
            ]
            == "ProteoCastOnly_minus_D2Deep"
        )
        & (
            continuous_summary[
                "regime"
            ].isin(
                [
                    "local_confidence",
                    "plddt_01",
                    "joint_confidence_plddt",
                ]
            )
        )
    ]

    print(
        "\nDRGN PROTEOCAST INTRINSIC RELIABILITY"
    )

    print(
        drgn_pc[
            [
                "regime",
                "level",
                "n_mean",
                "positive_fraction",
                "signed_utility_mean",
                "helpful_fraction",
                "harmful_fraction",
                "correction_mean",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n[3/5] OPTIONAL NATIVE CATEGORICAL REGIMES"
    )

    categorical_df = pd.DataFrame(
        categorical_rows
    )

    categorical_summary = (
        aggregate_regime_rows(
            categorical_df
        )
        if len(
            categorical_df
        )
        else pd.DataFrame()
    )

    if len(
        categorical_summary
    ):
        drgn_cat = categorical_summary[
            (
                categorical_summary[
                    "benchmark"
                ]
                == "drgn"
            )
            & (
                categorical_summary[
                    "comparison"
                ]
                == "ProteoCastOnly_minus_D2Deep"
            )
        ]

        print(
            "\nDRGN NATIVE CONTEXT REGIMES"
        )

        print(
            drgn_cat[
                [
                    "regime",
                    "level",
                    "n_mean",
                    "signed_utility_mean",
                    "helpful_fraction",
                ]
            ]
            .sort_values(
                [
                    "regime",
                    "signed_utility_mean",
                ],
                ascending=[
                    True,
                    False,
                ],
            )
            .to_string(
                index=False
            )
        )

    else:
        print(
            "No optional categorical context fields were available."
        )

    print(
        "\n[4/5] TRAIN-ONLY RELIABILITY TRANSFER DECISION"
    )

    primary_comp = (
        "ProteoCastOnly_minus_D2Deep"
    )

    transfer_rows = []

    strong = True

    for benchmark in [
        "internal",
        "five_gene",
        "drgn",
    ]:
        high = get_joint_utility(
            continuous_summary,
            benchmark=benchmark,
            comparison=(
                primary_comp
            ),
            level="high_high",
        )

        low = get_joint_utility(
            continuous_summary,
            benchmark=benchmark,
            comparison=(
                primary_comp
            ),
            level="low_low",
        )

        transfer_rows.append({
            "benchmark": (
                benchmark
            ),
            "high_high_utility": (
                high
            ),
            "low_low_utility": (
                low
            ),
            "high_minus_low": (
                high - low
                if np.isfinite(
                    high
                )
                and np.isfinite(
                    low
                )
                else np.nan
            ),
        })

        strong = (
            strong
            and np.isfinite(
                high
            )
            and np.isfinite(
                low
            )
            and (
                high > low
            )
        )

    transfer_df = pd.DataFrame(
        transfer_rows
    )

    drgn_high = float(
        transfer_df[
            transfer_df[
                "benchmark"
            ]
            == "drgn"
        ].iloc[
            0
        ][
            "high_high_utility"
        ]
    )

    strong = (
        strong
        and drgn_high > 0.0
    )

    print(
        transfer_df.to_string(
            index=False
        )
    )

    print(
        "\n[5/5] SAVE + VERDICT"
    )

    threshold_df = pd.DataFrame(
        threshold_rows
    )

    threshold_summary = (
        threshold_df
        .groupby(
            "feature",
            as_index=False,
        )
        .agg(
            seed_count=(
                "seed",
                "nunique",
            ),
            q33_mean=(
                "q33",
                "mean",
            ),
            q67_mean=(
                "q67",
                "mean",
            ),
            train_mean=(
                "train_mean",
                "mean",
            ),
            train_std=(
                "train_std",
                "mean",
            ),
        )
    )

    threshold_df.to_csv(
        out_root
        / "per_seed_train_reliability_thresholds.csv",
        index=False,
    )

    threshold_summary.to_csv(
        out_root
        / "train_reliability_threshold_summary.csv",
        index=False,
    )

    continuous_summary.to_csv(
        out_root
        / "continuous_reliability_utility.csv",
        index=False,
    )

    if len(
        categorical_summary
    ):
        categorical_summary.to_csv(
            out_root
            / "categorical_context_utility.csv",
            index=False,
        )

    transfer_df.to_csv(
        out_root
        / "joint_reliability_transfer.csv",
        index=False,
    )

    if strong:
        verdict = (
            "INTRINSIC_PROTEOCAST_RELIABILITY_SUPPORTED"
        )

        next_stage = (
            "Stage43D-11H Reliability-Aware ProteoCast: use INTERNAL-train "
            "intrinsic confidence features to modulate PC representation, "
            "with exact Stage43D-9A identity initialization and strict "
            "Internal preservation."
        )

        interpretation = (
            "The pre-specified high-confidence/high-pLDDT regime has better "
            "ProteoCast signed utility than the low-confidence/low-pLDDT "
            "regime in Internal, Five-Gene, and DRGN, and is positively useful "
            "on DRGN. This supports intrinsic reliability-aware ProteoCast."
        )

    else:
        verdict = (
            "INTRINSIC_RELIABILITY_NOT_SUFFICIENT"
        )

        next_stage = (
            "Do not tune confidence/pLDDT thresholds on external labels. "
            "Move away from scalar reliability weighting and audit whether "
            "ProteoCast adds class-conditional information only through "
            "specific interaction patterns with D2Deep."
        )

        interpretation = (
            "Pre-specified train-only intrinsic reliability regimes do not "
            "consistently separate transferable from harmful ProteoCast "
            "corrections across all development benchmarks."
        )

    summary = {
        "stage": (
            "43D-11G"
        ),
        "experiment": (
            "Intrinsic ProteoCast Reliability Regime Audit"
        ),
        "training": False,
        "selection": False,
        "hyperparameter_tuning": False,
        "external_threshold_fitting": False,
        "threshold_fit": (
            "internal canonical train context-complete rows only; labels unused"
        ),
        "primary_reliability_features": (
            PRIMARY_CONTINUOUS
        ),
        "primary_joint_rule": (
            "high_high / low_low from INTERNAL-train Q33/Q67 of "
            "local_confidence and plddt_01"
        ),
        "joint_transfer": (
            transfer_df.to_dict(
                orient="records"
            )
        ),
        "verdict": (
            verdict
        ),
        "interpretation": (
            interpretation
        ),
        "next_stage": (
            next_stage
        ),
        "hard_future_guardrail": {
            "drgn_vs_d2deep": (
                "AUROC>=0, AUPRC>=0, F1>0, MCC>0"
            ),
            "internal_vs_stage9a": (
                "all four core metrics cannot decrease"
            ),
            "five_gene_vs_stage9a": (
                "all four core metrics cannot decrease"
            ),
        },
        "external_labels_usage": (
            "post-hoc evaluation only; no fitting, threshold selection, "
            "checkpoint selection, or hyperparameter tuning"
        ),
    }

    (
        out_root
        / "stage43d11g_summary.json"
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
