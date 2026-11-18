#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41X.1
Repair DRGN ↔ training mutation identity matching.

Why
---
Stage41V established:
    Full DRGN exact overlap      = 947 / 3603
    Context-ready exact overlap  = 916 / 2578

But Stage41X removed 0 training rows, showing that the
existing string mutation_key formats were incompatible.

This script DOES NOT trust mutation_key strings.

Instead, it reconstructs mutation identity from:

    protein_id + WT_AA + position + MUT_AA

and automatically identifies which protein-ID column pairing
reproduces the frozen Stage41V overlap flags.

NO training.
NO inference.

Outputs
-------
data/processed/external/drgn/evaluation_bank/

    training_decontam_context_ready_fixed.csv
    removed_training_rows_context_ready_fixed.csv

    training_decontam_full_drgn_fixed.csv
    removed_training_rows_full_drgn_fixed.csv

    d2deep_style_5fold_summary_fixed.csv

    mutation_identity_scheme_audit.csv
    stage41x1_repair_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

BENCHMARK = (
    PROJECT_ROOT
    / "data/interim/drgn_strict_benchmark_audit"
    / "drgn_strict_benchmark_manifest.csv"
)

TRAINING = (
    PROJECT_ROOT
    / "data/processed/training"
    / "d2deep_training_pool_2200.csv"
)

BANK = (
    PROJECT_ROOT
    / "data/processed/external/drgn/evaluation_bank"
)

FULL_FOLDS = (
    BANK
    / "drgn_full_d2deep_style_5fold.csv"
)

READY_FOLDS = (
    BANK
    / "drgn_context_ready_d2deep_style_5fold.csv"
)


EXPECTED_FULL_OVERLAP = 947
EXPECTED_READY_OVERLAP = 916


# ============================================================
# Basic normalization
# ============================================================

def norm_id(x):

    if pd.isna(x):
        return ""

    return str(x).strip().upper()


def norm_aa(x):

    if pd.isna(x):
        return ""

    return str(x).strip().upper()


def norm_pos(x):

    return int(
        float(x)
    )


def bool_series(s):

    if pd.api.types.is_bool_dtype(
        s
    ):
        return s.astype(bool)

    return (
        s.astype(str)
        .str.strip()
        .str.lower()
        .isin(
            [
                "true",
                "1",
                "yes",
                "y",
            ]
        )
    )


# ============================================================
# Canonical mutation identity
# ============================================================

def build_identity(
    df,
    id_col,
):

    required = [
        id_col,
        "AA_orig",
        "position",
        "AA_targ",
    ]

    missing = [
        c
        for c in required
        if c not in df.columns
    ]

    if missing:

        raise RuntimeError(
            f"Missing columns for identity: {missing}"
        )

    values = []

    for uid, wt, pos, mut in zip(
        df[
            id_col
        ],
        df[
            "AA_orig"
        ],
        df[
            "position"
        ],
        df[
            "AA_targ"
        ],
    ):

        values.append(
            (
                f"{norm_id(uid)}|"
                f"{norm_aa(wt)}|"
                f"{norm_pos(pos)}|"
                f"{norm_aa(mut)}"
            )
        )

    return pd.Series(
        values,
        index=df.index,
        dtype=str,
    )


# ============================================================
# Candidate ID columns
# ============================================================

def id_candidates(
    df,
):

    preferred = [
        "uniprot",
        "uni_canonical",
        "proteocast_uniprot",
    ]

    return [
        c
        for c in preferred
        if c in df.columns
    ]


# ============================================================
# Audit identity schemes
# ============================================================

def audit_schemes(
    bench,
    training,
):

    frozen_overlap = bool_series(
        bench[
            "exact_mutation_overlap"
        ]
    ).to_numpy()

    context_ready = bool_series(
        bench[
            "context_ready"
        ]
    ).to_numpy()

    rows = []

    drgn_candidates = (
        id_candidates(
            bench
        )
    )

    train_candidates = (
        id_candidates(
            training
        )
    )

    if not drgn_candidates:

        raise RuntimeError(
            "No DRGN protein ID columns found."
        )

    if not train_candidates:

        raise RuntimeError(
            "No training protein ID columns found."
        )

    for drgn_id in drgn_candidates:

        drgn_key = build_identity(
            bench,
            drgn_id,
        )

        for train_id in train_candidates:

            train_key = build_identity(
                training,
                train_id,
            )

            train_key_set = set(
                train_key
            )

            computed = (
                drgn_key
                .isin(
                    train_key_set
                )
                .to_numpy()
            )

            full_overlap = int(
                computed.sum()
            )

            ready_overlap = int(
                (
                    computed
                    &
                    context_ready
                ).sum()
            )

            mismatches = int(
                (
                    computed
                    != frozen_overlap
                ).sum()
            )

            false_positive = int(
                (
                    computed
                    &
                    ~frozen_overlap
                ).sum()
            )

            false_negative = int(
                (
                    ~computed
                    &
                    frozen_overlap
                ).sum()
            )

            rows.append(
                {
                    "drgn_id_column":
                        drgn_id,

                    "training_id_column":
                        train_id,

                    "computed_full_overlap":
                        full_overlap,

                    "computed_ready_overlap":
                        ready_overlap,

                    "frozen_full_overlap":
                        int(
                            frozen_overlap.sum()
                        ),

                    "flag_mismatches":
                        mismatches,

                    "false_positive":
                        false_positive,

                    "false_negative":
                        false_negative,

                    "exact_frozen_match":
                        (
                            mismatches == 0
                            and
                            full_overlap
                            == EXPECTED_FULL_OVERLAP
                            and
                            ready_overlap
                            == EXPECTED_READY_OVERLAP
                        ),
                }
            )

    return pd.DataFrame(
        rows
    )


# ============================================================
# Decontamination
# ============================================================

def decontaminate(
    training,
    training_id_col,
    test,
    test_id_col,
    tag,
):

    train = training.copy()

    test_df = test.copy()

    train[
        "_canonical_mutation_identity"
    ] = build_identity(
        train,
        training_id_col,
    )

    test_df[
        "_canonical_mutation_identity"
    ] = build_identity(
        test_df,
        test_id_col,
    )

    test_keys = set(
        test_df[
            "_canonical_mutation_identity"
        ]
    )

    remove_mask = (
        train[
            "_canonical_mutation_identity"
        ]
        .isin(
            test_keys
        )
    )

    removed = (
        train[
            remove_mask
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    clean = (
        train[
            ~remove_mask
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    remaining_overlap = (
        set(
            clean[
                "_canonical_mutation_identity"
            ]
        )
        &
        test_keys
    )

    if remaining_overlap:

        raise RuntimeError(
            f"{tag}: overlap remains after decontamination."
        )

    # Keep identity column for traceability.
    clean_path = (
        BANK
        / f"training_decontam_{tag}_fixed.csv"
    )

    removed_path = (
        BANK
        / f"removed_training_rows_{tag}_fixed.csv"
    )

    clean.to_csv(
        clean_path,
        index=False,
    )

    removed.to_csv(
        removed_path,
        index=False,
    )

    return {
        "test_rows":
            int(
                len(
                    test_df
                )
            ),

        "test_unique_identity":
            int(
                test_df[
                    "_canonical_mutation_identity"
                ].nunique()
            ),

        "matched_test_keys":
            int(
                removed[
                    "_canonical_mutation_identity"
                ].nunique()
            ),

        "removed_training_rows":
            int(
                len(
                    removed
                )
            ),

        "remaining_training_rows":
            int(
                len(
                    clean
                )
            ),

        "remaining_overlap_keys":
            0,

        "clean_path":
            str(
                clean_path
            ),

        "removed_path":
            str(
                removed_path
            ),
    }


# ============================================================
# Recompute fold removal summary
# ============================================================

def fold_summary(
    training,
    training_id_col,
    fold_df,
    fold_test_id_col,
    dataset_name,
):

    train = training.copy()

    train[
        "_canonical_mutation_identity"
    ] = build_identity(
        train,
        training_id_col,
    )

    rows = []

    for fold_id in sorted(
        fold_df[
            "d2deep_style_fold"
        ].astype(int).unique()
    ):

        test = (
            fold_df[
                fold_df[
                    "d2deep_style_fold"
                ].astype(int)
                .eq(
                    fold_id
                )
            ]
            .copy()
        )

        test[
            "_canonical_mutation_identity"
        ] = build_identity(
            test,
            fold_test_id_col,
        )

        test_keys = set(
            test[
                "_canonical_mutation_identity"
            ]
        )

        remove_mask = (
            train[
                "_canonical_mutation_identity"
            ]
            .isin(
                test_keys
            )
        )

        removed = (
            train[
                remove_mask
            ]
        )

        rows.append(
            {
                "dataset":
                    dataset_name,

                "fold":
                    int(
                        fold_id
                    ),

                "test_rows":
                    int(
                        len(
                            test
                        )
                    ),

                "test_unique_keys":
                    int(
                        len(
                            test_keys
                        )
                    ),

                "training_rows_removed":
                    int(
                        remove_mask.sum()
                    ),

                "training_unique_keys_removed":
                    int(
                        removed[
                            "_canonical_mutation_identity"
                        ].nunique()
                    ),

                "training_rows_remaining":
                    int(
                        len(
                            train
                        )
                        -
                        remove_mask.sum()
                    ),
            }
        )

    return rows


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 120)
    print(
        "STAGE 41X.1 — REPAIR DRGN "
        "DECONTAMINATION IDENTITY"
    )
    print("=" * 120)

    BANK.mkdir(
        parents=True,
        exist_ok=True,
    )

    bench = pd.read_csv(
        BENCHMARK
    ).reset_index(
        drop=True
    )

    training = pd.read_csv(
        TRAINING
    ).reset_index(
        drop=True
    )

    if len(
        bench
    ) != 3603:

        raise RuntimeError(
            f"Expected DRGN=3603, got {len(bench)}"
        )

    if len(
        training
    ) != 6608:

        raise RuntimeError(
            f"Expected training=6608, got {len(training)}"
        )

    print()
    print("[1/5] IDENTITY SCHEME AUDIT")

    audit = audit_schemes(
        bench,
        training,
    )

    audit_path = (
        BANK
        / "mutation_identity_scheme_audit.csv"
    )

    audit.to_csv(
        audit_path,
        index=False,
    )

    print(
        audit.to_string(
            index=False
        )
    )

    valid = (
        audit[
            audit[
                "exact_frozen_match"
            ]
        ]
        .copy()
    )

    if len(
        valid
    ) == 0:

        raise RuntimeError(
            "No identity scheme reproduces the frozen "
            "947/916 overlap flags. "
            "STOP instead of guessing."
        )

    # Prefer first exact match.
    selected = (
        valid.iloc[
            0
        ]
    )

    drgn_id = str(
        selected[
            "drgn_id_column"
        ]
    )

    train_id = str(
        selected[
            "training_id_column"
        ]
    )

    print()
    print(
        "SELECTED DRGN ID:",
        drgn_id
    )

    print(
        "SELECTED TRAINING ID:",
        train_id
    )

    # --------------------------------------------------------
    # Exact consistency
    # --------------------------------------------------------

    print()
    print("[2/5] FROZEN OVERLAP CONSISTENCY")

    drgn_key = build_identity(
        bench,
        drgn_id,
    )

    train_key = build_identity(
        training,
        train_id,
    )

    computed_overlap = (
        drgn_key.isin(
            set(
                train_key
            )
        )
    )

    frozen_overlap = bool_series(
        bench[
            "exact_mutation_overlap"
        ]
    )

    ready_mask = bool_series(
        bench[
            "context_ready"
        ]
    )

    full_n = int(
        computed_overlap.sum()
    )

    ready_n = int(
        (
            computed_overlap
            &
            ready_mask
        ).sum()
    )

    print(
        "Computed full overlap:",
        full_n
    )

    print(
        "Computed context-ready overlap:",
        ready_n
    )

    print(
        "Frozen flag mismatches:",
        int(
            (
                computed_overlap
                !=
                frozen_overlap
            ).sum()
        )
    )

    if full_n != EXPECTED_FULL_OVERLAP:

        raise RuntimeError(
            "Full overlap != 947."
        )

    if ready_n != EXPECTED_READY_OVERLAP:

        raise RuntimeError(
            "Context-ready overlap != 916."
        )

    if (
        computed_overlap
        !=
        frozen_overlap
    ).any():

        raise RuntimeError(
            "Computed overlap disagrees with frozen flags."
        )

    # --------------------------------------------------------
    # Decontamination
    # --------------------------------------------------------

    print()
    print("[3/5] GLOBAL DECONTAMINATION")

    context_ready_df = (
        bench[
            ready_mask
        ]
        .copy()
    )

    context_summary = decontaminate(
        training=training,
        training_id_col=train_id,
        test=context_ready_df,
        test_id_col=drgn_id,
        tag="context_ready",
    )

    full_summary = decontaminate(
        training=training,
        training_id_col=train_id,
        test=bench,
        test_id_col=drgn_id,
        tag="full_drgn",
    )

    print()
    print(
        "Context-ready matched test keys:",
        context_summary[
            "matched_test_keys"
        ]
    )

    print(
        "Context-ready removed training rows:",
        context_summary[
            "removed_training_rows"
        ]
    )

    print(
        "Context-ready remaining training rows:",
        context_summary[
            "remaining_training_rows"
        ]
    )

    print()
    print(
        "Full DRGN matched test keys:",
        full_summary[
            "matched_test_keys"
        ]
    )

    print(
        "Full DRGN removed training rows:",
        full_summary[
            "removed_training_rows"
        ]
    )

    print(
        "Full DRGN remaining training rows:",
        full_summary[
            "remaining_training_rows"
        ]
    )

    # --------------------------------------------------------
    # Fold summaries
    # --------------------------------------------------------

    print()
    print("[4/5] FIXED 5-FOLD REMOVAL SUMMARY")

    fold_rows = []

    if FULL_FOLDS.exists():

        full_folds = pd.read_csv(
            FULL_FOLDS
        )

        fold_rows.extend(
            fold_summary(
                training,
                train_id,
                full_folds,
                drgn_id,
                "full_drgn",
            )
        )

    if READY_FOLDS.exists():

        ready_folds = pd.read_csv(
            READY_FOLDS
        )

        fold_rows.extend(
            fold_summary(
                training,
                train_id,
                ready_folds,
                drgn_id,
                "context_ready",
            )
        )

    fold_df = pd.DataFrame(
        fold_rows
    )

    fold_path = (
        BANK
        / "d2deep_style_5fold_summary_fixed.csv"
    )

    fold_df.to_csv(
        fold_path,
        index=False,
    )

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    print()
    print("[5/5] SUMMARY")

    summary = {
        "stage":
            "41X.1",

        "selected_identity_scheme": {
            "drgn_id_column":
                drgn_id,

            "training_id_column":
                train_id,

            "identity":
                "protein_id|AA_orig|position|AA_targ",
        },

        "frozen_overlap_validation": {
            "full_drgn":
                full_n,

            "context_ready":
                ready_n,

            "flag_mismatches":
                0,
        },

        "context_ready_decontamination":
            context_summary,

        "full_drgn_decontamination":
            full_summary,

        "outputs": {
            "identity_audit":
                str(
                    audit_path
                ),

            "fold_summary":
                str(
                    fold_path
                ),
        },
    }

    summary_path = (
        BANK
        / "stage41x1_repair_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 120)
    print(
        "STAGE 41X.1 SUMMARY"
    )
    print("=" * 120)

    print(
        "Selected identity:",
        f"{drgn_id} -> {train_id}"
    )

    print(
        "Full exact overlap:",
        full_n
    )

    print(
        "Context-ready exact overlap:",
        ready_n
    )

    print()

    print(
        "Context-ready removed training rows:",
        context_summary[
            "removed_training_rows"
        ]
    )

    print(
        "Context-ready remaining training rows:",
        context_summary[
            "remaining_training_rows"
        ]
    )

    print()

    print(
        "Full-DRGN removed training rows:",
        full_summary[
            "removed_training_rows"
        ]
    )

    print(
        "Full-DRGN remaining training rows:",
        full_summary[
            "remaining_training_rows"
        ]
    )

    print()

    print(
        "Summary:",
        summary_path
    )

    print("=" * 120)


if __name__ == "__main__":
    main()