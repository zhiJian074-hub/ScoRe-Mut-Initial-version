#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41X
Build a complete DRGN experiment bank.

NO TRAINING.
NO INFERENCE.
NO CHECKPOINT MODIFICATION.

Goals
-----
1. Freeze all scientifically meaningful DRGN subsets.
2. Build globally mutation-decontaminated training pools.
3. Build D2Deep-style 5-fold test assignments.
4. Never silently remove or reorder DRGN rows.

Inputs
------
data/interim/drgn_strict_benchmark_audit/
    drgn_strict_benchmark_manifest.csv

data/processed/training/
    d2deep_training_pool_2200.csv

Outputs
-------
data/processed/external/drgn/evaluation_bank/

Evaluation subsets:
    eval_full_drgn.csv
    eval_full_mutation_unseen.csv
    eval_full_known_protein_unseen_mutation.csv
    eval_full_unseen_protein.csv

    eval_context_ready_full.csv
    eval_context_ready_mutation_unseen.csv
    eval_context_ready_exact_seen.csv
    eval_context_unavailable.csv

Decontaminated training:
    training_decontam_context_ready.csv
    training_decontam_full_drgn.csv

Removed rows:
    removed_training_rows_context_ready.csv
    removed_training_rows_full_drgn.csv

5-fold:
    drgn_full_d2deep_style_5fold.csv
    drgn_context_ready_d2deep_style_5fold.csv
    d2deep_style_5fold_summary.csv

Summary:
    drgn_experiment_bank_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]

BENCHMARK = (
    PROJECT_ROOT
    / "data/interim/drgn_strict_benchmark_audit"
    / "drgn_strict_benchmark_manifest.csv"
)

TRAINING_POOL = (
    PROJECT_ROOT
    / "data/processed/training"
    / "d2deep_training_pool_2200.csv"
)

OUTDIR = (
    PROJECT_ROOT
    / "data/processed/external/drgn/evaluation_bank"
)

N_SPLITS = 5
FOLD_SEED = 42


# ============================================================
# Helpers
# ============================================================

def normalize_uid(x):

    if pd.isna(x):
        return ""

    return str(x).strip().upper()


def normalize_aa(x):

    if pd.isna(x):
        return ""

    return str(x).strip().upper()


def normalize_position(x):

    return int(
        float(x)
    )


def build_mutation_key(
    uniprot,
    aa_orig,
    position,
    aa_targ,
):

    return (
        f"{normalize_uid(uniprot)}_"
        f"{normalize_aa(aa_orig)}"
        f"{normalize_position(position)}"
        f"{normalize_aa(aa_targ)}"
    )


def ensure_mutation_key(
    df: pd.DataFrame,
) -> pd.Series:

    # --------------------------------------------
    # Prefer existing mutation_key when available.
    # --------------------------------------------

    if "mutation_key" in df.columns:

        key = (
            df[
                "mutation_key"
            ]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        if (
            key.ne("")
            .all()
        ):

            return key

    # --------------------------------------------
    # Otherwise reconstruct strictly.
    # --------------------------------------------

    required = [
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
    ]

    missing = [
        c
        for c
        in required
        if c not in df.columns
    ]

    if missing:

        raise RuntimeError(
            "Cannot construct mutation_key. "
            f"Missing columns: {missing}"
        )

    return pd.Series(
        [
            build_mutation_key(
                u,
                a,
                p,
                t,
            )
            for u, a, p, t
            in zip(
                df[
                    "uniprot"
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
            )
        ],
        index=df.index,
    )


def save_subset(
    df,
    name,
):

    path = (
        OUTDIR
        / f"{name}.csv"
    )

    df.to_csv(
        path,
        index=False,
    )

    return path


def subset_summary(
    df,
    name,
):

    labels = (
        df[
            "label"
        ]
        .astype(int)
        .value_counts()
        .sort_index()
        .to_dict()
    )

    return {
        "subset":
            name,

        "rows":
            int(
                len(df)
            ),

        "proteins":
            int(
                df[
                    "uniprot"
                ].nunique()
            ),

        "unique_mutation_keys":
            int(
                df[
                    "mutation_key"
                ].nunique()
            ),

        "label_0":
            int(
                labels.get(
                    0,
                    0,
                )
            ),

        "label_1":
            int(
                labels.get(
                    1,
                    0,
                )
            ),
    }


def build_decontaminated_training(
    training,
    test,
    name,
):

    """
    Remove ALL training rows whose mutation key occurs
    anywhere in the requested test set.

    This is deliberately stricter than removing one
    row per overlap key.
    """

    test_keys = set(
        test[
            "mutation_key"
        ].tolist()
    )

    remove_mask = (
        training[
            "mutation_key"
        ].isin(
            test_keys
        )
    )

    removed = (
        training[
            remove_mask
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    clean = (
        training[
            ~remove_mask
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    # --------------------------------------------
    # Strict leakage QC
    # --------------------------------------------

    remaining_overlap = (
        set(
            clean[
                "mutation_key"
            ]
        )
        &
        test_keys
    )

    if remaining_overlap:

        examples = sorted(
            remaining_overlap
        )[:10]

        raise RuntimeError(
            f"{name}: mutation leakage remains. "
            f"Examples={examples}"
        )

    clean_path = (
        OUTDIR
        / f"training_decontam_{name}.csv"
    )

    removed_path = (
        OUTDIR
        / f"removed_training_rows_{name}.csv"
    )

    clean.to_csv(
        clean_path,
        index=False,
    )

    removed.to_csv(
        removed_path,
        index=False,
    )

    summary = {
        "name":
            name,

        "original_training_rows":
            int(
                len(training)
            ),

        "original_unique_keys":
            int(
                training[
                    "mutation_key"
                ].nunique()
            ),

        "test_rows":
            int(
                len(test)
            ),

        "test_unique_keys":
            int(
                len(
                    test_keys
                )
            ),

        "removed_training_rows":
            int(
                len(
                    removed
                )
            ),

        "removed_unique_keys":
            int(
                removed[
                    "mutation_key"
                ].nunique()
            ),

        "remaining_training_rows":
            int(
                len(
                    clean
                )
            ),

        "remaining_unique_keys":
            int(
                clean[
                    "mutation_key"
                ].nunique()
            ),

        "remaining_test_overlap_keys":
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

    return (
        clean,
        removed,
        summary,
    )


def build_folds(
    df,
    name,
):

    """
    D2Deep-style fold assignment.

    Important:
    This follows the same leakage-control idea
    as D2Deep, but does NOT claim to reproduce
    the authors' exact historical fold assignment.
    """

    out = (
        df.copy()
        .reset_index(
            drop=True
        )
    )

    y = (
        out[
            "label"
        ]
        .astype(int)
        .to_numpy()
    )

    skf = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=FOLD_SEED,
    )

    fold = np.full(
        len(out),
        -1,
        dtype=np.int64,
    )

    dummy = np.zeros(
        len(out)
    )

    for fold_id, (
        _,
        test_idx,
    ) in enumerate(
        skf.split(
            dummy,
            y,
        )
    ):

        fold[
            test_idx
        ] = fold_id

    if (
        fold
        < 0
    ).any():

        raise RuntimeError(
            f"{name}: unassigned fold rows."
        )

    out[
        "d2deep_style_fold"
    ] = fold

    path = (
        OUTDIR
        / f"{name}_d2deep_style_5fold.csv"
    )

    out.to_csv(
        path,
        index=False,
    )

    return (
        out,
        path,
    )


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 120)
    print(
        "STAGE 41X — BUILD COMPLETE "
        "DRGN EXPERIMENT BANK"
    )
    print("=" * 120)

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for path in [
        BENCHMARK,
        TRAINING_POOL,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )

    # ========================================================
    # 1. Load
    # ========================================================

    print()
    print("[1/6] LOADING")

    bench = (
        pd.read_csv(
            BENCHMARK
        )
        .reset_index(
            drop=True
        )
    )

    training = (
        pd.read_csv(
            TRAINING_POOL
        )
        .reset_index(
            drop=True
        )
    )

    if len(
        bench
    ) != 3603:

        raise RuntimeError(
            f"Expected 3603 DRGN rows, "
            f"got {len(bench)}"
        )

    if len(
        training
    ) != 6608:

        raise RuntimeError(
            f"Expected 6608 training rows, "
            f"got {len(training)}"
        )

    bench[
        "mutation_key"
    ] = ensure_mutation_key(
        bench
    )

    training[
        "mutation_key"
    ] = ensure_mutation_key(
        training
    )

    # ========================================================
    # 2. Build all evaluation subsets
    # ========================================================

    print()
    print("[2/6] EVALUATION SUBSETS")

    exact_seen = (
        bench[
            "exact_mutation_overlap"
        ]
        .astype(bool)
    )

    context_ready = (
        bench[
            "context_ready"
        ]
        .astype(bool)
    )

    full = (
        bench.copy()
    )

    full_mutation_unseen = (
        bench[
            ~exact_seen
        ]
        .copy()
    )

    full_known_unseen = (
        bench[
            bench[
                "strict_eval_group"
            ].eq(
                "KNOWN_PROTEIN_UNSEEN_MUTATION"
            )
        ]
        .copy()
    )

    full_unseen_protein = (
        bench[
            bench[
                "strict_eval_group"
            ].eq(
                "UNSEEN_PROTEIN"
            )
        ]
        .copy()
    )

    ready = (
        bench[
            context_ready
        ]
        .copy()
    )

    ready_mutation_unseen = (
        bench[
            context_ready
            &
            ~exact_seen
        ]
        .copy()
    )

    ready_exact_seen = (
        bench[
            context_ready
            &
            exact_seen
        ]
        .copy()
    )

    unavailable = (
        bench[
            ~context_ready
        ]
        .copy()
    )

    subsets = {
        "eval_full_drgn":
            full,

        "eval_full_mutation_unseen":
            full_mutation_unseen,

        "eval_full_known_protein_unseen_mutation":
            full_known_unseen,

        "eval_full_unseen_protein":
            full_unseen_protein,

        "eval_context_ready_full":
            ready,

        "eval_context_ready_mutation_unseen":
            ready_mutation_unseen,

        "eval_context_ready_exact_seen":
            ready_exact_seen,

        "eval_context_unavailable":
            unavailable,
    }

    expected_counts = {
        "eval_full_drgn":
            3603,

        "eval_full_mutation_unseen":
            2656,

        "eval_full_known_protein_unseen_mutation":
            1898,

        "eval_full_unseen_protein":
            758,

        "eval_context_ready_full":
            2578,

        "eval_context_ready_mutation_unseen":
            1662,

        "eval_context_ready_exact_seen":
            916,

        "eval_context_unavailable":
            1025,
    }

    subset_summaries = []

    for name, df in (
        subsets.items()
    ):

        expected = (
            expected_counts[
                name
            ]
        )

        if len(
            df
        ) != expected:

            raise RuntimeError(
                f"{name}: expected "
                f"{expected}, got {len(df)}"
            )

        path = save_subset(
            df,
            name,
        )

        summary = subset_summary(
            df,
            name,
        )

        summary[
            "path"
        ] = str(
            path
        )

        subset_summaries.append(
            summary
        )

        print(
            f"{name:<48}"
            f"{len(df):>6}"
        )

    # ========================================================
    # 3. Global decontamination
    # ========================================================

    print()
    print(
        "[3/6] GLOBAL MUTATION DECONTAMINATION"
    )

    (
        clean_context,
        removed_context,
        context_decontam_summary,
    ) = build_decontaminated_training(
        training=training,
        test=ready,
        name="context_ready",
    )

    (
        clean_full,
        removed_full,
        full_decontam_summary,
    ) = build_decontaminated_training(
        training=training,
        test=full,
        name="full_drgn",
    )

    print()
    print(
        "Context-ready decontamination:"
    )

    print(
        "  removed training rows:",
        len(
            removed_context
        )
    )

    print(
        "  removed unique keys:",
        removed_context[
            "mutation_key"
        ].nunique()
    )

    print(
        "  remaining rows:",
        len(
            clean_context
        )
    )

    print()
    print(
        "Full-DRGN decontamination:"
    )

    print(
        "  removed training rows:",
        len(
            removed_full
        )
    )

    print(
        "  removed unique keys:",
        removed_full[
            "mutation_key"
        ].nunique()
    )

    print(
        "  remaining rows:",
        len(
            clean_full
        )
    )

    # ========================================================
    # 4. D2Deep-style 5-fold assignments
    # ========================================================

    print()
    print(
        "[4/6] D2DEEP-STYLE 5-FOLD ASSIGNMENTS"
    )

    (
        full_folds,
        full_fold_path,
    ) = build_folds(
        full,
        "drgn_full",
    )

    (
        ready_folds,
        ready_fold_path,
    ) = build_folds(
        ready,
        "drgn_context_ready",
    )

    fold_rows = []

    for dataset_name, fold_df in [
        (
            "full_drgn",
            full_folds,
        ),
        (
            "context_ready",
            ready_folds,
        ),
    ]:

        for fold_id in range(
            N_SPLITS
        ):

            test_fold = (
                fold_df[
                    fold_df[
                        "d2deep_style_fold"
                    ].eq(
                        fold_id
                    )
                ]
                .copy()
            )

            test_keys = set(
                test_fold[
                    "mutation_key"
                ]
            )

            remove_mask = (
                training[
                    "mutation_key"
                ].isin(
                    test_keys
                )
            )

            removed = (
                training[
                    remove_mask
                ]
            )

            fold_rows.append(
                {
                    "dataset":
                        dataset_name,

                    "fold":
                        fold_id,

                    "test_rows":
                        int(
                            len(
                                test_fold
                            )
                        ),

                    "test_label0":
                        int(
                            (
                                test_fold[
                                    "label"
                                ].astype(int)
                                == 0
                            ).sum()
                        ),

                    "test_label1":
                        int(
                            (
                                test_fold[
                                    "label"
                                ].astype(int)
                                == 1
                            ).sum()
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
                                "mutation_key"
                            ].nunique()
                        ),

                    "training_rows_remaining":
                        int(
                            len(training)
                            -
                            remove_mask.sum()
                        ),
                }
            )

    fold_summary = (
        pd.DataFrame(
            fold_rows
        )
    )

    fold_summary_path = (
        OUTDIR
        / "d2deep_style_5fold_summary.csv"
    )

    fold_summary.to_csv(
        fold_summary_path,
        index=False,
    )

    # ========================================================
    # 5. Strong QC
    # ========================================================

    print()
    print(
        "[5/6] STRICT QC"
    )

    if (
        ready[
            "mutation_key"
        ].nunique()
        !=
        len(
            ready
        )
    ):

        raise RuntimeError(
            "Context-ready DRGN contains "
            "duplicate mutation keys."
        )

    if (
        full[
            "mutation_key"
        ].nunique()
        !=
        len(
            full
        )
    ):

        raise RuntimeError(
            "Full DRGN contains "
            "duplicate mutation keys."
        )

    # Full mutation-unseen must contain zero
    # exact training overlap.
    if (
        full_mutation_unseen[
            "exact_mutation_overlap"
        ]
        .astype(bool)
        .any()
    ):

        raise RuntimeError(
            "Mutation-unseen subset still "
            "contains exact overlap."
        )

    # Context mutation-unseen must also be clean.
    if (
        ready_mutation_unseen[
            "exact_mutation_overlap"
        ]
        .astype(bool)
        .any()
    ):

        raise RuntimeError(
            "Context-ready mutation-unseen "
            "subset still contains overlap."
        )

    print(
        "Full mutation-unseen overlap: 0"
    )

    print(
        "Context-ready mutation-unseen overlap: 0"
    )

    print(
        "Decontaminated context-ready overlap: 0"
    )

    print(
        "Decontaminated full-DRGN overlap: 0"
    )

    # ========================================================
    # 6. Summary
    # ========================================================

    print()
    print(
        "[6/6] SUMMARY"
    )

    summary = {
        "stage":
            "41X",

        "evaluation_subsets":
            subset_summaries,

        "decontamination": {
            "context_ready":
                context_decontam_summary,

            "full_drgn":
                full_decontam_summary,
        },

        "d2deep_style_5fold": {
            "n_splits":
                N_SPLITS,

            "random_state":
                FOLD_SEED,

            "note":
                (
                    "Leakage-control idea follows D2Deep, "
                    "but fold assignment is newly generated "
                    "and is not claimed to reproduce the "
                    "authors' historical fold assignment."
                ),

            "full_assignment":
                str(
                    full_fold_path
                ),

            "context_ready_assignment":
                str(
                    ready_fold_path
                ),

            "fold_summary":
                str(
                    fold_summary_path
                ),
        },
    }

    summary_path = (
        OUTDIR
        / "drgn_experiment_bank_summary.json"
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
        "STAGE 41X SUMMARY"
    )
    print("=" * 120)

    print(
        "Evaluation subsets:",
        len(
            subsets
        )
    )

    print(
        "Full DRGN:",
        len(
            full
        )
    )

    print(
        "Full mutation-unseen:",
        len(
            full_mutation_unseen
        )
    )

    print(
        "Full known-protein unseen-mutation:",
        len(
            full_known_unseen
        )
    )

    print(
        "Full unseen-protein:",
        len(
            full_unseen_protein
        )
    )

    print()

    print(
        "Context-ready full:",
        len(
            ready
        )
    )

    print(
        "Context-ready mutation-unseen:",
        len(
            ready_mutation_unseen
        )
    )

    print(
        "Context-ready exact-seen:",
        len(
            ready_exact_seen
        )
    )

    print(
        "Context-unavailable:",
        len(
            unavailable
        )
    )

    print()

    print(
        "Training rows removed "
        "(context-ready decontam):",
        len(
            removed_context
        )
    )

    print(
        "Training rows remaining "
        "(context-ready decontam):",
        len(
            clean_context
        )
    )

    print()

    print(
        "Training rows removed "
        "(full-DRGN decontam):",
        len(
            removed_full
        )
    )

    print(
        "Training rows remaining "
        "(full-DRGN decontam):",
        len(
            clean_full
        )
    )

    print()

    print(
        "5-fold summary:",
        fold_summary_path
    )

    print(
        "Experiment bank:",
        OUTDIR
    )

    print(
        "Summary:",
        summary_path
    )

    print()

    print(
        "STAGE 41X: COMPLETE"
    )

    print("=" * 120)


if __name__ == "__main__":
    main()