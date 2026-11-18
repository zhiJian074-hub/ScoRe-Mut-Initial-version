#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41V
Audit the composition of the final BioD2Deep context-ready DRGN subset.

Goals
-----
1. Freeze the exact evaluation population for paired D2Deep vs BioD2Deep.
2. Quantify training-overlap/generalization strata within the strict subset.
3. Compare context-ready vs context-unavailable DRGN rows to detect
   potential availability/selection bias.

No model inference is performed.

Inputs
------
data/interim/drgn_proteocast_strict_manifest/
    drgn_proteocast_strict_manifest.csv

data/interim/drgn_downstream_audit/
    drgn_training_overlap_audit.csv

data/features/biod2deep/external/drgn/
    drgn_biod2deep_base_master.csv

Outputs
-------
data/interim/drgn_strict_benchmark_audit/

    drgn_strict_benchmark_manifest.csv
    drgn_context_ready_composition.csv
    drgn_context_unavailable_composition.csv
    drgn_context_availability_bias.csv
    drgn_strict_benchmark_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

STRICT_MANIFEST = (
    PROJECT_ROOT
    / "data/interim/drgn_proteocast_strict_manifest"
    / "drgn_proteocast_strict_manifest.csv"
)

TRAIN_OVERLAP = (
    PROJECT_ROOT
    / "data/interim/drgn_downstream_audit"
    / "drgn_training_overlap_audit.csv"
)

BASE_MASTER = (
    PROJECT_ROOT
    / "data/features/biod2deep/external/drgn"
    / "drgn_biod2deep_base_master.csv"
)

OUTDIR = (
    PROJECT_ROOT
    / "data/interim/drgn_strict_benchmark_audit"
)


def summarize_subset(
    df: pd.DataFrame,
    name: str,
) -> dict:

    n = len(df)

    if n == 0:
        return {
            "subset": name,
            "n": 0,
        }

    label = pd.to_numeric(
        df["label"],
        errors="raise",
    ).astype(int)

    lengths = pd.to_numeric(
        df["protein_length"],
        errors="coerce",
    )

    exact = (
        df[
            "exact_mutation_overlap"
        ]
        .astype(bool)
    )

    same_label = (
        df[
            "same_label_overlap"
        ]
        .astype(bool)
    )

    protein_seen = (
        df[
            "protein_seen_in_training"
        ]
        .astype(bool)
    )

    category_counts = (
        df[
            "generalization_category"
        ]
        .value_counts()
        .to_dict()
    )

    return {
        "subset":
            name,

        "n":
            int(n),

        "proteins":
            int(
                df[
                    "uniprot"
                ].nunique()
            ),

        "positive_n":
            int(
                (label == 1).sum()
            ),

        "negative_n":
            int(
                (label == 0).sum()
            ),

        "positive_fraction":
            float(
                (label == 1).mean()
            ),

        "exact_mutation_overlap_n":
            int(
                exact.sum()
            ),

        "exact_mutation_overlap_fraction":
            float(
                exact.mean()
            ),

        "same_label_overlap_n":
            int(
                same_label.sum()
            ),

        "protein_seen_n":
            int(
                protein_seen.sum()
            ),

        "known_protein_unseen_mutation_n":
            int(
                category_counts.get(
                    "known_protein_unseen_mutation",
                    0,
                )
            ),

        "unseen_protein_n":
            int(
                category_counts.get(
                    "unseen_protein",
                    0,
                )
            ),

        "mutation_unseen_n":
            int(
                (
                    ~exact
                ).sum()
            ),

        "protein_length_mean":
            float(
                lengths.mean()
            ),

        "protein_length_median":
            float(
                lengths.median()
            ),

        "protein_length_min":
            int(
                lengths.min()
            ),

        "protein_length_max":
            int(
                lengths.max()
            ),
    }


def standardized_difference(
    ready: pd.Series,
    unavailable: pd.Series,
) -> float:

    """
    Standardized mean difference.
    Useful as a simple descriptive selection-bias diagnostic.
    """

    a = pd.to_numeric(
        ready,
        errors="coerce",
    ).dropna().to_numpy(
        dtype=float
    )

    b = pd.to_numeric(
        unavailable,
        errors="coerce",
    ).dropna().to_numpy(
        dtype=float
    )

    if len(a) < 2 or len(b) < 2:
        return float("nan")

    pooled = np.sqrt(
        (
            np.var(
                a,
                ddof=1,
            )
            +
            np.var(
                b,
                ddof=1,
            )
        )
        / 2.0
    )

    if pooled < 1e-12:
        return 0.0

    return float(
        (
            np.mean(a)
            -
            np.mean(b)
        )
        / pooled
    )


def main():

    print("=" * 118)
    print(
        "STAGE 41V — STRICT DRGN "
        "BENCHMARK COMPOSITION AUDIT"
    )
    print("=" * 118)

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for path in [
        STRICT_MANIFEST,
        TRAIN_OVERLAP,
        BASE_MASTER,
    ]:

        if not path.exists():
            raise FileNotFoundError(
                path
            )

    # ========================================================
    # 1. Load
    # ========================================================

    print()
    print("[1/5] LOADING")

    strict = pd.read_csv(
        STRICT_MANIFEST
    )

    overlap = pd.read_csv(
        TRAIN_OVERLAP
    )

    master = pd.read_csv(
        BASE_MASTER
    )

    if len(strict) != 3603:
        raise RuntimeError(
            f"Strict manifest expected 3603, got {len(strict)}"
        )

    if len(overlap) != 3603:
        raise RuntimeError(
            f"Overlap audit expected 3603, got {len(overlap)}"
        )

    if len(master) != 3603:
        raise RuntimeError(
            f"Base master expected 3603, got {len(master)}"
        )

    # ========================================================
    # 2. Strict row alignment
    # ========================================================

    print()
    print("[2/5] ROW ALIGNMENT")

    for df_name, df in [
        ("strict", strict),
        ("overlap", overlap),
        ("master", master),
    ]:

        rows = pd.to_numeric(
            df[
                "feature_row"
            ],
            errors="raise",
        ).to_numpy(
            dtype=np.int64
        )

        if not np.array_equal(
            rows,
            np.arange(
                3603,
                dtype=np.int64,
            ),
        ):
            raise RuntimeError(
                f"{df_name}: feature_row order mismatch."
            )

    if not np.array_equal(
        strict[
            "source_row"
        ].to_numpy(
            np.int64
        ),
        overlap[
            "source_row"
        ].to_numpy(
            np.int64
        ),
    ):
        raise RuntimeError(
            "strict/overlap source_row mismatch."
        )

    if not np.array_equal(
        strict[
            "source_row"
        ].to_numpy(
            np.int64
        ),
        master[
            "source_row"
        ].to_numpy(
            np.int64
        ),
    ):
        raise RuntimeError(
            "strict/master source_row mismatch."
        )

    # ========================================================
    # 3. Merge benchmark attributes
    # ========================================================

    print()
    print("[3/5] BUILDING BENCHMARK MANIFEST")

    benchmark = strict.copy()

    benchmark[
        "generalization_category"
    ] = overlap[
        "generalization_category"
    ].to_numpy()

    benchmark[
        "exact_mutation_overlap"
    ] = overlap[
        "exact_mutation_overlap"
    ].to_numpy()

    benchmark[
        "same_label_overlap"
    ] = overlap[
        "same_label_overlap"
    ].to_numpy()

    benchmark[
        "conflicting_label_only"
    ] = overlap[
        "conflicting_label_only"
    ].to_numpy()

    benchmark[
        "protein_seen_in_training"
    ] = overlap[
        "protein_seen_in_training"
    ].to_numpy()

    benchmark[
        "protein_length"
    ] = master[
        "WT_sequence"
    ].astype(str).str.len().to_numpy()

    benchmark[
        "context_subset"
    ] = np.where(
        benchmark[
            "context_ready"
        ].astype(bool),
        "CONTEXT_READY",
        "CONTEXT_UNAVAILABLE",
    )

    benchmark[
        "mutation_unseen"
    ] = (
        ~benchmark[
            "exact_mutation_overlap"
        ].astype(bool)
    )

    benchmark[
        "strict_eval_group"
    ] = np.select(
        [
            benchmark[
                "exact_mutation_overlap"
            ].astype(bool),

            benchmark[
                "generalization_category"
            ].eq(
                "known_protein_unseen_mutation"
            ),

            benchmark[
                "generalization_category"
            ].eq(
                "unseen_protein"
            ),
        ],
        [
            "EXACT_MUTATION_SEEN",
            "KNOWN_PROTEIN_UNSEEN_MUTATION",
            "UNSEEN_PROTEIN",
        ],
        default="OTHER",
    )

    benchmark_path = (
        OUTDIR
        / "drgn_strict_benchmark_manifest.csv"
    )

    benchmark.to_csv(
        benchmark_path,
        index=False,
    )

    # ========================================================
    # 4. Composition + availability bias
    # ========================================================

    print()
    print("[4/5] COMPOSITION")

    ready = benchmark[
        benchmark[
            "context_ready"
        ].astype(bool)
    ].copy()

    unavailable = benchmark[
        ~benchmark[
            "context_ready"
        ].astype(bool)
    ].copy()

    if len(ready) != 2578:
        raise RuntimeError(
            f"Expected 2578 context-ready rows, "
            f"got {len(ready)}"
        )

    if len(unavailable) != 1025:
        raise RuntimeError(
            f"Expected 1025 unavailable rows, "
            f"got {len(unavailable)}"
        )

    summaries = [
        summarize_subset(
            benchmark,
            "FULL_DRGN",
        ),

        summarize_subset(
            ready,
            "CONTEXT_READY",
        ),

        summarize_subset(
            unavailable,
            "CONTEXT_UNAVAILABLE",
        ),

        summarize_subset(
            ready[
                ready[
                    "mutation_unseen"
                ]
            ],
            "CONTEXT_READY_MUTATION_UNSEEN",
        ),

        summarize_subset(
            ready[
                ready[
                    "strict_eval_group"
                ].eq(
                    "KNOWN_PROTEIN_UNSEEN_MUTATION"
                )
            ],
            "CONTEXT_READY_KNOWN_PROTEIN_UNSEEN_MUTATION",
        ),

        summarize_subset(
            ready[
                ready[
                    "strict_eval_group"
                ].eq(
                    "UNSEEN_PROTEIN"
                )
            ],
            "CONTEXT_READY_UNSEEN_PROTEIN",
        ),
    ]

    summary_df = pd.DataFrame(
        summaries
    )

    ready_summary_path = (
        OUTDIR
        / "drgn_context_ready_composition.csv"
    )

    unavailable_summary_path = (
        OUTDIR
        / "drgn_context_unavailable_composition.csv"
    )

    summary_df[
        summary_df[
            "subset"
        ].str.contains(
            "CONTEXT_READY"
        )
    ].to_csv(
        ready_summary_path,
        index=False,
    )

    summary_df[
        summary_df[
            "subset"
        ].eq(
            "CONTEXT_UNAVAILABLE"
        )
    ].to_csv(
        unavailable_summary_path,
        index=False,
    )

    # --------------------------------------------------------
    # Descriptive availability-bias table
    # --------------------------------------------------------

    bias_rows = []

    # Label
    ready_label = (
        ready[
            "label"
        ].astype(int)
    )

    unavail_label = (
        unavailable[
            "label"
        ].astype(int)
    )

    bias_rows.append(
        {
            "variable":
                "positive_label",

            "ready_mean":
                float(
                    ready_label.mean()
                ),

            "unavailable_mean":
                float(
                    unavail_label.mean()
                ),

            "difference":
                float(
                    ready_label.mean()
                    -
                    unavail_label.mean()
                ),

            "standardized_difference":
                standardized_difference(
                    ready_label,
                    unavail_label,
                ),
        }
    )

    # Exact mutation overlap
    ready_exact = (
        ready[
            "exact_mutation_overlap"
        ].astype(int)
    )

    unavail_exact = (
        unavailable[
            "exact_mutation_overlap"
        ].astype(int)
    )

    bias_rows.append(
        {
            "variable":
                "exact_training_mutation_overlap",

            "ready_mean":
                float(
                    ready_exact.mean()
                ),

            "unavailable_mean":
                float(
                    unavail_exact.mean()
                ),

            "difference":
                float(
                    ready_exact.mean()
                    -
                    unavail_exact.mean()
                ),

            "standardized_difference":
                standardized_difference(
                    ready_exact,
                    unavail_exact,
                ),
        }
    )

    # Unseen protein
    ready_unseen_protein = (
        ready[
            "strict_eval_group"
        ]
        .eq(
            "UNSEEN_PROTEIN"
        )
        .astype(int)
    )

    unavail_unseen_protein = (
        unavailable[
            "strict_eval_group"
        ]
        .eq(
            "UNSEEN_PROTEIN"
        )
        .astype(int)
    )

    bias_rows.append(
        {
            "variable":
                "unseen_protein",

            "ready_mean":
                float(
                    ready_unseen_protein.mean()
                ),

            "unavailable_mean":
                float(
                    unavail_unseen_protein.mean()
                ),

            "difference":
                float(
                    ready_unseen_protein.mean()
                    -
                    unavail_unseen_protein.mean()
                ),

            "standardized_difference":
                standardized_difference(
                    ready_unseen_protein,
                    unavail_unseen_protein,
                ),
        }
    )

    # Length
    ready_len = (
        ready[
            "protein_length"
        ]
    )

    unavail_len = (
        unavailable[
            "protein_length"
        ]
    )

    bias_rows.append(
        {
            "variable":
                "protein_length",

            "ready_mean":
                float(
                    ready_len.mean()
                ),

            "unavailable_mean":
                float(
                    unavail_len.mean()
                ),

            "difference":
                float(
                    ready_len.mean()
                    -
                    unavail_len.mean()
                ),

            "standardized_difference":
                standardized_difference(
                    ready_len,
                    unavail_len,
                ),
        }
    )

    bias_df = pd.DataFrame(
        bias_rows
    )

    bias_path = (
        OUTDIR
        / "drgn_context_availability_bias.csv"
    )

    bias_df.to_csv(
        bias_path,
        index=False,
    )

    # ========================================================
    # 5. Final summary
    # ========================================================

    print()
    print("[5/5] SUMMARY")

    ready_counts = (
        ready[
            "strict_eval_group"
        ]
        .value_counts()
        .to_dict()
    )

    ready_exact = int(
        ready[
            "exact_mutation_overlap"
        ].astype(bool).sum()
    )

    ready_mutation_unseen = int(
        (
            ~ready[
                "exact_mutation_overlap"
            ].astype(bool)
        ).sum()
    )

    known_unseen = int(
        ready_counts.get(
            "KNOWN_PROTEIN_UNSEEN_MUTATION",
            0,
        )
    )

    unseen_protein = int(
        ready_counts.get(
            "UNSEEN_PROTEIN",
            0,
        )
    )

    final_summary = {
        "stage":
            "41V",

        "full_drgn":
            3603,

        "context_ready":
            int(
                len(
                    ready
                )
            ),

        "context_unavailable":
            int(
                len(
                    unavailable
                )
            ),

        "context_ready_proteins":
            int(
                ready[
                    "uniprot"
                ].nunique()
            ),

        "context_ready_generalization": {
            "exact_mutation_seen":
                ready_exact,

            "mutation_unseen":
                ready_mutation_unseen,

            "known_protein_unseen_mutation":
                known_unseen,

            "unseen_protein":
                unseen_protein,
        },

        "context_ready_label_counts":
            {
                str(k): int(v)
                for k, v
                in ready[
                    "label"
                ]
                .value_counts()
                .sort_index()
                .items()
            },

        "context_unavailable_label_counts":
            {
                str(k): int(v)
                for k, v
                in unavailable[
                    "label"
                ]
                .value_counts()
                .sort_index()
                .items()
            },

        "outputs": {
            "benchmark_manifest":
                str(
                    benchmark_path
                ),

            "ready_composition":
                str(
                    ready_summary_path
                ),

            "unavailable_composition":
                str(
                    unavailable_summary_path
                ),

            "availability_bias":
                str(
                    bias_path
                ),
        },
    }

    summary_path = (
        OUTDIR
        / "drgn_strict_benchmark_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            final_summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 118)
    print(
        "STAGE 41V SUMMARY"
    )
    print("=" * 118)

    print(
        "Full DRGN:",
        3603
    )

    print(
        "Context-ready:",
        len(
            ready
        )
    )

    print(
        "Context-unavailable:",
        len(
            unavailable
        )
    )

    print(
        "Context-ready proteins:",
        ready[
            "uniprot"
        ].nunique()
    )

    print()
    print(
        "Within context-ready subset:"
    )

    print(
        "  Exact mutation seen:",
        ready_exact
    )

    print(
        "  Mutation unseen:",
        ready_mutation_unseen
    )

    print(
        "  Known protein + unseen mutation:",
        known_unseen
    )

    print(
        "  Unseen protein:",
        unseen_protein
    )

    print()
    print(
        "Ready labels:",
        ready[
            "label"
        ].value_counts().sort_index().to_dict()
    )

    print(
        "Unavailable labels:",
        unavailable[
            "label"
        ].value_counts().sort_index().to_dict()
    )

    print()
    print(
        "Availability-bias diagnostics:"
    )

    print(
        bias_df.to_string(
            index=False
        )
    )

    print()
    print(
        "Saved summary:",
        summary_path
    )

    print("=" * 118)


if __name__ == "__main__":

    main()