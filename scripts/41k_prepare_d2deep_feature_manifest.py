#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41K
Prepare a CSV mutation dataset for batch D2Deep 2200D feature generation.

Input schema
------------
uniprot
WT_sequence
mut_sequence
AA_orig
position
AA_targ
label

This stage DOES NOT run ProtT5.

It performs:
1. mutation QC
2. sequence-length QC
3. D2Deep <=2200 filtering
4. per-protein WT consistency QC
5. A3M availability audit
6. existing Stage-41I cache audit
7. generation task manifest creation

Outputs
-------
<output-dir>/
    mutation_manifest.csv
    protein_manifest.csv
    eligible_mutations.csv
    skipped_mutations.csv
    manifest_summary.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "uniprot",
    "WT_sequence",
    "mut_sequence",
    "AA_orig",
    "position",
    "AA_targ",
    "label",
]


def qc_mutation(row):

    wt = str(
        row["WT_sequence"]
    )

    mut = str(
        row["mut_sequence"]
    )

    aa_orig = str(
        row["AA_orig"]
    )

    aa_targ = str(
        row["AA_targ"]
    )

    position = int(
        row["position"]
    )

    same_length = (
        len(wt) == len(mut)
    )

    position_valid = (
        1 <= position <= len(wt)
    )

    wt_residue_ok = False
    mut_residue_ok = False
    diff_count = -1

    if (
        same_length
        and position_valid
    ):

        wt_residue_ok = (
            wt[position - 1]
            == aa_orig
        )

        mut_residue_ok = (
            mut[position - 1]
            == aa_targ
        )

        diff_count = sum(
            a != b
            for a, b
            in zip(wt, mut)
        )

    single_substitution = (
        diff_count == 1
    )

    mutation_qc_pass = (
        same_length
        and position_valid
        and wt_residue_ok
        and mut_residue_ok
        and single_substitution
    )

    return pd.Series(
        {
            "wt_length":
                len(wt),

            "mut_length":
                len(mut),

            "same_length":
                same_length,

            "position_valid":
                position_valid,

            "wt_residue_ok":
                wt_residue_ok,

            "mut_residue_ok":
                mut_residue_ok,

            "diff_count":
                diff_count,

            "single_substitution":
                single_substitution,

            "mutation_qc_pass":
                mutation_qc_pass,
        }
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-csv",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--msa-dir",
        type=Path,
        default=Path(
            "data/raw/d2deep/all_msas"
        ),
    )

    parser.add_argument(
        "--reproduction-dir",
        type=Path,
        default=Path(
            "data/features/d2deep/reproduction"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "data/interim/d2deep_feature_manifest"
        ),
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=2200,
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 100)
    print(
        "STAGE 41K — PREPARE D2DEEP "
        "BATCH FEATURE MANIFEST"
    )
    print("=" * 100)

    # ========================================================
    # Load
    # ========================================================

    df = pd.read_csv(
        args.input_csv
    )

    print(
        "\nInput:",
        args.input_csv
    )

    print(
        "Rows:",
        len(df)
    )

    print(
        "Columns:",
        list(df.columns)
    )

    missing = [
        col
        for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:

        raise RuntimeError(
            f"Missing required columns: "
            f"{missing}"
        )

    df = df.copy()

    df.insert(
        0,
        "source_row",
        np.arange(
            len(df),
            dtype=int,
        ),
    )

    # ========================================================
    # Mutation key
    # ========================================================

    df["mutation_key"] = (
        df["uniprot"].astype(str)
        + "_"
        + df["AA_orig"].astype(str)
        + df["position"].astype(int).astype(str)
        + df["AA_targ"].astype(str)
    )

    print(
        "\nUnique proteins:",
        df["uniprot"].nunique()
    )

    print(
        "Unique mutations:",
        df["mutation_key"].nunique()
    )

    print(
        "Duplicate mutation rows:",
        len(df)
        - df["mutation_key"].nunique()
    )

    # ========================================================
    # Row-level QC
    # ========================================================

    print(
        "\nRunning mutation QC..."
    )

    qc = df.apply(
        qc_mutation,
        axis=1,
    )

    df = pd.concat(
        [
            df,
            qc,
        ],
        axis=1,
    )

    print(
        "Mutation QC PASS:",
        int(
            df[
                "mutation_qc_pass"
            ].sum()
        ),
        "/",
        len(df),
    )

    # ========================================================
    # Protein-level WT consistency
    # ========================================================

    wt_counts = (
        df.groupby(
            "uniprot"
        )[
            "WT_sequence"
        ]
        .nunique()
        .rename(
            "unique_wt_sequences"
        )
    )

    df = df.merge(
        wt_counts,
        left_on="uniprot",
        right_index=True,
        how="left",
    )

    df[
        "protein_wt_consistent"
    ] = (
        df[
            "unique_wt_sequences"
        ]
        == 1
    )

    # ========================================================
    # D2Deep length filter
    # ========================================================

    df[
        "d2deep_length_eligible"
    ] = (
        df[
            "wt_length"
        ]
        <= args.max_length
    )

    print()
    print(
        f"Length <= {args.max_length}:",
        int(
            df[
                "d2deep_length_eligible"
            ].sum()
        ),
    )

    print(
        f"Length > {args.max_length}:",
        int(
            (
                ~df[
                    "d2deep_length_eligible"
                ]
            ).sum()
        ),
    )

    # ========================================================
    # A3M / cache availability
    # ========================================================

    def msa_path_for(
        uniprot
    ):

        return (
            args.msa_dir
            / f"{uniprot}.a3m"
        )


    def cache_path_for(
        uniprot
    ):

        return (
            args.reproduction_dir
            / str(uniprot)
            / (
                f"{uniprot}"
                "_msa_maxpool20_fp32.npy"
            )
        )


    df[
        "msa_file"
    ] = (
        df["uniprot"]
        .map(
            lambda x:
                str(
                    msa_path_for(x)
                )
        )
    )

    df[
        "msa_exists"
    ] = (
        df["uniprot"]
        .map(
            lambda x:
                msa_path_for(x)
                .exists()
        )
    )

    df[
        "msa_cache_file"
    ] = (
        df["uniprot"]
        .map(
            lambda x:
                str(
                    cache_path_for(x)
                )
        )
    )

    df[
        "msa_cache_exists"
    ] = (
        df["uniprot"]
        .map(
            lambda x:
                cache_path_for(x)
                .exists()
        )
    )

    # ========================================================
    # Final generation eligibility
    # ========================================================

    df[
        "eligible_for_generation"
    ] = (
        df[
            "mutation_qc_pass"
        ]
        &
        df[
            "protein_wt_consistent"
        ]
        &
        df[
            "d2deep_length_eligible"
        ]
        &
        df[
            "msa_exists"
        ]
    )

    # ========================================================
    # Protein manifest
    # ========================================================

    protein_rows = []

    for (
        uniprot,
        group
    ) in df.groupby(
        "uniprot",
        sort=True,
    ):

        wt_length = int(
            group[
                "wt_length"
            ].iloc[0]
        )

        msa_file = (
            msa_path_for(
                uniprot
            )
        )

        cache_file = (
            cache_path_for(
                uniprot
            )
        )

        protein_rows.append(
            {
                "uniprot":
                    uniprot,

                "mutation_rows":
                    len(group),

                "wt_length":
                    wt_length,

                "unique_wt_sequences":
                    int(
                        group[
                            "unique_wt_sequences"
                        ].iloc[0]
                    ),

                "d2deep_length_eligible":
                    bool(
                        wt_length
                        <= args.max_length
                    ),

                "msa_file":
                    str(
                        msa_file
                    ),

                "msa_exists":
                    msa_file.exists(),

                "cache_file":
                    str(
                        cache_file
                    ),

                "cache_exists":
                    cache_file.exists(),

                "generation_ready":
                    bool(
                        wt_length
                        <= args.max_length
                        and
                        msa_file.exists()
                        and
                        int(
                            group[
                                "unique_wt_sequences"
                            ].iloc[0]
                        )
                        == 1
                    ),
            }
        )

    protein_df = pd.DataFrame(
        protein_rows
    )

    # ========================================================
    # Split
    # ========================================================

    eligible_df = df[
        df[
            "eligible_for_generation"
        ]
    ].copy()

    skipped_df = df[
        ~df[
            "eligible_for_generation"
        ]
    ].copy()

    # ========================================================
    # Save
    # ========================================================

    mutation_manifest = (
        args.output_dir
        / "mutation_manifest.csv"
    )

    protein_manifest = (
        args.output_dir
        / "protein_manifest.csv"
    )

    eligible_file = (
        args.output_dir
        / "eligible_mutations.csv"
    )

    skipped_file = (
        args.output_dir
        / "skipped_mutations.csv"
    )

    df.to_csv(
        mutation_manifest,
        index=False,
    )

    protein_df.to_csv(
        protein_manifest,
        index=False,
    )

    eligible_df.to_csv(
        eligible_file,
        index=False,
    )

    skipped_df.to_csv(
        skipped_file,
        index=False,
    )

    # ========================================================
    # Summary
    # ========================================================

    length_eligible_proteins = (
        protein_df[
            protein_df[
                "d2deep_length_eligible"
            ]
        ]
    )

    summary = {
        "input_csv":
            str(
                args.input_csv
            ),

        "rows_total":
            int(
                len(df)
            ),

        "proteins_total":
            int(
                df[
                    "uniprot"
                ].nunique()
            ),

        "unique_mutations":
            int(
                df[
                    "mutation_key"
                ].nunique()
            ),

        "mutation_qc_pass":
            int(
                df[
                    "mutation_qc_pass"
                ].sum()
            ),

        "length_eligible_rows":
            int(
                df[
                    "d2deep_length_eligible"
                ].sum()
            ),

        "length_ineligible_rows":
            int(
                (
                    ~df[
                        "d2deep_length_eligible"
                    ]
                ).sum()
            ),

        "length_eligible_proteins":
            int(
                len(
                    length_eligible_proteins
                )
            ),

        "length_eligible_proteins_with_msa":
            int(
                (
                    length_eligible_proteins[
                        "msa_exists"
                    ]
                ).sum()
            ),

        "length_eligible_proteins_missing_msa":
            int(
                (
                    ~length_eligible_proteins[
                        "msa_exists"
                    ]
                ).sum()
            ),

        "proteins_with_existing_cache":
            int(
                protein_df[
                    "cache_exists"
                ].sum()
            ),

        "rows_eligible_for_generation":
            int(
                df[
                    "eligible_for_generation"
                ].sum()
            ),

        "rows_skipped":
            int(
                (
                    ~df[
                        "eligible_for_generation"
                    ]
                ).sum()
            ),
    }

    summary_file = (
        args.output_dir
        / "manifest_summary.json"
    )

    summary_file.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ========================================================
    # Console summary
    # ========================================================

    print()
    print("=" * 100)
    print(
        "STAGE 41K SUMMARY"
    )
    print("=" * 100)

    for key, value in (
        summary.items()
    ):

        print(
            f"{key:42s}: {value}"
        )

    print()
    print(
        "Saved:",
        mutation_manifest
    )

    print(
        "Saved:",
        protein_manifest
    )

    print(
        "Saved:",
        eligible_file
    )

    print(
        "Saved:",
        skipped_file
    )

    print(
        "Saved:",
        summary_file
    )

    print()
    print("=" * 100)
    print(
        "STAGE 41K: COMPLETE"
    )
    print("=" * 100)


if __name__ == "__main__":
    main()