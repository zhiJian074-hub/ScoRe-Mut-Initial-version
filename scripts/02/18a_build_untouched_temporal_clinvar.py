#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage18A — Untouched Temporal ClinVar Benchmark Builder
=======================================================

Purpose
-------
Build a PREDECLARED temporal ClinVar evaluation set after BioD2Deep
development has been frozen.

This script DOES NOT:
    - train BioD2Deep,
    - select checkpoints,
    - tune thresholds,
    - use test labels to modify the model,
    - remove samples because D2Deep/BioD2Deep performs poorly.

It only:
    1) normalizes a candidate ClinVar-style mutation table;
    2) applies a user-specified temporal cutoff;
    3) enforces binary labels;
    4) removes exact mutation overlap with the frozen D2Deep development pool;
    5) reports protein overlap separately;
    6) writes a locked untouched benchmark manifest.

Required candidate columns
--------------------------
The input CSV/TSV should contain, or be mappable to:

    uniprot
    WT_sequence
    mut_sequence
    AA_orig
    position
    AA_targ
    label
    date

label:
    1 = deleterious/pathogenic
    0 = benign/likely benign

date:
    ISO-like date parsable by pandas, e.g. 2026-07-13.

Optional columns are preserved.

Default development pool
------------------------
    data/processed/training/d2deep_training_pool_2200.csv

Frozen BioD2Deep candidate
--------------------------
    Stage12H
    seeds 42,43,44,45,46
    mean-logit
    threshold 0.5

Important
---------
The temporal cutoff MUST be declared before inspecting model results.

Recommended usage
-----------------
cd D:\\1\\D2Deep-PLUS\\pythonProject

python .\\scripts\\02\\18a_build_untouched_temporal_clinvar.py `
  --input-csv .\\data\\raw\\clinvar\\clinvar_candidate_mutations.csv `
  --cutoff-date YYYY-MM-DD

The script writes:
    data/processed/untouched/temporal_clinvar_<cutoff>.csv
    outputs/final/stage18a_untouched_temporal_clinvar/
        benchmark_manifest.json
        overlap_audit.csv
        benchmark_summary.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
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
    "date",
]


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )

    ap.add_argument(
        "--input-csv",
        type=Path,
        required=True,
        help="Candidate ClinVar-style mutation CSV/TSV.",
    )

    ap.add_argument(
        "--cutoff-date",
        type=str,
        required=True,
        help=(
            "Predeclared temporal cutoff. Only rows strictly AFTER this date "
            "are retained. Example: 2026-01-01"
        ),
    )

    ap.add_argument(
        "--date-column",
        type=str,
        default="date",
    )

    ap.add_argument(
        "--delimiter",
        type=str,
        default=None,
        help=(
            "Optional delimiter. If omitted, inferred from .csv/.tsv suffix."
        ),
    )

    ap.add_argument(
        "--require-context-ready",
        action="store_true",
        help=(
            "If set, retain only rows with non-empty UniProt + WT/mut sequence "
            "fields. This is label-independent."
        ),
    )

    return ap.parse_args()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024):
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def read_table(path: Path, delimiter=None):
    if not path.exists():
        raise FileNotFoundError(
            path
        )

    if delimiter is not None:
        return pd.read_csv(
            path,
            sep=delimiter,
        )

    suffix = path.suffix.lower()

    if suffix == ".tsv":
        return pd.read_csv(
            path,
            sep="\t",
        )

    return pd.read_csv(
        path
    )


def normalize_text(series):
    return (
        series
        .astype(str)
        .str.strip()
    )


def canonical_mutation_key(df):
    """
    Exact mutation identity used for overlap auditing.

    Prefer UniProt + AA_orig + position + AA_targ.
    This is stable across sequence-file formatting differences.
    """
    return (
        normalize_text(
            df[
                "uniprot"
            ]
        )
        + "|"
        + normalize_text(
            df[
                "AA_orig"
            ]
        ).str.upper()
        + "|"
        + pd.to_numeric(
            df[
                "position"
            ],
            errors="raise",
        ).astype(int).astype(str)
        + "|"
        + normalize_text(
            df[
                "AA_targ"
            ]
        ).str.upper()
    )


def validate_binary_label(series):
    y = pd.to_numeric(
        series,
        errors="raise",
    )

    if not set(
        y.dropna().unique().tolist()
    ).issubset(
        {
            0,
            1,
        }
    ):
        raise RuntimeError(
            "label must be binary 0/1."
        )

    return y.astype(
        np.int64
    )


def main():
    args = parse_args()

    root = (
        args.project_root
        .resolve()
    )

    input_path = (
        args.input_csv
        if args.input_csv.is_absolute()
        else (
            root
            / args.input_csv
        )
    ).resolve()

    cutoff = pd.Timestamp(
        args.cutoff_date
    )

    if pd.isna(
        cutoff
    ):
        raise RuntimeError(
            f"Invalid cutoff date: {args.cutoff_date}"
        )

    pool_path = (
        root
        / "data/processed/training/d2deep_training_pool_2200.csv"
    )

    if not pool_path.exists():
        raise FileNotFoundError(
            pool_path
        )

    df = read_table(
        input_path,
        delimiter=(
            args.delimiter
        ),
    ).copy()

    if args.date_column != "date":
        if args.date_column not in df.columns:
            raise RuntimeError(
                f"Date column not found: {args.date_column}"
            )

        df = df.rename(
            columns={
                args.date_column:
                "date"
            }
        )

    missing = [
        c
        for c in REQUIRED_COLUMNS
        if c not in df.columns
    ]

    if missing:
        raise RuntimeError(
            f"Missing required columns: {missing}"
        )

    print("=" * 132)
    print(
        "STAGE18A — UNTOUCHED TEMPORAL CLINVAR BENCHMARK BUILDER"
    )
    print("=" * 132)
    print(
        f"Input:            {input_path}"
    )
    print(
        f"Cutoff:           {cutoff.date()} (retain date > cutoff)"
    )
    print(
        "Training:         NONE"
    )
    print(
        "Model selection:  NONE"
    )
    print(
        "Label use:        benchmark construction/evaluation only"
    )

    original_n = len(
        df
    )

    df[
        "label"
    ] = validate_binary_label(
        df[
            "label"
        ]
    )

    df[
        "date"
    ] = pd.to_datetime(
        df[
            "date"
        ],
        errors="coerce",
    )

    bad_date = int(
        df[
            "date"
        ].isna().sum()
    )

    df = df.loc[
        df[
            "date"
        ].notna()
    ].copy()

    after_cutoff_mask = (
        df[
            "date"
        ]
        > cutoff
    )

    pre_temporal_n = len(
        df
    )

    df = df.loc[
        after_cutoff_mask
    ].copy()

    temporal_n = len(
        df
    )

    # Label-independent context readiness check.
    if args.require_context_ready:
        context_mask = np.ones(
            len(
                df
            ),
            dtype=bool,
        )

        for c in [
            "uniprot",
            "WT_sequence",
            "mut_sequence",
        ]:
            vals = normalize_text(
                df[
                    c
                ]
            )

            context_mask &= (
                vals.ne("")
                & vals.ne("nan")
                & vals.ne("None")
            ).to_numpy(
                bool
            )

        df = df.loc[
            context_mask
        ].copy()

    df[
        "mutation_key"
    ] = canonical_mutation_key(
        df
    )

    # Remove exact duplicates inside candidate set deterministically.
    before_dups = len(
        df
    )

    df = (
        df
        .sort_values(
            [
                "date",
                "mutation_key",
            ]
        )
        .drop_duplicates(
            subset=[
                "mutation_key"
            ],
            keep="first",
        )
        .reset_index(
            drop=True
        )
    )

    duplicate_removed = (
        before_dups
        - len(
            df
        )
    )

    # Development-pool exact overlap audit.
    pool = pd.read_csv(
        pool_path
    ).copy()

    pool_required = [
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
    ]

    missing_pool = [
        c
        for c in pool_required
        if c not in pool.columns
    ]

    if missing_pool:
        raise RuntimeError(
            f"Development pool missing mutation columns: {missing_pool}"
        )

    pool[
        "mutation_key"
    ] = canonical_mutation_key(
        pool
    )

    development_mutations = set(
        pool[
            "mutation_key"
        ].astype(str)
    )

    development_proteins = set(
        normalize_text(
            pool[
                "uniprot"
            ]
        )
    )

    df[
        "exact_mutation_seen_in_development"
    ] = (
        df[
            "mutation_key"
        ]
        .isin(
            development_mutations
        )
    )

    df[
        "protein_seen_in_development"
    ] = (
        normalize_text(
            df[
                "uniprot"
            ]
        )
        .isin(
            development_proteins
        )
    )

    overlap_audit = df[
        [
            "mutation_key",
            "uniprot",
            "AA_orig",
            "position",
            "AA_targ",
            "date",
            "label",
            "exact_mutation_seen_in_development",
            "protein_seen_in_development",
        ]
    ].copy()

    exact_overlap_n = int(
        df[
            "exact_mutation_seen_in_development"
        ].sum()
    )

    # Untouched benchmark excludes exact mutation overlap.
    untouched = (
        df.loc[
            ~df[
                "exact_mutation_seen_in_development"
            ]
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    if len(
        untouched
    ) == 0:
        raise RuntimeError(
            "No untouched rows remain after temporal and overlap filtering."
        )

    output_data_dir = (
        root
        / "data/processed/untouched"
    )

    output_data_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    cutoff_tag = (
        cutoff
        .strftime(
            "%Y%m%d"
        )
    )

    output_csv = (
        output_data_dir
        / f"temporal_clinvar_after_{cutoff_tag}.csv"
    )

    untouched.to_csv(
        output_csv,
        index=False,
    )

    out_dir = (
        root
        / "outputs/final/stage18a_untouched_temporal_clinvar"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    overlap_audit.to_csv(
        out_dir
        / "overlap_audit.csv",
        index=False,
    )

    protein_seen_n = int(
        untouched[
            "protein_seen_in_development"
        ].sum()
    )

    protein_unseen_n = int(
        len(
            untouched
        )
        - protein_seen_n
    )

    positives = int(
        untouched[
            "label"
        ].sum()
    )

    negatives = int(
        len(
            untouched
        )
        - positives
    )

    summary = {
        "input_rows": int(
            original_n
        ),
        "invalid_date_rows_removed": int(
            bad_date
        ),
        "rows_with_valid_date": int(
            pre_temporal_n
        ),
        "rows_after_temporal_cutoff": int(
            temporal_n
        ),
        "duplicate_mutations_removed": int(
            duplicate_removed
        ),
        "exact_mutation_overlap_removed": int(
            exact_overlap_n
        ),
        "untouched_rows": int(
            len(
                untouched
            )
        ),
        "positives": (
            positives
        ),
        "negatives": (
            negatives
        ),
        "known_protein_new_mutation": (
            protein_seen_n
        ),
        "unseen_protein": (
            protein_unseen_n
        ),
    }

    pd.DataFrame(
        [
            summary
        ]
    ).to_csv(
        out_dir
        / "benchmark_summary.csv",
        index=False,
    )

    manifest = {
        "stage": (
            "18A"
        ),
        "experiment": (
            "Untouched Temporal ClinVar Benchmark Builder"
        ),
        "created_utc": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),
        "input_file": str(
            input_path
        ),
        "input_sha256": (
            sha256_file(
                input_path
            )
        ),
        "development_pool": str(
            pool_path
        ),
        "development_pool_sha256": (
            sha256_file(
                pool_path
            )
        ),
        "cutoff_date": (
            cutoff.date().isoformat()
        ),
        "temporal_rule": (
            "date > cutoff_date"
        ),
        "exact_overlap_rule": (
            "Remove exact UniProt|AA_orig|position|AA_targ mutation overlap "
            "with frozen D2Deep development pool"
        ),
        "protein_overlap_policy": (
            "Do NOT remove known proteins. Report known-protein/new-mutation "
            "and unseen-protein counts separately."
        ),
        "duplicate_policy": (
            "Within candidate benchmark, retain earliest row per exact mutation key."
        ),
        "context_ready_filter": bool(
            args.require_context_ready
        ),
        "model_used_during_construction": False,
        "performance_based_filtering": False,
        "summary": (
            summary
        ),
        "output_csv": str(
            output_csv
        ),
        "output_sha256": (
            sha256_file(
                output_csv
            )
        ),
        "next_step": (
            "Generate frozen PhysChem/ProteoCast context for this benchmark, "
            "then evaluate Stage12H seeds 42-46 with mean-logit. "
            "Do not alter the frozen Stage17A development candidate."
        ),
    }

    manifest_path = (
        out_dir
        / "benchmark_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        "\nBenchmark summary:"
    )

    for k, v in summary.items():
        print(
            f"  {k:35s}: {v}"
        )

    print(
        "\nUntouched CSV:",
        output_csv,
    )

    print(
        "Manifest:",
        manifest_path,
    )

    print(
        "\nSTATUS: BENCHMARK_BUILT"
    )
    print(
        "Next action: context generation + frozen Stage12H evaluation only."
    )


if __name__ == "__main__":
    main()
