#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41Q
Audit existing ProteoCast coverage for the 195 DRGN proteins.

NO ProteoCast computation is performed here.

The audit distinguishes:

1. READY_EXTRACTED
   Exact UniProt has already appeared in a table containing the
   complete BioD2Deep ProteoCast context schema.

2. RAW_JOB_AVAILABLE
   Exact UniProt is found in existing ProteoCast job files/directories,
   but DRGN mutation-level BioD2Deep context still needs extraction.

3. ISOFORM_BASE_CANDIDATE
   Example:
       DRGN       O75030-2
       local job  O75030
   This is NOT treated as a valid match automatically.

4. MISSING
   No exact existing ProteoCast evidence was found.

Inputs
------
data/features/biod2deep/external/drgn/
    drgn_biod2deep_base_master.csv

Existing ProteoCast sources are discovered from common project paths,
especially:
    data/raw/proteoCast/proteocast_jobs

Outputs
-------
data/interim/drgn_proteocast_coverage/

    drgn_proteocast_protein_coverage.csv
    drgn_proteocast_mutation_coverage.csv
    drgn_proteocast_table_audit.csv
    drgn_proteocast_missing_exact_proteins.txt
    drgn_proteocast_isoform_base_candidates.csv
    drgn_proteocast_coverage_summary.json
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MASTER = (
    PROJECT_ROOT
    / "data/features/biod2deep/external/drgn"
    / "drgn_biod2deep_base_master.csv"
)

OUTDIR = (
    PROJECT_ROOT
    / "data/interim/drgn_proteocast_coverage"
)


# ============================================================
# Existing raw ProteoCast locations
# ============================================================

RAW_ROOT_CANDIDATES = [
    PROJECT_ROOT
    / "data/raw/proteoCast/proteocast_jobs",

    PROJECT_ROOT
    / "data/raw/proteocast/proteocast_jobs",

    PROJECT_ROOT
    / "data/raw/proteoCast",

    PROJECT_ROOT
    / "data/raw/proteocast",

    PROJECT_ROOT
    / "MutationDataset/datasets/ProteoCast",
]


# ============================================================
# Previously extracted feature tables
# ============================================================

TABLE_CANDIDATES = [
    PROJECT_ROOT
    / "data/interim/proteocast/proteocast_features_final.csv",

    PROJECT_ROOT
    / "data/interim/proteoCast/proteocast_features_final.csv",

    PROJECT_ROOT
    / "data/interim/proteocast/proteocast_qc_final.csv",

    PROJECT_ROOT
    / "data/interim/proteoCast/proteocast_qc_final.csv",

    PROJECT_ROOT
    / "data/processed/master/d2deep_plus_master.csv",
]


# ============================================================
# Final BioD2Deep ProteoCast context
# ============================================================

REQUIRED_CONTEXT_FIELDS = [
    "gemme_variant_score",
    "gemme_mean",
    "local_confidence",

    "variant_class",
    "residue_class",

    "burial_weight",
    "plddt",

    "gemme_segment_mean",
    "gemme_segment_state",

    "plddt_segment_mean",
    "plddt_segment_state",
]


ID_COLUMN_CANDIDATES = [
    "proteocast_uniprot",
    "uniprot",
    "uni_canonical",
    "uniprot_id",
    "UniProt",
    "protein_id",
]


# ============================================================
# Helpers
# ============================================================

def normalize_id(x) -> str:

    if pd.isna(x):
        return ""

    return str(x).strip().upper()


def exact_token_match(
    text: str,
    uid: str,
) -> bool:
    """
    Exact UniProt token inside a path.

    Examples:
        AF-P04637-F1-model_v6.pdb
        -> matches P04637

        O75030
        -> does NOT count as O75030-2
    """

    text = str(text).upper()
    uid = str(uid).upper()

    pattern = (
        r"(?<![A-Z0-9])"
        + re.escape(uid)
        + r"(?![A-Z0-9])"
    )

    return (
        re.search(
            pattern,
            text,
        )
        is not None
    )


def existing_unique_paths(
    paths,
):

    output = []
    seen = set()

    for path in paths:

        if not path.exists():
            continue

        resolved = path.resolve()

        key = str(
            resolved
        ).lower()

        if key in seen:
            continue

        seen.add(
            key
        )

        output.append(
            resolved
        )

    return output


def scan_raw_paths(
    roots,
):
    """
    Build a searchable list of existing ProteoCast
    files + directories.

    We do NOT inspect file contents.
    """

    records = []

    for root in roots:

        print(
            "Scanning raw ProteoCast root:",
            root
        )

        # Include root itself.
        records.append(
            str(root)
        )

        for current, dirs, files in os.walk(
            root
        ):

            current_path = Path(
                current
            )

            for name in dirs:

                records.append(
                    str(
                        current_path
                        / name
                    )
                )

            for name in files:

                records.append(
                    str(
                        current_path
                        / name
                    )
                )

    return records


def find_hits(
    path_records,
    uid,
    max_examples=5,
):

    hits = []

    for path in path_records:

        if exact_token_match(
            path,
            uid,
        ):

            hits.append(
                path
            )

            if len(
                hits
            ) >= max_examples:

                break

    return hits


def detect_id_column(
    df,
):

    for col in ID_COLUMN_CANDIDATES:

        if col in df.columns:

            return col

    return None


def has_full_context_schema(
    df,
):

    missing = [
        c
        for c in REQUIRED_CONTEXT_FIELDS
        if c not in df.columns
    ]

    return (
        len(missing) == 0,
        missing,
    )


# ============================================================
# Discover extracted tables
# ============================================================

def discover_tables():

    candidates = list(
        TABLE_CANDIDATES
    )

    # Also discover likely ProteoCast CSVs
    # without assuming exact historical folder names.
    search_roots = [
        PROJECT_ROOT
        / "data/interim",

        PROJECT_ROOT
        / "data/processed",
    ]

    for root in search_roots:

        if not root.exists():
            continue

        for path in root.rglob(
            "*.csv"
        ):

            if "proteocast" in (
                str(path).lower()
            ):

                candidates.append(
                    path
                )

    return existing_unique_paths(
        candidates
    )


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 112)
    print(
        "STAGE 41Q — DRGN PROTEOCAST COVERAGE AUDIT"
    )
    print("=" * 112)

    if not MASTER.exists():

        raise FileNotFoundError(
            MASTER
        )

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # DRGN master
    # --------------------------------------------------------

    print()
    print("[1/5] DRGN TARGET PROTEINS")

    master = pd.read_csv(
        MASTER
    ).reset_index(
        drop=True
    )

    required_master = [
        "feature_row",
        "source_row",
        "mutation_key",
        "uniprot",
        "label",
    ]

    missing = [
        c
        for c in required_master
        if c not in master.columns
    ]

    if missing:

        raise RuntimeError(
            f"Master missing columns: "
            f"{missing}"
        )

    if len(master) != 3603:

        raise RuntimeError(
            f"Expected 3603 mutations, "
            f"got {len(master)}"
        )

    proteins = sorted(
        {
            normalize_id(x)
            for x
            in master[
                "uniprot"
            ]
            .tolist()
            if normalize_id(x)
        }
    )

    if len(proteins) != 195:

        raise RuntimeError(
            f"Expected 195 proteins, "
            f"got {len(proteins)}"
        )

    print(
        "Mutations:",
        len(master)
    )

    print(
        "Unique proteins:",
        len(proteins)
    )

    # --------------------------------------------------------
    # Raw jobs
    # --------------------------------------------------------

    print()
    print("[2/5] RAW PROTEOCAST JOB DISCOVERY")

    raw_roots = existing_unique_paths(
        RAW_ROOT_CANDIDATES
    )

    print(
        "Existing raw roots:",
        len(raw_roots)
    )

    for root in raw_roots:

        print(
            "  ",
            root
        )

    raw_paths = scan_raw_paths(
        raw_roots
    )

    print(
        "Indexed filesystem paths:",
        len(raw_paths)
    )

    # --------------------------------------------------------
    # Extracted tables
    # --------------------------------------------------------

    print()
    print("[3/5] EXISTING EXTRACTED TABLES")

    tables = discover_tables()

    print(
        "Candidate tables:",
        len(tables)
    )

    table_infos = []
    loaded_tables = []

    for path in tables:

        try:

            df = pd.read_csv(
                path
            )

        except Exception as exc:

            table_infos.append(
                {
                    "path":
                        str(path),

                    "readable":
                        False,

                    "rows":
                        np.nan,

                    "id_column":
                        "",

                    "full_context_schema":
                        False,

                    "missing_context_fields":
                        "",

                    "error":
                        (
                            f"{type(exc).__name__}: "
                            f"{exc}"
                        ),
                }
            )

            continue

        id_col = detect_id_column(
            df
        )

        (
            full_schema,
            missing_fields,
        ) = has_full_context_schema(
            df
        )

        table_infos.append(
            {
                "path":
                    str(path),

                "readable":
                    True,

                "rows":
                    len(df),

                "id_column":
                    (
                        id_col
                        if id_col
                        else ""
                    ),

                "full_context_schema":
                    full_schema,

                "missing_context_fields":
                    ";".join(
                        missing_fields
                    ),

                "error":
                    "",
            }
        )

        if id_col:

            id_values = (
                df[
                    id_col
                ]
                .map(
                    normalize_id
                )
            )

            loaded_tables.append(
                {
                    "path":
                        path,

                    "df":
                        df,

                    "id_col":
                        id_col,

                    "ids":
                        set(
                            id_values[
                                id_values.ne("")
                            ].tolist()
                        ),

                    "full_schema":
                        full_schema,
                }
            )

        print(
            f"  {path.name}: "
            f"rows={len(df)}, "
            f"id_col={id_col}, "
            f"full_context={full_schema}"
        )

    table_audit = pd.DataFrame(
        table_infos
    )

    table_audit_path = (
        OUTDIR
        / "drgn_proteocast_table_audit.csv"
    )

    table_audit.to_csv(
        table_audit_path,
        index=False,
    )

    # --------------------------------------------------------
    # Per-protein coverage
    # --------------------------------------------------------

    print()
    print("[4/5] PER-PROTEIN COVERAGE")

    coverage_rows = []

    for uid in proteins:

        raw_exact_hits = find_hits(
            raw_paths,
            uid,
        )

        raw_exact = (
            len(
                raw_exact_hits
            )
            > 0
        )

        # -------------------------------
        # Isoform base candidate
        # -------------------------------

        base_uid = ""

        base_hits = []

        if "-" in uid:

            base_uid = uid.split(
                "-",
                1,
            )[0]

            if base_uid != uid:

                base_hits = find_hits(
                    raw_paths,
                    base_uid,
                )

        base_candidate = (
            (not raw_exact)
            and
            len(base_hits) > 0
        )

        # -------------------------------
        # Existing extracted tables
        # -------------------------------

        extracted_any = False

        extracted_full = False

        extracted_sources = []

        full_sources = []

        for info in loaded_tables:

            if uid in info[
                "ids"
            ]:

                extracted_any = True

                extracted_sources.append(
                    str(
                        info[
                            "path"
                        ]
                    )
                )

                if info[
                    "full_schema"
                ]:

                    extracted_full = True

                    full_sources.append(
                        str(
                            info[
                                "path"
                            ]
                        )
                    )

        # -------------------------------
        # Conservative status
        # -------------------------------

        if extracted_full:

            status = (
                "READY_EXTRACTED"
            )

        elif raw_exact:

            status = (
                "RAW_JOB_AVAILABLE"
            )

        elif base_candidate:

            status = (
                "ISOFORM_BASE_CANDIDATE"
            )

        else:

            status = (
                "MISSING"
            )

        coverage_rows.append(
            {
                "uniprot":
                    uid,

                "is_isoform":
                    "-" in uid,

                "base_uniprot":
                    base_uid,

                "raw_exact_job_found":
                    raw_exact,

                "raw_exact_examples":
                    " | ".join(
                        raw_exact_hits
                    ),

                "isoform_base_candidate_found":
                    base_candidate,

                "isoform_base_examples":
                    " | ".join(
                        base_hits
                    ),

                "extracted_any_table":
                    extracted_any,

                "extracted_full_context":
                    extracted_full,

                "extracted_sources":
                    " | ".join(
                        extracted_sources
                    ),

                "full_context_sources":
                    " | ".join(
                        full_sources
                    ),

                "coverage_status":
                    status,
            }
        )

    coverage = pd.DataFrame(
        coverage_rows
    )

    protein_coverage_path = (
        OUTDIR
        / "drgn_proteocast_protein_coverage.csv"
    )

    coverage.to_csv(
        protein_coverage_path,
        index=False,
    )

    # --------------------------------------------------------
    # Mutation-level coverage
    # --------------------------------------------------------

    mutation_coverage = (
        master.merge(
            coverage[
                [
                    "uniprot",
                    "raw_exact_job_found",
                    "isoform_base_candidate_found",
                    "extracted_full_context",
                    "coverage_status",
                ]
            ],
            on="uniprot",
            how="left",
            validate="many_to_one",
        )
    )

    if len(
        mutation_coverage
    ) != len(
        master
    ):

        raise RuntimeError(
            "Mutation coverage merge changed row count."
        )

    if not np.array_equal(
        mutation_coverage[
            "feature_row"
        ].to_numpy(
            np.int64
        ),
        master[
            "feature_row"
        ].to_numpy(
            np.int64
        ),
    ):

        raise RuntimeError(
            "Mutation row order changed."
        )

    mutation_coverage_path = (
        OUTDIR
        / "drgn_proteocast_mutation_coverage.csv"
    )

    mutation_coverage.to_csv(
        mutation_coverage_path,
        index=False,
    )

    # --------------------------------------------------------
    # Missing / isoform candidate lists
    # --------------------------------------------------------

    missing_df = coverage[
        coverage[
            "coverage_status"
        ].eq(
            "MISSING"
        )
    ].copy()

    missing_path = (
        OUTDIR
        / "drgn_proteocast_missing_exact_proteins.txt"
    )

    missing_path.write_text(
        "\n".join(
            missing_df[
                "uniprot"
            ].tolist()
        )
        + (
            "\n"
            if len(
                missing_df
            )
            else ""
        ),
        encoding="utf-8",
    )

    isoform_df = coverage[
        coverage[
            "coverage_status"
        ].eq(
            "ISOFORM_BASE_CANDIDATE"
        )
    ].copy()

    isoform_path = (
        OUTDIR
        / "drgn_proteocast_isoform_base_candidates.csv"
    )

    isoform_df.to_csv(
        isoform_path,
        index=False,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print("[5/5] SUMMARY")

    protein_counts = (
        coverage[
            "coverage_status"
        ]
        .value_counts()
        .to_dict()
    )

    mutation_counts = (
        mutation_coverage[
            "coverage_status"
        ]
        .value_counts()
        .to_dict()
    )

    summary = {
        "stage":
            "41Q",

        "drgn_mutations":
            int(
                len(master)
            ),

        "drgn_proteins":
            int(
                len(proteins)
            ),

        "raw_roots":
            [
                str(x)
                for x
                in raw_roots
            ],

        "indexed_raw_paths":
            int(
                len(raw_paths)
            ),

        "candidate_extracted_tables":
            int(
                len(tables)
            ),

        "protein_status_counts":
            {
                str(k): int(v)
                for k, v
                in protein_counts.items()
            },

        "mutation_status_counts":
            {
                str(k): int(v)
                for k, v
                in mutation_counts.items()
            },

        "exact_raw_job_proteins":
            int(
                coverage[
                    "raw_exact_job_found"
                ].sum()
            ),

        "full_context_extracted_proteins":
            int(
                coverage[
                    "extracted_full_context"
                ].sum()
            ),

        "isoform_base_candidate_proteins":
            int(
                coverage[
                    "isoform_base_candidate_found"
                ].sum()
            ),

        "strict_missing_proteins":
            int(
                len(
                    missing_df
                )
            ),

        "outputs": {
            "protein_coverage":
                str(
                    protein_coverage_path
                ),

            "mutation_coverage":
                str(
                    mutation_coverage_path
                ),

            "table_audit":
                str(
                    table_audit_path
                ),

            "missing_proteins":
                str(
                    missing_path
                ),

            "isoform_candidates":
                str(
                    isoform_path
                ),
        },
    }

    summary_path = (
        OUTDIR
        / "drgn_proteocast_coverage_summary.json"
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
    print("=" * 112)
    print(
        "STAGE 41Q SUMMARY"
    )
    print("=" * 112)

    print(
        "DRGN mutations:",
        len(master)
    )

    print(
        "DRGN proteins:",
        len(proteins)
    )

    print()
    print(
        "Protein status counts:"
    )

    for key, value in (
        protein_counts.items()
    ):

        print(
            f"  {key:<28}: {value}"
        )

    print()
    print(
        "Mutation status counts:"
    )

    for key, value in (
        mutation_counts.items()
    ):

        print(
            f"  {key:<28}: {value}"
        )

    print()
    print(
        "Exact raw-job proteins:",
        int(
            coverage[
                "raw_exact_job_found"
            ].sum()
        )
    )

    print(
        "Already full-context extracted:",
        int(
            coverage[
                "extracted_full_context"
            ].sum()
        )
    )

    print(
        "Isoform/base candidates:",
        int(
            coverage[
                "isoform_base_candidate_found"
            ].sum()
        )
    )

    print(
        "Strict missing proteins:",
        len(
            missing_df
        )
    )

    print()
    print(
        "Saved summary:",
        summary_path
    )

    print("=" * 112)


if __name__ == "__main__":

    main()