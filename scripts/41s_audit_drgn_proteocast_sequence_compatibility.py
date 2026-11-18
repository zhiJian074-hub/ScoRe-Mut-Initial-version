#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41S
DRGN ↔ ProteoCast sequence compatibility audit.

Important
---------
A matching UniProt accession alone is NOT sufficient.

ProteoCast context is reusable only when the ProteoCast query
sequence is exactly identical to the DRGN WT sequence.

We intentionally do NOT perform approximate coordinate mapping.

Outputs
-------
data/interim/drgn_proteocast_sequence_audit/

    drgn_proteocast_sequence_compatibility.csv
    drgn_proteocast_sequence_safe.csv
    drgn_proteocast_sequence_unsafe.csv
    drgn_proteocast_sequence_summary.json
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MASTER = (
    PROJECT_ROOT
    / "data/features/biod2deep/external/drgn"
    / "drgn_biod2deep_base_master.csv"
)

COVERAGE = (
    PROJECT_ROOT
    / "data/interim/drgn_proteocast_coverage"
    / "drgn_proteocast_protein_coverage.csv"
)

MUT_AUDIT = (
    PROJECT_ROOT
    / "data/interim/drgn_proteocast_mutation_audit"
    / "drgn_exact_proteocast_mutation_audit.csv"
)

RAW_JOB_ROOTS = [
    PROJECT_ROOT
    / "data/raw/proteoCast/proteocast_jobs",

    PROJECT_ROOT
    / "data/raw/proteocast/proteocast_jobs",
]

OUTDIR = (
    PROJECT_ROOT
    / "data/interim/drgn_proteocast_sequence_audit"
)


def normalize_uid(x):

    if pd.isna(x):
        return ""

    return str(x).strip().upper()


def read_first_fasta_sequence(path):

    sequence = []

    seen_header = False

    with open(
        path,
        "r",
        encoding="utf-8",
        errors="ignore",
    ) as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):

                if seen_header and sequence:
                    break

                seen_header = True
                continue

            if seen_header:

                sequence.append(
                    line
                )

    return (
        "".join(sequence)
        .replace(" ", "")
        .upper()
    )


def find_job_dir(uid):

    for root in RAW_JOB_ROOTS:

        if not root.exists():
            continue

        path = root / uid

        if path.exists():
            return path.resolve()

    return None


def find_query_fasta(job_dir):

    if job_dir is None:
        return None

    preferred = (
        job_dir
        / "1.query.fasta"
    )

    if preferred.exists():
        return preferred.resolve()

    candidates = list(
        job_dir.glob(
            "*query*.fasta"
        )
    )

    if candidates:

        return sorted(
            candidates
        )[0].resolve()

    return None


def mismatch_preview(
    a,
    b,
    limit=10,
):

    if len(a) != len(b):
        return ""

    output = []

    for i, (x, y) in enumerate(
        zip(a, b),
        start=1,
    ):

        if x != y:

            output.append(
                f"{i}:{x}>{y}"
            )

            if len(output) >= limit:
                break

    return ";".join(
        output
    )


def main():

    print("=" * 112)
    print(
        "STAGE 41S — DRGN / PROTEOCAST "
        "SEQUENCE COMPATIBILITY AUDIT"
    )
    print("=" * 112)

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    master = pd.read_csv(
        MASTER
    )

    coverage = pd.read_csv(
        COVERAGE
    )

    if len(master) != 3603:
        raise RuntimeError(
            f"Expected 3603 DRGN rows, got {len(master)}"
        )

    # ========================================================
    # One WT sequence per DRGN protein
    # ========================================================

    protein_groups = {}

    for uid, sub in master.groupby(
        "uniprot"
    ):

        uid = normalize_uid(
            uid
        )

        sequences = (
            sub[
                "WT_sequence"
            ]
            .astype(str)
            .str.strip()
            .str.upper()
            .unique()
            .tolist()
        )

        protein_groups[
            uid
        ] = {
            "mutation_count":
                len(sub),

            "sequences":
                sequences,
        }

    rows = []

    # ========================================================
    # Audit all 195 proteins
    # ========================================================

    for _, cov in (
        coverage.iterrows()
    ):

        uid = normalize_uid(
            cov[
                "uniprot"
            ]
        )

        original_status = str(
            cov[
                "coverage_status"
            ]
        )

        base_uid = normalize_uid(
            cov.get(
                "base_uniprot",
                "",
            )
        )

        info = protein_groups[
            uid
        ]

        drgn_sequences = info[
            "sequences"
        ]

        mutation_count = info[
            "mutation_count"
        ]

        # --------------------------
        # DRGN sequence consistency
        # --------------------------

        if len(
            drgn_sequences
        ) != 1:

            rows.append(
                {
                    "uniprot":
                        uid,

                    "mutation_count":
                        mutation_count,

                    "stage41q_status":
                        original_status,

                    "target_job_uniprot":
                        "",

                    "drgn_length":
                        np.nan,

                    "proteocast_length":
                        np.nan,

                    "exact_sequence_match":
                        False,

                    "same_length":
                        False,

                    "mismatch_count":
                        np.nan,

                    "mismatch_preview":
                        "",

                    "query_fasta":
                        "",

                    "sequence_status":
                        "DRGN_MULTIPLE_WT_SEQUENCES",
                }
            )

            continue

        drgn_seq = (
            drgn_sequences[
                0
            ]
        )

        # --------------------------
        # Which ProteoCast job?
        # --------------------------

        if original_status == (
            "READY_EXTRACTED"
        ):

            target_uid = uid

            source_type = (
                "EXACT_ACCESSION"
            )

        elif original_status == (
            "ISOFORM_BASE_CANDIDATE"
        ):

            target_uid = base_uid

            source_type = (
                "BASE_ACCESSION"
            )

        else:

            target_uid = ""

            source_type = (
                "NONE"
            )

        if not target_uid:

            rows.append(
                {
                    "uniprot":
                        uid,

                    "mutation_count":
                        mutation_count,

                    "stage41q_status":
                        original_status,

                    "source_type":
                        source_type,

                    "target_job_uniprot":
                        "",

                    "drgn_length":
                        len(
                            drgn_seq
                        ),

                    "proteocast_length":
                        np.nan,

                    "exact_sequence_match":
                        False,

                    "same_length":
                        False,

                    "mismatch_count":
                        np.nan,

                    "mismatch_preview":
                        "",

                    "query_fasta":
                        "",

                    "sequence_status":
                        "UNAVAILABLE_NO_JOB",
                }
            )

            continue

        # --------------------------
        # Job + FASTA
        # --------------------------

        job_dir = find_job_dir(
            target_uid
        )

        if job_dir is None:

            rows.append(
                {
                    "uniprot":
                        uid,

                    "mutation_count":
                        mutation_count,

                    "stage41q_status":
                        original_status,

                    "source_type":
                        source_type,

                    "target_job_uniprot":
                        target_uid,

                    "drgn_length":
                        len(
                            drgn_seq
                        ),

                    "proteocast_length":
                        np.nan,

                    "exact_sequence_match":
                        False,

                    "same_length":
                        False,

                    "mismatch_count":
                        np.nan,

                    "mismatch_preview":
                        "",

                    "query_fasta":
                        "",

                    "sequence_status":
                        "UNAVAILABLE_JOB_DIR_MISSING",
                }
            )

            continue

        query_fasta = (
            find_query_fasta(
                job_dir
            )
        )

        if query_fasta is None:

            rows.append(
                {
                    "uniprot":
                        uid,

                    "mutation_count":
                        mutation_count,

                    "stage41q_status":
                        original_status,

                    "source_type":
                        source_type,

                    "target_job_uniprot":
                        target_uid,

                    "drgn_length":
                        len(
                            drgn_seq
                        ),

                    "proteocast_length":
                        np.nan,

                    "exact_sequence_match":
                        False,

                    "same_length":
                        False,

                    "mismatch_count":
                        np.nan,

                    "mismatch_preview":
                        "",

                    "query_fasta":
                        "",

                    "sequence_status":
                        "UNAVAILABLE_QUERY_FASTA_MISSING",
                }
            )

            continue

        pc_seq = (
            read_first_fasta_sequence(
                query_fasta
            )
        )

        exact_match = (
            drgn_seq
            == pc_seq
        )

        same_length = (
            len(
                drgn_seq
            )
            ==
            len(
                pc_seq
            )
        )

        if same_length:

            mismatch_count = sum(
                a != b
                for a, b
                in zip(
                    drgn_seq,
                    pc_seq,
                )
            )

        else:

            mismatch_count = np.nan

        preview = mismatch_preview(
            drgn_seq,
            pc_seq,
        )

        # --------------------------
        # Strict reuse decision
        # --------------------------

        if exact_match:

            if source_type == (
                "EXACT_ACCESSION"
            ):

                sequence_status = (
                    "SAFE_EXACT_SEQUENCE"
                )

            else:

                sequence_status = (
                    "SAFE_BASE_REUSE_EXACT_SEQUENCE"
                )

        else:

            sequence_status = (
                "UNSAFE_SEQUENCE_MISMATCH"
            )

        rows.append(
            {
                "uniprot":
                    uid,

                "mutation_count":
                    mutation_count,

                "stage41q_status":
                    original_status,

                "source_type":
                    source_type,

                "target_job_uniprot":
                    target_uid,

                "drgn_length":
                    len(
                        drgn_seq
                    ),

                "proteocast_length":
                    len(
                        pc_seq
                    ),

                "exact_sequence_match":
                    exact_match,

                "same_length":
                    same_length,

                "mismatch_count":
                    mismatch_count,

                "mismatch_preview":
                    preview,

                "query_fasta":
                    str(
                        query_fasta
                    ),

                "sequence_status":
                    sequence_status,
            }
        )

    audit = pd.DataFrame(
        rows
    )

    audit = audit.sort_values(
        "uniprot"
    ).reset_index(
        drop=True
    )

    # ========================================================
    # Save
    # ========================================================

    full_path = (
        OUTDIR
        / "drgn_proteocast_sequence_compatibility.csv"
    )

    safe_path = (
        OUTDIR
        / "drgn_proteocast_sequence_safe.csv"
    )

    unsafe_path = (
        OUTDIR
        / "drgn_proteocast_sequence_unsafe.csv"
    )

    audit.to_csv(
        full_path,
        index=False,
    )

    safe = audit[
        audit[
            "sequence_status"
        ].str.startswith(
            "SAFE_"
        )
    ].copy()

    unsafe = audit[
        ~audit.index.isin(
            safe.index
        )
    ].copy()

    safe.to_csv(
        safe_path,
        index=False,
    )

    unsafe.to_csv(
        unsafe_path,
        index=False,
    )

    # ========================================================
    # Summary
    # ========================================================

    protein_counts = (
        audit[
            "sequence_status"
        ]
        .value_counts()
        .to_dict()
    )

    mutation_counts = (
        audit.groupby(
            "sequence_status"
        )[
            "mutation_count"
        ]
        .sum()
        .to_dict()
    )

    summary = {
        "stage":
            "41S",

        "proteins":
            int(
                len(audit)
            ),

        "mutations":
            int(
                audit[
                    "mutation_count"
                ].sum()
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

        "safe_sequence_proteins":
            int(
                len(safe)
            ),

        "safe_sequence_mutations":
            int(
                safe[
                    "mutation_count"
                ].sum()
            ),

        "outputs": {
            "full":
                str(
                    full_path
                ),

            "safe":
                str(
                    safe_path
                ),

            "unsafe":
                str(
                    unsafe_path
                ),
        },
    }

    summary_path = (
        OUTDIR
        / "drgn_proteocast_sequence_summary.json"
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
        "STAGE 41S SUMMARY"
    )
    print("=" * 112)

    print(
        "Proteins:",
        len(
            audit
        )
    )

    print(
        "Mutations:",
        int(
            audit[
                "mutation_count"
            ].sum()
        )
    )

    print()
    print(
        "Protein sequence status:"
    )

    for k, v in (
        protein_counts.items()
    ):

        print(
            f"  {k:<38}: {v}"
        )

    print()
    print(
        "Mutation sequence status:"
    )

    for k, v in (
        mutation_counts.items()
    ):

        print(
            f"  {k:<38}: {int(v)}"
        )

    print()
    print(
        "Safe sequence proteins:",
        len(
            safe
        )
    )

    print(
        "Safe sequence mutations:",
        int(
            safe[
                "mutation_count"
            ].sum()
        )
    )

    print()
    print(
        "Saved:",
        summary_path
    )

    print("=" * 112)


if __name__ == "__main__":

    main()