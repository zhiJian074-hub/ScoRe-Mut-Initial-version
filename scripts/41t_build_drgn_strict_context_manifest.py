#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41T
Build the final strict ProteoCast context-readiness manifest for DRGN.

This stage combines:

Stage41Q
    protein/job availability

Stage41R
    exact-protein mutation-level ProteoCast readiness

Stage41S
    DRGN WT sequence ↔ ProteoCast query sequence compatibility

Important
---------
SAFE SEQUENCE alone does NOT mean context-ready.

Final strict-ready criteria:

A) Exact accession
   - sequence exact
   - mutation exists exactly once
   - ProteoCast core schema available
   => STRICT_READY_EXACT

B) Base-accession reuse
   - DRGN sequence exactly identical to base ProteoCast sequence
   - mutation exists exactly once
   - core schema complete
   - segmentation exists
   - ResRSA exists
   - PDB exists
   => STRICT_READY_BASE_REUSE

Outputs
-------
data/interim/drgn_proteocast_strict_manifest/

    drgn_proteocast_strict_manifest.csv
    drgn_proteocast_strict_ready.csv
    drgn_proteocast_not_ready.csv
    drgn_proteocast_strict_summary.json
"""

from __future__ import annotations

import json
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

SEQ_AUDIT = (
    PROJECT_ROOT
    / "data/interim/drgn_proteocast_sequence_audit"
    / "drgn_proteocast_sequence_compatibility.csv"
)

EXACT_MUT_AUDIT = (
    PROJECT_ROOT
    / "data/interim/drgn_proteocast_mutation_audit"
    / "drgn_exact_proteocast_mutation_audit.csv"
)

OUTDIR = (
    PROJECT_ROOT
    / "data/interim/drgn_proteocast_strict_manifest"
)


RAW_ROOT_CANDIDATES = [
    PROJECT_ROOT
    / "data/raw/proteoCast/proteocast_jobs",

    PROJECT_ROOT
    / "data/raw/proteocast/proteocast_jobs",
]


# ============================================================
# Helpers
# ============================================================

def normalize_uid(x):

    if pd.isna(x):
        return ""

    return str(x).strip().upper()


def normalize_colname(x):

    return re.sub(
        r"[^a-z0-9]+",
        "",
        str(x).lower(),
    )


def find_column(
    df,
    candidates,
):

    normalized = {
        normalize_colname(c): c
        for c in df.columns
    }

    for candidate in candidates:

        key = normalize_colname(
            candidate
        )

        if key in normalized:

            return normalized[
                key
            ]

    return None


def mutation_short(
    aa_orig,
    position,
    aa_targ,
):

    return (
        f"{str(aa_orig).strip().upper()}"
        f"{int(float(position))}"
        f"{str(aa_targ).strip().upper()}"
    )


def find_job_dir(uid):

    uid = normalize_uid(
        uid
    )

    for root in RAW_ROOT_CANDIDATES:

        if not root.exists():
            continue

        path = root / uid

        if path.exists():

            return (
                path.resolve()
            )

    return None


def load_csv_safe(path):

    try:

        return pd.read_csv(
            path
        )

    except Exception:

        return pd.read_csv(
            path,
            sep=None,
            engine="python",
        )


def audit_base_reuse(
    target_uid,
    mutation,
):

    """
    Strictly audit the one SAFE_BASE_REUSE case.

    Required:
        exact mutation
        core ProteoCast fields
        segmentation
        ResRSA
        PDB
    """

    job_dir = find_job_dir(
        target_uid
    )

    if job_dir is None:

        return {
            "ready":
                False,

            "status":
                "BASE_JOB_DIR_MISSING",

            "source_csv":
                "",
        }

    pc_csvs = sorted(
        [
            p
            for p
            in job_dir.rglob(
                "*.csv"
            )
            if p.name.lower()
            .endswith(
                "_proteocast.csv"
            )
        ]
    )

    if not pc_csvs:

        return {
            "ready":
                False,

            "status":
                "BASE_PROTEOCAST_CSV_MISSING",

            "source_csv":
                "",
        }

    best = None

    best_matches = -1

    for path in pc_csvs:

        try:

            df = load_csv_safe(
                path
            )

        except Exception:

            continue

        mutation_col = find_column(
            df,
            [
                "Mutation",
                "mutation",
                "Variant",
                "variant",
            ],
        )

        if mutation_col is None:
            continue

        values = (
            df[
                mutation_col
            ]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        n_matches = int(
            values.eq(
                mutation.upper()
            ).sum()
        )

        if n_matches > best_matches:

            best_matches = (
                n_matches
            )

            best = (
                path,
                df,
                mutation_col,
            )

    if best is None:

        return {
            "ready":
                False,

            "status":
                "BASE_NO_USABLE_PROTEOCAST_CSV",

            "source_csv":
                "",
        }

    (
        best_path,
        df,
        mutation_col,
    ) = best

    # --------------------------------------------------------
    # Core columns
    # --------------------------------------------------------

    variant_score_col = find_column(
        df,
        [
            "Variant_score",
            "Variant score",
            "raw_score",
        ],
    )

    local_conf_col = find_column(
        df,
        [
            "LocalConfidence",
            "local_confidence",
        ],
    )

    variant_class_col = find_column(
        df,
        [
            "Variant_class",
            "variant class",
        ],
    )

    residue_class_col = find_column(
        df,
        [
            "Residue_class",
            "residue class",
        ],
    )

    core_schema_complete = all(
        [
            mutation_col
            is not None,

            variant_score_col
            is not None,

            local_conf_col
            is not None,

            variant_class_col
            is not None,

            residue_class_col
            is not None,
        ]
    )

    mutation_values = (
        df[
            mutation_col
        ]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    n_matches = int(
        mutation_values.eq(
            mutation.upper()
        ).sum()
    )

    # --------------------------------------------------------
    # Required protein-level context files
    # --------------------------------------------------------

    segmentation = list(
        job_dir.rglob(
            "*Segmentation.csv"
        )
    )

    resrsa = [
        p
        for p
        in job_dir.rglob(
            "*.pdb"
        )
        if "resrsa"
        in p.name.lower()
    ]

    pdbs = list(
        job_dir.rglob(
            "*.pdb"
        )
    )

    segmentation_found = (
        len(
            segmentation
        )
        > 0
    )

    resrsa_found = (
        len(
            resrsa
        )
        > 0
    )

    pdb_found = (
        len(
            pdbs
        )
        > 0
    )

    # --------------------------------------------------------
    # Final decision
    # --------------------------------------------------------

    if n_matches == 0:

        status = (
            "BASE_MUTATION_NOT_FOUND"
        )

        ready = False

    elif n_matches > 1:

        status = (
            "BASE_MUTATION_DUPLICATE"
        )

        ready = False

    elif not core_schema_complete:

        status = (
            "BASE_CORE_SCHEMA_INCOMPLETE"
        )

        ready = False

    elif not segmentation_found:

        status = (
            "BASE_SEGMENTATION_MISSING"
        )

        ready = False

    elif not resrsa_found:

        status = (
            "BASE_RESRSA_MISSING"
        )

        ready = False

    elif not pdb_found:

        status = (
            "BASE_PDB_MISSING"
        )

        ready = False

    else:

        status = (
            "STRICT_READY_BASE_REUSE"
        )

        ready = True

    return {
        "ready":
            ready,

        "status":
            status,

        "source_csv":
            str(
                best_path
            ),

        "n_matches":
            n_matches,

        "core_schema_complete":
            core_schema_complete,

        "segmentation_found":
            segmentation_found,

        "resrsa_found":
            resrsa_found,

        "pdb_found":
            pdb_found,
    }


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 116)
    print(
        "STAGE 41T — BUILD STRICT "
        "DRGN PROTEOCAST CONTEXT MANIFEST"
    )
    print("=" * 116)

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for path in [
        MASTER,
        SEQ_AUDIT,
        EXACT_MUT_AUDIT,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    print()
    print(
        "[1/4] LOADING AUDITS"
    )

    master = pd.read_csv(
        MASTER
    ).reset_index(
        drop=True
    )

    seq = pd.read_csv(
        SEQ_AUDIT
    )

    exact_mut = pd.read_csv(
        EXACT_MUT_AUDIT
    )

    if len(master) != 3603:

        raise RuntimeError(
            f"Expected 3603 DRGN mutations, "
            f"got {len(master)}"
        )

    seq[
        "uniprot"
    ] = (
        seq[
            "uniprot"
        ]
        .map(
            normalize_uid
        )
    )

    master[
        "uniprot"
    ] = (
        master[
            "uniprot"
        ]
        .map(
            normalize_uid
        )
    )

    seq_index = (
        seq.set_index(
            "uniprot"
        )
    )

    exact_status = {
        int(r.feature_row):
            str(
                r.status
            )

        for r
        in exact_mut.itertuples()
    }

    exact_source = {
        int(r.feature_row):
            str(
                r.source_csv
            )

        for r
        in exact_mut.itertuples()
    }

    # --------------------------------------------------------
    # Build final row-level manifest
    # --------------------------------------------------------

    print()
    print(
        "[2/4] STRICT READINESS"
    )

    rows = []

    base_reuse_audited = 0

    for r in (
        master.itertuples()
    ):

        feature_row = int(
            r.feature_row
        )

        uid = normalize_uid(
            r.uniprot
        )

        if uid not in (
            seq_index.index
        ):

            raise RuntimeError(
                f"{uid} missing from Stage41S."
            )

        s = seq_index.loc[
            uid
        ]

        sequence_status = str(
            s[
                "sequence_status"
            ]
        )

        target_uid = normalize_uid(
            s.get(
                "target_job_uniprot",
                "",
            )
        )

        mutation = (
            mutation_short(
                r.AA_orig,
                r.position,
                r.AA_targ,
            )
        )

        final_status = ""
        context_ready = False
        source_csv = ""

        # ====================================================
        # Exact accession + exact sequence
        # ====================================================

        if sequence_status == (
            "SAFE_EXACT_SEQUENCE"
        ):

            mut_status = (
                exact_status.get(
                    feature_row,
                    "",
                )
            )

            source_csv = (
                exact_source.get(
                    feature_row,
                    "",
                )
            )

            if mut_status == (
                "READY_MUTATION_EXACT"
            ):

                final_status = (
                    "STRICT_READY_EXACT"
                )

                context_ready = True

            else:

                final_status = (
                    "EXACT_CONTEXT_NOT_READY"
                )

                context_ready = False

        # ====================================================
        # Base accession, but sequence exactly identical
        # ====================================================

        elif sequence_status == (
            "SAFE_BASE_REUSE_EXACT_SEQUENCE"
        ):

            base_reuse_audited += 1

            result = (
                audit_base_reuse(
                    target_uid=target_uid,
                    mutation=mutation,
                )
            )

            final_status = (
                result[
                    "status"
                ]
            )

            context_ready = bool(
                result[
                    "ready"
                ]
            )

            source_csv = (
                result.get(
                    "source_csv",
                    "",
                )
            )

        # ====================================================
        # Sequence mismatch
        # ====================================================

        elif sequence_status == (
            "UNSAFE_SEQUENCE_MISMATCH"
        ):

            final_status = (
                "UNSAFE_SEQUENCE_MISMATCH"
            )

        # ====================================================
        # No usable job
        # ====================================================

        elif sequence_status.startswith(
            "UNAVAILABLE"
        ):

            final_status = (
                "UNAVAILABLE_NO_JOB"
            )

        else:

            final_status = (
                "REVIEW_REQUIRED"
            )

        rows.append(
            {
                "feature_row":
                    feature_row,

                "source_row":
                    int(
                        r.source_row
                    ),

                "mutation_key":
                    r.mutation_key,

                "uniprot":
                    uid,

                "AA_orig":
                    r.AA_orig,

                "position":
                    int(
                        float(
                            r.position
                        )
                    ),

                "AA_targ":
                    r.AA_targ,

                "label":
                    int(
                        r.label
                    ),

                "sequence_status":
                    sequence_status,

                "target_job_uniprot":
                    target_uid,

                "proteocast_mutation":
                    mutation,

                "context_ready":
                    context_ready,

                "final_status":
                    final_status,

                "source_csv":
                    source_csv,
            }
        )

    manifest = pd.DataFrame(
        rows
    )

    manifest = (
        manifest.sort_values(
            "feature_row"
        )
        .reset_index(
            drop=True
        )
    )

    # --------------------------------------------------------
    # Strict ordering QC
    # --------------------------------------------------------

    if not np.array_equal(
        manifest[
            "feature_row"
        ].to_numpy(
            np.int64
        ),
        np.arange(
            3603,
            dtype=np.int64,
        ),
    ):

        raise RuntimeError(
            "feature_row ordering changed."
        )

    if not np.array_equal(
        manifest[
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
            "source_row alignment changed."
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    print()
    print(
        "[3/4] SAVING"
    )

    manifest_path = (
        OUTDIR
        / "drgn_proteocast_strict_manifest.csv"
    )

    ready_path = (
        OUTDIR
        / "drgn_proteocast_strict_ready.csv"
    )

    not_ready_path = (
        OUTDIR
        / "drgn_proteocast_not_ready.csv"
    )

    manifest.to_csv(
        manifest_path,
        index=False,
    )

    ready = (
        manifest[
            manifest[
                "context_ready"
            ]
            .astype(bool)
        ]
        .copy()
    )

    not_ready = (
        manifest[
            ~manifest[
                "context_ready"
            ]
            .astype(bool)
        ]
        .copy()
    )

    ready.to_csv(
        ready_path,
        index=False,
    )

    not_ready.to_csv(
        not_ready_path,
        index=False,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print(
        "[4/4] SUMMARY"
    )

    status_counts = (
        manifest[
            "final_status"
        ]
        .value_counts()
        .to_dict()
    )

    ready_proteins = (
        ready[
            "uniprot"
        ]
        .nunique()
    )

    summary = {
        "stage":
            "41T",

        "total_mutations":
            3603,

        "strict_ready_mutations":
            int(
                len(
                    ready
                )
            ),

        "strict_ready_proteins":
            int(
                ready_proteins
            ),

        "not_ready_mutations":
            int(
                len(
                    not_ready
                )
            ),

        "base_reuse_rows_audited":
            int(
                base_reuse_audited
            ),

        "status_counts":
            {
                str(k): int(v)
                for k, v
                in status_counts.items()
            },

        "outputs": {
            "manifest":
                str(
                    manifest_path
                ),

            "strict_ready":
                str(
                    ready_path
                ),

            "not_ready":
                str(
                    not_ready_path
                ),
        },
    }

    summary_path = (
        OUTDIR
        / "drgn_proteocast_strict_summary.json"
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
    print("=" * 116)
    print(
        "STAGE 41T SUMMARY"
    )
    print("=" * 116)

    print(
        "Total DRGN mutations:",
        len(
            manifest
        )
    )

    print(
        "Strict context-ready mutations:",
        len(
            ready
        )
    )

    print(
        "Strict context-ready proteins:",
        ready_proteins
    )

    print(
        "Not ready mutations:",
        len(
            not_ready
        )
    )

    print()
    print(
        "Final status counts:"
    )

    for key, value in (
        status_counts.items()
    ):

        print(
            f"  {key:<38}: {value}"
        )

    print()
    print(
        "Saved summary:",
        summary_path
    )

    print("=" * 116)


if __name__ == "__main__":

    main()