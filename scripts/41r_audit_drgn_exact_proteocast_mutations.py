#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41R
Mutation-level ProteoCast readiness audit for DRGN proteins
that have an EXACT existing ProteoCast job.

Purpose
-------
Stage41Q established protein-level coverage:

    exact ProteoCast proteins
    isoform/base candidates
    missing proteins

Stage41R now validates whether every DRGN mutation belonging
to an exact-job protein is actually present in the corresponding
ProteoCast mutational landscape.

NO new ProteoCast computation is performed.

Outputs
-------
data/interim/drgn_proteocast_mutation_audit/

    drgn_exact_proteocast_mutation_audit.csv
    drgn_exact_proteocast_protein_audit.csv
    drgn_exact_proteocast_missing_mutations.csv
    drgn_exact_proteocast_summary.json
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

PROTEIN_COVERAGE = (
    PROJECT_ROOT
    / "data/interim/drgn_proteocast_coverage"
    / "drgn_proteocast_protein_coverage.csv"
)

OUTDIR = (
    PROJECT_ROOT
    / "data/interim/drgn_proteocast_mutation_audit"
)


RAW_ROOT_CANDIDATES = [
    PROJECT_ROOT
    / "data/raw/proteoCast/proteocast_jobs",

    PROJECT_ROOT
    / "data/raw/proteocast/proteocast_jobs",

    PROJECT_ROOT
    / "data/raw/proteoCast",

    PROJECT_ROOT
    / "data/raw/proteocast",
]


# ============================================================
# Helpers
# ============================================================

def normalize_uid(x):

    if pd.isna(x):
        return ""

    return str(x).strip().upper()


def exact_token_match(text, uid):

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


def load_proteocast_csv(path):

    try:

        df = pd.read_csv(
            path
        )

    except Exception:

        df = pd.read_csv(
            path,
            sep=None,
            engine="python",
        )

    if len(df) == 0:

        raise RuntimeError(
            f"Empty ProteoCast CSV: {path}"
        )

    return df


def mutation_key_short(
    aa_orig,
    position,
    aa_targ,
):

    return (
        f"{str(aa_orig).strip().upper()}"
        f"{int(position)}"
        f"{str(aa_targ).strip().upper()}"
    )


def discover_proteocast_csvs():

    roots = []

    seen_roots = set()

    for root in RAW_ROOT_CANDIDATES:

        if not root.exists():
            continue

        resolved = root.resolve()

        k = str(
            resolved
        ).lower()

        if k in seen_roots:
            continue

        seen_roots.add(
            k
        )

        roots.append(
            resolved
        )

    print(
        "Existing raw roots:"
    )

    for root in roots:

        print(
            "  ",
            root
        )

    paths = []

    seen = set()

    for root in roots:

        for path in root.rglob(
            "*.csv"
        ):

            if not (
                path.name.lower()
                .endswith(
                    "_proteocast.csv"
                )
            ):
                continue

            resolved = (
                path.resolve()
            )

            k = str(
                resolved
            ).lower()

            if k in seen:
                continue

            seen.add(
                k
            )

            paths.append(
                resolved
            )

    return paths


def find_nearby(
    source_csv,
    predicate,
):

    source_csv = Path(
        source_csv
    )

    search_dirs = [
        source_csv.parent,
    ]

    if (
        source_csv.parent.parent
        != source_csv.parent
    ):

        search_dirs.append(
            source_csv.parent.parent
        )

    hits = []

    seen = set()

    for root in search_dirs:

        if not root.exists():
            continue

        try:

            iterator = root.rglob(
                "*"
            )

            for path in iterator:

                if not path.is_file():
                    continue

                if not predicate(
                    path
                ):
                    continue

                resolved = (
                    path.resolve()
                )

                k = str(
                    resolved
                ).lower()

                if k in seen:
                    continue

                seen.add(
                    k
                )

                hits.append(
                    resolved
                )

        except PermissionError:
            continue

    return hits


def inspect_candidate(
    csv_path,
    requested_mutations,
):

    df = load_proteocast_csv(
        csv_path
    )

    mutation_col = find_column(
        df,
        [
            "Mutation",
            "mutation",
            "Variant",
            "variant",
        ],
    )

    variant_score_col = find_column(
        df,
        [
            "Variant_score",
            "variant_score",
            "Variant score",
            "raw_score",
        ],
    )

    local_conf_col = find_column(
        df,
        [
            "LocalConfidence",
            "local_confidence",
            "local confidence",
        ],
    )

    variant_class_col = find_column(
        df,
        [
            "Variant_class",
            "variant_class",
            "variant class",
        ],
    )

    residue_class_col = find_column(
        df,
        [
            "Residue_class",
            "residue_class",
            "residue class",
        ],
    )

    residue_col = find_column(
        df,
        [
            "Residue",
            "residue",
            "Position",
            "position",
        ],
    )

    rsa_variant_col = find_column(
        df,
        [
            "RSA*Variant_score",
            "RSA Variant score",
            "rsa_x_gemme",
        ],
    )

    if mutation_col is None:

        return {
            "readable":
                True,

            "df":
                df,

            "mutation_col":
                None,

            "variant_score_col":
                variant_score_col,

            "local_conf_col":
                local_conf_col,

            "variant_class_col":
                variant_class_col,

            "residue_class_col":
                residue_class_col,

            "residue_col":
                residue_col,

            "rsa_variant_col":
                rsa_variant_col,

            "found":
                set(),

            "n_found":
                0,
        }

    mutation_values = (
        df[
            mutation_col
        ]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    present = set(
        mutation_values.tolist()
    )

    found = (
        requested_mutations
        & present
    )

    return {
        "readable":
            True,

        "df":
            df,

        "mutation_col":
            mutation_col,

        "variant_score_col":
            variant_score_col,

        "local_conf_col":
            local_conf_col,

        "variant_class_col":
            variant_class_col,

        "residue_class_col":
            residue_class_col,

        "residue_col":
            residue_col,

        "rsa_variant_col":
            rsa_variant_col,

        "found":
            found,

        "n_found":
            len(found),
    }


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 116)
    print(
        "STAGE 41R — EXACT-PROTEIN "
        "DRGN PROTEOCAST MUTATION AUDIT"
    )
    print("=" * 116)

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for path in [
        MASTER,
        PROTEIN_COVERAGE,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )

    # --------------------------------------------------------
    # Inputs
    # --------------------------------------------------------

    print()
    print(
        "[1/5] LOADING DRGN + STAGE41Q"
    )

    master = pd.read_csv(
        MASTER
    ).reset_index(
        drop=True
    )

    coverage = pd.read_csv(
        PROTEIN_COVERAGE
    )

    if len(
        master
    ) != 3603:

        raise RuntimeError(
            f"Expected 3603 DRGN rows, "
            f"got {len(master)}"
        )

    exact_proteins = (
        coverage.loc[
            coverage[
                "raw_exact_job_found"
            ].astype(bool),
            "uniprot",
        ]
        .map(
            normalize_uid
        )
        .tolist()
    )

    exact_proteins = sorted(
        set(
            exact_proteins
        )
    )

    exact_master = (
        master[
            master[
                "uniprot"
            ]
            .map(
                normalize_uid
            )
            .isin(
                exact_proteins
            )
        ]
        .copy()
    )

    print(
        "Exact-job proteins:",
        len(
            exact_proteins
        )
    )

    print(
        "Exact-job DRGN mutations:",
        len(
            exact_master
        )
    )

    # Stage41Q expectation.
    if len(
        exact_proteins
    ) != 132:

        print(
            "WARNING: expected 132 "
            "exact-job proteins from Stage41Q."
        )

    if len(
        exact_master
    ) != 2591:

        print(
            "WARNING: expected 2591 "
            "exact-job mutations from Stage41Q."
        )

    # --------------------------------------------------------
    # Discover raw ProteoCast landscapes
    # --------------------------------------------------------

    print()
    print(
        "[2/5] DISCOVERING *_ProteoCast.csv"
    )

    all_pc_csvs = (
        discover_proteocast_csvs()
    )

    print(
        "ProteoCast landscape CSVs found:",
        len(
            all_pc_csvs
        )
    )

    # --------------------------------------------------------
    # Protein-level audit
    # --------------------------------------------------------

    print()
    print(
        "[3/5] PROTEIN-LEVEL LANDSCAPE AUDIT"
    )

    protein_rows = []

    mutation_rows = []

    for protein_i, uid in enumerate(
        exact_proteins,
        start=1,
    ):

        sub = exact_master[
            exact_master[
                "uniprot"
            ]
            .map(
                normalize_uid
            )
            .eq(
                uid
            )
        ].copy()

        requested = {
            mutation_key_short(
                r[
                    "AA_orig"
                ],
                r[
                    "position"
                ],
                r[
                    "AA_targ"
                ],
            )
            for _, r
            in sub.iterrows()
        }

        candidates = [
            p
            for p in all_pc_csvs
            if exact_token_match(
                str(p),
                uid,
            )
        ]

        print()
        print(
            f"[{protein_i}/{len(exact_proteins)}] "
            f"{uid} | "
            f"DRGN={len(sub)} | "
            f"candidate_csvs={len(candidates)}"
        )

        candidate_results = []

        for path in candidates:

            try:

                result = (
                    inspect_candidate(
                        path,
                        requested,
                    )
                )

                result[
                    "path"
                ] = path

                candidate_results.append(
                    result
                )

            except Exception as exc:

                print(
                    "    unreadable:",
                    path,
                    type(exc).__name__,
                    str(exc),
                )

        # --------------------------------------------
        # Select best candidate by requested mutation
        # coverage.
        # --------------------------------------------

        if not candidate_results:

            protein_rows.append(
                {
                    "uniprot":
                        uid,

                    "drgn_mutations":
                        len(sub),

                    "candidate_csvs":
                        len(candidates),

                    "best_csv":
                        "",

                    "mutation_column":
                        "",

                    "found_mutations":
                        0,

                    "missing_mutations":
                        len(sub),

                    "mutation_coverage_complete":
                        False,

                    "core_schema_complete":
                        False,

                    "segmentation_found":
                        False,

                    "resrsa_found":
                        False,

                    "pdb_found":
                        False,

                    "status":
                        "NO_USABLE_PROTEOCAST_CSV",
                }
            )

            for _, r in (
                sub.iterrows()
            ):

                short = (
                    mutation_key_short(
                        r[
                            "AA_orig"
                        ],
                        r[
                            "position"
                        ],
                        r[
                            "AA_targ"
                        ],
                    )
                )

                mutation_rows.append(
                    {
                        "feature_row":
                            int(
                                r[
                                    "feature_row"
                                ]
                            ),

                        "source_row":
                            int(
                                r[
                                    "source_row"
                                ]
                            ),

                        "mutation_key":
                            r[
                                "mutation_key"
                            ],

                        "uniprot":
                            uid,

                        "proteocast_mutation":
                            short,

                        "found":
                            False,

                        "core_values_available":
                            False,

                        "source_csv":
                            "",

                        "status":
                            "NO_USABLE_PROTEOCAST_CSV",
                    }
                )

            continue

        candidate_results.sort(
            key=lambda x:
                x[
                    "n_found"
                ],
            reverse=True,
        )

        best = candidate_results[
            0
        ]

        best_score = best[
            "n_found"
        ]

        tied_best = [
            x
            for x in candidate_results
            if x[
                "n_found"
            ]
            == best_score
        ]

        best_path = best[
            "path"
        ]

        print(
            "    best:",
            best_path
        )

        print(
            "    mutation coverage:",
            f"{best_score}/{len(requested)}"
        )

        # --------------------------------------------
        # Schema
        # --------------------------------------------

        core_schema_complete = all(
            [
                best[
                    "mutation_col"
                ]
                is not None,

                best[
                    "variant_score_col"
                ]
                is not None,

                best[
                    "local_conf_col"
                ]
                is not None,

                best[
                    "variant_class_col"
                ]
                is not None,

                best[
                    "residue_class_col"
                ]
                is not None,
            ]
        )

        # --------------------------------------------
        # Nearby context files
        # --------------------------------------------

        segmentation = find_nearby(
            best_path,
            lambda p:
                p.name.lower()
                .endswith(
                    "_segmentation.csv"
                ),
        )

        resrsa = find_nearby(
            best_path,
            lambda p:
                (
                    p.suffix.lower()
                    == ".pdb"
                    and
                    "resrsa"
                    in p.name.lower()
                ),
        )

        pdbs = find_nearby(
            best_path,
            lambda p:
                p.suffix.lower()
                == ".pdb",
        )

        complete_mutations = (
            best_score
            == len(
                requested
            )
        )

        if (
            complete_mutations
            and
            core_schema_complete
        ):

            status = (
                "READY_MUTATION_EXACT"
            )

        elif not complete_mutations:

            status = (
                "MUTATIONS_MISSING"
            )

        else:

            status = (
                "CORE_SCHEMA_MISSING"
            )

        if len(
            tied_best
        ) > 1:

            status = (
                status
                + "_MULTIPLE_BEST_CSV"
            )

        protein_rows.append(
            {
                "uniprot":
                    uid,

                "drgn_mutations":
                    len(sub),

                "candidate_csvs":
                    len(candidates),

                "best_csv":
                    str(
                        best_path
                    ),

                "mutation_column":
                    best[
                        "mutation_col"
                    ]
                    or "",

                "variant_score_column":
                    best[
                        "variant_score_col"
                    ]
                    or "",

                "local_confidence_column":
                    best[
                        "local_conf_col"
                    ]
                    or "",

                "variant_class_column":
                    best[
                        "variant_class_col"
                    ]
                    or "",

                "residue_class_column":
                    best[
                        "residue_class_col"
                    ]
                    or "",

                "rsa_variant_column":
                    best[
                        "rsa_variant_col"
                    ]
                    or "",

                "found_mutations":
                    best_score,

                "missing_mutations":
                    (
                        len(
                            requested
                        )
                        - best_score
                    ),

                "mutation_coverage_complete":
                    complete_mutations,

                "core_schema_complete":
                    core_schema_complete,

                "segmentation_found":
                    len(
                        segmentation
                    )
                    > 0,

                "segmentation_examples":
                    " | ".join(
                        str(x)
                        for x
                        in segmentation[
                            :3
                        ]
                    ),

                "resrsa_found":
                    len(
                        resrsa
                    )
                    > 0,

                "resrsa_examples":
                    " | ".join(
                        str(x)
                        for x
                        in resrsa[
                            :3
                        ]
                    ),

                "pdb_found":
                    len(
                        pdbs
                    )
                    > 0,

                "pdb_examples":
                    " | ".join(
                        str(x)
                        for x
                        in pdbs[
                            :3
                        ]
                    ),

                "status":
                    status,
            }
        )

        # --------------------------------------------
        # Mutation-level table
        # --------------------------------------------

        df_pc = best[
            "df"
        ]

        mutation_col = best[
            "mutation_col"
        ]

        if mutation_col is not None:

            pc_keys = (
                df_pc[
                    mutation_col
                ]
                .astype(str)
                .str.strip()
                .str.upper()
            )

            key_to_rows = {}

            for idx, key in (
                pc_keys.items()
            ):

                key_to_rows.setdefault(
                    key,
                    []
                ).append(
                    idx
                )

        else:

            key_to_rows = {}

        for _, r in (
            sub.iterrows()
        ):

            short = (
                mutation_key_short(
                    r[
                        "AA_orig"
                    ],
                    r[
                        "position"
                    ],
                    r[
                        "AA_targ"
                    ],
                )
            )

            matches = (
                key_to_rows.get(
                    short,
                    [],
                )
            )

            found = (
                len(
                    matches
                )
                > 0
            )

            unique_match = (
                len(
                    matches
                )
                == 1
            )

            core_values_available = (
                found
                and
                core_schema_complete
            )

            mutation_rows.append(
                {
                    "feature_row":
                        int(
                            r[
                                "feature_row"
                            ]
                        ),

                    "source_row":
                        int(
                            r[
                                "source_row"
                            ]
                        ),

                    "mutation_key":
                        r[
                            "mutation_key"
                        ],

                    "uniprot":
                        uid,

                    "AA_orig":
                        r[
                            "AA_orig"
                        ],

                    "position":
                        int(
                            r[
                                "position"
                            ]
                        ),

                    "AA_targ":
                        r[
                            "AA_targ"
                        ],

                    "proteocast_mutation":
                        short,

                    "found":
                        found,

                    "unique_match":
                        unique_match,

                    "n_matches":
                        len(
                            matches
                        ),

                    "core_values_available":
                        core_values_available,

                    "source_csv":
                        str(
                            best_path
                        ),

                    "status":
                        (
                            "READY_MUTATION_EXACT"
                            if (
                                found
                                and
                                unique_match
                                and
                                core_schema_complete
                            )
                            else
                            (
                                "MUTATION_NOT_FOUND"
                                if not found
                                else
                                (
                                    "DUPLICATE_MUTATION_ROWS"
                                    if not unique_match
                                    else
                                    "CORE_SCHEMA_MISSING"
                                )
                            )
                        ),
                }
            )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    print()
    print(
        "[4/5] SAVING AUDIT"
    )

    protein_audit = pd.DataFrame(
        protein_rows
    )

    mutation_audit = pd.DataFrame(
        mutation_rows
    )

    mutation_audit = (
        mutation_audit.sort_values(
            "feature_row"
        )
        .reset_index(
            drop=True
        )
    )

    protein_path = (
        OUTDIR
        / "drgn_exact_proteocast_protein_audit.csv"
    )

    mutation_path = (
        OUTDIR
        / "drgn_exact_proteocast_mutation_audit.csv"
    )

    missing_path = (
        OUTDIR
        / "drgn_exact_proteocast_missing_mutations.csv"
    )

    protein_audit.to_csv(
        protein_path,
        index=False,
    )

    mutation_audit.to_csv(
        mutation_path,
        index=False,
    )

    missing = (
        mutation_audit[
            mutation_audit[
                "status"
            ].ne(
                "READY_MUTATION_EXACT"
            )
        ]
        .copy()
    )

    missing.to_csv(
        missing_path,
        index=False,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print(
        "[5/5] SUMMARY"
    )

    mutation_status_counts = (
        mutation_audit[
            "status"
        ]
        .value_counts()
        .to_dict()
    )

    protein_status_counts = (
        protein_audit[
            "status"
        ]
        .value_counts()
        .to_dict()
    )

    ready_mutations = int(
        mutation_audit[
            "status"
        ]
        .eq(
            "READY_MUTATION_EXACT"
        )
        .sum()
    )

    ready_proteins = int(
        protein_audit[
            "status"
        ]
        .str.startswith(
            "READY_MUTATION_EXACT"
        )
        .sum()
    )

    segmentation_proteins = int(
        protein_audit[
            "segmentation_found"
        ]
        .fillna(
            False
        )
        .astype(bool)
        .sum()
    )

    resrsa_proteins = int(
        protein_audit[
            "resrsa_found"
        ]
        .fillna(
            False
        )
        .astype(bool)
        .sum()
    )

    pdb_proteins = int(
        protein_audit[
            "pdb_found"
        ]
        .fillna(
            False
        )
        .astype(bool)
        .sum()
    )

    summary = {
        "stage":
            "41R",

        "exact_job_proteins":
            int(
                len(
                    exact_proteins
                )
            ),

        "exact_job_drgn_mutations":
            int(
                len(
                    exact_master
                )
            ),

        "ready_mutation_exact":
            ready_mutations,

        "ready_proteins":
            ready_proteins,

        "protein_status_counts":
            {
                str(k): int(v)
                for k, v
                in protein_status_counts.items()
            },

        "mutation_status_counts":
            {
                str(k): int(v)
                for k, v
                in mutation_status_counts.items()
            },

        "segmentation_available_proteins":
            segmentation_proteins,

        "resrsa_available_proteins":
            resrsa_proteins,

        "pdb_available_proteins":
            pdb_proteins,

        "outputs": {
            "protein_audit":
                str(
                    protein_path
                ),

            "mutation_audit":
                str(
                    mutation_path
                ),

            "unresolved_mutations":
                str(
                    missing_path
                ),
        },
    }

    summary_path = (
        OUTDIR
        / "drgn_exact_proteocast_summary.json"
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
        "STAGE 41R SUMMARY"
    )
    print("=" * 116)

    print(
        "Exact-job proteins:",
        len(
            exact_proteins
        )
    )

    print(
        "Exact-job DRGN mutations:",
        len(
            exact_master
        )
    )

    print(
        "Mutation-level READY:",
        ready_mutations,
        "/",
        len(
            exact_master
        )
    )

    print(
        "Protein-level READY:",
        ready_proteins,
        "/",
        len(
            exact_proteins
        )
    )

    print(
        "Segmentation available:",
        segmentation_proteins,
        "/",
        len(
            exact_proteins
        )
    )

    print(
        "ResRSA available:",
        resrsa_proteins,
        "/",
        len(
            exact_proteins
        )
    )

    print(
        "Any PDB available:",
        pdb_proteins,
        "/",
        len(
            exact_proteins
        )
    )

    print()
    print(
        "Mutation status counts:"
    )

    for key, value in (
        mutation_status_counts.items()
    ):

        print(
            f"  {key:<34}: {value}"
        )

    print()
    print(
        "Saved summary:",
        summary_path
    )

    print("=" * 116)


if __name__ == "__main__":

    main()