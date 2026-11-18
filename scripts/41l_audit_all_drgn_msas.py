#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41L
Audit all D2Deep-compatible DRGN protein MSAs before expensive
ProtT5 feature generation.

Input
-----
data/interim/d2deep_feature_manifest/eligible_mutations.csv

Checks for every protein:
1. exactly one WT sequence
2. A3M exists
3. official msa_protocol() succeeds
4. filtered MSA L == WT length
5. filtered row-0 == WT
6. determine official batch size
7. determine official effective MSA N
8. estimate production cache size

No ProtT5 inference is performed.

Outputs
-------
data/interim/d2deep_feature_manifest/
    protein_msa_audit.csv
    protein_msa_audit_failed.csv
    protein_msa_audit_summary.json
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"

import json
import sys
from pathlib import Path

import pandas as pd


ELIGIBLE_FILE = Path(
    "data/interim/d2deep_feature_manifest/eligible_mutations.csv"
)

D2DEEP_DIR = Path(
    "data/raw/d2deep"
)

MSA_DIR = (
    D2DEEP_DIR
    / "all_msas"
)

REPRO_DIR = Path(
    "data/features/d2deep/reproduction"
)

OUTDIR = Path(
    "data/interim/d2deep_feature_manifest"
)


sys.path.insert(
    0,
    str(D2DEEP_DIR.resolve())
)

from D2Deep_functions import msa_protocol


def bytes_to_gb(x):
    return x / (1024 ** 3)


def get_row0(aln):

    row0 = "".join(
        str(x)
        for x in aln.matrix[0, :].tolist()
    )

    return (
        row0
        .replace("-", "")
        .replace(".", "")
    )


def audit_protein(
    uniprot,
    group,
):

    result = {
        "uniprot": uniprot,
        "mutation_rows": int(len(group)),
        "status": "FAIL",
        "error": None,
    }

    try:

        # --------------------------------------------------
        # WT
        # --------------------------------------------------

        wt_unique = (
            group["WT_sequence"]
            .dropna()
            .astype(str)
            .unique()
        )

        result[
            "unique_wt_sequences"
        ] = int(
            len(wt_unique)
        )

        if len(wt_unique) != 1:
            raise RuntimeError(
                f"unique WT sequences = "
                f"{len(wt_unique)}"
            )

        wt = wt_unique[0]

        protein_length = len(wt)

        result[
            "protein_length"
        ] = protein_length

        # --------------------------------------------------
        # MSA file
        # --------------------------------------------------

        msa_file = (
            MSA_DIR
            / f"{uniprot}.a3m"
        )

        result[
            "msa_file"
        ] = str(msa_file)

        result[
            "msa_exists"
        ] = msa_file.exists()

        if not msa_file.exists():

            raise FileNotFoundError(
                msa_file
            )

        # --------------------------------------------------
        # Official msa_protocol()
        # --------------------------------------------------

        aln = msa_protocol(
            str(msa_file)
        )

        result[
            "filtered_msa_n"
        ] = int(aln.N)

        result[
            "filtered_msa_l"
        ] = int(aln.L)

        result[
            "msa_length_match"
        ] = (
            int(aln.L)
            == protein_length
        )

        if aln.L != protein_length:

            raise RuntimeError(
                f"MSA L={aln.L}, "
                f"WT L={protein_length}"
            )

        if aln.N <= 0:

            raise RuntimeError(
                "Filtered MSA contains "
                "zero sequences."
            )

        # --------------------------------------------------
        # row0
        # --------------------------------------------------

        row0 = get_row0(
            aln
        )

        row0_exact = (
            row0 == wt
        )

        result[
            "row0_exact_wt"
        ] = row0_exact

        if not row0_exact:

            raise RuntimeError(
                "Filtered row-0 != WT"
            )

        # --------------------------------------------------
        # Official batching
        # --------------------------------------------------

        if protein_length < 501:

            batch_size = 15

        else:

            batch_size = 1

        effective_n = (
            aln.N
            // batch_size
        ) * batch_size

        omitted_tail = (
            aln.N
            - effective_n
        )

        n_batches = (
            effective_n
            // batch_size
        )

        result[
            "official_batch_size"
        ] = batch_size

        result[
            "effective_msa_n"
        ] = effective_n

        result[
            "omitted_tail"
        ] = omitted_tail

        result[
            "n_batches"
        ] = n_batches

        if effective_n <= 0:

            raise RuntimeError(
                "Official effective MSA N <= 0"
            )

        # --------------------------------------------------
        # Existing cache
        # --------------------------------------------------

        cache_file = (
            REPRO_DIR
            / uniprot
            / (
                f"{uniprot}"
                "_msa_maxpool20_fp32.npy"
            )
        )

        result[
            "cache_file"
        ] = str(cache_file)

        result[
            "cache_exists"
        ] = cache_file.exists()

        # --------------------------------------------------
        # Storage estimates
        #
        # float32 = 4 bytes
        # --------------------------------------------------

        full_1024_bytes = (
            effective_n
            * protein_length
            * 1024
            * 4
        )

        pooled_20_bytes = (
            effective_n
            * protein_length
            * 20
            * 4
        )

        result[
            "estimated_full1024_gb"
        ] = bytes_to_gb(
            full_1024_bytes
        )

        result[
            "estimated_pooled20_gb"
        ] = bytes_to_gb(
            pooled_20_bytes
        )

        result[
            "status"
        ] = "PASS"

    except Exception as e:

        result[
            "error"
        ] = (
            f"{type(e).__name__}: {e}"
        )

    return result


def main():

    print("=" * 104)
    print(
        "STAGE 41L — AUDIT ALL DRGN "
        "D2DEEP-COMPATIBLE MSAs"
    )
    print("=" * 104)

    if not ELIGIBLE_FILE.exists():

        raise FileNotFoundError(
            ELIGIBLE_FILE
        )

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(
        ELIGIBLE_FILE
    )

    print(
        "Eligible mutation rows:",
        len(df)
    )

    print(
        "Eligible proteins:",
        df["uniprot"].nunique()
    )

    results = []

    grouped = list(
        df.groupby(
            "uniprot",
            sort=True,
        )
    )

    total = len(
        grouped
    )

    for idx, (
        uniprot,
        group,
    ) in enumerate(
        grouped,
        start=1,
    ):

        print(
            f"[{idx:3d}/{total}] "
            f"{uniprot:10s} "
            f"mutations={len(group):4d}",
            end=" ... ",
            flush=True,
        )

        result = audit_protein(
            uniprot,
            group,
        )

        results.append(
            result
        )

        if (
            result[
                "status"
            ]
            == "PASS"
        ):

            print(
                "PASS | "
                f"L={result['protein_length']} | "
                f"N={result['filtered_msa_n']} | "
                f"effective="
                f"{result['effective_msa_n']} | "
                f"batch="
                f"{result['official_batch_size']}"
            )

        else:

            print(
                "FAIL |",
                result[
                    "error"
                ]
            )

    audit = pd.DataFrame(
        results
    )

    failed = audit[
        audit[
            "status"
        ].ne(
            "PASS"
        )
    ].copy()

    passed = audit[
        audit[
            "status"
        ].eq(
            "PASS"
        )
    ].copy()

    # ------------------------------------------------------
    # Mutation rows covered by PASS proteins
    # ------------------------------------------------------

    pass_proteins = set(
        passed[
            "uniprot"
        ].tolist()
    )

    covered_rows = int(
        df[
            "uniprot"
        ].isin(
            pass_proteins
        )
        .sum()
    )

    # ------------------------------------------------------
    # Summary
    # ------------------------------------------------------

    total_full_gb = float(
        passed[
            "estimated_full1024_gb"
        ].sum()
    )

    total_pooled_gb = float(
        passed[
            "estimated_pooled20_gb"
        ].sum()
    )

    summary = {
        "eligible_mutation_rows":
            int(len(df)),

        "eligible_proteins":
            int(total),

        "msa_audit_pass_proteins":
            int(len(passed)),

        "msa_audit_failed_proteins":
            int(len(failed)),

        "mutation_rows_covered_by_pass_proteins":
            covered_rows,

        "existing_pooled_cache_proteins":
            int(
                passed[
                    "cache_exists"
                ].sum()
            ),

        "remaining_proteins_to_generate":
            int(
                (
                    ~passed[
                        "cache_exists"
                    ]
                ).sum()
            ),

        "estimated_full1024_total_gb":
            total_full_gb,

        "estimated_pooled20_total_gb":
            total_pooled_gb,

        "storage_reduction_factor":
            (
                total_full_gb
                / total_pooled_gb
                if total_pooled_gb > 0
                else None
            ),

        "short_proteins_batch15":
            int(
                (
                    passed[
                        "official_batch_size"
                    ]
                    == 15
                ).sum()
            ),

        "long_proteins_batch1":
            int(
                (
                    passed[
                        "official_batch_size"
                    ]
                    == 1
                ).sum()
            ),

        "max_protein_length":
            (
                int(
                    passed[
                        "protein_length"
                    ].max()
                )
                if len(passed)
                else None
            ),

        "max_effective_msa_n":
            (
                int(
                    passed[
                        "effective_msa_n"
                    ].max()
                )
                if len(passed)
                else None
            ),
    }

    # ------------------------------------------------------
    # Save
    # ------------------------------------------------------

    audit_path = (
        OUTDIR
        / "protein_msa_audit.csv"
    )

    failed_path = (
        OUTDIR
        / "protein_msa_audit_failed.csv"
    )

    summary_path = (
        OUTDIR
        / "protein_msa_audit_summary.json"
    )

    audit.to_csv(
        audit_path,
        index=False,
    )

    failed.to_csv(
        failed_path,
        index=False,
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
    print("=" * 104)
    print(
        "STAGE 41L SUMMARY"
    )
    print("=" * 104)

    for key, value in (
        summary.items()
    ):

        print(
            f"{key:44s}: {value}"
        )

    print()
    print(
        "Saved:",
        audit_path
    )

    print(
        "Saved:",
        failed_path
    )

    print(
        "Saved:",
        summary_path
    )

    print()
    print("=" * 104)

    if len(failed) == 0:

        print(
            "STAGE 41L: ALL PROTEINS PASS"
        )

    else:

        print(
            f"STAGE 41L: "
            f"{len(failed)} PROTEINS REQUIRE REVIEW"
        )

    print("=" * 104)


if __name__ == "__main__":
    main()