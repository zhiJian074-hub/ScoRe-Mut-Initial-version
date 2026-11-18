#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41H
Preflight audit for the second D2Deep reproduction protein:

    P25445

Goals
-----
1. Confirm training WT sequence.
2. Confirm known mutations.
3. Confirm official A3M exists.
4. Run official msa_protocol().
5. Verify filtered row-0 equals training WT.
6. Determine official batch size and effective MSA N.

No ProtT5 inference is performed in this step.
"""

import os
import sys
from pathlib import Path

import pandas as pd


# Keep Windows/MKL behavior stable.
os.environ["OMP_NUM_THREADS"] = "1"


UNIPROT = "P25445"

POOL = Path(
    "data/processed/training/d2deep_training_pool_2200.csv"
)

D2DEEP_DIR = Path(
    "data/raw/d2deep"
)

MSA_FILE = (
    D2DEEP_DIR
    / "all_msas"
    / f"{UNIPROT}.a3m"
)


sys.path.insert(
    0,
    str(D2DEEP_DIR.resolve())
)

from D2Deep_functions import msa_protocol


def main():

    print("=" * 90)
    print(
        "STAGE 41H — P25445 D2DEEP REPRODUCTION PREFLIGHT"
    )
    print("=" * 90)

    # ----------------------------------------------------------
    # 1. Training data
    # ----------------------------------------------------------

    df = pd.read_csv(
        POOL
    )

    sub = df[
        df["uniprot"].eq(
            UNIPROT
        )
    ].copy()

    print("\n[1/5] TRAINING DATA")

    print(
        "Training rows:",
        len(sub)
    )

    print(
        "Unique WT sequences:",
        sub["WT_sequence"].nunique()
    )

    if len(sub) == 0:
        raise RuntimeError(
            f"{UNIPROT} not found in training pool."
        )

    if sub["WT_sequence"].nunique() != 1:
        raise RuntimeError(
            "Multiple WT sequences detected."
        )

    wt = str(
        sub.iloc[0][
            "WT_sequence"
        ]
    )

    print(
        "WT length:",
        len(wt)
    )

    print("\nKnown mutations:")

    print(
        sub[
            [
                "AA_orig",
                "position",
                "AA_targ",
                "label",
            ]
        ]
        .sort_values(
            "position"
        )
        .to_string(
            index=False
        )
    )

    # Validate mutation coordinates.
    coord_ok = True

    for _, r in sub.iterrows():

        pos = int(
            r["position"]
        )

        expected = str(
            r["AA_orig"]
        )

        actual = wt[
            pos - 1
        ]

        if actual != expected:

            coord_ok = False

            print(
                f"Coordinate ERROR: "
                f"{expected}{pos}{r['AA_targ']} "
                f"but WT[{pos}]={actual}"
            )

    print(
        "\nMutation coordinate QC:",
        coord_ok
    )

    # ----------------------------------------------------------
    # 2. MSA exists
    # ----------------------------------------------------------

    print("\n[2/5] MSA FILE")

    print(
        "MSA path:",
        MSA_FILE
    )

    print(
        "MSA exists:",
        MSA_FILE.exists()
    )

    if not MSA_FILE.exists():
        raise FileNotFoundError(
            MSA_FILE
        )

    print(
        "MSA size MB:",
        round(
            MSA_FILE.stat().st_size
            / 1024
            / 1024,
            2,
        )
    )

    # ----------------------------------------------------------
    # 3. Official preprocessing
    # ----------------------------------------------------------

    print(
        "\n[3/5] OFFICIAL msa_protocol()"
    )

    aln = msa_protocol(
        str(MSA_FILE)
    )

    print(
        "Filtered MSA N:",
        aln.N
    )

    print(
        "Filtered MSA L:",
        aln.L
    )

    # ----------------------------------------------------------
    # 4. Row-0 WT check
    # ----------------------------------------------------------

    print(
        "\n[4/5] FILTERED ROW-0 CHECK"
    )

    row0 = "".join(
        str(x)
        for x in
        aln.matrix[0].tolist()
    )

    row0_ungapped = (
        row0
        .replace("-", "")
        .replace(".", "")
    )

    print(
        "Row-0 aligned length:",
        len(row0)
    )

    print(
        "Row-0 ungapped length:",
        len(row0_ungapped)
    )

    print(
        "Training WT length:",
        len(wt)
    )

    print(
        "Row-0 exact WT match:",
        row0_ungapped == wt
    )

    print(
        "\nRow-0 first 30:"
    )

    print(
        row0_ungapped[:30]
    )

    print(
        "WT first 30:"
    )

    print(
        wt[:30]
    )

    # ----------------------------------------------------------
    # 5. Official batching
    # ----------------------------------------------------------

    print(
        "\n[5/5] OFFICIAL BATCHING"
    )

    if aln.L < 501:
        batch_size = 15
    else:
        batch_size = 1

    effective_n = (
        aln.N
        // batch_size
    ) * batch_size

    omitted = (
        aln.N
        - effective_n
    )

    print(
        "Official batch size:",
        batch_size
    )

    print(
        "Filtered MSA N:",
        aln.N
    )

    print(
        "Official effective N:",
        effective_n
    )

    print(
        "Official omitted tail:",
        omitted
    )

    passed = (
        coord_ok
        and aln.L == len(wt)
        and row0_ungapped == wt
        and effective_n > 0
    )

    print()
    print("=" * 90)

    print(
        "STAGE 41H PREFLIGHT PASS:",
        passed
    )

    print("=" * 90)


if __name__ == "__main__":
    main()