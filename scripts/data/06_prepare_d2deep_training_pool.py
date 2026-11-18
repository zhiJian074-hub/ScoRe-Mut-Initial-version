#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 4A (revised): Build the D2Deep model-eligible training pool.

Important distinction
---------------------
`Balanced_training_set.csv` / `d2deep_plus_master.csv` is the curated source pool.
The published D2Deep architecture uses ProtT5 and a maximum sequence length of
2200 amino acids. The paper reports that after removing sequences >2200 aa,
the final training set contains:

    6608 mutations
    3652 benign (label 0)
    2956 deleterious (label 1)
    1012 genes

This script keeps the full 7510-row master unchanged and creates a separate
training-eligible subset for baseline reproduction.

Input
-----
data/processed/master/d2deep_plus_master.csv

Outputs
-------
data/processed/training/
├── d2deep_training_pool_2200.csv
├── d2deep_excluded_over2200.csv
└── d2deep_training_pool_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PAPER_EXPECTED = {
    "rows": 6608,
    "label_0": 3652,
    "label_1": 2956,
    "unique_canonical": 1012,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root; default assumes scripts/data/06_prepare_d2deep_training_pool.py",
    )
    args = ap.parse_args()
    root = args.project_root.resolve()

    master_csv = root / "data/processed/master/d2deep_plus_master.csv"
    if not master_csv.exists():
        raise FileNotFoundError(master_csv)

    out_dir = root / "data/processed/training"
    out_dir.mkdir(parents=True, exist_ok=True)

    eligible_csv = out_dir / "d2deep_training_pool_2200.csv"
    excluded_csv = out_dir / "d2deep_excluded_over2200.csv"
    summary_json = out_dir / "d2deep_training_pool_summary.json"

    df = pd.read_csv(master_csv)

    required = [
        "d2deep_row_id",
        "WT_sequence",
        "mut_sequence",
        "label",
        "uniprot",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Master table missing required columns: {missing}")

    print("=" * 80)
    print("STEP 4A - PREPARE D2DEEP TRAINING-ELIGIBLE POOL (<=2200 AA)")
    print("=" * 80)
    print(f"Master rows: {len(df)}")
    print()

    work = df.copy()
    work["WT_length"] = work["WT_sequence"].astype(str).str.len()
    work["MUT_length"] = work["mut_sequence"].astype(str).str.len()

    # Missense substitutions should preserve length, but audit explicitly.
    work["sequence_length_equal"] = (
        work["WT_length"] == work["MUT_length"]
    )

    # Published D2Deep constraint.
    work["d2deep_length_eligible"] = (
        (work["WT_length"] <= 2200)
        & (work["MUT_length"] <= 2200)
    )

    eligible = work[work["d2deep_length_eligible"]].copy()
    excluded = work[~work["d2deep_length_eligible"]].copy()

    eligible.to_csv(eligible_csv, index=False)
    excluded.to_csv(excluded_csv, index=False)

    label_counts = (
        eligible["label"]
        .value_counts(dropna=False)
        .sort_index()
        .to_dict()
    )

    unique_canonical = None
    if "uni_canonical" in eligible.columns:
        unique_canonical = int(
            eligible["uni_canonical"].dropna().astype(str).nunique()
        )

    summary = {
        "source_master_rows": int(len(work)),
        "eligible_rows": int(len(eligible)),
        "excluded_over2200_rows": int(len(excluded)),
        "sequence_length_mismatch_rows": int(
            (~work["sequence_length_equal"]).sum()
        ),
        "eligible_label_counts": {
            str(k): int(v) for k, v in label_counts.items()
        },
        "eligible_unique_uniprot": int(
            eligible["uniprot"].nunique()
        ),
        "eligible_unique_canonical": unique_canonical,
        "max_eligible_WT_length": int(
            eligible["WT_length"].max()
        ) if len(eligible) else None,
        "min_excluded_WT_length": int(
            excluded["WT_length"].min()
        ) if len(excluded) else None,
        "paper_expected": PAPER_EXPECTED,
        "outputs": {
            "eligible_csv": str(eligible_csv),
            "excluded_csv": str(excluded_csv),
        },
    }

    summary_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("[Length filtering]")
    print(f"Eligible <=2200:                 {len(eligible)}")
    print(f"Excluded >2200:                 {len(excluded)}")
    print(
        f"WT/MUT length mismatches:        "
        f"{int((~work['sequence_length_equal']).sum())}"
    )
    print()

    print("[Eligible training pool]")
    print(
        f"label 0 (benign):                "
        f"{int(label_counts.get(0, 0))}"
    )
    print(
        f"label 1 (deleterious):           "
        f"{int(label_counts.get(1, 0))}"
    )
    print(
        f"Unique raw UniProt IDs:          "
        f"{eligible['uniprot'].nunique()}"
    )
    if unique_canonical is not None:
        print(
            f"Unique canonical IDs / genes:    "
            f"{unique_canonical}"
        )

    print()
    print("[Published D2Deep check]")
    checks = {
        "rows": len(eligible) == PAPER_EXPECTED["rows"],
        "label_0": int(label_counts.get(0, 0)) == PAPER_EXPECTED["label_0"],
        "label_1": int(label_counts.get(1, 0)) == PAPER_EXPECTED["label_1"],
        "unique_canonical": (
            unique_canonical == PAPER_EXPECTED["unique_canonical"]
            if unique_canonical is not None else False
        ),
    }

    for k, ok in checks.items():
        print(f"{k:20s}: {'MATCH' if ok else 'DIFFERENT'}")

    print()
    print("[OUTPUT]")
    print(eligible_csv)
    print(excluded_csv)
    print(summary_json)

    if all(checks.values()):
        print()
        print("[OK] The <=2200 subset exactly matches the published D2Deep training-set counts.")
        print("Next: audit duplicate/conflicting labels on THIS 6608-row training pool.")
    else:
        print()
        print("[WARNING] Counts differ from the published training-set description.")
        print("Review the summary before continuing.")


if __name__ == "__main__":
    main()
