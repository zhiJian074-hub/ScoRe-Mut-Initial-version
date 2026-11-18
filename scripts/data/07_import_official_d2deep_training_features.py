#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 07 (final): Import the official D2Deep TRAINING feature file and align it
exactly to the 6608-row D2Deep training pool.

Expected layout
---------------
data/raw/d2deep/features/
├── training/
│   └── log_probWT_MUT_Tier1_2_3_common_balanced+-2_2200AA_57maxpool.csv
└── protein_landscapes/
    └── log_probWT_MUT_<UniProt>_2200AA_57_maxpool.csv ...

Input metadata
--------------
data/processed/training/d2deep_training_pool_2200.csv

Official training-feature CSV format
------------------------------------
mutation_key, "[variable-length epistatic vector]", label

Example:
A0A087X235_P115A,"[...]",1

Outputs
-------
data/features/d2deep/
├── d2deep_official_2200.npz
├── d2deep_official_feature_index.csv
└── d2deep_official_feature_summary.json

NPZ arrays
----------
X       float32 [6608, 2200]
y       int64   [6608]
row_ids int64   [6608]

Alignment strategy
------------------
The official file contains duplicate mutations and conflicting labels.
Therefore alignment is NOT performed by mutation key alone.

We align by:
    (mutation_key, label, occurrence_index)

where occurrence_index is the order within each duplicated
(mutation_key, label) group. Before writing the final NPZ, the script requires
the full multiset of (mutation_key, label) pairs to match exactly between the
official feature file and d2deep_training_pool_2200.csv.

No rows are dropped or relabelled.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


MAX_LEN = 2200
OFFICIAL_FILENAME = (
    "log_probWT_MUT_Tier1_2_3_common_balanced+-2_2200AA_57maxpool.csv"
)


def norm_id(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def build_feature_key(row: pd.Series) -> str:
    return (
        f"{norm_id(row['uniprot'])}_"
        f"{str(row['AA_orig']).strip().upper()}"
        f"{int(row['position'])}"
        f"{str(row['AA_targ']).strip().upper()}"
    )


def parse_vector(text: str) -> np.ndarray:
    obj = ast.literal_eval(text)
    if not isinstance(obj, (list, tuple)):
        raise ValueError("Feature field is not a Python list/tuple.")
    arr = np.asarray(obj, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D vector, got {arr.shape}")
    return arr


def vector_hash(arr: np.ndarray) -> str:
    # Hash float32 bytes so duplicated mutation rows can be checked without
    # keeping all vectors in memory.
    return hashlib.sha256(
        np.asarray(arr, dtype=np.float32).tobytes()
    ).hexdigest()


def pair_to_text(pair):
    return f"{pair[0]}|label={pair[1]}"


def main():
    ap = argparse.ArgumentParser(
        description="Import official D2Deep 6608-row training features."
    )
    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help=(
            "Project root; default assumes "
            "scripts/data/07_import_official_d2deep_training_features.py"
        ),
    )
    ap.add_argument(
        "--official-feature-file",
        type=Path,
        default=None,
        help=(
            "Optional explicit path to the official training feature CSV. "
            "Default: data/raw/d2deep/features/training/"
            + OFFICIAL_FILENAME
        ),
    )
    args = ap.parse_args()

    root = args.project_root.resolve()

    training_pool_csv = (
        root / "data/processed/training/d2deep_training_pool_2200.csv"
    )

    official_csv = (
        args.official_feature_file.resolve()
        if args.official_feature_file is not None
        else root
        / "data/raw/d2deep/features/training"
        / OFFICIAL_FILENAME
    )

    out_dir = root / "data/features/d2deep"
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_path = out_dir / "d2deep_official_2200.npz"
    index_csv = out_dir / "d2deep_official_feature_index.csv"
    summary_json = out_dir / "d2deep_official_feature_summary.json"

    if not training_pool_csv.exists():
        raise FileNotFoundError(training_pool_csv)

    if not official_csv.exists():
        raise FileNotFoundError(
            f"{official_csv}\n"
            "Place the official 6608-row D2Deep training feature CSV under "
            "data/raw/d2deep/features/training/."
        )

    pool = pd.read_csv(training_pool_csv).reset_index(drop=True)

    required = [
        "d2deep_row_id",
        "uniprot",
        "WT_sequence",
        "AA_orig",
        "position",
        "AA_targ",
        "label",
    ]
    missing = [c for c in required if c not in pool.columns]
    if missing:
        raise ValueError(
            f"Training pool missing required columns: {missing}"
        )

    pool["feature_key"] = pool.apply(build_feature_key, axis=1)
    pool["label"] = pd.to_numeric(
        pool["label"], errors="raise"
    ).astype(int)
    pool["WT_length"] = pool["WT_sequence"].astype(str).str.len()

    if len(pool) != 6608:
        raise ValueError(
            f"Expected the published 6608-row training pool, got {len(pool)}."
        )

    if (pool["WT_length"] > MAX_LEN).any():
        raise ValueError(
            "Training pool contains sequence(s) longer than 2200 aa."
        )

    # ---------------------------------------------------------------
    # Build exact expected multiplicities.
    # ---------------------------------------------------------------
    target_rows = defaultdict(list)
    expected_pair_counts = Counter()
    expected_key_labels = defaultdict(set)

    for i, row in pool.iterrows():
        pair = (row["feature_key"], int(row["label"]))
        target_rows[pair].append(i)
        expected_pair_counts[pair] += 1
        expected_key_labels[row["feature_key"]].add(int(row["label"]))

    # ---------------------------------------------------------------
    # Prepare matrices.
    # ---------------------------------------------------------------
    n = len(pool)
    X = np.zeros((n, MAX_LEN), dtype=np.float32)
    y = pool["label"].to_numpy(dtype=np.int64)
    row_ids = pd.to_numeric(
        pool["d2deep_row_id"], errors="raise"
    ).to_numpy(dtype=np.int64)

    assigned = np.zeros(n, dtype=bool)

    # Official-file audits.
    official_pair_counts = Counter()
    official_key_counts = Counter()
    official_key_labels = defaultdict(set)
    pair_seen = Counter()

    first_hash_by_key = {}
    duplicate_vector_mismatch_keys = set()

    records = []
    malformed_rows = []
    extra_occurrences = []

    print("=" * 84)
    print("STEP 07 - IMPORT OFFICIAL D2DEEP TRAINING FEATURES")
    print("=" * 84)
    print(f"Training pool:                 {training_pool_csv}")
    print(f"Official feature file:         {official_csv}")
    print(f"Training rows expected:        {n}")
    print()

    official_rows = 0

    with official_csv.open(
        "r",
        encoding="utf-8",
        errors="replace",
        newline="",
    ) as f:
        reader = csv.reader(f)

        for official_row_index, csv_row in enumerate(reader):
            official_rows += 1

            if len(csv_row) != 3:
                malformed_rows.append(
                    {
                        "official_row_index": official_row_index,
                        "field_count": len(csv_row),
                        "reason": "expected exactly 3 CSV fields",
                    }
                )
                continue

            key = csv_row[0].strip()

            try:
                label = int(str(csv_row[2]).strip())
            except Exception:
                malformed_rows.append(
                    {
                        "official_row_index": official_row_index,
                        "feature_key": key,
                        "reason": f"invalid label: {csv_row[2]!r}",
                    }
                )
                continue

            pair = (key, label)
            occurrence = pair_seen[pair]
            pair_seen[pair] += 1

            official_pair_counts[pair] += 1
            official_key_counts[key] += 1
            official_key_labels[key].add(label)

            try:
                vec = parse_vector(csv_row[1])
            except Exception as exc:
                malformed_rows.append(
                    {
                        "official_row_index": official_row_index,
                        "feature_key": key,
                        "label": label,
                        "reason": f"vector parse error: {exc}",
                    }
                )
                continue

            # Same biological mutation should have exactly the same official
            # epistatic vector even when duplicated with different labels.
            h = vector_hash(vec)
            if key not in first_hash_by_key:
                first_hash_by_key[key] = h
            elif first_hash_by_key[key] != h:
                duplicate_vector_mismatch_keys.add(key)

            if pair not in target_rows or occurrence >= len(
                target_rows[pair]
            ):
                extra_occurrences.append(
                    {
                        "official_row_index": official_row_index,
                        "feature_key": key,
                        "label": label,
                        "occurrence_index": occurrence,
                    }
                )
                continue

            target_i = target_rows[pair][occurrence]
            target = pool.iloc[target_i]

            vector_length = int(len(vec))
            wt_length = int(target["WT_length"])

            vector_length_matches_wt = (
                vector_length == wt_length
            )
            vector_within_2200 = vector_length <= MAX_LEN
            vector_finite = bool(np.isfinite(vec).all())

            qc_pass = bool(
                vector_length_matches_wt
                and vector_within_2200
                and vector_finite
            )

            if qc_pass:
                X[target_i, :vector_length] = vec
                assigned[target_i] = True

            records.append(
                {
                    "training_row_index": int(target_i),
                    "d2deep_row_id": int(target["d2deep_row_id"]),
                    "official_row_index": int(official_row_index),
                    "feature_key": key,
                    "label": int(label),
                    "occurrence_index": int(occurrence),
                    "uniprot": norm_id(target["uniprot"]),
                    "AA_orig": str(target["AA_orig"]).strip().upper(),
                    "position": int(target["position"]),
                    "AA_targ": str(target["AA_targ"]).strip().upper(),
                    "WT_length": wt_length,
                    "vector_length": vector_length,
                    "vector_length_matches_WT": vector_length_matches_wt,
                    "vector_within_2200": vector_within_2200,
                    "vector_finite": vector_finite,
                    "feature_qc_pass": qc_pass,
                }
            )

            if official_rows % 500 == 0:
                print(
                    f"[INFO] official rows processed: "
                    f"{official_rows}"
                )

    # ---------------------------------------------------------------
    # Multiset equality: the strongest row-identity check available.
    # ---------------------------------------------------------------
    pair_count_match = (
        official_pair_counts == expected_pair_counts
    )

    missing_pair_counts = []
    for pair, expected_n in expected_pair_counts.items():
        got = official_pair_counts.get(pair, 0)
        if got != expected_n:
            missing_pair_counts.append(
                {
                    "pair": pair_to_text(pair),
                    "expected": int(expected_n),
                    "official": int(got),
                    "difference": int(got - expected_n),
                }
            )

    extra_pairs = []
    for pair, got in official_pair_counts.items():
        expected_n = expected_pair_counts.get(pair, 0)
        if got != expected_n and pair not in expected_pair_counts:
            extra_pairs.append(
                {
                    "pair": pair_to_text(pair),
                    "expected": 0,
                    "official": int(got),
                }
            )

    index_df = pd.DataFrame(records)

    # Sort index to match the training matrix row order.
    if not index_df.empty:
        index_df = index_df.sort_values(
            "training_row_index"
        ).reset_index(drop=True)

    index_df.to_csv(index_csv, index=False)

    # ---------------------------------------------------------------
    # Duplicate/conflict audit directly on the official feature file.
    # ---------------------------------------------------------------
    duplicate_keys = [
        k for k, c in official_key_counts.items()
        if c > 1
    ]
    conflicting_keys = [
        k for k, labels in official_key_labels.items()
        if len(labels) > 1
    ]
    same_label_duplicate_keys = [
        k for k in duplicate_keys
        if len(official_key_labels[k]) == 1
    ]

    feature_qc_rows = (
        int(index_df["feature_qc_pass"].sum())
        if len(index_df)
        else 0
    )

    all_pass = bool(
        official_rows == n
        and pair_count_match
        and len(malformed_rows) == 0
        and len(extra_occurrences) == 0
        and len(duplicate_vector_mismatch_keys) == 0
        and len(index_df) == n
        and feature_qc_rows == n
        and bool(assigned.all())
    )

    # Only publish final NPZ after every invariant passes.
    if all_pass:
        np.savez_compressed(
            npz_path,
            X=X,
            y=y,
            row_ids=row_ids,
        )
        npz_written = True
    else:
        npz_written = False
        if npz_path.exists():
            npz_path.unlink()

    summary = {
        "training_pool_rows": int(n),
        "official_feature_rows": int(official_rows),
        "label_counts": {
            str(k): int(v)
            for k, v in Counter(y.tolist()).items()
        },
        "unique_mutation_keys": int(
            len(official_key_counts)
        ),
        "duplicate_mutation_groups": int(
            len(duplicate_keys)
        ),
        "same_label_duplicate_groups": int(
            len(same_label_duplicate_keys)
        ),
        "conflicting_label_groups": int(
            len(conflicting_keys)
        ),
        "duplicate_vector_mismatch_keys": int(
            len(duplicate_vector_mismatch_keys)
        ),
        "pair_multiset_exact_match": bool(
            pair_count_match
        ),
        "malformed_rows": int(len(malformed_rows)),
        "extra_occurrences": int(
            len(extra_occurrences)
        ),
        "aligned_rows": int(len(index_df)),
        "feature_qc_pass_rows": int(
            feature_qc_rows
        ),
        "all_training_rows_assigned": bool(
            assigned.all()
        ),
        "npz_written": bool(npz_written),
        "npz_shape": (
            [int(X.shape[0]), int(X.shape[1])]
            if npz_written
            else None
        ),
        "diagnostics": {
            "pair_count_mismatches_preview": (
                missing_pair_counts[:20]
            ),
            "extra_pairs_preview": extra_pairs[:20],
            "malformed_rows_preview": malformed_rows[:20],
            "extra_occurrences_preview": (
                extra_occurrences[:20]
            ),
            "duplicate_vector_mismatch_keys_preview": sorted(
                duplicate_vector_mismatch_keys
            )[:20],
        },
        "outputs": {
            "npz": (
                str(npz_path)
                if npz_written
                else None
            ),
            "index_csv": str(index_csv),
        },
    }

    summary_json.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 84)
    print("RESULT")
    print("=" * 84)
    print(
        f"Official feature rows:          "
        f"{official_rows} / {n}"
    )
    print(
        f"Unique mutation keys:           "
        f"{len(official_key_counts)}"
    )
    print(
        f"Pair multiset exact match:      "
        f"{pair_count_match}"
    )
    print(
        f"Aligned rows:                   "
        f"{len(index_df)} / {n}"
    )
    print(
        f"Vector / WT length QC pass:     "
        f"{feature_qc_rows} / {n}"
    )
    print(
        f"All training rows assigned:     "
        f"{bool(assigned.all())}"
    )
    print()
    print("[Official duplicate audit]")
    print(
        f"Duplicate mutation groups:      "
        f"{len(duplicate_keys)}"
    )
    print(
        f"Same-label duplicate groups:    "
        f"{len(same_label_duplicate_keys)}"
    )
    print(
        f"Conflicting-label groups:       "
        f"{len(conflicting_keys)}"
    )
    print(
        f"Duplicate vector mismatches:    "
        f"{len(duplicate_vector_mismatch_keys)}"
    )
    print()

    if npz_written:
        print(
            f"[OK] Official D2Deep matrix:     "
            f"{X.shape[0]} x {X.shape[1]}"
        )
        print(npz_path)
        print()
        print(
            "Next: Step 08 - create train/validation split "
            "protocols using the exact same 6608 rows."
        )
    else:
        print("[STOP] NPZ was NOT written.")
        print(
            "Review d2deep_official_feature_summary.json "
            "before proceeding."
        )

    print()
    print("[OUTPUT]")
    print(index_csv)
    print(summary_json)


if __name__ == "__main__":
    main()
