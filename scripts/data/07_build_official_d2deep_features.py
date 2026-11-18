#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 07: Build the official D2Deep training feature matrix from the raw
per-protein epistatic feature files.

Expected project layout
-----------------------
data/
├── raw/
│   └── d2deep/
│       ├── Balanced_training_set.csv
│       └── features/
│           ├── <protein feature csv files...>
│           └── ...
├── processed/
│   └── training/
│       └── d2deep_training_pool_2200.csv
└── features/
    └── d2deep/

Input training pool
-------------------
data/processed/training/d2deep_training_pool_2200.csv

Raw feature library
-------------------
data/raw/d2deep/features/

The raw D2Deep feature files are expected to contain rows similar to:
    Q15116_M1A,"[v1, v2, ..., vL]"

where the feature vector length L should equal the WT protein length.

Outputs
-------
data/features/d2deep/
├── d2deep_official_2200.npz
├── d2deep_feature_index.csv
├── d2deep_missing_features.csv
└── d2deep_feature_summary.json

NPZ arrays
----------
X       : float32, shape [6608, 2200]
y       : int64,   shape [6608]
row_ids : int64,   shape [6608]

Important
---------
- Uses the original D2Deep `uniprot` + mutation coordinate as the lookup key.
- Does NOT silently map to `uni_canonical`.
- Duplicate training rows reuse the same official feature vector.
- No row is silently dropped.
- The final NPZ is written only when every training row has a valid feature.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


MAX_LEN = 2200


def normalize_id(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def build_feature_key(row: pd.Series) -> str:
    uid = normalize_id(row["uniprot"])
    aa0 = str(row["AA_orig"]).strip().upper()
    pos = int(row["position"])
    aa1 = str(row["AA_targ"]).strip().upper()
    return f"{uid}_{aa0}{pos}{aa1}"


def parse_vector(text: str) -> np.ndarray:
    """
    Parse a Python-list-like CSV field safely.
    """
    value = ast.literal_eval(text)
    if not isinstance(value, (list, tuple)):
        raise ValueError("Feature field is not a list/tuple.")
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D feature vector, got shape {arr.shape}.")
    return arr


def iter_feature_files(features_dir: Path) -> List[Path]:
    """
    Scan recursively. CSV is the known official format.
    """
    files = sorted(features_dir.rglob("*.csv"))
    return [p for p in files if p.is_file()]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build official D2Deep 2200-D feature matrix."
    )
    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root; default assumes scripts/data/07_build_official_d2deep_features.py",
    )
    args = ap.parse_args()
    root = args.project_root.resolve()

    training_csv = (
        root / "data/processed/training/d2deep_training_pool_2200.csv"
    )
    features_dir = root / "data/raw/d2deep/features"

    out_dir = root / "data/features/d2deep"
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_path = out_dir / "d2deep_official_2200.npz"
    index_csv = out_dir / "d2deep_feature_index.csv"
    missing_csv = out_dir / "d2deep_missing_features.csv"
    summary_json = out_dir / "d2deep_feature_summary.json"

    if not training_csv.exists():
        raise FileNotFoundError(training_csv)
    if not features_dir.exists():
        raise FileNotFoundError(
            f"{features_dir}\n"
            "Create data/raw/d2deep/features/ and extract the official "
            "D2Deep feature CSV files into it."
        )

    df = pd.read_csv(training_csv)

    required = [
        "d2deep_row_id",
        "uniprot",
        "WT_sequence",
        "AA_orig",
        "position",
        "AA_targ",
        "label",
    ]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Training pool missing required columns: {missing_cols}"
        )

    # Preserve current training-pool row order.
    df = df.reset_index(drop=True).copy()
    df["feature_key"] = df.apply(build_feature_key, axis=1)
    df["WT_length_check"] = df["WT_sequence"].astype(str).str.len()

    if (df["WT_length_check"] > MAX_LEN).any():
        raise ValueError(
            "Training pool still contains WT sequences >2200 aa."
        )

    # A single official feature can legitimately map to multiple duplicate
    # training rows, so lookup is unique-feature-key -> row indices.
    key_to_rows: Dict[str, List[int]] = {}
    for i, key in enumerate(df["feature_key"]):
        key_to_rows.setdefault(key, []).append(i)

    needed_keys = set(key_to_rows)

    feature_files = iter_feature_files(features_dir)
    if not feature_files:
        raise FileNotFoundError(
            f"No CSV files found recursively under {features_dir}"
        )

    print("=" * 82)
    print("STEP 07 - BUILD OFFICIAL D2DEEP FEATURES")
    print("=" * 82)
    print(f"Training rows:                 {len(df)}")
    print(f"Unique required feature keys:  {len(needed_keys)}")
    print(f"Raw feature CSV files found:   {len(feature_files)}")
    print(f"Feature directory:             {features_dir}")
    print()

    # Store only the vectors needed by the 6608 training rows.
    found: Dict[str, Tuple[np.ndarray, str]] = {}
    duplicate_identical_hits = 0
    duplicate_conflicting_hits = 0
    parse_errors = []

    remaining = set(needed_keys)

    for file_idx, path in enumerate(feature_files, start=1):
        if not remaining:
            break

        rel_path = str(path.relative_to(features_dir))

        try:
            with path.open(
                "r",
                encoding="utf-8",
                errors="replace",
                newline="",
            ) as f:
                reader = csv.reader(f)

                for line_no, row in enumerate(reader, start=1):
                    if len(row) < 2:
                        continue

                    key = row[0].strip()

                    # Ignore header-like rows or mutations not needed for
                    # this 6608-row training pool.
                    if key not in needed_keys:
                        continue

                    try:
                        vec = parse_vector(row[1])
                    except Exception as exc:
                        parse_errors.append(
                            {
                                "feature_key": key,
                                "source_file": rel_path,
                                "line_no": line_no,
                                "error": str(exc),
                            }
                        )
                        continue

                    if key in found:
                        old_vec, old_file = found[key]
                        if (
                            old_vec.shape == vec.shape
                            and np.allclose(
                                old_vec,
                                vec,
                                rtol=1e-6,
                                atol=1e-7,
                                equal_nan=True,
                            )
                        ):
                            duplicate_identical_hits += 1
                        else:
                            duplicate_conflicting_hits += 1
                            raise ValueError(
                                "Conflicting official D2Deep vectors found "
                                f"for {key}:\n"
                                f"  first: {old_file}\n"
                                f"  next : {rel_path}"
                            )
                    else:
                        found[key] = (vec, rel_path)
                        remaining.discard(key)

        except UnicodeDecodeError as exc:
            parse_errors.append(
                {
                    "feature_key": "",
                    "source_file": rel_path,
                    "line_no": "",
                    "error": f"Unicode error: {exc}",
                }
            )

        if (
            file_idx == 1
            or file_idx % 25 == 0
            or not remaining
        ):
            print(
                f"[INFO] files {file_idx}/{len(feature_files)} | "
                f"found unique keys {len(found)}/{len(needed_keys)} | "
                f"remaining {len(remaining)}"
            )

    # --------------------------------------------------------------
    # Build per-row audit/index table.
    # --------------------------------------------------------------
    records = []
    all_rows_valid = True

    X = np.zeros((len(df), MAX_LEN), dtype=np.float32)
    y = pd.to_numeric(df["label"], errors="raise").astype(np.int64).to_numpy()
    row_ids = pd.to_numeric(
        df["d2deep_row_id"], errors="raise"
    ).astype(np.int64).to_numpy()

    for i, row in df.iterrows():
        key = row["feature_key"]
        wt_len = int(row["WT_length_check"])

        rec = {
            "training_row_index": int(i),
            "d2deep_row_id": int(row["d2deep_row_id"]),
            "uniprot": normalize_id(row["uniprot"]),
            "AA_orig": str(row["AA_orig"]).strip().upper(),
            "position": int(row["position"]),
            "AA_targ": str(row["AA_targ"]).strip().upper(),
            "label": int(row["label"]),
            "feature_key": key,
            "feature_found": False,
            "vector_length": np.nan,
            "WT_length": wt_len,
            "vector_length_matches_WT": False,
            "vector_within_2200": False,
            "source_file": "",
            "feature_qc_pass": False,
        }

        if key in found:
            vec, source_file = found[key]
            vec_len = int(len(vec))

            rec["feature_found"] = True
            rec["vector_length"] = vec_len
            rec["vector_length_matches_WT"] = vec_len == wt_len
            rec["vector_within_2200"] = vec_len <= MAX_LEN
            rec["source_file"] = source_file
            rec["feature_qc_pass"] = bool(
                rec["vector_length_matches_WT"]
                and rec["vector_within_2200"]
                and np.isfinite(vec).all()
            )

            if rec["feature_qc_pass"]:
                X[i, :vec_len] = vec
            else:
                all_rows_valid = False
        else:
            all_rows_valid = False

        records.append(rec)

    index_df = pd.DataFrame(records)
    index_df.to_csv(index_csv, index=False)

    missing_df = index_df[
        ~index_df["feature_qc_pass"]
    ].copy()
    missing_df.to_csv(missing_csv, index=False)

    if parse_errors:
        parse_error_csv = out_dir / "d2deep_feature_parse_errors.csv"
        pd.DataFrame(parse_errors).to_csv(
            parse_error_csv,
            index=False,
        )
    else:
        parse_error_csv = None

    # --------------------------------------------------------------
    # Only publish final NPZ if every row is valid.
    # --------------------------------------------------------------
    if all_rows_valid and len(missing_df) == 0:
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
        "training_rows": int(len(df)),
        "unique_required_feature_keys": int(len(needed_keys)),
        "raw_feature_csv_files": int(len(feature_files)),
        "unique_feature_keys_found": int(len(found)),
        "unique_feature_keys_missing": int(
            len(needed_keys) - len(found)
        ),
        "rows_feature_found": int(
            index_df["feature_found"].sum()
        ),
        "rows_feature_qc_pass": int(
            index_df["feature_qc_pass"].sum()
        ),
        "rows_feature_qc_fail": int(
            (~index_df["feature_qc_pass"]).sum()
        ),
        "vector_length_match_rows": int(
            index_df["vector_length_matches_WT"].sum()
        ),
        "duplicate_identical_feature_hits": int(
            duplicate_identical_hits
        ),
        "duplicate_conflicting_feature_hits": int(
            duplicate_conflicting_hits
        ),
        "parse_error_count": int(len(parse_errors)),
        "npz_written": bool(npz_written),
        "npz_shape": (
            [int(X.shape[0]), int(X.shape[1])]
            if npz_written
            else None
        ),
        "outputs": {
            "npz": str(npz_path) if npz_written else None,
            "index_csv": str(index_csv),
            "missing_csv": str(missing_csv),
            "parse_error_csv": (
                str(parse_error_csv)
                if parse_error_csv is not None
                else None
            ),
        },
    }

    summary_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print()
    print("=" * 82)
    print("RESULT")
    print("=" * 82)
    print(f"Training rows:                  {len(df)}")
    print(
        f"Unique feature keys found:      "
        f"{len(found)} / {len(needed_keys)}"
    )
    print(
        f"Rows with feature found:        "
        f"{int(index_df['feature_found'].sum())} / {len(df)}"
    )
    print(
        f"Vector length = WT length:      "
        f"{int(index_df['vector_length_matches_WT'].sum())} / {len(df)}"
    )
    print(
        f"FEATURE QC PASS:                "
        f"{int(index_df['feature_qc_pass'].sum())} / {len(df)}"
    )
    print(
        f"Duplicate identical hits:       "
        f"{duplicate_identical_hits}"
    )
    print(
        f"Parse errors:                   "
        f"{len(parse_errors)}"
    )
    print()

    if npz_written:
        print(
            f"[OK] Official D2Deep matrix:     "
            f"{X.shape[0]} x {X.shape[1]}"
        )
        print(npz_path)
    else:
        print("[STOP] Final NPZ was NOT written.")
        print(
            "Review missing/QC-failed rows before continuing "
            "to train/validation splitting."
        )

    print()
    print("[OUTPUT]")
    print(index_csv)
    print(missing_csv)
    print(summary_json)

    if npz_written:
        print()
        print("Next: Step 08 - define leakage-safe train/validation splits.")


if __name__ == "__main__":
    main()
