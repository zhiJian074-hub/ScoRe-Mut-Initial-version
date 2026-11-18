#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 21c: Extract DRGN D2Deep epistatic vectors from official protein_landscape CSVs.

Key discovery from Step 21b
---------------------------
The landscape CSV files are HEADERLESS two-column files:
    column 0: mutation key, e.g. P04637_M1A
    column 1: Python-style list representing a mutation-specific positional vector

The vector length should match the source protein/isoform length. D2Deep pads this
positional vector with zeros on the RIGHT to 2200 dimensions before classification.

This script:
1) reads the Step-21b mapping audit;
2) streams only the landscape rows needed by eligible DRGN mutations;
3) parses and validates the positional vector;
4) rejects unsafe isoform/base mappings when vector length != DRGN WT length;
5) pads accepted vectors to exactly 2200D;
6) separates the mutation-clean external subset (no exact training-mutation overlap);
7) cross-checks overlapping training mutations against the previously imported official
   D2Deep training 2200D matrix. This is the most important representation sanity check.

It does NOT train/evaluate any model.

Run:
    python scripts/21c_extract_drgn_d2deep_features.py
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


MAX_LEN = 2200


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--drgn",
        type=Path,
        default=Path("data/processed/external/drgn/drgn_eligible_2200.csv"),
    )
    p.add_argument(
        "--mapping",
        type=Path,
        default=Path(
            "data/processed/external/drgn/landscape_inspection/"
            "drgn_landscape_mapping_audit.csv"
        ),
    )
    p.add_argument(
        "--landscapes",
        type=Path,
        default=Path("data/raw/d2deep/features/protein_landscapes"),
    )
    p.add_argument(
        "--train-index",
        type=Path,
        default=Path("data/features/d2deep/d2deep_official_feature_index.csv"),
    )
    p.add_argument(
        "--train-npz",
        type=Path,
        default=Path("data/features/d2deep/d2deep_official_2200.npz"),
    )
    p.add_argument(
        "--outdir",
        type=Path,
        default=Path("data/features/d2deep/external/drgn"),
    )
    return p.parse_args()


def base_accession(x: str) -> str:
    return re.sub(r"-\d+$", "", str(x).strip())


def relaxed_file_id(path: Path):
    """
    Accept small filename variations around the official pattern.
    Examples:
      log_probWT_MUT_P04637_2200AA_57_maxpool.csv
      log_probWT_MUT_XXX_2200AA_57maxpool.csv
    """
    name = path.name
    prefix = "log_probWT_MUT_"
    if not name.startswith(prefix) or not name.lower().endswith(".csv"):
        return None

    stem = name[:-4]
    rest = stem[len(prefix):]

    # Everything before "_2200AA" is treated as the protein/isoform id.
    marker = "_2200AA"
    idx = rest.find(marker)
    if idx <= 0:
        return None
    return rest[:idx]


def make_landscape_key(file_id: str, aa_orig: str, position: int, aa_targ: str) -> str:
    return f"{file_id}_{str(aa_orig).upper()}{int(position)}{str(aa_targ).upper()}"


def parse_vector(text: str) -> np.ndarray:
    obj = ast.literal_eval(text)
    if not isinstance(obj, (list, tuple)):
        raise ValueError(f"Vector cell is not a list/tuple: {type(obj)}")
    arr = np.asarray(obj, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D vector, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Vector contains NaN/Inf")
    return arr


def pad_to_2200(arr: np.ndarray) -> np.ndarray:
    if len(arr) > MAX_LEN:
        raise ValueError(f"Vector length {len(arr)} exceeds {MAX_LEN}")
    out = np.zeros(MAX_LEN, dtype=np.float32)
    out[: len(arr)] = arr
    return out


def find_npz_matrix(npz_path: Path):
    """
    Find a 2D matrix with second dimension == 2200.
    Returns (key, matrix).
    """
    z = np.load(npz_path, allow_pickle=False)
    candidates = []
    for k in z.files:
        a = z[k]
        if a.ndim == 2 and a.shape[1] == MAX_LEN:
            candidates.append((k, a))
    if len(candidates) != 1:
        desc = {k: tuple(z[k].shape) for k in z.files}
        raise RuntimeError(
            f"Expected exactly one (*,2200) matrix in {npz_path}; "
            f"found {len(candidates)}. Contents: {desc}"
        )
    return candidates[0]


def normalize_training_index(df: pd.DataFrame):
    df = df.copy()
    if "mutation_key" not in df.columns:
        required = ["uniprot", "AA_orig", "position", "AA_targ"]
        miss = [c for c in required if c not in df.columns]
        if miss:
            raise ValueError(
                f"Training feature index has no mutation_key and lacks columns {miss}"
            )
        df["mutation_key"] = (
            df["uniprot"].astype(str).str.strip()
            + "_"
            + df["AA_orig"].astype(str).str.upper()
            + pd.to_numeric(df["position"]).astype(int).astype(str)
            + df["AA_targ"].astype(str).str.upper()
        )
    else:
        df["mutation_key"] = df["mutation_key"].astype(str).str.strip()
    return df


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    for p in [args.drgn, args.mapping, args.landscapes]:
        if not p.exists():
            raise FileNotFoundError(p)

    drgn = pd.read_csv(args.drgn)
    mapping = pd.read_csv(args.mapping)

    if "drgn_row_id" not in drgn.columns or "drgn_row_id" not in mapping.columns:
        raise ValueError("Both DRGN and mapping audit must contain drgn_row_id")

    # Keep authoritative data columns from Step 21a; add only mapping-related fields.
    map_cols = [
        "drgn_row_id",
        "landscape_exact_match",
        "landscape_unique_base_match",
        "landscape_ambiguous_base_match",
        "resolved_landscape_file_id",
        "landscape_resolved",
    ]
    missing_map = [c for c in map_cols if c not in mapping.columns]
    if missing_map:
        raise ValueError(f"Mapping audit lacks columns: {missing_map}")

    # Avoid duplicate columns if script is rerun on enriched tables.
    for c in map_cols[1:]:
        if c in drgn.columns:
            drgn = drgn.drop(columns=c)

    df = drgn.merge(mapping[map_cols], on="drgn_row_id", how="left", validate="one_to_one")

    # Normalize types.
    df["uniprot"] = df["uniprot"].astype(str).str.strip()
    df["AA_orig"] = df["AA_orig"].astype(str).str.upper()
    df["AA_targ"] = df["AA_targ"].astype(str).str.upper()
    df["position"] = pd.to_numeric(df["position"]).astype(int)
    df["wt_length"] = df["WT_sequence"].astype(str).str.len()

    if "mutation_key" not in df.columns:
        df["mutation_key"] = (
            df["uniprot"]
            + "_"
            + df["AA_orig"]
            + df["position"].astype(str)
            + df["AA_targ"]
        )

    # Build a relaxed local index across ALL CSVs, including filenames Step21b regex missed.
    landscape_paths = sorted([p for p in args.landscapes.glob("*.csv") if p.is_file()])
    fid_to_paths = defaultdict(list)
    unparsable_files = []

    for p in landscape_paths:
        fid = relaxed_file_id(p)
        if fid is None:
            unparsable_files.append(p.name)
        else:
            fid_to_paths[fid].append(p)

    duplicate_file_ids = {k: [str(x) for x in v] for k, v in fid_to_paths.items() if len(v) > 1}

    # Prepare target keys by resolved file id.
    target_rows_by_fid = defaultdict(list)

    for idx, row in df.iterrows():
        fid = str(row.get("resolved_landscape_file_id", "")).strip()
        if not fid or fid.lower() == "nan":
            continue
        target_rows_by_fid[fid].append(idx)

    # Result bookkeeping.
    df["landscape_file_found"] = False
    df["landscape_mutation_row_found"] = False
    df["raw_vector_length"] = np.nan
    df["vector_length_matches_drgn_wt"] = False
    df["feature_status"] = "unresolved_landscape"
    df["resolved_landscape_path"] = ""

    extracted = {}

    print("=" * 110)
    print("STEP 21c — EXTRACT DRGN D2DEEP 2200D FEATURES")
    print("=" * 110)
    print(f"Eligible DRGN rows:               {len(df)}")
    print(f"Landscape CSV files on disk:      {len(landscape_paths)}")
    print(f"Relaxed parsed file IDs:          {len(fid_to_paths)}")
    print(f"Unparsable files:                 {len(unparsable_files)}")
    print(f"Duplicate landscape file IDs:     {len(duplicate_file_ids)}")
    print(f"Resolved IDs requested by DRGN:   {len(target_rows_by_fid)}")
    print("-" * 110)

    # Process each needed landscape file once.
    for n, (fid, row_indices) in enumerate(sorted(target_rows_by_fid.items()), start=1):
        paths = fid_to_paths.get(fid, [])

        if len(paths) != 1:
            status = "landscape_file_missing" if len(paths) == 0 else "duplicate_landscape_files"
            for idx in row_indices:
                df.at[idx, "feature_status"] = status
            print(
                f"[{n:3d}/{len(target_rows_by_fid):3d}] {fid:16s} "
                f"targets={len(row_indices):4d}  {status}"
            )
            continue

        path = paths[0]
        for idx in row_indices:
            df.at[idx, "landscape_file_found"] = True
            df.at[idx, "resolved_landscape_path"] = str(path)

        # Map exact landscape mutation key -> DRGN dataframe indices.
        wanted = defaultdict(list)
        for idx in row_indices:
            r = df.loc[idx]
            key = make_landscape_key(fid, r["AA_orig"], r["position"], r["AA_targ"])
            wanted[key].append(idx)

        found_keys = set()

        # Critical: files are headerless. csv.reader reads the first row as DATA.
        with open(path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            for raw in reader:
                if len(raw) < 2:
                    continue
                key = raw[0].strip()
                if key not in wanted:
                    continue

                # Rejoin defensive case if malformed CSV produces >2 columns.
                vec_text = raw[1] if len(raw) == 2 else ",".join(raw[1:])

                try:
                    arr = parse_vector(vec_text)
                except Exception as e:
                    for idx in wanted[key]:
                        df.at[idx, "feature_status"] = f"vector_parse_error:{type(e).__name__}"
                    found_keys.add(key)
                    continue

                for idx in wanted[key]:
                    found_keys.add(key)
                    df.at[idx, "landscape_mutation_row_found"] = True
                    df.at[idx, "raw_vector_length"] = len(arr)

                    expected_len = int(df.at[idx, "wt_length"])
                    len_ok = len(arr) == expected_len
                    df.at[idx, "vector_length_matches_drgn_wt"] = bool(len_ok)

                    if not len_ok:
                        # Important for base-accession / isoform fallback safety.
                        df.at[idx, "feature_status"] = (
                            f"length_mismatch:landscape={len(arr)},drgn={expected_len}"
                        )
                        continue

                    try:
                        vec2200 = pad_to_2200(arr)
                    except Exception as e:
                        df.at[idx, "feature_status"] = f"pad_error:{type(e).__name__}"
                        continue

                    extracted[int(df.at[idx, "drgn_row_id"])] = vec2200
                    df.at[idx, "feature_status"] = "ok"

        # Not-found mutation rows.
        for key, indices in wanted.items():
            if key not in found_keys:
                for idx in indices:
                    if df.at[idx, "feature_status"] not in {
                        "duplicate_landscape_files",
                        "landscape_file_missing",
                    }:
                        df.at[idx, "feature_status"] = "mutation_not_found_in_landscape"

        ok_count = sum(df.at[i, "feature_status"] == "ok" for i in row_indices)
        print(
            f"[{n:3d}/{len(target_rows_by_fid):3d}] {fid:16s} "
            f"targets={len(row_indices):4d}  extracted={ok_count:4d}"
        )

    # Build accepted feature matrix in deterministic DRGN-row order.
    ok_df = df.loc[df["feature_status"].eq("ok")].copy()
    ok_df = ok_df.sort_values("drgn_row_id").reset_index(drop=True)

    if len(ok_df):
        X_all = np.stack([extracted[int(x)] for x in ok_df["drgn_row_id"]]).astype(np.float32)
    else:
        X_all = np.empty((0, MAX_LEN), dtype=np.float32)

    # Mutation-clean subset.
    if "overlap_train_mutation" not in ok_df.columns:
        raise ValueError(
            "Expected overlap_train_mutation from Step21a in drgn_eligible_2200.csv"
        )

    clean_mask = ~ok_df["overlap_train_mutation"].astype(bool)
    clean_df = ok_df.loc[clean_mask].copy().reset_index(drop=True)
    X_clean = X_all[clean_mask.to_numpy()]

    # Save features and row-aligned indices.
    np.savez_compressed(args.outdir / "drgn_landscape_covered_all_2200.npz", X=X_all)
    ok_df.to_csv(args.outdir / "drgn_landscape_covered_all_index.csv", index=False)

    np.savez_compressed(args.outdir / "drgn_landscape_covered_clean_2200.npz", X=X_clean)
    clean_df.to_csv(args.outdir / "drgn_landscape_covered_clean_index.csv", index=False)

    df.to_csv(args.outdir / "drgn_feature_extraction_audit.csv", index=False)

    # ------------------------------------------------------------------
    # Strong validation: compare exact-overlap mutations against the
    # previously imported official D2Deep training feature matrix.
    # ------------------------------------------------------------------
    crosscheck = {
        "performed": False,
        "n_shared_rows": 0,
        "n_exact_or_close": 0,
        "max_abs_diff_overall": None,
        "mean_abs_diff_overall": None,
        "training_npz_key": None,
    }

    cross_rows = []

    if args.train_index.exists() and args.train_npz.exists() and len(ok_df):
        train_index = normalize_training_index(pd.read_csv(args.train_index))
        npz_key, X_train = find_npz_matrix(args.train_npz)

        if len(train_index) != X_train.shape[0]:
            raise RuntimeError(
                f"Training index rows ({len(train_index)}) != training feature rows ({X_train.shape[0]})"
            )

        # A mutation may occur multiple times in training; vectors should be identical.
        train_key_to_rows = defaultdict(list)
        for i, k in enumerate(train_index["mutation_key"].astype(str)):
            train_key_to_rows[k].append(i)

        diffs = []
        matches = 0

        for i, r in ok_df.iterrows():
            key = str(r["mutation_key"])
            tr_rows = train_key_to_rows.get(key, [])
            if not tr_rows:
                continue

            x = X_all[i]

            # Compare against every training occurrence; take minimum max-abs diff.
            candidates = []
            for tr_i in tr_rows:
                y = np.asarray(X_train[tr_i], dtype=np.float32)
                d = np.abs(x - y)
                candidates.append(
                    (tr_i, float(d.max()), float(d.mean()))
                )

            tr_i, maxd, meand = min(candidates, key=lambda z: z[1])
            close = bool(np.allclose(x, np.asarray(X_train[tr_i], dtype=np.float32),
                                      rtol=1e-6, atol=1e-6))
            if close:
                matches += 1
            diffs.append((maxd, meand))

            cross_rows.append(
                {
                    "mutation_key": key,
                    "drgn_row_id": int(r["drgn_row_id"]),
                    "training_feature_row": int(tr_i),
                    "training_duplicate_count": len(tr_rows),
                    "max_abs_diff": maxd,
                    "mean_abs_diff": meand,
                    "allclose_1e-6": close,
                }
            )

        if diffs:
            crosscheck = {
                "performed": True,
                "n_shared_rows": len(diffs),
                "n_exact_or_close": int(matches),
                "fraction_exact_or_close": float(matches / len(diffs)),
                "max_abs_diff_overall": float(max(x[0] for x in diffs)),
                "mean_abs_diff_overall": float(np.mean([x[1] for x in diffs])),
                "training_npz_key": npz_key,
            }

    pd.DataFrame(cross_rows).to_csv(
        args.outdir / "landscape_vs_training_feature_crosscheck.csv", index=False
    )

    status_counts = {
        str(k): int(v) for k, v in df["feature_status"].value_counts(dropna=False).items()
    }

    summary = {
        "eligible_drgn_rows": int(len(df)),
        "successful_feature_rows": int(len(ok_df)),
        "successful_unique_uniprot": int(ok_df["uniprot"].nunique()) if len(ok_df) else 0,
        "successful_label_counts": (
            {str(k): int(v) for k, v in ok_df["label"].value_counts().sort_index().items()}
            if len(ok_df) else {}
        ),
        "successful_mutation_clean_rows": int(len(clean_df)),
        "successful_mutation_clean_unique_uniprot": (
            int(clean_df["uniprot"].nunique()) if len(clean_df) else 0
        ),
        "successful_mutation_clean_label_counts": (
            {str(k): int(v) for k, v in clean_df["label"].value_counts().sort_index().items()}
            if len(clean_df) else {}
        ),
        "feature_status_counts": status_counts,
        "landscape_files_total": len(landscape_paths),
        "relaxed_parsed_file_ids": len(fid_to_paths),
        "unparsable_files": unparsable_files,
        "duplicate_file_ids": duplicate_file_ids,
        "training_feature_crosscheck": crosscheck,
    }

    with open(args.outdir / "drgn_d2deep_feature_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("-" * 110)
    print("EXTRACTION SUMMARY")
    print("-" * 110)
    print(f"Successful 2200D rows:            {len(ok_df)}/{len(df)}")
    print(f"Successful unique UniProt:        {ok_df['uniprot'].nunique() if len(ok_df) else 0}")
    print(
        f"Covered labels:                   "
        f"{dict(ok_df['label'].value_counts().sort_index()) if len(ok_df) else {}}"
    )
    print(f"Mutation-clean covered rows:      {len(clean_df)}")
    print(
        f"Clean covered labels:             "
        f"{dict(clean_df['label'].value_counts().sort_index()) if len(clean_df) else {}}"
    )
    print(f"Status counts:                    {status_counts}")
    print("-" * 110)
    print("OFFICIAL TRAINING-FEATURE CROSS-CHECK")
    print("-" * 110)

    if crosscheck["performed"]:
        print(f"Shared DRGN/training rows checked: {crosscheck['n_shared_rows']}")
        print(f"allclose (1e-6):                   {crosscheck['n_exact_or_close']}")
        print(f"fraction allclose:                 {crosscheck['fraction_exact_or_close']:.6f}")
        print(f"max abs diff overall:              {crosscheck['max_abs_diff_overall']:.9g}")
        print(f"mean abs diff overall:             {crosscheck['mean_abs_diff_overall']:.9g}")
        print(f"Training NPZ key:                  {crosscheck['training_npz_key']}")
    else:
        print("Cross-check not performed (training index/NPZ unavailable or no shared extracted rows).")

    print("-" * 110)
    print(f"Outputs: {args.outdir}")
    print("")
    print("STOP CONDITION:")
    print("Before external inference, the training-feature cross-check should be ~100% allclose.")
    print("If it is not, do NOT evaluate the model yet; inspect vector construction/order first.")
    print("=" * 110)


if __name__ == "__main__":
    main()
