#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 21c2: Diagnose why DRGN protein-landscape vectors do not always match
the official D2Deep training feature matrix for identical mutations.

This is a READ-ONLY diagnostic. It does NOT train or evaluate a model.

It answers:
1) Are mismatches concentrated in base/isoform fallback mappings?
2) Do mismatched mutations use the exact same WT sequence as the training row?
3) Are differences localized near the mutated residue (position +/- 2)?
4) Are mismatches concentrated in a few proteins?
5) How many coordinates differ and by how much?

Run from project root:
    python scripts/21c2_diagnose_drgn_feature_mismatch.py
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


MAX_LEN = 2200
ATOL = 1e-6


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--drgn-index",
        type=Path,
        default=Path(
            "data/features/d2deep/external/drgn/"
            "drgn_landscape_covered_all_index.csv"
        ),
    )
    p.add_argument(
        "--drgn-npz",
        type=Path,
        default=Path(
            "data/features/d2deep/external/drgn/"
            "drgn_landscape_covered_all_2200.npz"
        ),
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
        "--train-pool",
        type=Path,
        default=Path("data/processed/training/d2deep_training_pool_2200.csv"),
    )
    p.add_argument(
        "--outdir",
        type=Path,
        default=Path(
            "data/features/d2deep/external/drgn/feature_mismatch_diagnosis"
        ),
    )
    return p.parse_args()


def load_2200_matrix(path: Path):
    z = np.load(path, allow_pickle=False)
    candidates = [(k, z[k]) for k in z.files if z[k].ndim == 2 and z[k].shape[1] == MAX_LEN]
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one (*,{MAX_LEN}) matrix in {path}; "
            f"found {[ (k, a.shape) for k, a in candidates ]}"
        )
    return candidates[0]


def ensure_mutation_key(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "mutation_key" in df.columns:
        df["mutation_key"] = df["mutation_key"].astype(str).str.strip()
        return df

    req = ["uniprot", "AA_orig", "position", "AA_targ"]
    miss = [c for c in req if c not in df.columns]
    if miss:
        raise ValueError(f"Cannot build mutation_key; missing: {miss}")

    df["uniprot"] = df["uniprot"].astype(str).str.strip()
    df["AA_orig"] = df["AA_orig"].astype(str).str.upper()
    df["AA_targ"] = df["AA_targ"].astype(str).str.upper()
    df["position"] = pd.to_numeric(df["position"]).astype(int)
    df["mutation_key"] = (
        df["uniprot"] + "_" + df["AA_orig"]
        + df["position"].astype(str) + df["AA_targ"]
    )
    return df


def normalize_bool_value(x):
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    s = str(x).strip().lower()
    return s in {"1", "true", "t", "yes", "y"}


def hamming_if_same_length(a: str, b: str):
    if not isinstance(a, str) or not isinstance(b, str):
        return np.nan
    if len(a) != len(b):
        return np.nan
    return int(sum(x != y for x, y in zip(a, b)))


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    for p in [args.drgn_index, args.drgn_npz, args.train_index, args.train_npz]:
        if not p.exists():
            raise FileNotFoundError(p)

    drgn_idx = ensure_mutation_key(pd.read_csv(args.drgn_index))
    train_idx = ensure_mutation_key(pd.read_csv(args.train_index))

    drgn_key, Xd = load_2200_matrix(args.drgn_npz)
    train_key, Xt = load_2200_matrix(args.train_npz)

    if len(drgn_idx) != Xd.shape[0]:
        raise RuntimeError(
            f"DRGN index rows {len(drgn_idx)} != matrix rows {Xd.shape[0]}"
        )
    if len(train_idx) != Xt.shape[0]:
        raise RuntimeError(
            f"Train index rows {len(train_idx)} != matrix rows {Xt.shape[0]}"
        )

    # Optional training-pool sequence lookup.
    train_seq_by_key = defaultdict(list)
    if args.train_pool.exists():
        pool = ensure_mutation_key(pd.read_csv(args.train_pool))
        if "WT_sequence" in pool.columns:
            for r in pool.itertuples(index=False):
                train_seq_by_key[str(r.mutation_key)].append(str(r.WT_sequence))

    train_rows_by_key = defaultdict(list)
    for i, k in enumerate(train_idx["mutation_key"].astype(str)):
        train_rows_by_key[k].append(i)

    records = []

    for di, r in drgn_idx.iterrows():
        key = str(r["mutation_key"])
        trows = train_rows_by_key.get(key, [])
        if not trows:
            continue

        x = np.asarray(Xd[di], dtype=np.float64)

        # Choose closest duplicate training row.
        candidates = []
        for ti in trows:
            y = np.asarray(Xt[ti], dtype=np.float64)
            d = np.abs(x - y)
            candidates.append((ti, float(d.max()), float(d.mean())))
        ti, _, _ = min(candidates, key=lambda z: z[1])

        y = np.asarray(Xt[ti], dtype=np.float64)
        delta = x - y
        ad = np.abs(delta)
        diff_mask = ad > ATOL
        diff_pos = np.flatnonzero(diff_mask) + 1  # 1-based residue/feature coordinate

        pos = int(r["position"]) if "position" in r else np.nan

        if len(diff_pos):
            distances = np.abs(diff_pos - pos)
            all_within_0 = bool(np.all(distances <= 0))
            all_within_1 = bool(np.all(distances <= 1))
            all_within_2 = bool(np.all(distances <= 2))
            fraction_within_2 = float(np.mean(distances <= 2))
            maxdiff_idx = int(np.argmax(ad)) + 1
        else:
            all_within_0 = all_within_1 = all_within_2 = True
            fraction_within_2 = 1.0
            maxdiff_idx = np.nan

        exact_map = normalize_bool_value(
            r.get("landscape_exact_match", False)
        )
        base_map = normalize_bool_value(
            r.get("landscape_unique_base_match", False)
        )
        if exact_map:
            mapping_type = "exact_accession"
        elif base_map:
            mapping_type = "base_isoform_fallback"
        else:
            mapping_type = "other"

        drgn_seq = str(r.get("WT_sequence", ""))
        training_seqs = train_seq_by_key.get(key, [])
        if training_seqs:
            seq_equal_any = any(drgn_seq == s for s in training_seqs)
            same_len_any = any(len(drgn_seq) == len(s) for s in training_seqs)
            min_hamming = np.nan
            same_len_seqs = [s for s in training_seqs if len(s) == len(drgn_seq)]
            if same_len_seqs:
                min_hamming = min(hamming_if_same_length(drgn_seq, s) for s in same_len_seqs)
        else:
            seq_equal_any = np.nan
            same_len_any = np.nan
            min_hamming = np.nan

        nonzero_len = int(r.get("raw_vector_length", len(drgn_seq)))

        # Correlation only across biologically occupied coordinates.
        L = min(nonzero_len, MAX_LEN)
        if L > 1 and np.std(x[:L]) > 0 and np.std(y[:L]) > 0:
            corr = float(np.corrcoef(x[:L], y[:L])[0, 1])
        else:
            corr = np.nan

        records.append(
            {
                "mutation_key": key,
                "uniprot": str(r.get("uniprot", "")),
                "position": pos,
                "label": r.get("label", np.nan),
                "mapping_type": mapping_type,
                "resolved_landscape_file_id": str(
                    r.get("resolved_landscape_file_id", "")
                ),
                "raw_vector_length": nonzero_len,
                "training_duplicate_count": len(trows),
                "allclose_1e-6": bool(np.allclose(x, y, rtol=1e-6, atol=1e-6)),
                "n_diff_gt_1e-6": int(diff_mask.sum()),
                "n_diff_gt_1e-5": int((ad > 1e-5).sum()),
                "n_diff_gt_1e-4": int((ad > 1e-4).sum()),
                "n_diff_gt_1e-3": int((ad > 1e-3).sum()),
                "n_diff_gt_1e-2": int((ad > 1e-2).sum()),
                "max_abs_diff": float(ad.max()),
                "mean_abs_diff": float(ad.mean()),
                "max_diff_coordinate_1based": maxdiff_idx,
                "all_diff_at_mutation_position": all_within_0,
                "all_diff_within_mutation_plusminus1": all_within_1,
                "all_diff_within_mutation_plusminus2": all_within_2,
                "fraction_diff_within_plusminus2": fraction_within_2,
                "pearson_within_raw_length": corr,
                "drgn_vs_training_wt_sequence_equal": seq_equal_any,
                "drgn_vs_training_wt_same_length": same_len_any,
                "min_hamming_same_length_training_seq": min_hamming,
                "diff_positions_1based": "|".join(map(str, diff_pos[:100])),
            }
        )

    detail = pd.DataFrame(records)
    detail.to_csv(args.outdir / "shared_mutation_feature_diagnostics.csv", index=False)

    if detail.empty:
        raise RuntimeError("No shared DRGN/training mutations found.")

    mismatch = detail.loc[~detail["allclose_1e-6"]].copy()
    match = detail.loc[detail["allclose_1e-6"]].copy()

    # Summary by mapping type.
    by_mapping = (
        detail.groupby("mapping_type", dropna=False)
        .agg(
            n=("mutation_key", "size"),
            n_allclose=("allclose_1e-6", "sum"),
            median_n_diff=("n_diff_gt_1e-6", "median"),
            median_max_abs_diff=("max_abs_diff", "median"),
            median_mean_abs_diff=("mean_abs_diff", "median"),
        )
        .reset_index()
    )
    by_mapping["fraction_allclose"] = by_mapping["n_allclose"] / by_mapping["n"]
    by_mapping.to_csv(args.outdir / "summary_by_mapping_type.csv", index=False)

    # Summary by protein.
    by_protein = (
        detail.groupby("uniprot", dropna=False)
        .agg(
            n=("mutation_key", "size"),
            n_allclose=("allclose_1e-6", "sum"),
            median_n_diff=("n_diff_gt_1e-6", "median"),
            max_abs_diff=("max_abs_diff", "max"),
            median_corr=("pearson_within_raw_length", "median"),
        )
        .reset_index()
    )
    by_protein["fraction_allclose"] = by_protein["n_allclose"] / by_protein["n"]
    by_protein = by_protein.sort_values(
        ["fraction_allclose", "n"], ascending=[True, False]
    )
    by_protein.to_csv(args.outdir / "summary_by_protein.csv", index=False)

    # Sequence-equality summary if available.
    seq_col = detail["drgn_vs_training_wt_sequence_equal"]
    seq_available = seq_col.notna().any()
    if seq_available:
        seq_summary = (
            detail.groupby("drgn_vs_training_wt_sequence_equal", dropna=False)
            .agg(
                n=("mutation_key", "size"),
                n_allclose=("allclose_1e-6", "sum"),
                median_n_diff=("n_diff_gt_1e-6", "median"),
                median_max_abs_diff=("max_abs_diff", "median"),
            )
            .reset_index()
        )
        seq_summary["fraction_allclose"] = seq_summary["n_allclose"] / seq_summary["n"]
        seq_summary.to_csv(args.outdir / "summary_by_wt_sequence_equality.csv", index=False)

    # Compact summary.
    summary = {
        "shared_mutations_checked": int(len(detail)),
        "allclose_count": int(detail["allclose_1e-6"].sum()),
        "allclose_fraction": float(detail["allclose_1e-6"].mean()),
        "mismatch_count": int(len(mismatch)),
        "mismatch_all_diff_at_mutation_position": int(
            mismatch["all_diff_at_mutation_position"].sum()
        ),
        "mismatch_all_diff_within_plusminus1": int(
            mismatch["all_diff_within_mutation_plusminus1"].sum()
        ),
        "mismatch_all_diff_within_plusminus2": int(
            mismatch["all_diff_within_mutation_plusminus2"].sum()
        ),
        "mismatch_median_n_diff_gt_1e6": (
            float(mismatch["n_diff_gt_1e-6"].median()) if len(mismatch) else 0
        ),
        "mismatch_median_max_abs_diff": (
            float(mismatch["max_abs_diff"].median()) if len(mismatch) else 0
        ),
        "mismatch_median_pearson": (
            float(mismatch["pearson_within_raw_length"].median()) if len(mismatch) else None
        ),
        "sequence_comparison_available": bool(seq_available),
        "drgn_npz_key": drgn_key,
        "train_npz_key": train_key,
    }

    with open(args.outdir / "diagnostic_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 108)
    print("STEP 21c2 — DRGN / TRAINING FEATURE MISMATCH DIAGNOSIS")
    print("=" * 108)
    print(f"Shared mutations checked:               {len(detail)}")
    print(f"Allclose (1e-6):                        {int(detail['allclose_1e-6'].sum())}")
    print(f"Fraction allclose:                      {detail['allclose_1e-6'].mean():.6f}")
    print(f"Mismatched mutations:                   {len(mismatch)}")
    print("-" * 108)

    print("BY MAPPING TYPE")
    print(by_mapping.to_string(index=False))
    print("-" * 108)

    if len(mismatch):
        print("MISMATCH LOCALIZATION")
        print(
            f"All differing coords only at mutation position: "
            f"{int(mismatch['all_diff_at_mutation_position'].sum())}/{len(mismatch)}"
        )
        print(
            f"All differing coords within mutation ±1:       "
            f"{int(mismatch['all_diff_within_mutation_plusminus1'].sum())}/{len(mismatch)}"
        )
        print(
            f"All differing coords within mutation ±2:       "
            f"{int(mismatch['all_diff_within_mutation_plusminus2'].sum())}/{len(mismatch)}"
        )
        print(
            f"Median # coords differing >1e-6:               "
            f"{mismatch['n_diff_gt_1e-6'].median():.1f}"
        )
        print(
            f"Median max abs diff:                           "
            f"{mismatch['max_abs_diff'].median():.9g}"
        )
        print(
            f"Median Pearson corr within raw length:         "
            f"{mismatch['pearson_within_raw_length'].median():.9f}"
        )
        print("-" * 108)

    if seq_available:
        print("BY WT-SEQUENCE EQUALITY")
        seq_summary = pd.read_csv(args.outdir / "summary_by_wt_sequence_equality.csv")
        print(seq_summary.to_string(index=False))
        print("-" * 108)

    print("TOP PROTEINS WITH MISMATCHES")
    problem_proteins = by_protein.loc[by_protein["fraction_allclose"] < 1].head(20)
    print(problem_proteins.to_string(index=False))
    print("-" * 108)
    print(f"Outputs: {args.outdir}")
    print("")
    print("Please paste:")
    print("  1) BY MAPPING TYPE")
    print("  2) MISMATCH LOCALIZATION")
    print("  3) BY WT-SEQUENCE EQUALITY (if shown)")
    print("  4) TOP PROTEINS WITH MISMATCHES")
    print("=" * 108)


if __name__ == "__main__":
    main()
