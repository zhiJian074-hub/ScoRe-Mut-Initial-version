#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 16A QC: verify that Structure V2 and Regional Context are truly using
different source variables.

Checks:
- burial_weight vs gemme_segment_mean
- plddt vs plddt_segment_mean
- exact/allclose equality on overlapping finite rows
- Pearson correlation
- rank/Spearman-like correlation using pandas ranks
- missing/availability-mask overlap
- summary statistics and unique counts

This script does NOT modify any data.
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def pearson(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def rank_corr(x, y):
    xr = pd.Series(x).rank(method="average").to_numpy(dtype=float)
    yr = pd.Series(y).rank(method="average").to_numpy(dtype=float)
    return pearson(xr, yr)


def compare(df, a, b):
    xa = pd.to_numeric(df[a], errors="coerce").to_numpy(dtype=float)
    xb = pd.to_numeric(df[b], errors="coerce").to_numpy(dtype=float)

    finite = np.isfinite(xa) & np.isfinite(xb)
    aa = xa[finite]
    bb = xb[finite]

    print(f"\n[{a}  vs  {b}]")
    print(f"Overlapping finite rows:       {finite.sum()} / {len(df)}")
    print(f"Exact equal rows:              {np.sum(aa == bb)} / {len(aa)}")
    print(f"Allclose overall:              {np.allclose(aa, bb, rtol=1e-7, atol=1e-9)}")
    print(f"Mean absolute difference:      {np.mean(np.abs(aa - bb)):.8f}")
    print(f"Median absolute difference:    {np.median(np.abs(aa - bb)):.8f}")
    print(f"Pearson correlation:           {pearson(aa, bb):.6f}")
    print(f"Rank correlation:              {rank_corr(aa, bb):.6f}")
    print(f"{a} unique finite:".ljust(32), len(np.unique(aa)))
    print(f"{b} unique finite:".ljust(32), len(np.unique(bb)))
    print(f"{a} mean/std:".ljust(32), f"{np.mean(aa):.6f} / {np.std(aa):.6f}")
    print(f"{b} mean/std:".ljust(32), f"{np.mean(bb):.6f} / {np.std(bb):.6f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = ap.parse_args()

    pool_path = (
        args.project_root.resolve()
        / "data/processed/training/d2deep_training_pool_2200.csv"
    )

    if not pool_path.exists():
        raise FileNotFoundError(pool_path)

    df = pd.read_csv(pool_path)

    cols = [
        "burial_weight",
        "plddt",
        "gemme_segment_mean",
        "plddt_segment_mean",
    ]

    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    print("=" * 88)
    print("STEP 16A - STRUCTURE / REGION FEATURE INDEPENDENCE QC")
    print("=" * 88)
    print(f"Rows:                          {len(df)}")

    for c in cols:
        x = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(x)
        print(
            f"{c:<28} finite={finite.sum():4d}  "
            f"missing={len(df)-finite.sum():3d}  "
            f"unique={len(np.unique(x[finite])):4d}"
        )

    compare(df, "burial_weight", "gemme_segment_mean")
    compare(df, "plddt", "plddt_segment_mean")

    burial = pd.to_numeric(df["burial_weight"], errors="coerce").to_numpy(float)
    plddt = pd.to_numeric(df["plddt"], errors="coerce").to_numpy(float)
    region = pd.to_numeric(df["gemme_segment_mean"], errors="coerce").to_numpy(float)
    region_rel = pd.to_numeric(df["plddt_segment_mean"], errors="coerce").to_numpy(float)

    struct_mask = np.isfinite(burial) & np.isfinite(plddt)
    region_mask = np.isfinite(region) & np.isfinite(region_rel)

    print("\n[Availability masks]")
    print(f"Structure available:           {struct_mask.sum()} / {len(df)}")
    print(f"Region available:              {region_mask.sum()} / {len(df)}")
    print(f"Both available:                {(struct_mask & region_mask).sum()} / {len(df)}")
    print(f"Structure only:                {(struct_mask & ~region_mask).sum()}")
    print(f"Region only:                   {(~struct_mask & region_mask).sum()}")
    print(f"Neither:                       {(~struct_mask & ~region_mask).sum()}")
    print(f"Masks exactly identical:       {np.array_equal(struct_mask, region_mask)}")

    print("\n[QC interpretation]")
    print("- If biological-signal columns are not equal and correlation is not ~1,")
    print("  Structure V2 and Regional Context are genuinely different inputs.")
    print("- Identical availability masks alone are not a problem; they may arise")
    print("  because both features come from the same ProteoCast job coverage.")
    print("- If either pair is exactly/allclose equal, inspect the upstream merge/extraction.")


if __name__ == "__main__":
    main()
