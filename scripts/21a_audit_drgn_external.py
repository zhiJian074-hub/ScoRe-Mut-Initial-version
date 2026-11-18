#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step E01 / 21a: Audit DRGN external test set and inspect downloaded D2Deep protein landscapes.

Purpose
-------
1) Reproduce the D2Deep length eligibility rule (WT sequence length <= 2200 aa).
2) Build a stable mutation_key.
3) Audit exact mutation overlap against the prepared 6608-row D2Deep training pool.
4) Export:
   - eligible DRGN set
   - mutation-clean DRGN set
   - overlap rows
   - audit summary
5) Inspect the local protein_landscapes directory WITHOUT assuming its internal file format.

This script does NOT:
- train a model
- generate D2Deep 2200D mutation features
- fit any scaler
- touch ProteoCast

Run from project root:
python scripts/21a_audit_drgn_external.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd


REQUIRED_MUTATION_COLS = [
    "uniprot",
    "WT_sequence",
    "AA_orig",
    "position",
    "AA_targ",
    "label",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--drgn",
        type=Path,
        default=Path("data/raw/d2deep/DRGN_testset.csv"),
        help="Raw DRGN_testset.csv",
    )
    p.add_argument(
        "--train",
        type=Path,
        default=Path("data/processed/training/d2deep_training_pool_2200.csv"),
        help="Prepared 6608-row D2Deep training pool",
    )
    p.add_argument(
        "--landscapes",
        type=Path,
        default=Path("data/raw/d2deep/features/protein_landscapes"),
        help="Downloaded official D2Deep protein_landscapes directory",
    )
    p.add_argument(
        "--outdir",
        type=Path,
        default=Path("data/processed/external/drgn"),
        help="Output directory",
    )
    return p.parse_args()


def require_columns(df: pd.DataFrame, cols, name: str):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def normalize_mutation_table(df: pd.DataFrame, name: str) -> pd.DataFrame:
    df = df.copy()

    require_columns(df, ["uniprot", "AA_orig", "position", "AA_targ"], name)

    df["uniprot"] = df["uniprot"].astype(str).str.strip()
    df["AA_orig"] = df["AA_orig"].astype(str).str.strip().str.upper()
    df["AA_targ"] = df["AA_targ"].astype(str).str.strip().str.upper()

    pos_num = pd.to_numeric(df["position"], errors="coerce")
    if pos_num.isna().any():
        bad = df.loc[pos_num.isna(), ["uniprot", "AA_orig", "position", "AA_targ"]].head(10)
        raise ValueError(
            f"{name}: non-numeric positions found. Examples:\n{bad.to_string(index=False)}"
        )

    df["position"] = pos_num.astype(int)

    df["mutation_key"] = (
        df["uniprot"]
        + "_"
        + df["AA_orig"]
        + df["position"].astype(str)
        + df["AA_targ"]
    )
    return df


def audit_sequence_consistency(df: pd.DataFrame):
    """
    Check whether AA_orig matches WT_sequence[position-1].
    Invalid/missing sequence or out-of-range positions are counted separately.
    """
    ok = []
    valid_position = []

    for row in df.itertuples(index=False):
        seq = str(getattr(row, "WT_sequence", "")).strip()
        pos = int(getattr(row, "position"))
        aa = str(getattr(row, "AA_orig")).upper()

        valid = bool(seq) and seq.lower() != "nan" and 1 <= pos <= len(seq)
        valid_position.append(valid)

        if valid:
            ok.append(seq[pos - 1].upper() == aa)
        else:
            ok.append(False)

    return pd.Series(valid_position, index=df.index), pd.Series(ok, index=df.index)


def inspect_landscape_dir(root: Path, max_examples: int = 30):
    if not root.exists():
        return {
            "exists": False,
            "root": str(root),
            "n_files": 0,
            "extension_counts": {},
            "example_files": [],
        }

    files = sorted([p for p in root.rglob("*") if p.is_file()])
    ext_counts = Counter((p.suffix.lower() if p.suffix else "<no_ext>") for p in files)

    examples = []
    for p in files[:max_examples]:
        try:
            size = p.stat().st_size
        except OSError:
            size = None
        examples.append(
            {
                "relative_path": str(p.relative_to(root)),
                "suffix": p.suffix.lower() if p.suffix else "<no_ext>",
                "size_bytes": size,
            }
        )

    return {
        "exists": True,
        "root": str(root),
        "n_files": len(files),
        "extension_counts": dict(ext_counts.most_common()),
        "example_files": examples,
    }


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    if not args.drgn.exists():
        raise FileNotFoundError(f"DRGN file not found: {args.drgn}")
    if not args.train.exists():
        raise FileNotFoundError(f"Training pool not found: {args.train}")

    drgn = pd.read_csv(args.drgn)
    train = pd.read_csv(args.train)

    require_columns(drgn, REQUIRED_MUTATION_COLS, "DRGN")
    require_columns(train, ["uniprot", "WT_sequence", "AA_orig", "position", "AA_targ", "label"], "TRAIN")

    drgn = normalize_mutation_table(drgn, "DRGN")
    train = normalize_mutation_table(train, "TRAIN")

    # Stable external row id before any filtering.
    drgn.insert(0, "drgn_row_id", range(len(drgn)))

    # Basic sequence QC.
    drgn["wt_length"] = drgn["WT_sequence"].astype(str).str.len()
    valid_pos, wt_aa_match = audit_sequence_consistency(drgn)
    drgn["position_in_range"] = valid_pos
    drgn["wt_aa_match"] = wt_aa_match

    # Reproduce the D2Deep model-eligibility length rule.
    drgn["eligible_2200"] = drgn["wt_length"].le(2200)

    eligible = drgn.loc[drgn["eligible_2200"]].copy()

    # Exact mutation overlap audit against the prepared training pool.
    train_keys = set(train["mutation_key"].astype(str))
    eligible["overlap_train_mutation"] = eligible["mutation_key"].isin(train_keys)

    overlap = eligible.loc[eligible["overlap_train_mutation"]].copy()
    clean = eligible.loc[~eligible["overlap_train_mutation"]].copy()

    # Protein-level overlap is reported, but NOT removed from the main mutation-clean set.
    train_uniprots = set(train["uniprot"].astype(str))
    eligible["overlap_train_uniprot"] = eligible["uniprot"].isin(train_uniprots)
    clean["overlap_train_uniprot"] = clean["uniprot"].isin(train_uniprots)

    # Save tables.
    drgn.to_csv(args.outdir / "drgn_audited_all.csv", index=False)
    eligible.to_csv(args.outdir / "drgn_eligible_2200.csv", index=False)
    overlap.to_csv(args.outdir / "drgn_overlap_train_mutation.csv", index=False)
    clean.to_csv(args.outdir / "drgn_clean_mutation.csv", index=False)

    landscape_info = inspect_landscape_dir(args.landscapes)

    label_counts_raw = {
        str(k): int(v) for k, v in drgn["label"].value_counts(dropna=False).sort_index().items()
    }
    label_counts_eligible = {
        str(k): int(v) for k, v in eligible["label"].value_counts(dropna=False).sort_index().items()
    }
    label_counts_clean = {
        str(k): int(v) for k, v in clean["label"].value_counts(dropna=False).sort_index().items()
    }

    summary = {
        "drgn_path": str(args.drgn),
        "training_pool_path": str(args.train),
        "landscape_dir": str(args.landscapes),
        "raw_rows": int(len(drgn)),
        "raw_unique_mutation_keys": int(drgn["mutation_key"].nunique()),
        "raw_unique_uniprot": int(drgn["uniprot"].nunique()),
        "raw_label_counts": label_counts_raw,
        "position_in_range_rows": int(drgn["position_in_range"].sum()),
        "wt_aa_match_rows": int(drgn["wt_aa_match"].sum()),
        "eligible_2200_rows": int(len(eligible)),
        "excluded_gt_2200_rows": int((~drgn["eligible_2200"]).sum()),
        "eligible_unique_mutation_keys": int(eligible["mutation_key"].nunique()),
        "eligible_unique_uniprot": int(eligible["uniprot"].nunique()),
        "eligible_label_counts": label_counts_eligible,
        "exact_train_mutation_overlap_rows": int(len(overlap)),
        "exact_train_mutation_overlap_unique_keys": int(overlap["mutation_key"].nunique()),
        "mutation_clean_rows": int(len(clean)),
        "mutation_clean_unique_mutation_keys": int(clean["mutation_key"].nunique()),
        "mutation_clean_unique_uniprot": int(clean["uniprot"].nunique()),
        "mutation_clean_label_counts": label_counts_clean,
        "eligible_rows_with_train_uniprot_overlap": int(eligible["uniprot"].isin(train_uniprots).sum()),
        "eligible_unique_uniprots_overlapping_train": int(
            eligible.loc[eligible["uniprot"].isin(train_uniprots), "uniprot"].nunique()
        ),
        "protein_landscapes": landscape_info,
    }

    with open(args.outdir / "drgn_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Human-readable console report.
    print("=" * 96)
    print("DRGN EXTERNAL TEST AUDIT")
    print("=" * 96)
    print(f"Raw rows:                              {len(drgn)}")
    print(f"Raw unique mutations:                  {drgn['mutation_key'].nunique()}")
    print(f"Raw unique UniProt:                    {drgn['uniprot'].nunique()}")
    print(f"Raw label counts:                      {label_counts_raw}")
    print("-" * 96)
    print(f"Position in range:                     {int(drgn['position_in_range'].sum())}/{len(drgn)}")
    print(f"WT AA matches sequence:                {int(drgn['wt_aa_match'].sum())}/{len(drgn)}")
    print(f"Eligible (WT length <= 2200):          {len(eligible)}")
    print(f"Excluded (>2200 aa):                   {int((~drgn['eligible_2200']).sum())}")
    print(f"Eligible label counts:                 {label_counts_eligible}")
    print("-" * 96)
    print(f"Exact train-mutation overlap rows:     {len(overlap)}")
    print(f"Mutation-clean DRGN rows:              {len(clean)}")
    print(f"Mutation-clean label counts:           {label_counts_clean}")
    print(f"Eligible UniProt-overlap rows:         {int(eligible['uniprot'].isin(train_uniprots).sum())}")
    print("-" * 96)
    print("PROTEIN LANDSCAPES PREFLIGHT")
    print("-" * 96)
    print(f"Landscape directory exists:            {landscape_info['exists']}")
    print(f"Landscape files found:                 {landscape_info['n_files']}")
    print(f"Extension counts:                      {landscape_info['extension_counts']}")
    print("")
    print("First landscape files:")
    for item in landscape_info["example_files"]:
        print(f"  {item['relative_path']}    [{item['size_bytes']} bytes]")
    print("-" * 96)
    print(f"Outputs: {args.outdir}")
    print("")
    print("IMPORTANT:")
    print("This step only audits the external set and inspects the downloaded feature directory.")
    print("Do NOT train or evaluate a checkpoint yet.")
    print("Next step is to identify the exact protein_landscape file schema and construct the")
    print("same 2200D mutation feature representation used by the trained D2Deep classifier.")
    print("=" * 96)


if __name__ == "__main__":
    main()
