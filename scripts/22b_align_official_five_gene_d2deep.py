#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 22b — Parse the official five-gene D2Deep combined results and align them
to the mutation-clean five-gene ClinVar benchmark created in Step 22a.

This step fixes a delimiter issue from Step 22a:
the combined file is comma-separated and should be read explicitly with sep=','.

What it does
------------
1) Reads 5genes_clinvarlabels_D2D_confidence_all.csv correctly.
2) Drops accidental unnamed index columns.
3) Normalizes column names while preserving original names in a mapping.
4) Builds the official mutation_key:
       uniprot + "_" + AA_orig + position + AA_targ
5) Audits duplicate keys and conflicting official values.
6) Matches official five-gene D2Deep outputs to the Step-22a clean benchmark.
7) Prints distributions/ranges for:
       D2D_prediction
       lab_clinvar
       overall_confidence
       Log_prob
       correct_label
       log_normalized
       clinvar_label
       SIFT / Polyphen2 / EVE / DEOGEN2 / FATHMM_cancer
8) Exports a row-aligned table for the next step:
       clean ClinVar labels + official D2Deep outputs.

It DOES NOT yet run our local Original-V2 checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--rawdir",
        type=Path,
        default=Path("data/raw/d2deep"),
    )
    p.add_argument(
        "--clean",
        type=Path,
        default=Path(
            "data/processed/external/five_gene_clinvar/"
            "five_gene_mutation_clean_binary_unique.csv"
        ),
    )
    p.add_argument(
        "--outdir",
        type=Path,
        default=Path(
            "data/processed/external/five_gene_clinvar/official_d2deep_alignment"
        ),
    )
    return p.parse_args()


def find_combined(root: Path) -> Path:
    stem = "5genes_clinvarlabels_D2D_confidence_all"
    matches = [
        p for p in root.rglob("*")
        if p.is_file() and (p.stem == stem or p.name.startswith(stem + "."))
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {stem} file, found: {matches}")
    return matches[0]


def norm_col(c: str) -> str:
    c = str(c).strip()
    c = c.replace("\ufeff", "")
    c = c.replace(" ", "_")
    c = c.replace("-", "_")
    return c


def numeric_summary(s: pd.Series):
    x = pd.to_numeric(s, errors="coerce")
    finite = x[np.isfinite(x)]
    return {
        "n_total": int(len(s)),
        "n_numeric": int(finite.notna().sum()),
        "n_missing_or_non_numeric": int(len(s) - finite.notna().sum()),
        "min": float(finite.min()) if len(finite) else None,
        "max": float(finite.max()) if len(finite) else None,
        "mean": float(finite.mean()) if len(finite) else None,
        "median": float(finite.median()) if len(finite) else None,
        "n_unique_numeric": int(finite.nunique()) if len(finite) else 0,
    }


def value_counts_preview(s: pd.Series, n=20):
    vc = s.astype(str).value_counts(dropna=False).head(n)
    return {str(k): int(v) for k, v in vc.items()}


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    combined_path = find_combined(args.rawdir)
    if not args.clean.exists():
        raise FileNotFoundError(args.clean)

    # Explicit comma parsing: Step22a's delimiter sniffer incorrectly chose tab.
    official = pd.read_csv(
        combined_path,
        sep=",",
        encoding="utf-8-sig",
        low_memory=False,
    )

    # Drop accidental index columns such as "Unnamed: 0".
    unnamed = [c for c in official.columns if str(c).strip().lower().startswith("unnamed:")]
    if unnamed:
        official = official.drop(columns=unnamed)

    original_columns = list(official.columns)
    rename_map = {c: norm_col(c) for c in official.columns}
    official = official.rename(columns=rename_map)

    clean = pd.read_csv(args.clean)

    # Expected official columns after normalization.
    required = ["uniprot_id", "AA_orig", "position", "AA_targ"]
    missing = [c for c in required if c not in official.columns]
    if missing:
        raise ValueError(
            "Combined official file did not parse into expected columns. "
            f"Missing {missing}. Parsed columns: {list(official.columns)}"
        )

    official["uniprot_id"] = official["uniprot_id"].astype(str).str.strip()
    official["AA_orig"] = official["AA_orig"].astype(str).str.strip().str.upper()
    official["AA_targ"] = official["AA_targ"].astype(str).str.strip().str.upper()
    official["position_num"] = pd.to_numeric(official["position"], errors="coerce")

    bad_pos = official["position_num"].isna()
    if bad_pos.any():
        print(f"WARNING: {int(bad_pos.sum())} official rows have non-numeric positions.")

    official["mutation_key"] = (
        official["uniprot_id"]
        + "_"
        + official["AA_orig"]
        + official["position_num"].fillna(-1).astype(int).astype(str)
        + official["AA_targ"]
    )

    # Duplicate audit.
    dup_groups = (
        official.groupby("mutation_key", dropna=False)
        .size()
        .reset_index(name="n_rows")
    )
    duplicate_keys = set(dup_groups.loc[dup_groups["n_rows"] > 1, "mutation_key"])

    # Inspect candidate official output columns.
    interesting = [
        "D2D_prediction",
        "conc_mutation",
        "lab_clinvar",
        "overall_confidence",
        "Log_prob",
        "condition",
        "correct_label",
        "log_normalized",
        "clinvar_label",
        "SIFT",
        "Polyphen2",
        "EVE",
        "DEOGEN2",
        "FATHMM_cancer",
    ]
    present_interesting = [c for c in interesting if c in official.columns]

    col_audit = {}
    for c in present_interesting:
        col_audit[c] = {
            "top_values": value_counts_preview(official[c]),
            "numeric": numeric_summary(official[c]),
        }

    # Prepare clean benchmark keys.
    if "mutation_key" not in clean.columns:
        raise ValueError("Step22a clean file must contain mutation_key")
    clean["mutation_key"] = clean["mutation_key"].astype(str).str.strip()

    # If official contains duplicate mutation keys, keep only unambiguous rows where
    # all interesting official values are identical. Otherwise exclude from alignment.
    official_records = []
    ambiguous_duplicate_keys = []

    comparison_cols = [c for c in present_interesting if c != "condition"]

    for key, g in official.groupby("mutation_key", sort=False, dropna=False):
        if len(g) == 1:
            official_records.append(g.iloc[0])
            continue

        conflict = False
        for c in comparison_cols:
            vals = g[c].astype(str).fillna("").unique()
            if len(vals) > 1:
                conflict = True
                break

        if conflict:
            ambiguous_duplicate_keys.append(str(key))
        else:
            official_records.append(g.iloc[0])

    official_unique = pd.DataFrame(official_records).reset_index(drop=True)

    # Prefix official columns to keep provenance obvious.
    keep_cols = ["mutation_key", "uniprot_id", "AA_orig", "position_num", "AA_targ"]
    keep_cols += [c for c in present_interesting if c in official_unique.columns]
    official_unique = official_unique[keep_cols].copy()

    prefix_map = {
        c: f"official_{c}"
        for c in official_unique.columns
        if c != "mutation_key"
    }
    official_unique = official_unique.rename(columns=prefix_map)

    aligned = clean.merge(
        official_unique,
        on="mutation_key",
        how="left",
        validate="one_to_one",
    )

    official_output_cols = [c for c in aligned.columns if c.startswith("official_")]
    # A row is considered matched if official uniprot exists.
    matched = aligned["official_uniprot_id"].notna() if "official_uniprot_id" in aligned.columns else pd.Series(False, index=aligned.index)

    aligned["official_combined_match"] = matched

    # Compare clean binary label with official clinvar-like columns where numeric.
    label_agreement = {}
    for c in ["official_clinvar_label", "official_lab_clinvar", "official_correct_label"]:
        if c not in aligned.columns:
            continue
        x = pd.to_numeric(aligned[c], errors="coerce")
        y = pd.to_numeric(aligned["binary_label"], errors="coerce")
        mask = x.notna() & y.notna()
        if mask.any():
            # Do not assume semantics; just report exact numerical agreement.
            label_agreement[c] = {
                "n_compared": int(mask.sum()),
                "exact_numeric_agreement": int((x[mask] == y[mask]).sum()),
                "fraction_exact_numeric_agreement": float((x[mask] == y[mask]).mean()),
            }

    # Save.
    official.to_csv(args.outdir / "official_combined_parsed.csv", index=False)
    dup_groups.to_csv(args.outdir / "official_duplicate_key_counts.csv", index=False)
    official_unique.to_csv(args.outdir / "official_combined_unique_mutations.csv", index=False)
    aligned.to_csv(args.outdir / "five_gene_clean_aligned_official_d2deep.csv", index=False)

    with open(args.outdir / "column_audit.json", "w", encoding="utf-8") as f:
        json.dump(col_audit, f, ensure_ascii=False, indent=2)

    summary = {
        "combined_file": str(combined_path),
        "official_rows": int(len(official)),
        "official_columns_original": original_columns,
        "official_columns_normalized": list(official.columns),
        "official_unique_mutation_keys": int(official["mutation_key"].nunique()),
        "official_duplicate_key_groups": int(len(duplicate_keys)),
        "ambiguous_duplicate_key_groups": int(len(ambiguous_duplicate_keys)),
        "ambiguous_duplicate_keys": ambiguous_duplicate_keys,
        "clean_benchmark_rows": int(len(clean)),
        "clean_rows_matched_to_official_combined": int(matched.sum()),
        "clean_rows_not_matched": int((~matched).sum()),
        "present_interesting_columns": present_interesting,
        "label_numeric_agreement_checks": label_agreement,
    }

    with open(args.outdir / "official_alignment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 112)
    print("STEP 22b — OFFICIAL FIVE-GENE D2DEEP OUTPUT ALIGNMENT")
    print("=" * 112)
    print(f"Official combined file:                  {combined_path.name}")
    print(f"Rows:                                    {len(official)}")
    print(f"Parsed columns:                          {len(official.columns)}")
    print(f"Unique mutation keys:                    {official['mutation_key'].nunique()}")
    print(f"Duplicate mutation-key groups:           {len(duplicate_keys)}")
    print(f"Ambiguous duplicate groups:              {len(ambiguous_duplicate_keys)}")
    print("-" * 112)
    print(f"Step22a clean benchmark rows:             {len(clean)}")
    print(f"Matched to official combined file:       {int(matched.sum())}")
    print(f"Not matched:                             {int((~matched).sum())}")
    print("-" * 112)
    print("PARSED COLUMNS")
    for c in official.columns:
        print(f"  - {c}")

    print("-" * 112)
    print("KEY OFFICIAL COLUMNS")
    for c in present_interesting:
        print(f"\n[{c}]")
        print(f"  top values: {col_audit[c]['top_values']}")
        ns = col_audit[c]["numeric"]
        print(
            f"  numeric: n={ns['n_numeric']}/{ns['n_total']}, "
            f"min={ns['min']}, max={ns['max']}, "
            f"mean={ns['mean']}, median={ns['median']}, "
            f"unique={ns['n_unique_numeric']}"
        )

    if label_agreement:
        print("-" * 112)
        print("NUMERICAL LABEL-AGREEMENT CHECKS (SEMANTICS NOT ASSUMED YET)")
        for c, s in label_agreement.items():
            print(
                f"{c:30s}: {s['exact_numeric_agreement']}/{s['n_compared']} "
                f"= {s['fraction_exact_numeric_agreement']:.6f}"
            )

    print("-" * 112)
    print(f"Outputs: {args.outdir}")
    print("")
    print("NEXT:")
    print("Paste the D2D_prediction / Log_prob / overall_confidence / clinvar_label")
    print("summaries and the matched-row count. Then we can define Step22c:")
    print("extract the five-gene 2200D landscape vectors and run the frozen local")
    print("reproduced-D2Deep checkpoint against the official D2Deep outputs.")
    print("=" * 112)


if __name__ == "__main__":
    main()
