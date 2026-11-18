#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step E02 / 21b: Inspect D2Deep protein_landscape schema and DRGN coverage.

This is a READ-ONLY diagnostic step.

Goals
-----
1) Parse the UniProt/isoform identifier from every official protein_landscape filename.
2) Measure exact and base-accession coverage of the eligible DRGN set.
3) Inspect CSV schemas without loading the multi-GB collection into memory.
4) Print representative rows/columns from a few files so the next extraction step can
   reproduce the official D2Deep 2200D mutation representation exactly.

Run from project root:
    python scripts/21b_inspect_drgn_protein_landscapes.py
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


FILE_RE = re.compile(r"^log_probWT_MUT_(.+)_2200AA_57_maxpool\.csv$", re.IGNORECASE)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--drgn",
        type=Path,
        default=Path("data/processed/external/drgn/drgn_eligible_2200.csv"),
        help="Eligible DRGN table from Step 21a",
    )
    p.add_argument(
        "--landscapes",
        type=Path,
        default=Path("data/raw/d2deep/features/protein_landscapes"),
        help="Official D2Deep protein_landscapes directory",
    )
    p.add_argument(
        "--outdir",
        type=Path,
        default=Path("data/processed/external/drgn/landscape_inspection"),
    )
    p.add_argument(
        "--sample-files",
        type=int,
        default=5,
        help="Number of representative landscape files to inspect with nrows=3",
    )
    return p.parse_args()


def base_accession(x: str) -> str:
    """
    Strip a terminal UniProt isoform suffix only, e.g. P01116-2 -> P01116.
    Does not otherwise alter the accession.
    """
    x = str(x).strip()
    return re.sub(r"-\d+$", "", x)


def parse_landscape_id(path: Path):
    m = FILE_RE.match(path.name)
    return m.group(1) if m else None


def safe_read_header(path: Path):
    try:
        df0 = pd.read_csv(path, nrows=0)
        return list(df0.columns), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def safe_read_preview(path: Path, nrows: int = 3):
    try:
        df = pd.read_csv(path, nrows=nrows)
        return df, None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    if not args.drgn.exists():
        raise FileNotFoundError(f"Eligible DRGN not found: {args.drgn}")
    if not args.landscapes.exists():
        raise FileNotFoundError(f"Landscape directory not found: {args.landscapes}")

    drgn = pd.read_csv(args.drgn)
    required = ["uniprot", "AA_orig", "position", "AA_targ", "label"]
    missing = [c for c in required if c not in drgn.columns]
    if missing:
        raise ValueError(f"DRGN table missing columns: {missing}")

    drgn = drgn.copy()
    drgn["uniprot"] = drgn["uniprot"].astype(str).str.strip()
    drgn["base_uniprot"] = drgn["uniprot"].map(base_accession)

    files = sorted([p for p in args.landscapes.glob("*.csv") if p.is_file()])
    parsed = []
    unparsable = []

    for p in files:
        fid = parse_landscape_id(p)
        if fid is None:
            unparsable.append(p.name)
            continue
        parsed.append(
            {
                "file_id": fid,
                "base_file_id": base_accession(fid),
                "filename": p.name,
                "path": str(p),
                "size_bytes": int(p.stat().st_size),
            }
        )

    file_df = pd.DataFrame(parsed)
    if file_df.empty:
        raise RuntimeError("No landscape filenames matched the expected naming pattern.")

    exact_ids = set(file_df["file_id"])
    base_to_file_ids = defaultdict(list)
    for r in file_df.itertuples(index=False):
        base_to_file_ids[r.base_file_id].append(r.file_id)

    # Exact and base-level coverage.
    drgn["landscape_exact_match"] = drgn["uniprot"].isin(exact_ids)
    drgn["landscape_base_match"] = drgn["base_uniprot"].isin(set(base_to_file_ids))

    # Base-level mapping is safe only if exactly one landscape file corresponds to the base accession.
    def base_candidate_count(b):
        return len(base_to_file_ids.get(b, []))

    drgn["base_landscape_candidate_count"] = drgn["base_uniprot"].map(base_candidate_count)
    drgn["landscape_unique_base_match"] = (
        ~drgn["landscape_exact_match"]
        & drgn["landscape_base_match"]
        & drgn["base_landscape_candidate_count"].eq(1)
    )
    drgn["landscape_ambiguous_base_match"] = (
        ~drgn["landscape_exact_match"]
        & drgn["landscape_base_match"]
        & drgn["base_landscape_candidate_count"].gt(1)
    )

    def candidate_string(b):
        vals = base_to_file_ids.get(b, [])
        return "|".join(vals)

    drgn["base_landscape_candidates"] = drgn["base_uniprot"].map(candidate_string)

    def resolved_file_id(row):
        if row["landscape_exact_match"]:
            return row["uniprot"]
        if row["landscape_unique_base_match"]:
            return base_to_file_ids[row["base_uniprot"]][0]
        return ""

    drgn["resolved_landscape_file_id"] = drgn.apply(resolved_file_id, axis=1)
    drgn["landscape_resolved"] = drgn["resolved_landscape_file_id"].ne("")

    # Protein-level summary.
    protein_summary = (
        drgn.groupby(["uniprot", "base_uniprot"], as_index=False)
        .agg(
            n_drgn_rows=("uniprot", "size"),
            exact_match=("landscape_exact_match", "max"),
            unique_base_match=("landscape_unique_base_match", "max"),
            ambiguous_base_match=("landscape_ambiguous_base_match", "max"),
            resolved=("landscape_resolved", "max"),
            resolved_landscape_file_id=("resolved_landscape_file_id", "first"),
            candidates=("base_landscape_candidates", "first"),
        )
        .sort_values(["resolved", "n_drgn_rows"], ascending=[True, False])
    )

    # Header-only schema scan for all files. This is fast and memory-light.
    schema_rows = []
    schema_signature_counts = Counter()

    for i, r in enumerate(file_df.itertuples(index=False), start=1):
        path = Path(r.path)
        cols, err = safe_read_header(path)
        if cols is None:
            schema_rows.append(
                {
                    "file_id": r.file_id,
                    "filename": r.filename,
                    "n_columns": None,
                    "first_columns": "",
                    "last_columns": "",
                    "schema_signature": "",
                    "error": err,
                }
            )
            continue

        signature = "|||".join(cols)
        schema_signature_counts[signature] += 1
        schema_rows.append(
            {
                "file_id": r.file_id,
                "filename": r.filename,
                "n_columns": len(cols),
                "first_columns": "|".join(cols[:15]),
                "last_columns": "|".join(cols[-15:]),
                "schema_signature": signature,
                "error": "",
            }
        )

    schema_df = pd.DataFrame(schema_rows)

    # Representative files:
    # prioritize P04637 if present, then files mapped to high-count DRGN proteins, then others.
    sample_ids = []
    if "P04637" in exact_ids:
        sample_ids.append("P04637")

    resolved_counts = (
        drgn.loc[drgn["landscape_resolved"]]
        .groupby("resolved_landscape_file_id")
        .size()
        .sort_values(ascending=False)
    )
    for fid in resolved_counts.index:
        if fid not in sample_ids:
            sample_ids.append(fid)
        if len(sample_ids) >= args.sample_files:
            break

    if len(sample_ids) < args.sample_files:
        for fid in file_df["file_id"]:
            if fid not in sample_ids:
                sample_ids.append(fid)
            if len(sample_ids) >= args.sample_files:
                break

    preview_txt = []
    preview_meta = []

    file_id_to_path = dict(zip(file_df["file_id"], file_df["path"]))

    for fid in sample_ids[: args.sample_files]:
        path = Path(file_id_to_path[fid])
        df_preview, err = safe_read_preview(path, nrows=3)

        preview_txt.append("=" * 120)
        preview_txt.append(f"FILE_ID: {fid}")
        preview_txt.append(f"FILE: {path.name}")
        preview_txt.append(f"SIZE_BYTES: {path.stat().st_size}")

        if df_preview is None:
            preview_txt.append(f"ERROR: {err}")
            preview_meta.append(
                {
                    "file_id": fid,
                    "filename": path.name,
                    "n_columns": None,
                    "columns": [],
                    "preview_error": err,
                }
            )
            continue

        cols = list(df_preview.columns)
        preview_txt.append(f"N_COLUMNS: {len(cols)}")
        preview_txt.append("COLUMNS:")
        preview_txt.append(repr(cols))
        preview_txt.append("")
        preview_txt.append("FIRST 3 ROWS:")
        preview_txt.append(df_preview.to_string(index=False, max_cols=30))
        preview_txt.append("")

        preview_meta.append(
            {
                "file_id": fid,
                "filename": path.name,
                "n_columns": len(cols),
                "columns": cols,
                "preview_error": "",
            }
        )

    # Save outputs.
    file_df.to_csv(args.outdir / "landscape_file_index.csv", index=False)
    drgn.to_csv(args.outdir / "drgn_landscape_mapping_audit.csv", index=False)
    protein_summary.to_csv(args.outdir / "drgn_landscape_protein_coverage.csv", index=False)
    schema_df.to_csv(args.outdir / "landscape_schema_scan.csv", index=False)

    with open(args.outdir / "landscape_preview.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(preview_txt))

    # Compact JSON summary.
    unique_drgn_proteins = drgn["uniprot"].nunique()
    resolved_proteins = protein_summary.loc[protein_summary["resolved"], "uniprot"].nunique()

    # Schema counts by number of columns are easier to interpret than the full signature.
    ncol_counts = {
        str(k): int(v)
        for k, v in schema_df["n_columns"].dropna().astype(int).value_counts().sort_index().items()
    }

    summary = {
        "eligible_drgn_rows": int(len(drgn)),
        "eligible_drgn_unique_uniprot": int(unique_drgn_proteins),
        "landscape_files_total": int(len(files)),
        "landscape_files_parsed": int(len(file_df)),
        "unparsable_filenames": unparsable,
        "exact_match_rows": int(drgn["landscape_exact_match"].sum()),
        "unique_base_only_match_rows": int(drgn["landscape_unique_base_match"].sum()),
        "ambiguous_base_match_rows": int(drgn["landscape_ambiguous_base_match"].sum()),
        "resolved_rows_total": int(drgn["landscape_resolved"].sum()),
        "unresolved_rows_total": int((~drgn["landscape_resolved"]).sum()),
        "resolved_unique_uniprot": int(resolved_proteins),
        "unresolved_unique_uniprot": int(unique_drgn_proteins - resolved_proteins),
        "schema_n_columns_counts": ncol_counts,
        "unique_schema_signatures": int(len(schema_signature_counts)),
        "sampled_file_ids": sample_ids[: args.sample_files],
    }

    with open(args.outdir / "landscape_inspection_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 100)
    print("STEP 21b — DRGN ↔ D2Deep PROTEIN LANDSCAPE INSPECTION")
    print("=" * 100)
    print(f"Eligible DRGN rows:                    {len(drgn)}")
    print(f"Eligible DRGN unique UniProt:          {unique_drgn_proteins}")
    print(f"Landscape CSV files:                   {len(files)}")
    print(f"Parsed landscape file IDs:             {len(file_df)}")
    print("-" * 100)
    print(f"Exact landscape-match rows:            {int(drgn['landscape_exact_match'].sum())}")
    print(f"Unique base-only match rows:           {int(drgn['landscape_unique_base_match'].sum())}")
    print(f"Ambiguous base-match rows:             {int(drgn['landscape_ambiguous_base_match'].sum())}")
    print(f"TOTAL resolved DRGN rows:              {int(drgn['landscape_resolved'].sum())}/{len(drgn)}")
    print(f"TOTAL unresolved DRGN rows:            {int((~drgn['landscape_resolved']).sum())}/{len(drgn)}")
    print(f"Resolved unique DRGN UniProt:          {resolved_proteins}/{unique_drgn_proteins}")
    print("-" * 100)
    print(f"Number-of-columns distribution:        {ncol_counts}")
    print(f"Unique full schema signatures:         {len(schema_signature_counts)}")
    print("-" * 100)

    print("Top unresolved DRGN proteins by mutation count:")
    unresolved = protein_summary.loc[~protein_summary["resolved"]].head(20)
    if len(unresolved) == 0:
        print("  NONE")
    else:
        for r in unresolved.itertuples(index=False):
            print(
                f"  {r.uniprot:15s} rows={r.n_drgn_rows:4d} "
                f"base={r.base_uniprot:12s} candidates={r.candidates or '-'}"
            )

    print("-" * 100)
    print("Representative landscape previews:")
    print(f"  {args.outdir / 'landscape_preview.txt'}")
    print("")
    print("Please paste the contents of landscape_preview.txt (or at least the P04637 block)")
    print("together with this console summary. That will determine whether each CSV already")
    print("contains mutation-level 2200D vectors or whether an additional aggregation step is needed.")
    print("=" * 100)


if __name__ == "__main__":
    main()
