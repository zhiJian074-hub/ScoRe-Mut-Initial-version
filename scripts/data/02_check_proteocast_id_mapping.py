#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 2A: Audit and resolve D2Deep -> ProteoCast protein identifiers.

Why this step exists
--------------------
Step 0 showed that:
- D2Deep contains more unique `uniprot` IDs than the ProteoCast input list.
- D2Deep also contains `uni_canonical`, which may explain part of the mismatch.

This script DOES NOT extract ProteoCast mutation features yet.
It first builds a transparent, auditable protein-ID mapping table.

Expected project layout
-----------------------
data/raw/d2deep/Balanced_training_set.csv
data/raw/lists/uniprot_list.txt
data/raw/lists/success_list_all.txt
data/raw/lists/failed_list_all.txt
data/interim/proteocast/proteocast_raw_audit.csv

Outputs
-------
data/interim/proteocast/
├── d2deep_proteocast_id_mapping.csv
├── d2deep_unmapped_ids.csv
├── proteocast_unused_ids.csv
└── proteocast_id_mapping_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd


def read_ids(path: Path) -> list[str]:
    return [
        x.strip()
        for x in path.read_text(encoding="utf-8-sig").splitlines()
        if x.strip()
    ]


def norm_id(value) -> str:
    if pd.isna(value):
        return ""
    s = str(value).strip()
    # Common CSV artifact: "nan" string after previous processing
    if s.lower() in {"", "nan", "none", "null"}:
        return ""
    return s


def split_candidate_ids(value) -> list[str]:
    """
    Keep this conservative.

    Usually uni_canonical is a single UniProt accession.
    If a cell contains simple separators, expose every candidate so ambiguity
    is visible instead of silently choosing one.
    """
    s = norm_id(value)
    if not s:
        return []

    candidates = [s]

    # Only split when clear list-like separators are present.
    for sep in [";", ",", "|"]:
        if sep in s:
            candidates = [x.strip() for x in s.split(sep) if x.strip()]
            break

    # Stable de-duplication
    seen = set()
    out = []
    for x in candidates:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def choose_mapping(
    raw_uniprot: str,
    canonical_candidates: Iterable[str],
    available_ids: set[str],
) -> dict:
    raw_hit = raw_uniprot in available_ids if raw_uniprot else False
    canonical_hits = [x for x in canonical_candidates if x in available_ids]

    result = {
        "raw_uniprot_in_proteocast_list": raw_hit,
        "canonical_hit_count": len(canonical_hits),
        "canonical_hits": ";".join(canonical_hits),
        "mapping_ambiguous": False,
        "proteocast_uniprot": "",
        "mapping_source": "unmapped",
    }

    # Most conservative rule:
    # 1) exact original ID wins;
    # 2) otherwise one unique canonical hit is accepted;
    # 3) multiple canonical hits remain ambiguous and are NOT silently chosen.
    if raw_hit:
        result["proteocast_uniprot"] = raw_uniprot
        result["mapping_source"] = "uniprot"
        if canonical_hits and any(x != raw_uniprot for x in canonical_hits):
            result["mapping_ambiguous"] = True
    elif len(canonical_hits) == 1:
        result["proteocast_uniprot"] = canonical_hits[0]
        result["mapping_source"] = "uni_canonical"
    elif len(canonical_hits) > 1:
        result["mapping_ambiguous"] = True
        result["mapping_source"] = "ambiguous_canonical"

    return result


def main():
    ap = argparse.ArgumentParser(
        description="Audit D2Deep uniprot/uni_canonical mapping to ProteoCast IDs."
    )
    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root; default assumes scripts/data/02_check_proteocast_id_mapping.py",
    )
    args = ap.parse_args()
    root = args.project_root.resolve()

    d2deep_csv = root / "data/raw/d2deep/Balanced_training_set.csv"
    list_dir = root / "data/raw/lists"
    all_file = list_dir / "uniprot_list.txt"
    success_file = list_dir / "success_list_all.txt"
    failed_file = list_dir / "failed_list_all.txt"
    audit_file = root / "data/interim/proteocast/proteocast_raw_audit.csv"

    out_dir = root / "data/interim/proteocast"
    out_dir.mkdir(parents=True, exist_ok=True)

    mapping_csv = out_dir / "d2deep_proteocast_id_mapping.csv"
    unmapped_csv = out_dir / "d2deep_unmapped_ids.csv"
    unused_csv = out_dir / "proteocast_unused_ids.csv"
    summary_json = out_dir / "proteocast_id_mapping_summary.json"

    for p in [d2deep_csv, all_file, success_file, failed_file, audit_file]:
        if not p.exists():
            raise FileNotFoundError(p)

    d2d = pd.read_csv(d2deep_csv)
    if "uniprot" not in d2d.columns:
        raise ValueError("Balanced_training_set.csv is missing `uniprot`.")

    has_canonical = "uni_canonical" in d2d.columns
    if not has_canonical:
        print("[WARNING] `uni_canonical` column is absent. Only direct UniProt mapping can be tested.")
        d2d["uni_canonical"] = ""

    d2d["uniprot"] = d2d["uniprot"].map(norm_id)
    d2d["uni_canonical"] = d2d["uni_canonical"].map(norm_id)

    all_ids = set(read_ids(all_file))
    success_ids = set(read_ids(success_file))
    failed_ids = set(read_ids(failed_file))

    audit = pd.read_csv(audit_file)
    audit["uniprot"] = audit["uniprot"].map(norm_id)
    audit_by_id = audit.set_index("uniprot", drop=False)

    print("=" * 76)
    print("STEP 2A - D2Deep ↔ ProteoCast ID MAPPING AUDIT")
    print("=" * 76)
    print(f"D2Deep rows: {len(d2d)}")
    print(f"D2Deep unique uniprot: {d2d['uniprot'].nunique()}")
    print(f"ProteoCast input IDs: {len(all_ids)}")
    print(f"`uni_canonical` available: {has_canonical}")
    print()

    # Build one row per unique raw D2Deep UniProt.
    records = []

    for raw_uid, group in d2d.groupby("uniprot", sort=True):
        canonical_values = []
        for v in group["uni_canonical"]:
            canonical_values.extend(split_candidate_ids(v))

        # stable unique candidates
        canonical_candidates = []
        seen = set()
        for x in canonical_values:
            if x and x not in seen:
                seen.add(x)
                canonical_candidates.append(x)

        mapping = choose_mapping(raw_uid, canonical_candidates, all_ids)

        chosen = mapping["proteocast_uniprot"]

        rec = {
            "d2deep_uniprot": raw_uid,
            "d2deep_mutation_rows": int(len(group)),
            "uni_canonical_values": ";".join(canonical_candidates),
            "uni_canonical_unique_count": len(canonical_candidates),
            **mapping,
            "listed_success": chosen in success_ids if chosen else False,
            "listed_failed": chosen in failed_ids if chosen else False,
            "folder_exists": False,
            "extractable_core": False,
            "extractable_structure": False,
            "extractable_region": False,
            "extractable_msa": False,
        }

        if chosen and chosen in audit_by_id.index:
            a = audit_by_id.loc[chosen]
            # audit should have unique UniProt rows, but handle duplicate index safely.
            if isinstance(a, pd.DataFrame):
                a = a.iloc[0]

            for col in [
                "folder_exists",
                "extractable_core",
                "extractable_structure",
                "extractable_region",
                "extractable_msa",
            ]:
                if col in a.index:
                    rec[col] = bool(a[col])

        records.append(rec)

    mapping_df = pd.DataFrame(records)

    # Add useful scientific/QC categories.
    mapping_df["mapped_to_proteocast_list"] = (
        mapping_df["proteocast_uniprot"].astype(str).str.len() > 0
    )
    mapping_df["mapped_and_success"] = (
        mapping_df["mapped_to_proteocast_list"] &
        mapping_df["listed_success"]
    )
    mapping_df["mapped_and_core_extractable"] = (
        mapping_df["mapped_to_proteocast_list"] &
        mapping_df["extractable_core"]
    )

    mapping_df.to_csv(mapping_csv, index=False)

    unmapped = mapping_df[
        ~mapping_df["mapped_to_proteocast_list"] |
        mapping_df["mapping_ambiguous"]
    ].copy()
    unmapped.to_csv(unmapped_csv, index=False)

    used_pc_ids = set(
        mapping_df.loc[
            mapping_df["mapped_to_proteocast_list"],
            "proteocast_uniprot"
        ].astype(str)
    )
    unused_ids = sorted(all_ids - used_pc_ids)

    unused_rows = []
    for uid in unused_ids:
        rec = {
            "proteocast_uniprot": uid,
            "listed_success": uid in success_ids,
            "listed_failed": uid in failed_ids,
        }
        if uid in audit_by_id.index:
            a = audit_by_id.loc[uid]
            if isinstance(a, pd.DataFrame):
                a = a.iloc[0]
            for col in [
                "folder_exists",
                "extractable_core",
                "extractable_structure",
                "extractable_region",
                "extractable_msa",
            ]:
                rec[col] = bool(a[col]) if col in a.index else False
        unused_rows.append(rec)

    pd.DataFrame(unused_rows).to_csv(unused_csv, index=False)

    source_counts = (
        mapping_df["mapping_source"]
        .value_counts(dropna=False)
        .to_dict()
    )

    # Mutation-row coverage, not only protein coverage.
    row_lookup = mapping_df.set_index("d2deep_uniprot")
    row_coverage = d2d[["uniprot"]].copy()
    row_coverage["mapping_source"] = row_coverage["uniprot"].map(
        row_lookup["mapping_source"]
    )
    row_coverage["mapped"] = row_coverage["uniprot"].map(
        row_lookup["mapped_to_proteocast_list"]
    )
    row_coverage["success"] = row_coverage["uniprot"].map(
        row_lookup["mapped_and_success"]
    )
    row_coverage["core"] = row_coverage["uniprot"].map(
        row_lookup["mapped_and_core_extractable"]
    )

    summary = {
        "d2deep": {
            "rows": int(len(d2d)),
            "unique_uniprot": int(d2d["uniprot"].nunique()),
            "has_uni_canonical": bool(has_canonical),
        },
        "proteocast": {
            "input_unique_ids": int(len(all_ids)),
            "success_unique_ids": int(len(success_ids)),
            "failed_unique_ids": int(len(failed_ids)),
        },
        "protein_level_mapping": {
            "mapping_source_counts": {
                str(k): int(v) for k, v in source_counts.items()
            },
            "mapped_unique_d2deep_proteins": int(
                mapping_df["mapped_to_proteocast_list"].sum()
            ),
            "mapped_success_unique_d2deep_proteins": int(
                mapping_df["mapped_and_success"].sum()
            ),
            "mapped_core_extractable_unique_d2deep_proteins": int(
                mapping_df["mapped_and_core_extractable"].sum()
            ),
            "ambiguous_unique_d2deep_proteins": int(
                mapping_df["mapping_ambiguous"].sum()
            ),
            "unmapped_unique_d2deep_proteins": int(
                (~mapping_df["mapped_to_proteocast_list"]).sum()
            ),
            "unused_proteocast_ids": int(len(unused_ids)),
        },
        "mutation_row_level_mapping": {
            "mapped_rows": int(row_coverage["mapped"].sum()),
            "mapped_success_rows": int(row_coverage["success"].sum()),
            "mapped_core_extractable_rows": int(row_coverage["core"].sum()),
            "unmapped_rows": int((~row_coverage["mapped"]).sum()),
        },
        "outputs": {
            "mapping_csv": str(mapping_csv),
            "unmapped_csv": str(unmapped_csv),
            "unused_csv": str(unused_csv),
        },
    }

    summary_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("[Protein-level mapping]")
    for key in [
        "uniprot",
        "uni_canonical",
        "ambiguous_canonical",
        "unmapped",
    ]:
        print(f"{key:22s}: {int(source_counts.get(key, 0))}")

    print()
    print(f"Mapped D2Deep proteins:         {int(mapping_df['mapped_to_proteocast_list'].sum())}")
    print(f"Mapped + success:              {int(mapping_df['mapped_and_success'].sum())}")
    print(f"Mapped + core extractable:     {int(mapping_df['mapped_and_core_extractable'].sum())}")
    print(f"Ambiguous mappings:            {int(mapping_df['mapping_ambiguous'].sum())}")
    print(f"Unmapped D2Deep proteins:      {int((~mapping_df['mapped_to_proteocast_list']).sum())}")
    print(f"Unused ProteoCast input IDs:   {len(unused_ids)}")

    print()
    print("[Mutation-row coverage]")
    print(f"Mapped rows:                   {int(row_coverage['mapped'].sum())} / {len(d2d)}")
    print(f"Mapped + success rows:         {int(row_coverage['success'].sum())} / {len(d2d)}")
    print(f"Mapped + core extractable rows:{int(row_coverage['core'].sum())} / {len(d2d)}")
    print(f"Unmapped rows:                 {int((~row_coverage['mapped']).sum())} / {len(d2d)}")

    print()
    print("[OUTPUT]")
    print(mapping_csv)
    print(unmapped_csv)
    print(unused_csv)
    print(summary_json)

    print()
    if int(mapping_df["mapping_ambiguous"].sum()) > 0:
        print("[ACTION REQUIRED] Ambiguous mappings exist. Review them before feature extraction.")
    else:
        print("[OK] No ambiguous protein-ID mappings were created.")
        print("Next: Step 2B - extract ProteoCast features using this mapping table.")


if __name__ == "__main__":
    main()
