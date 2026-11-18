#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd

D2DEEP_REQUIRED_COLUMNS = [
    "uniprot","WT_sequence","mut_sequence","AA_orig",
    "position","AA_targ","label"
]

PROSITE_REQUIRED_COLUMNS = [
    "residue","steric_parameter","polarizability",
    "volume","hydrophobicity","isoelectric_pt"
]

PROTEOCAST_PATTERNS = {
    "proteocast_csv": "*ProteoCast.csv",
    "gemme_plddt_csv": "*GEMME_pLDDT.csv",
    "segmentation_csv": "*Segmentation.csv",
    "mapping_csv": "mapping_fasta_pdb.csv",
    "rsa_csv": "rsa_values.csv",
    "msa_a3m": "*.a3m",
}

def read_ids(path: Path):
    return [x.strip() for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]

def first_match(folder: Path, pattern: str):
    hits = sorted(folder.glob(pattern))
    return str(hits[0]) if hits else ""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root; default assumes scripts/data/00_check_raw_data.py",
    )
    args = ap.parse_args()
    root = args.project_root.resolve()

    d2deep_csv = root / "data/raw/d2deep/Balanced_training_set.csv"
    prosite_csv = root / "data/raw/prositehunter/labeled_features_meiler2001new.csv"
    list_dir = root / "data/raw/lists"
    uniprot_file = list_dir / "uniprot_list.txt"
    success_file = list_dir / "success_list_all.txt"
    failed_file = list_dir / "failed_list_all.txt"

    # Updated project convention:
    proteocast_jobs = root / "data/raw/proteocast/proteocast_jobs"

    out_dir = root / "data/interim/proteocast"
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_csv = out_dir / "proteocast_raw_audit.csv"
    summary_json = out_dir / "raw_data_summary.json"

    required = {
        "D2Deep CSV": d2deep_csv,
        "ProSiteHunter table": prosite_csv,
        "uniprot_list.txt": uniprot_file,
        "success_list_all.txt": success_file,
        "failed_list_all.txt": failed_file,
        "proteocast_jobs": proteocast_jobs,
    }

    print("=" * 72)
    print("STEP 0 - RAW DATA AUDIT")
    print("=" * 72)
    print(f"Project root: {root}\n")

    missing = []
    for name, path in required.items():
        ok = path.exists()
        print(f"[{'OK' if ok else 'MISSING'}] {name}: {path}")
        if not ok:
            missing.append(str(path))
    if missing:
        raise FileNotFoundError("Missing raw data:\n" + "\n".join(missing))

    # D2Deep
    d2d = pd.read_csv(d2deep_csv)
    miss_cols = [c for c in D2DEEP_REQUIRED_COLUMNS if c not in d2d.columns]
    if miss_cols:
        raise ValueError(f"D2Deep missing columns: {miss_cols}")

    d2d["uniprot"] = d2d["uniprot"].astype(str).str.strip()
    wt_bad = 0
    mut_bad = 0
    pos_bad = 0

    for _, r in d2d.iterrows():
        try:
            pos = int(r["position"])
            if pos < 1:
                raise ValueError
            wt = str(r["WT_sequence"]).strip().upper()
            mut = str(r["mut_sequence"]).strip().upper()
            aa0 = str(r["AA_orig"]).strip().upper()
            aa1 = str(r["AA_targ"]).strip().upper()
            if pos > len(wt) or wt[pos-1] != aa0:
                wt_bad += 1
            if pos > len(mut) or mut[pos-1] != aa1:
                mut_bad += 1
        except Exception:
            pos_bad += 1

    print("\n[D2Deep]")
    print(f"Rows: {len(d2d)}")
    print(f"Unique UniProt IDs: {d2d['uniprot'].nunique()}")
    print(f"Invalid position rows: {pos_bad}")
    print(f"WT sequence mismatches: {wt_bad}")
    print(f"MUT sequence mismatches: {mut_bad}")
    print("Label counts:")
    print(d2d["label"].value_counts(dropna=False).sort_index())

    # ProSiteHunter
    prosite = pd.read_csv(prosite_csv)
    miss_prosite = [c for c in PROSITE_REQUIRED_COLUMNS if c not in prosite.columns]
    if miss_prosite:
        raise ValueError(f"ProSiteHunter missing columns: {miss_prosite}")
    print("\n[ProSiteHunter]")
    print(f"Rows: {len(prosite)}")
    print("Required physicochemical columns: OK")

    # Lists
    all_ids = read_ids(uniprot_file)
    success_ids = read_ids(success_file)
    failed_ids = read_ids(failed_file)

    all_set = set(all_ids)
    success_set = set(success_ids)
    failed_set = set(failed_ids)

    overlap = success_set & failed_set
    missing_class = all_set - (success_set | failed_set)
    extras = (success_set | failed_set) - all_set

    print("\n[ProteoCast lists]")
    print(f"uniprot_list: {len(all_ids)} rows / {len(all_set)} unique")
    print(f"success_list: {len(success_ids)} rows / {len(success_set)} unique")
    print(f"failed_list : {len(failed_ids)} rows / {len(failed_set)} unique")
    print(f"success ∩ failed: {len(overlap)}")
    print(f"all - (success ∪ failed): {len(missing_class)}")
    print(f"(success ∪ failed) - all: {len(extras)}")

    # ProteoCast folders
    job_dirs = {p.name: p for p in proteocast_jobs.iterdir() if p.is_dir()}
    records = []

    for uid in sorted(all_set):
        folder = proteocast_jobs / uid
        rec = {
            "uniprot": uid,
            "listed_success": uid in success_set,
            "listed_failed": uid in failed_set,
            "folder_exists": folder.is_dir(),
        }
        for key, pattern in PROTEOCAST_PATTERNS.items():
            path = first_match(folder, pattern) if folder.is_dir() else ""
            rec[f"has_{key}"] = bool(path)
            rec[f"path_{key}"] = path

        rec["extractable_core"] = rec["folder_exists"] and rec["has_proteocast_csv"]
        rec["extractable_structure"] = (
            rec["has_gemme_plddt_csv"] and rec["has_mapping_csv"] and rec["has_rsa_csv"]
        )
        rec["extractable_region"] = rec["has_segmentation_csv"]
        rec["extractable_msa"] = rec["has_msa_a3m"]
        records.append(rec)

    audit = pd.DataFrame(records)
    audit.to_csv(audit_csv, index=False)

    print("\n[ProteoCast jobs]")
    print(f"Job directories found: {len(job_dirs)}")
    print(f"Core extractable: {int(audit['extractable_core'].sum())}")
    print(f"Structure extractable: {int(audit['extractable_structure'].sum())}")
    print(f"Region extractable: {int(audit['extractable_region'].sum())}")
    print(f"MSA extractable: {int(audit['extractable_msa'].sum())}")

    success_missing_folder = int((audit["listed_success"] & ~audit["folder_exists"]).sum())
    success_missing_core = int((audit["listed_success"] & ~audit["extractable_core"]).sum())
    failed_with_core = int((audit["listed_failed"] & audit["extractable_core"]).sum())

    d2d_set = set(d2d["uniprot"])
    d2d_not_listed = d2d_set - all_set
    listed_not_d2d = all_set - d2d_set

    print(f"Success IDs missing folder: {success_missing_folder}")
    print(f"Success IDs missing core ProteoCast CSV: {success_missing_core}")
    print(f"Failed IDs with core output present: {failed_with_core}")
    print(f"D2Deep UniProt not in uniprot_list: {len(d2d_not_listed)}")
    print(f"uniprot_list not in D2Deep: {len(listed_not_d2d)}")

    summary = {
        "d2deep_rows": len(d2d),
        "d2deep_unique_uniprot": int(d2d["uniprot"].nunique()),
        "wt_sequence_mismatches": wt_bad,
        "mut_sequence_mismatches": mut_bad,
        "uniprot_list_unique": len(all_set),
        "success_unique": len(success_set),
        "failed_unique": len(failed_set),
        "success_failed_overlap": len(overlap),
        "unclassified_ids": len(missing_class),
        "job_directory_count": len(job_dirs),
        "core_extractable_count": int(audit["extractable_core"].sum()),
        "structure_extractable_count": int(audit["extractable_structure"].sum()),
        "region_extractable_count": int(audit["extractable_region"].sum()),
        "msa_extractable_count": int(audit["extractable_msa"].sum()),
        "success_missing_folder": success_missing_folder,
        "success_missing_core": success_missing_core,
        "failed_with_core": failed_with_core,
        "d2deep_uniprot_not_in_uniprot_list": len(d2d_not_listed),
        "uniprot_list_not_in_d2deep": len(listed_not_d2d),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n[OUTPUT]")
    print(audit_csv)
    print(summary_json)

    issues = []
    if overlap:
        issues.append(f"{len(overlap)} IDs are in both success and failed lists")
    if missing_class:
        issues.append(f"{len(missing_class)} IDs are in neither success nor failed")
    if extras:
        issues.append(f"{len(extras)} success/failed IDs are absent from uniprot_list")
    if wt_bad:
        issues.append(f"{wt_bad} WT sequence annotations mismatch")
    if mut_bad:
        issues.append(f"{mut_bad} mutant sequence annotations mismatch")

    if issues:
        print("\n[WARNING] Review before Step 1:")
        for x in issues:
            print(" -", x)
    else:
        print("\n[OK] Raw-data consistency checks passed.")
        print("Next: Step 1 - build physicochemical features.")

if __name__ == "__main__":
    main()
