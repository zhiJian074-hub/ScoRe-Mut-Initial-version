#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 22a — Audit the five-gene ClinVar external benchmark.

Expected local data root:
    data/raw/d2deep/

Expected six files (extensions may vary):
    5genes_clinvarlabels_D2D_confidence_all*
    TP53_expert_multiple_single_submitters*
    BRAF_expert_multiple_single_submitters*
    CHEK2_expert_multiple_single_submitters*
    AR_expert_multiple_single_submitters*
    PTEN_expert_multiple_single_submitters*

Official D2Deep protein landscapes already downloaded under:
    data/raw/d2deep/features/protein_landscapes/

What this step does
-------------------
1) Finds the six downloaded files automatically.
2) Reads the five per-gene ClinVar files.
3) Normalizes ClinVar significance into:
       label=1: Pathogenic / Likely pathogenic / Pathogenic-Likely pathogenic
       label=0: Benign / Likely benign / Benign-Likely benign
       excluded: VUS / unsupported categories
4) Resolves protein-change aliases (e.g. AR "L16F, L548F") against the
   actual D2Deep landscape keys instead of guessing which numbering is correct.
5) Builds D2Deep mutation keys.
6) Audits exact overlap with the 6608-row D2Deep training pool.
7) Audits duplicate protein substitutions and label conflicts.
8) Exports a mutation-clean, binary, landscape-resolved external subset.
9) Inspects the combined 5-gene file schema for use in the next step,
   where we can compare our local Original-D2Deep predictions against the
   official D2Deep confidence/prediction columns if present.

This script does NOT run any neural-network inference.

Run:
    python scripts/22a_audit_five_gene_clinvar.py
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd


GENE_TO_UNIPROT = {
    "TP53": "P04637",
    "BRAF": "P15056",
    "CHEK2": "O96017",
    "AR": "P10275",
    "PTEN": "P60484",
}

FILE_STEMS = {
    "TP53": "TP53_expert_multiple_single_submitters",
    "BRAF": "BRAF_expert_multiple_single_submitters",
    "CHEK2": "CHEK2_expert_multiple_single_submitters",
    "AR": "AR_expert_multiple_single_submitters",
    "PTEN": "PTEN_expert_multiple_single_submitters",
}

COMBINED_STEM = "5genes_clinvarlabels_D2D_confidence_all"

AA3_TO_1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--rawdir",
        type=Path,
        default=Path("data/raw/d2deep"),
    )
    p.add_argument(
        "--landscapes",
        type=Path,
        default=Path("data/raw/d2deep/features/protein_landscapes"),
    )
    p.add_argument(
        "--train",
        type=Path,
        default=Path("data/processed/training/d2deep_training_pool_2200.csv"),
    )
    p.add_argument(
        "--outdir",
        type=Path,
        default=Path("data/processed/external/five_gene_clinvar"),
    )
    return p.parse_args()


def find_named_file(root: Path, stem: str) -> Path:
    matches = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        # avoid our own processed outputs if rawdir is broad
        if p.stem == stem or p.name == stem or p.name.startswith(stem + "."):
            matches.append(p)
    if len(matches) == 0:
        raise FileNotFoundError(f"Could not find file matching '{stem}' under {root}")
    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple files match '{stem}':\n" + "\n".join(map(str, matches))
        )
    return matches[0]


def sniff_delimiter(path: Path) -> str:
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        sample = f.read(8192)
    try:
        return csv.Sniffer().sniff(sample, delimiters="\t,;").delimiter
    except Exception:
        # Zenodo ClinVar files are commonly tab-separated.
        return "\t"


def read_table(path: Path) -> pd.DataFrame:
    delim = sniff_delimiter(path)
    return pd.read_csv(
        path,
        sep=delim,
        dtype=str,
        encoding="utf-8-sig",
        keep_default_na=False,
    )


def normalize_significance(raw: str):
    """
    Returns (normalized_class, binary_label_or_None).
    """
    s = str(raw).strip().strip('"')
    # remove "(Last reviewed: ...)" suffix
    s = re.sub(r"\s*\(Last reviewed:.*$", "", s, flags=re.I).strip()

    sl = s.lower()

    # Explicit uncertainty / conflicting states are not binary ground truth.
    if "uncertain significance" in sl:
        return "VUS", None
    if "conflicting" in sl:
        return "Conflicting", None

    # Check compound categories before single categories.
    if ("pathogenic/likely pathogenic" in sl
            or "pathogenic / likely pathogenic" in sl):
        return "Pathogenic/Likely pathogenic", 1

    if ("benign/likely benign" in sl
            or "benign / likely benign" in sl):
        return "Benign/Likely benign", 0

    if sl == "pathogenic" or sl.startswith("pathogenic"):
        return "Pathogenic", 1

    if "likely pathogenic" in sl:
        return "Likely pathogenic", 1

    if sl == "benign" or sl.startswith("benign"):
        return "Benign", 0

    if "likely benign" in sl:
        return "Likely benign", 0

    return s if s else "Unknown", None


def extract_change_candidates(protein_change: str):
    """
    Extract one-letter protein substitutions from strings such as:
        M1L
        "L16F, L548F"
        "A597T, A65T, R569H"

    Returns unique candidates in original order.
    """
    s = str(protein_change).upper()
    vals = re.findall(r"(?<![A-Z0-9])([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])(?![A-Z0-9])", s)
    out = []
    seen = set()
    for a, pos, b in vals:
        token = f"{a}{int(pos)}{b}"
        if token not in seen:
            seen.add(token)
            out.append(token)
    return out


def parse_change_from_name(name: str):
    """
    Fallback for names containing '(p.Met1Leu)' if Protein change is absent/broken.
    """
    m = re.search(
        r"\(p\.(" + "|".join(AA3_TO_1) + r")(\d+)(" + "|".join(AA3_TO_1) + r")\)",
        str(name)
    )
    if not m:
        return []
    return [f"{AA3_TO_1[m.group(1)]}{int(m.group(2))}{AA3_TO_1[m.group(3)]}"]


def landscape_path(root: Path, uniprot: str) -> Path:
    candidates = [
        root / f"log_probWT_MUT_{uniprot}_2200AA_57_maxpool.csv",
        root / f"log_probWT_MUT_{uniprot}_2200AA_57maxpool.csv",
    ]
    existing = [p for p in candidates if p.exists()]
    if len(existing) == 1:
        return existing[0]
    if len(existing) > 1:
        raise RuntimeError(f"Multiple landscape files for {uniprot}: {existing}")

    # relaxed fallback
    matches = list(root.glob(f"log_probWT_MUT_{uniprot}_2200AA_57*maxpool.csv"))
    if len(matches) == 1:
        return matches[0]
    if len(matches) == 0:
        raise FileNotFoundError(f"No landscape file for {uniprot} under {root}")
    raise RuntimeError(f"Ambiguous landscape files for {uniprot}: {matches}")


def read_landscape_keys(path: Path):
    """
    Fast read: only parse text before the first comma on each headerless line.
    No vector parsing required in this audit.
    """
    keys = set()
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            key = line.split(",", 1)[0].strip().strip('"')
            if key:
                keys.add(key)
    return keys


def ensure_training_keys(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if "mutation_key" in df.columns:
        return set(df["mutation_key"].astype(str).str.strip())

    req = ["uniprot", "AA_orig", "position", "AA_targ"]
    miss = [c for c in req if c not in df.columns]
    if miss:
        raise ValueError(f"Training pool missing columns: {miss}")
    keys = (
        df["uniprot"].astype(str).str.strip()
        + "_"
        + df["AA_orig"].astype(str).str.upper()
        + pd.to_numeric(df["position"]).astype(int).astype(str)
        + df["AA_targ"].astype(str).str.upper()
    )
    return set(keys)


def split_change(token: str):
    m = re.fullmatch(r"([A-Z])(\d+)([A-Z])", str(token))
    if not m:
        return None, None, None
    return m.group(1), int(m.group(2)), m.group(3)


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    train_keys = ensure_training_keys(args.train)

    # Find all six files.
    expert_paths = {
        gene: find_named_file(args.rawdir, stem)
        for gene, stem in FILE_STEMS.items()
    }
    combined_path = find_named_file(args.rawdir, COMBINED_STEM)

    # Preload five landscape key sets.
    landscape_info = {}
    for gene, uniprot in GENE_TO_UNIPROT.items():
        lp = landscape_path(args.landscapes, uniprot)
        keys = read_landscape_keys(lp)
        landscape_info[gene] = {
            "uniprot": uniprot,
            "path": lp,
            "keys": keys,
        }

    all_records = []
    per_gene_summary = {}

    for gene in ["TP53", "BRAF", "CHEK2", "AR", "PTEN"]:
        path = expert_paths[gene]
        df = read_table(path)

        required = ["Protein change", "Clinical significance (Last reviewed)"]
        miss = [c for c in required if c not in df.columns]
        if miss:
            raise ValueError(f"{path.name} missing columns: {miss}")

        uniprot = GENE_TO_UNIPROT[gene]
        landscape_keys = landscape_info[gene]["keys"]

        gene_rows = []

        for row_id, row in df.iterrows():
            protein_change_raw = str(row.get("Protein change", "")).strip()
            candidates = extract_change_candidates(protein_change_raw)
            if not candidates:
                candidates = parse_change_from_name(row.get("Name", ""))

            candidate_keys = [f"{uniprot}_{x}" for x in candidates]
            matched = [
                change for change, key in zip(candidates, candidate_keys)
                if key in landscape_keys
            ]

            if len(matched) == 1:
                resolution_status = "resolved_unique_landscape_match"
                resolved_change = matched[0]
            elif len(matched) > 1:
                resolution_status = "ambiguous_multiple_landscape_matches"
                resolved_change = ""
            elif len(candidates) == 0:
                resolution_status = "no_parseable_protein_change"
                resolved_change = ""
            else:
                resolution_status = "no_landscape_match"
                resolved_change = ""

            sig_norm, label = normalize_significance(
                row.get("Clinical significance (Last reviewed)", "")
            )

            aa_orig = position = aa_targ = None
            mutation_key = ""
            if resolved_change:
                aa_orig, position, aa_targ = split_change(resolved_change)
                mutation_key = f"{uniprot}_{resolved_change}"

            rec = {
                "source_gene": gene,
                "source_file": path.name,
                "source_row_id": int(row_id),
                "uniprot": uniprot,
                "protein_change_raw": protein_change_raw,
                "candidate_changes": "|".join(candidates),
                "n_candidate_changes": len(candidates),
                "matched_landscape_changes": "|".join(matched),
                "n_landscape_matches": len(matched),
                "resolution_status": resolution_status,
                "resolved_change": resolved_change,
                "AA_orig": aa_orig if aa_orig is not None else "",
                "position": position if position is not None else "",
                "AA_targ": aa_targ if aa_targ is not None else "",
                "mutation_key": mutation_key,
                "clinical_significance_raw": row.get(
                    "Clinical significance (Last reviewed)", ""
                ),
                "clinical_significance_norm": sig_norm,
                "binary_label": label if label is not None else "",
                "review_status": row.get("Review status", ""),
                "condition": row.get("Condition(s)", ""),
                "clinvar_accession": row.get("Accession", ""),
                "variation_id": row.get("VariationID", ""),
                "exact_training_mutation_overlap": (
                    bool(mutation_key and mutation_key in train_keys)
                ),
            }
            gene_rows.append(rec)
            all_records.append(rec)

        g = pd.DataFrame(gene_rows)

        resolved = g["resolution_status"].eq("resolved_unique_landscape_match")
        binary = g["binary_label"].astype(str).isin(["0", "1"])
        clean = resolved & binary & ~g["exact_training_mutation_overlap"]

        per_gene_summary[gene] = {
            "file": str(path),
            "raw_rows": int(len(g)),
            "resolved_unique_landscape_rows": int(resolved.sum()),
            "ambiguous_rows": int(
                g["resolution_status"].eq(
                    "ambiguous_multiple_landscape_matches"
                ).sum()
            ),
            "no_landscape_match_rows": int(
                g["resolution_status"].eq("no_landscape_match").sum()
            ),
            "binary_evaluable_rows": int(binary.sum()),
            "vus_rows": int(g["clinical_significance_norm"].eq("VUS").sum()),
            "training_overlap_rows": int(
                g["exact_training_mutation_overlap"].sum()
            ),
            "binary_clean_rows_before_dedup": int(clean.sum()),
        }

    all_df = pd.DataFrame(all_records)

    # Duplicate / conflict audit on binary, resolved rows.
    resolved_binary = all_df.loc[
        all_df["resolution_status"].eq("resolved_unique_landscape_match")
        & all_df["binary_label"].astype(str).isin(["0", "1"])
    ].copy()
    resolved_binary["binary_label"] = resolved_binary["binary_label"].astype(int)

    group_rows = []
    for key, gg in resolved_binary.groupby("mutation_key", sort=False):
        labels = sorted(set(gg["binary_label"].tolist()))
        group_rows.append(
            {
                "mutation_key": key,
                "n_records": int(len(gg)),
                "n_unique_labels": len(labels),
                "labels": "|".join(map(str, labels)),
                "label_conflict": len(labels) > 1,
                "exact_training_mutation_overlap": bool(
                    gg["exact_training_mutation_overlap"].any()
                ),
            }
        )
    group_df = pd.DataFrame(group_rows)

    conflict_keys = set(
        group_df.loc[group_df["label_conflict"], "mutation_key"]
    ) if len(group_df) else set()

    # Create unique mutation-level clean set:
    # - resolved against landscape
    # - binary label
    # - no exact training mutation overlap
    # - no conflicting labels
    clean_records = resolved_binary.loc[
        ~resolved_binary["exact_training_mutation_overlap"]
        & ~resolved_binary["mutation_key"].isin(conflict_keys)
    ].copy()

    # Same mutation may appear in multiple ClinVar records / nucleotide events.
    # Keep one row per protein substitution for evaluation, while preserving
    # duplicate count in a separate field.
    dup_counts = clean_records["mutation_key"].value_counts().to_dict()
    clean_unique = (
        clean_records.sort_values(
            ["source_gene", "mutation_key", "source_row_id"]
        )
        .drop_duplicates("mutation_key", keep="first")
        .copy()
    )
    clean_unique["n_clinvar_records_for_mutation"] = (
        clean_unique["mutation_key"].map(dup_counts).astype(int)
    )

    # Save expert audit tables.
    all_df.to_csv(args.outdir / "five_gene_expert_all_records_audit.csv", index=False)
    resolved_binary.to_csv(
        args.outdir / "five_gene_resolved_binary_records.csv", index=False
    )
    group_df.to_csv(
        args.outdir / "five_gene_duplicate_conflict_audit.csv", index=False
    )
    clean_unique.to_csv(
        args.outdir / "five_gene_mutation_clean_binary_unique.csv", index=False
    )

    # Update per-gene clean counts after mutation-level dedup.
    for gene in per_gene_summary:
        sub = clean_unique.loc[clean_unique["source_gene"].eq(gene)]
        per_gene_summary[gene]["mutation_clean_unique_rows"] = int(len(sub))
        per_gene_summary[gene]["clean_label_0"] = int((sub["binary_label"] == 0).sum())
        per_gene_summary[gene]["clean_label_1"] = int((sub["binary_label"] == 1).sum())

    # Inspect combined official 5-gene file without assuming its schema.
    combined = read_table(combined_path)
    combined.head(50).to_csv(
        args.outdir / "combined_5genes_preview_first50.csv", index=False
    )

    combined_schema = {
        "file": str(combined_path),
        "rows": int(len(combined)),
        "columns": list(combined.columns),
        "n_columns": int(len(combined.columns)),
    }

    summary = {
        "gene_to_uniprot": GENE_TO_UNIPROT,
        "expert_files": {k: str(v) for k, v in expert_paths.items()},
        "combined_file": str(combined_path),
        "per_gene": per_gene_summary,
        "all_expert_records": int(len(all_df)),
        "resolved_binary_records": int(len(resolved_binary)),
        "duplicate_mutation_groups": int(
            (group_df["n_records"] > 1).sum()
        ) if len(group_df) else 0,
        "conflicting_label_mutation_groups": int(
            group_df["label_conflict"].sum()
        ) if len(group_df) else 0,
        "final_mutation_clean_binary_unique_rows": int(len(clean_unique)),
        "final_label_counts": {
            "0": int((clean_unique["binary_label"] == 0).sum()),
            "1": int((clean_unique["binary_label"] == 1).sum()),
        },
        "combined_schema": combined_schema,
    }

    with open(args.outdir / "five_gene_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 112)
    print("STEP 22a — FIVE-GENE CLINVAR EXTERNAL BENCHMARK AUDIT")
    print("=" * 112)
    print("Gene   Raw   Resolved   Binary   VUS   TrainOverlap   CleanUnique   Label0   Label1")
    print("-" * 112)
    for gene in ["TP53", "BRAF", "CHEK2", "AR", "PTEN"]:
        s = per_gene_summary[gene]
        print(
            f"{gene:5s} "
            f"{s['raw_rows']:5d} "
            f"{s['resolved_unique_landscape_rows']:10d} "
            f"{s['binary_evaluable_rows']:8d} "
            f"{s['vus_rows']:5d} "
            f"{s['training_overlap_rows']:12d} "
            f"{s['mutation_clean_unique_rows']:12d} "
            f"{s['clean_label_0']:8d} "
            f"{s['clean_label_1']:8d}"
        )

    print("-" * 112)
    print(f"All expert records:                       {len(all_df)}")
    print(f"Resolved binary records:                  {len(resolved_binary)}")
    print(
        f"Duplicate protein-substitution groups:    "
        f"{int((group_df['n_records'] > 1).sum()) if len(group_df) else 0}"
    )
    print(
        f"Conflicting-label mutation groups:        "
        f"{int(group_df['label_conflict'].sum()) if len(group_df) else 0}"
    )
    print(f"FINAL clean unique mutations:             {len(clean_unique)}")
    print(
        f"FINAL labels 0/1:                         "
        f"{int((clean_unique['binary_label'] == 0).sum())}/"
        f"{int((clean_unique['binary_label'] == 1).sum())}"
    )
    print("-" * 112)
    print("COMBINED 5-GENE FILE")
    print(f"File:                                      {combined_path.name}")
    print(f"Rows:                                      {len(combined)}")
    print(f"Columns ({len(combined.columns)}):")
    for c in combined.columns:
        print(f"  - {c}")
    print("-" * 112)
    print(f"Outputs: {args.outdir}")
    print("")
    print("NEXT DECISION:")
    print("If the combined file contains official D2Deep score/confidence columns,")
    print("the next step should first compare our local Original-D2Deep inference")
    print("against those official values on matched mutations before testing PhysChem.")
    print("=" * 112)


if __name__ == "__main__":
    main()
