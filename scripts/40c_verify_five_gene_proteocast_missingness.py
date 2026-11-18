#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
40c_verify_five_gene_proteocast_missingness.py

Stage 40C — Verify Whether the 461 Five-Gene Variants Are Truly Missing
=======================================================================

Purpose
-------
Before regenerating any ProteoCast outputs, perform a source-by-source audit
for every one of the fixed 594 five-gene benchmark mutations.

Checks:
1) d2deep_plus_master.csv
2) raw ProteoCast job files for each of the five proteins:
   *ProteoCast.csv
   *GEMME_pLDDT.csv
   *Segmentation.csv
   mapping_fasta_pdb.csv
   rsa_values.csv
3) mutation-key normalization:
   R175H, p.R175H, Arg175His -> R175H

The script distinguishes:
A. Complete context already in master
B. Mutation exists in raw ProteoCast job but was not merged into master
C. Exact mutation is absent, but residue/structure/region context exists
D. Residue exists but context is incomplete
E. Not found in existing job outputs

No training and no feature regeneration occur here.

Run:
    python scripts/40c_verify_five_gene_proteocast_missingness.py
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


GENE_ORDER = ["AR", "BRAF", "CHEK2", "PTEN", "TP53"]

EXPECTED_COUNTS = {
    "AR": 111,
    "BRAF": 77,
    "CHEK2": 9,
    "PTEN": 164,
    "TP53": 233,
}

GENE_TO_UNIPROT = {
    "AR": "P10275",
    "BRAF": "P15056",
    "CHEK2": "O96017",
    "PTEN": "P60484",
    "TP53": "P04637",
}

EXPECTED_TOTAL = sum(EXPECTED_COUNTS.values())

FINAL_CONTEXT_FIELDS = [
    "gemme_variant_score",
    "gemme_mean",
    "local_confidence",
    "burial_weight",
    "plddt",
    "variant_class",
    "residue_class",
    "gemme_segment_mean",
    "gemme_segment_state",
    "plddt_segment_mean",
    "plddt_segment_state",
]

NUMERIC_CONTEXT_FIELDS = {
    "gemme_variant_score",
    "gemme_mean",
    "burial_weight",
    "plddt",
    "gemme_segment_mean",
    "gemme_segment_state",
    "plddt_segment_mean",
    "plddt_segment_state",
}

AA3_TO_AA1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

VALID_AA1 = set("ARNDCQEGHILKMFPSTWYV")


def norm_text(x: Any) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip()
    if s.lower() in {"", "nan", "none", "null"}:
        return ""
    return s


def first_match(folder: Path, pattern: str) -> Optional[Path]:
    hits = sorted(folder.glob(pattern))
    return hits[0] if hits else None


def safe_read_csv(path: Optional[Path]) -> Optional[pd.DataFrame]:
    if path is None or not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def canonical_mutation_key(aa0: str, pos: int, aa1: str) -> str:
    return f"{aa0.upper()}{int(pos)}{aa1.upper()}"


def full_mutation_key(uid: str, aa0: str, pos: int, aa1: str) -> str:
    return f"{uid}_{canonical_mutation_key(aa0, pos, aa1)}"


def normalize_mutation_string(value: Any) -> str:
    s = norm_text(value)
    if not s:
        return ""

    s = re.sub(r"^\s*p\.\s*", "", s, flags=re.I)
    s = s.replace("(", "").replace(")", "")
    s = re.sub(r"\s+", "", s)

    m = re.fullmatch(r"([A-Za-z])(\d+)([A-Za-z])", s)
    if m:
        aa0, pos, aa1 = m.groups()
        aa0 = aa0.upper()
        aa1 = aa1.upper()
        if aa0 in VALID_AA1 and aa1 in VALID_AA1:
            return f"{aa0}{int(pos)}{aa1}"

    m = re.fullmatch(r"([A-Za-z]{3})(\d+)([A-Za-z]{3})", s)
    if m:
        aa03, pos, aa13 = m.groups()
        aa0 = AA3_TO_AA1.get(aa03.upper())
        aa1 = AA3_TO_AA1.get(aa13.upper())
        if aa0 and aa1:
            return f"{aa0}{int(pos)}{aa1}"

    return ""


def master_key_series(df: pd.DataFrame) -> pd.Series:
    req = ["uniprot", "AA_orig", "position", "AA_targ"]
    if not all(c in df.columns for c in req):
        raise ValueError("Master table is missing mutation identity columns.")

    pos = pd.to_numeric(
        df["position"],
        errors="coerce",
    ).fillna(-1).astype(int).astype(str)

    return (
        df["uniprot"].astype(str).str.strip()
        + "_"
        + df["AA_orig"].astype(str).str.upper().str.strip()
        + pos
        + df["AA_targ"].astype(str).str.upper().str.strip()
    )


def load_benchmark(root: Path) -> pd.DataFrame:
    path = (
        root
        / "data/processed/external/five_gene_clinvar"
        / "five_gene_mutation_clean_binary_unique.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path).reset_index(drop=True)

    req = [
        "source_gene",
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
        "binary_label",
    ]

    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Benchmark missing columns: {missing}")

    df["source_gene"] = df["source_gene"].astype(str).str.strip()
    df["uniprot"] = df["uniprot"].astype(str).str.strip()
    df["AA_orig"] = df["AA_orig"].astype(str).str.upper().str.strip()
    df["AA_targ"] = df["AA_targ"].astype(str).str.upper().str.strip()
    df["position"] = pd.to_numeric(df["position"], errors="raise").astype(int)
    df["binary_label"] = pd.to_numeric(
        df["binary_label"],
        errors="raise",
    ).astype(int)

    df["local_mutation_key"] = [
        canonical_mutation_key(a0, pos, a1)
        for a0, pos, a1 in zip(
            df["AA_orig"],
            df["position"],
            df["AA_targ"],
        )
    ]

    df["mutation_key"] = [
        full_mutation_key(uid, a0, pos, a1)
        for uid, a0, pos, a1 in zip(
            df["uniprot"],
            df["AA_orig"],
            df["position"],
            df["AA_targ"],
        )
    ]

    if len(df) != EXPECTED_TOTAL:
        raise ValueError(f"Expected {EXPECTED_TOTAL} rows, got {len(df)}")

    for gene, expected in EXPECTED_COUNTS.items():
        observed = int((df["source_gene"] == gene).sum())
        if observed != expected:
            raise ValueError(
                f"{gene}: expected {expected}, got {observed}"
            )

    return df


def load_master(root: Path) -> pd.DataFrame:
    path = (
        root
        / "data/processed/master"
        / "d2deep_plus_master.csv"
    )
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    df = df.copy()
    df["mutation_key"] = master_key_series(df)
    return df


def prepare_job_tables(folder: Path) -> Dict[str, Optional[pd.DataFrame]]:
    main = safe_read_csv(first_match(folder, "*ProteoCast.csv"))
    gp = safe_read_csv(first_match(folder, "*GEMME_pLDDT.csv"))
    seg = safe_read_csv(first_match(folder, "*Segmentation.csv"))
    mapping = safe_read_csv(first_match(folder, "mapping_fasta_pdb.csv"))
    rsa = safe_read_csv(first_match(folder, "rsa_values.csv"))

    if main is not None:
        main = main.copy()

        if "Mutation" in main.columns:
            main["_normalized_mutation"] = main[
                "Mutation"
            ].map(normalize_mutation_string)

        if "Residue" in main.columns:
            main["Residue"] = pd.to_numeric(
                main["Residue"],
                errors="coerce",
            )

    if gp is not None:
        gp = gp.copy()

        unnamed = [
            c
            for c in gp.columns
            if str(c).lower().startswith("unnamed")
        ]
        if unnamed:
            gp = gp.drop(columns=unnamed)

        if "Residue" not in gp.columns:
            gp.insert(0, "Residue", np.arange(1, len(gp) + 1))

        gp["Residue"] = pd.to_numeric(
            gp["Residue"],
            errors="coerce",
        )

    if seg is not None:
        seg = seg.copy()
        for c in ["start", "end", "mean", "state"]:
            if c in seg.columns:
                seg[c] = pd.to_numeric(
                    seg[c],
                    errors="coerce",
                )

    if mapping is not None:
        mapping = mapping.copy()
        if "fasta_pos" in mapping.columns:
            mapping["fasta_pos"] = pd.to_numeric(
                mapping["fasta_pos"],
                errors="coerce",
            )
        if "pdb_pos" in mapping.columns:
            mapping["pdb_pos"] = pd.to_numeric(
                mapping["pdb_pos"],
                errors="coerce",
            )

    if rsa is not None:
        rsa = rsa.copy()
        if "residue" in rsa.columns:
            rsa["residue"] = pd.to_numeric(
                rsa["residue"],
                errors="coerce",
            )

    return {
        "main": main,
        "gp": gp,
        "seg": seg,
        "mapping": mapping,
        "rsa": rsa,
    }


def inventory_job(gene: str, uid: str, folder: Path) -> Dict[str, Any]:
    tables = prepare_job_tables(folder) if folder.is_dir() else {
        "main": None,
        "gp": None,
        "seg": None,
        "mapping": None,
        "rsa": None,
    }

    main = tables["main"]
    gp = tables["gp"]
    seg = tables["seg"]
    mapping = tables["mapping"]
    rsa = tables["rsa"]

    result = {
        "gene": gene,
        "uniprot": uid,
        "folder_exists": folder.is_dir(),
        "main_rows": int(len(main)) if main is not None else 0,
        "gp_rows": int(len(gp)) if gp is not None else 0,
        "seg_rows": int(len(seg)) if seg is not None else 0,
        "mapping_rows": int(len(mapping)) if mapping is not None else 0,
        "rsa_rows": int(len(rsa)) if rsa is not None else 0,
        "unique_normalized_mutations": 0,
        "unique_residues_in_main": 0,
        "median_mutations_per_residue": np.nan,
    }

    if (
        main is not None
        and {"_normalized_mutation", "Residue"}.issubset(main.columns)
    ):
        valid = main[
            main["_normalized_mutation"].astype(str).ne("")
            & main["Residue"].notna()
        ].copy()

        result["unique_normalized_mutations"] = int(
            valid["_normalized_mutation"].nunique()
        )
        result["unique_residues_in_main"] = int(
            valid["Residue"].nunique()
        )

        counts = valid.groupby("Residue").size()
        if len(counts):
            result["median_mutations_per_residue"] = float(counts.median())

    return result


def audit_master(master: pd.DataFrame, key: str) -> Dict[str, Any]:
    hits = master[
        master["mutation_key"] == key
    ]

    result = {
        "master_hit_count": int(len(hits)),
        "master_exact_hit": bool(len(hits) > 0),
        "master_any_context": False,
        "master_complete_context": False,
    }

    if hits.empty:
        return result

    any_context = False
    complete_any_row = False

    for _, row in hits.iterrows():
        flags = []

        for field in FINAL_CONTEXT_FIELDS:
            if field not in hits.columns:
                flags.append(False)
                continue

            value = row[field]

            if field in NUMERIC_CONTEXT_FIELDS:
                ok = pd.notna(
                    pd.to_numeric(
                        pd.Series([value]),
                        errors="coerce",
                    ).iloc[0]
                )
            else:
                ok = bool(norm_text(value))

            flags.append(ok)

        any_context = any_context or any(flags)
        complete_any_row = complete_any_row or all(flags)

    result["master_any_context"] = bool(any_context)
    result["master_complete_context"] = bool(complete_any_row)

    return result


def audit_raw_job(
    tables: Dict[str, Optional[pd.DataFrame]],
    aa0: str,
    pos: int,
    aa1: str,
) -> Dict[str, Any]:
    main = tables["main"]
    gp = tables["gp"]
    seg = tables["seg"]
    mapping = tables["mapping"]
    rsa = tables["rsa"]

    target = canonical_mutation_key(aa0, pos, aa1)

    result = {
        "raw_exact_mutation_hit_count": 0,
        "raw_normalized_mutation_hit_count": 0,
        "raw_mutation_hit": False,
        "raw_residue_match_in_mutation_row": False,

        "raw_residue_rows_in_main": 0,
        "raw_mutations_at_residue": 0,

        "gp_residue_hit_count": 0,
        "gp_gemme_mean_available": False,
        "gp_plddt_available": False,

        "gemme_segment_hit_count": 0,
        "plddt_segment_hit_count": 0,

        "structure_mapping_hit_count": 0,
        "rsa_hit_count": 0,
        "rsa_available": False,

        "residue_context_available": False,
        "region_context_available": False,
        "structure_context_available": False,
    }

    selected = None

    if main is not None and "Mutation" in main.columns:
        exact = main[
            main["Mutation"].astype(str).str.strip() == target
        ]
        result["raw_exact_mutation_hit_count"] = int(len(exact))

        if len(exact) == 1:
            selected = exact.iloc[0]

        norm_hits = main[
            main["_normalized_mutation"] == target
        ]
        result["raw_normalized_mutation_hit_count"] = int(len(norm_hits))

        if selected is None and len(norm_hits) == 1:
            selected = norm_hits.iloc[0]

        result["raw_mutation_hit"] = bool(selected is not None)

        if "Residue" in main.columns:
            residue_rows = main[
                main["Residue"] == int(pos)
            ]

            result["raw_residue_rows_in_main"] = int(len(residue_rows))

            if "_normalized_mutation" in residue_rows.columns:
                keys = residue_rows[
                    "_normalized_mutation"
                ].dropna().astype(str)

                keys = keys[keys.ne("")]

                result["raw_mutations_at_residue"] = int(
                    keys.nunique()
                )

        if selected is not None:
            pc_residue = pd.to_numeric(
                pd.Series([
                    selected.get("Residue", np.nan)
                ]),
                errors="coerce",
            ).iloc[0]

            result[
                "raw_residue_match_in_mutation_row"
            ] = bool(
                pd.notna(pc_residue)
                and int(pc_residue) == int(pos)
            )

    if gp is not None and "Residue" in gp.columns:
        hits = gp[
            gp["Residue"] == int(pos)
        ]

        result["gp_residue_hit_count"] = int(len(hits))

        if len(hits) == 1:
            row = hits.iloc[0]

            result["gp_gemme_mean_available"] = bool(
                pd.notna(
                    pd.to_numeric(
                        pd.Series([
                            row.get("GEMME_mean", np.nan)
                        ]),
                        errors="coerce",
                    ).iloc[0]
                )
            )

            result["gp_plddt_available"] = bool(
                pd.notna(
                    pd.to_numeric(
                        pd.Series([
                            row.get("pLDDT", np.nan)
                        ]),
                        errors="coerce",
                    ).iloc[0]
                )
            )

    result["residue_context_available"] = bool(
        result["gp_residue_hit_count"] == 1
        and result["gp_gemme_mean_available"]
        and result["gp_plddt_available"]
    )

    if seg is not None:
        required = {"type", "start", "end", "mean", "state"}

        if required.issubset(seg.columns):
            g = seg[
                seg["type"].astype(str).str.upper().eq("GEMME")
                & (seg["start"] <= pos)
                & (seg["end"] >= pos)
            ]

            p = seg[
                seg["type"].astype(str).str.upper().eq("PLDDT")
                & (seg["start"] <= pos)
                & (seg["end"] >= pos)
            ]

            result["gemme_segment_hit_count"] = int(len(g))
            result["plddt_segment_hit_count"] = int(len(p))

    result["region_context_available"] = bool(
        result["gemme_segment_hit_count"] == 1
        and result["plddt_segment_hit_count"] == 1
    )

    if (
        mapping is not None
        and {"fasta_pos", "pdb_pos"}.issubset(mapping.columns)
    ):
        mhits = mapping[
            mapping["fasta_pos"] == int(pos)
        ]

        result["structure_mapping_hit_count"] = int(len(mhits))

        if len(mhits) == 1:
            pdb_pos = pd.to_numeric(
                pd.Series([mhits.iloc[0]["pdb_pos"]]),
                errors="coerce",
            ).iloc[0]

            if (
                pd.notna(pdb_pos)
                and rsa is not None
                and "residue" in rsa.columns
            ):
                rhits = rsa[
                    rsa["residue"] == float(pdb_pos)
                ]

                result["rsa_hit_count"] = int(len(rhits))

                if len(rhits) >= 1 and "rsa" in rhits.columns:
                    result["rsa_available"] = bool(
                        pd.to_numeric(
                            rhits["rsa"],
                            errors="coerce",
                        ).notna().any()
                    )

    result["structure_context_available"] = bool(
        result["structure_mapping_hit_count"] == 1
        and result["rsa_hit_count"] >= 1
        and result["rsa_available"]
        and result["gp_plddt_available"]
    )

    return result


def classify_row(row: pd.Series) -> str:
    if row["master_complete_context"]:
        return "A_complete_in_master"

    if row["raw_mutation_hit"]:
        if (
            row["residue_context_available"]
            and row["region_context_available"]
            and row["structure_context_available"]
        ):
            return "B_full_raw_job_recoverable"

        return "B_raw_mutation_hit_partial_context"

    if (
        row["residue_context_available"]
        or row["region_context_available"]
        or row["structure_context_available"]
    ):
        return "C_mutation_missing_but_position_context_exists"

    if (
        row["raw_residue_rows_in_main"] > 0
        or row["gp_residue_hit_count"] > 0
    ):
        return "D_residue_exists_but_context_incomplete"

    return "E_not_found_in_existing_job_outputs"


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )

    ap.add_argument(
        "--jobs-dir",
        type=Path,
        default=None,
    )

    args = ap.parse_args()

    root = args.project_root.resolve()

    jobs_dir = (
        args.jobs_dir.resolve()
        if args.jobs_dir is not None
        else root / "data/raw/proteocast/proteocast_jobs"
    )

    if not jobs_dir.exists():
        raise FileNotFoundError(jobs_dir)

    benchmark = load_benchmark(root)
    master = load_master(root)

    out_dir = (
        root
        / "outputs/final/five_gene_biod2deep/missingness_audit"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print()
    print("=" * 170)
    print("STAGE 40C — VERIFY FIVE-GENE PROTEOCAST MISSINGNESS")
    print("=" * 170)

    inventory_rows = []
    job_tables = {}

    for gene in GENE_ORDER:
        uid = GENE_TO_UNIPROT[gene]
        folder = jobs_dir / uid

        inventory_rows.append(
            inventory_job(
                gene,
                uid,
                folder,
            )
        )

        job_tables[uid] = (
            prepare_job_tables(folder)
            if folder.is_dir()
            else {
                "main": None,
                "gp": None,
                "seg": None,
                "mapping": None,
                "rsa": None,
            }
        )

    inventory_df = pd.DataFrame(inventory_rows)

    print()
    print("JOB FILE INVENTORY")
    print("-" * 170)
    print(
        inventory_df[
            [
                "gene",
                "uniprot",
                "folder_exists",
                "main_rows",
                "unique_normalized_mutations",
                "unique_residues_in_main",
                "median_mutations_per_residue",
                "gp_rows",
                "seg_rows",
                "mapping_rows",
                "rsa_rows",
            ]
        ].to_string(index=False)
    )

    audit_rows = []

    for i, r in benchmark.iterrows():
        out = {
            "benchmark_row": int(i),
            "source_gene": r["source_gene"],
            "uniprot": r["uniprot"],
            "AA_orig": r["AA_orig"],
            "position": int(r["position"]),
            "AA_targ": r["AA_targ"],
            "binary_label": int(r["binary_label"]),
            "local_mutation_key": r["local_mutation_key"],
            "mutation_key": r["mutation_key"],
        }

        out.update(
            audit_master(
                master,
                r["mutation_key"],
            )
        )

        out.update(
            audit_raw_job(
                job_tables[r["uniprot"]],
                r["AA_orig"],
                int(r["position"]),
                r["AA_targ"],
            )
        )

        audit_rows.append(out)

    audit_df = pd.DataFrame(audit_rows)

    audit_df["availability_class"] = audit_df.apply(
        classify_row,
        axis=1,
    )

    source_summary = pd.DataFrame([
        {
            "criterion": "complete_in_master",
            "n": int(
                audit_df["master_complete_context"].sum()
            ),
        },
        {
            "criterion": "mutation_found_in_existing_raw_job",
            "n": int(
                audit_df["raw_mutation_hit"].sum()
            ),
        },
        {
            "criterion": "mutation_missing_but_residue_context_exists",
            "n": int(
                (
                    ~audit_df["raw_mutation_hit"]
                    & audit_df["residue_context_available"]
                ).sum()
            ),
        },
        {
            "criterion": "mutation_missing_but_region_context_exists",
            "n": int(
                (
                    ~audit_df["raw_mutation_hit"]
                    & audit_df["region_context_available"]
                ).sum()
            ),
        },
        {
            "criterion": "mutation_missing_but_structure_context_exists",
            "n": int(
                (
                    ~audit_df["raw_mutation_hit"]
                    & audit_df["structure_context_available"]
                ).sum()
            ),
        },
    ])

    class_counts = (
        audit_df["availability_class"]
        .value_counts()
        .rename_axis("availability_class")
        .reset_index(name="n")
    )

    per_gene_rows = []

    for gene in GENE_ORDER:
        sub = audit_df[
            audit_df["source_gene"] == gene
        ]

        per_gene_rows.append({
            "gene": gene,
            "n": int(len(sub)),
            "master_complete": int(
                sub["master_complete_context"].sum()
            ),
            "raw_mutation_hit": int(
                sub["raw_mutation_hit"].sum()
            ),
            "raw_mutation_missing": int(
                (~sub["raw_mutation_hit"]).sum()
            ),
            "residue_context_available": int(
                sub["residue_context_available"].sum()
            ),
            "region_context_available": int(
                sub["region_context_available"].sum()
            ),
            "structure_context_available": int(
                sub["structure_context_available"].sum()
            ),
        })

    per_gene_df = pd.DataFrame(per_gene_rows)

    residue_summary = []

    for gene in GENE_ORDER:
        sub = audit_df[
            audit_df["source_gene"] == gene
        ]

        residue_summary.append({
            "gene": gene,
            "benchmark_mutations": int(len(sub)),
            "benchmark_unique_positions": int(
                sub["position"].nunique()
            ),
            "positions_present_in_main": int(
                sub.loc[
                    sub["raw_residue_rows_in_main"] > 0,
                    "position",
                ].nunique()
            ),
            "positions_present_in_gemme_plddt": int(
                sub.loc[
                    sub["gp_residue_hit_count"] == 1,
                    "position",
                ].nunique()
            ),
            "benchmark_mutations_found_in_main": int(
                sub["raw_mutation_hit"].sum()
            ),
        })

    residue_summary_df = pd.DataFrame(residue_summary)

    recoverable = audit_df[
        ~audit_df["master_complete_context"]
        & audit_df["raw_mutation_hit"]
    ].copy()

    truly_missing = audit_df[
        ~audit_df["master_complete_context"]
        & ~audit_df["raw_mutation_hit"]
    ].copy()

    audit_path = out_dir / "per_mutation_source_audit.csv"
    source_path = out_dir / "source_summary.csv"
    gene_path = out_dir / "per_gene_summary.csv"
    inventory_path = out_dir / "job_file_inventory.csv"
    residue_path = out_dir / "residue_landscape_summary.csv"
    missing_path = out_dir / "truly_missing_mutations.csv"
    recoverable_path = out_dir / "recoverable_from_raw_jobs.csv"
    summary_path = out_dir / "audit_summary.json"

    audit_df.to_csv(audit_path, index=False)
    source_summary.to_csv(source_path, index=False)
    per_gene_df.to_csv(gene_path, index=False)
    inventory_df.to_csv(inventory_path, index=False)
    residue_summary_df.to_csv(residue_path, index=False)
    truly_missing.to_csv(missing_path, index=False)
    recoverable.to_csv(recoverable_path, index=False)

    summary = {
        "experiment": "Stage 40C - Verify Five-Gene ProteoCast Missingness",
        "benchmark_rows": int(len(audit_df)),
        "complete_in_master": int(
            audit_df["master_complete_context"].sum()
        ),
        "raw_job_mutation_hit_after_normalization": int(
            audit_df["raw_mutation_hit"].sum()
        ),
        "recoverable_from_raw_jobs_but_not_complete_in_master": int(
            len(recoverable)
        ),
        "truly_missing_mutation_level_after_master_and_raw_job_audit": int(
            len(truly_missing)
        ),
        "mutation_missing_but_residue_context_available": int(
            (
                ~audit_df["raw_mutation_hit"]
                & audit_df["residue_context_available"]
            ).sum()
        ),
        "mutation_missing_but_region_context_available": int(
            (
                ~audit_df["raw_mutation_hit"]
                & audit_df["region_context_available"]
            ).sum()
        ),
        "mutation_missing_but_structure_context_available": int(
            (
                ~audit_df["raw_mutation_hit"]
                & audit_df["structure_context_available"]
            ).sum()
        ),
        "availability_classes": class_counts.to_dict(
            orient="records"
        ),
        "next_action": (
            "Only mutations in truly_missing_mutations.csv should be "
            "considered for new mutation-specific ProteoCast generation."
        ),
    }

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("SOURCE SUMMARY")
    print("-" * 170)
    print(source_summary.to_string(index=False))

    print()
    print("AVAILABILITY CLASS")
    print("-" * 170)
    print(class_counts.to_string(index=False))

    print()
    print("PER-GENE SUMMARY")
    print("-" * 170)
    print(per_gene_df.to_string(index=False))

    print()
    print("RESIDUE LANDSCAPE SUMMARY")
    print("-" * 170)
    print(residue_summary_df.to_string(index=False))

    print()
    print("FINAL MISSINGNESS VERDICT")
    print("-" * 170)
    print(
        f"Complete in master                         : "
        f"{int(audit_df['master_complete_context'].sum())}/{len(audit_df)}"
    )
    print(
        f"Mutation found in existing raw jobs       : "
        f"{int(audit_df['raw_mutation_hit'].sum())}/{len(audit_df)}"
    )
    print(
        f"Recoverable raw-job variants beyond master: "
        f"{len(recoverable)}"
    )
    print(
        f"Truly missing mutation-level variants     : "
        f"{len(truly_missing)}"
    )
    print(
        f"Missing mutation but residue context exists: "
        f"{int((~audit_df['raw_mutation_hit'] & audit_df['residue_context_available']).sum())}"
    )
    print(
        f"Missing mutation but region context exists : "
        f"{int((~audit_df['raw_mutation_hit'] & audit_df['region_context_available']).sum())}"
    )
    print(
        f"Missing mutation but structure exists      : "
        f"{int((~audit_df['raw_mutation_hit'] & audit_df['structure_context_available']).sum())}"
    )

    print()
    print("SAVED FILES")
    print("-" * 170)
    for p in [
        audit_path,
        source_path,
        gene_path,
        inventory_path,
        residue_path,
        missing_path,
        recoverable_path,
        summary_path,
    ]:
        print(p)

    print("=" * 170)


if __name__ == "__main__":
    main()
