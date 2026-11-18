#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 1: Build ProSiteHunter-derived physicochemical features for D2Deep.

Input
-----
data/raw/d2deep/Balanced_training_set.csv
data/raw/prositehunter/labeled_features_meiler2001new.csv

Output
------
data/interim/physicochemical/training_physicochemical_v2.csv
data/interim/physicochemical/physicochemical_summary.json

Design
------
For each D2Deep mutation AA_orig -> AA_targ, extract five residue-level
physicochemical properties from the ProSiteHunter source table:

1. steric_parameter
2. polarizability
3. volume
4. hydrophobicity
5. isoelectric_pt

Generate:
- WT_*    : wild-type residue state
- MUT_*   : mutant residue state
- DELTA_* : MUT - WT

No normalization is performed at this stage. Normalization must be fitted
on the training split only during model training to avoid data leakage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


BASE_REQUIRED = [
    "uniprot",
    "WT_sequence",
    "mut_sequence",
    "AA_orig",
    "position",
    "AA_targ",
    "label",
]

PROPERTY_COLUMNS = [
    "steric_parameter",
    "polarizability",
    "volume",
    "hydrophobicity",
    "isoelectric_pt",
]

STANDARD_AA = set("ARNDCQEGHILKMFPSTWYV")

THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


def normalize_residue_name(value: object) -> str | None:
    """
    Accept either one-letter or three-letter amino-acid notation.
    Non-standard rows in the ProSiteHunter source table are ignored.
    """
    s = str(value).strip().upper()

    if len(s) == 1 and s in STANDARD_AA:
        return s

    if s in THREE_TO_ONE:
        return THREE_TO_ONE[s]

    return None


def load_prositehunter_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = ["residue", *PROPERTY_COLUMNS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"ProSiteHunter table missing required columns: {missing}"
        )

    x = df[required].copy()
    x["aa"] = x["residue"].map(normalize_residue_name)

    # The source file may contain additional/non-standard rows.
    # Only the 20 standard amino acids are used for the physicochemical block.
    x = x[x["aa"].notna()].copy()

    if x["aa"].duplicated().any():
        dup = sorted(x.loc[x["aa"].duplicated(keep=False), "aa"].unique())
        raise ValueError(
            f"Duplicate standard amino-acid entries in ProSiteHunter table: {dup}"
        )

    found = set(x["aa"])
    missing_aa = sorted(STANDARD_AA - found)
    extra_aa = sorted(found - STANDARD_AA)

    if missing_aa:
        raise ValueError(
            "ProSiteHunter table does not contain all 20 standard amino acids. "
            f"Missing: {missing_aa}"
        )

    if extra_aa:
        raise ValueError(
            f"Unexpected amino-acid keys after normalization: {extra_aa}"
        )

    for col in PROPERTY_COLUMNS:
        x[col] = pd.to_numeric(x[col], errors="raise")

    return x.set_index("aa")[PROPERTY_COLUMNS].sort_index()


def validate_d2deep(df: pd.DataFrame) -> None:
    missing = [c for c in BASE_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"D2Deep table missing required columns: {missing}")

    for i, row in df.iterrows():
        try:
            pos = int(row["position"])
        except Exception as exc:
            raise ValueError(
                f"Row {i}: invalid position {row['position']!r}"
            ) from exc

        if pos < 1:
            raise ValueError(f"Row {i}: position must be >= 1, got {pos}")

        wt = str(row["WT_sequence"]).strip().upper()
        mut = str(row["mut_sequence"]).strip().upper()
        aa_orig = str(row["AA_orig"]).strip().upper()
        aa_targ = str(row["AA_targ"]).strip().upper()

        if aa_orig not in STANDARD_AA:
            raise ValueError(f"Row {i}: invalid AA_orig {aa_orig!r}")
        if aa_targ not in STANDARD_AA:
            raise ValueError(f"Row {i}: invalid AA_targ {aa_targ!r}")

        if pos > len(wt) or wt[pos - 1] != aa_orig:
            actual = wt[pos - 1] if 1 <= pos <= len(wt) else "OUT_OF_RANGE"
            raise ValueError(
                f"Row {i}: WT mismatch at position {pos}. "
                f"AA_orig={aa_orig}, WT_sequence={actual}"
            )

        if pos > len(mut) or mut[pos - 1] != aa_targ:
            actual = mut[pos - 1] if 1 <= pos <= len(mut) else "OUT_OF_RANGE"
            raise ValueError(
                f"Row {i}: mutant mismatch at position {pos}. "
                f"AA_targ={aa_targ}, mut_sequence={actual}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build ProSiteHunter-derived physicochemical features."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root; default assumes scripts/data/01_build_physicochemical.py",
    )
    args = parser.parse_args()

    root = args.project_root.resolve()

    input_csv = root / "data/raw/d2deep/Balanced_training_set.csv"
    prosite_csv = (
        root
        / "data/raw/prositehunter/labeled_features_meiler2001new.csv"
    )

    output_dir = root / "data/interim/physicochemical"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_csv = output_dir / "training_physicochemical_v2.csv"
    summary_json = output_dir / "physicochemical_summary.json"

    print("=" * 72)
    print("STEP 1 - PHYSICOCHEMICAL FEATURE GENERATION")
    print("=" * 72)
    print(f"D2Deep input : {input_csv}")
    print(f"Property table: {prosite_csv}")
    print()

    if not input_csv.exists():
        raise FileNotFoundError(input_csv)
    if not prosite_csv.exists():
        raise FileNotFoundError(prosite_csv)

    d2d = pd.read_csv(input_csv)
    original_columns = list(d2d.columns)

    validate_d2deep(d2d)
    prop = load_prositehunter_table(prosite_csv)

    print(f"[OK] D2Deep rows: {len(d2d)}")
    print(f"[OK] Standard amino acids loaded from ProSiteHunter: {len(prop)}")

    # Stable identity for all downstream joins.
    out = d2d.copy()
    out.insert(0, "d2deep_row_id", range(len(out)))

    out["AA_orig"] = out["AA_orig"].astype(str).str.strip().str.upper()
    out["AA_targ"] = out["AA_targ"].astype(str).str.strip().str.upper()
    out["position"] = pd.to_numeric(out["position"], errors="raise").astype(int)

    out["mutation_key"] = (
        out["AA_orig"]
        + out["position"].astype(str)
        + out["AA_targ"]
    )

    # WT, MUT and mutation-induced change.
    for p in PROPERTY_COLUMNS:
        wt_map = prop[p].to_dict()

        out[f"WT_{p}"] = out["AA_orig"].map(wt_map)
        out[f"MUT_{p}"] = out["AA_targ"].map(wt_map)
        out[f"DELTA_{p}"] = out[f"MUT_{p}"] - out[f"WT_{p}"]

    feature_columns = (
        [f"WT_{p}" for p in PROPERTY_COLUMNS]
        + [f"MUT_{p}" for p in PROPERTY_COLUMNS]
        + [f"DELTA_{p}" for p in PROPERTY_COLUMNS]
    )

    # All physicochemical mappings must be complete.
    missing_feature_rows = int(out[feature_columns].isna().any(axis=1).sum())
    if missing_feature_rows:
        raise ValueError(
            f"{missing_feature_rows} rows contain missing physicochemical values."
        )

    # Important downstream invariants.
    if len(out) != len(d2d):
        raise AssertionError("Row count changed during physicochemical generation.")

    if out["d2deep_row_id"].duplicated().any():
        raise AssertionError("d2deep_row_id is not unique.")

    # Verify labels and original mutation ordering have not changed.
    identity_cols = ["uniprot", "AA_orig", "position", "AA_targ", "label"]
    before = d2d.copy()
    before["AA_orig"] = before["AA_orig"].astype(str).str.strip().str.upper()
    before["AA_targ"] = before["AA_targ"].astype(str).str.strip().str.upper()
    before["position"] = pd.to_numeric(before["position"], errors="raise").astype(int)

    if not before[identity_cols].reset_index(drop=True).equals(
        out[identity_cols].reset_index(drop=True)
    ):
        raise AssertionError("D2Deep row identity/order changed unexpectedly.")

    out.to_csv(output_csv, index=False)

    summary = {
        "input_rows": int(len(d2d)),
        "output_rows": int(len(out)),
        "input_columns": int(len(original_columns)),
        "output_columns": int(len(out.columns)),
        "added_physicochemical_features": len(feature_columns),
        "property_names": PROPERTY_COLUMNS,
        "standard_amino_acids_loaded": int(len(prop)),
        "missing_feature_rows": missing_feature_rows,
        "label_counts": {
            str(k): int(v)
            for k, v in out["label"].value_counts(dropna=False).sort_index().items()
        },
        "unique_uniprot": int(out["uniprot"].nunique()),
        "output_csv": str(output_csv),
    }

    summary_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print()
    print("[RESULT]")
    print(f"Rows preserved: {len(out)}")
    print(f"Unique UniProt IDs: {out['uniprot'].nunique()}")
    print(f"Physicochemical features added: {len(feature_columns)}")
    print(f"Missing physicochemical rows: {missing_feature_rows}")
    print(f"Final columns: {len(out.columns)}")
    print()
    print(f"[OK] CSV : {output_csv}")
    print(f"[OK] JSON: {summary_json}")
    print()
    print("Next step: ProteoCast extraction (Step 2).")


if __name__ == "__main__":
    main()
