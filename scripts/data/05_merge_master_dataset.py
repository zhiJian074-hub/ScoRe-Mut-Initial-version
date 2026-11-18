#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 3: Merge D2Deep + ProSiteHunter physicochemical features
        + final ProteoCast features into one master table.

Inputs
------
data/raw/d2deep/Balanced_training_set.csv
data/interim/physicochemical/training_physicochemical_v2.csv
data/interim/proteocast/proteocast_features_final.csv
data/interim/proteocast/proteocast_qc_final.csv

Outputs
-------
data/processed/master/
├── d2deep_plus_master.csv
├── master_summary.json
└── duplicate_mutation_audit.csv

Important design choices
------------------------
1. Merge by `d2deep_row_id`, NOT by mutation key.
   This preserves the original D2Deep row order and avoids accidental
   many-to-many joins when duplicate mutations exist.

2. Raw D2Deep rows are never dropped.

3. ProteoCast-missing rows remain in the master table with NaN feature values
   and explicit availability/QC flags.

4. Duplicate/conflicting labels are audited, but NOT automatically removed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Expected feature groups
# ---------------------------------------------------------------------

PHYSICOCHEMICAL_PROPERTIES = [
    "steric_parameter",
    "polarizability",
    "volume",
    "hydrophobicity",
    "isoelectric_pt",
]

PHYSICOCHEMICAL_FEATURES = (
    [f"WT_{p}" for p in PHYSICOCHEMICAL_PROPERTIES]
    + [f"MUT_{p}" for p in PHYSICOCHEMICAL_PROPERTIES]
    + [f"DELTA_{p}" for p in PHYSICOCHEMICAL_PROPERTIES]
)

PROTEOCAST_FEATURES = [
    # identity / mapping traceability
    "proteocast_uniprot",
    "mapping_source",
    "proteocast_position",
    "proteocast_mutation_key",

    # mutation-level evolutionary features
    "gemme_variant_score",
    "local_confidence",

    # optional categorical derivatives
    "variant_class",
    "residue_class",

    # residue-level evolutionary context
    "gemme_mean",

    # structure-level context
    "pdb_pos",
    "rsa_raw",
    "burial_weight",
    "plddt",
    "rsa_x_gemme",
    "structure_weight_from_output",
    "aligned",

    # regional context
    "gemme_segment_mean",
    "gemme_segment_state",
    "plddt_segment_mean",
    "plddt_segment_state",
]

PROTEOCAST_QC_COLUMNS = [
    "query_sequence_available",
    "sequence_equal",
    "sequence_mapping_method",
    "position_mapped",
    "position_residue_match",
    "position_mutation_found",
    "position_qc_pass",

    "core_file_available",
    "mutation_found_unique",
    "proteocast_residue_match",
    "residue_table_found_unique",

    "structure_mapped",
    "rsa_available",
    "rsa_aa_match",
    "plddt_available",

    "core_qc_pass",
    "structure_qc_pass",
]


def assert_same_series(a: pd.Series, b: pd.Series, name: str) -> None:
    """
    Compare identity columns after string normalization.
    """
    aa = a.astype(str).str.strip().reset_index(drop=True)
    bb = b.astype(str).str.strip().reset_index(drop=True)

    if not aa.equals(bb):
        bad = np.where(aa.to_numpy() != bb.to_numpy())[0]
        preview = bad[:10].tolist()
        raise AssertionError(
            f"Column `{name}` differs between tables. "
            f"First mismatch rows: {preview}"
        )


def main():
    ap = argparse.ArgumentParser(
        description="Merge D2Deep, physicochemical and final ProteoCast data."
    )
    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root; default assumes scripts/data/05_merge_master_dataset.py",
    )
    args = ap.parse_args()
    root = args.project_root.resolve()

    d2deep_csv = root / "data/raw/d2deep/Balanced_training_set.csv"
    phys_csv = (
        root
        / "data/interim/physicochemical/training_physicochemical_v2.csv"
    )
    pc_feat_csv = (
        root
        / "data/interim/proteocast/proteocast_features_final.csv"
    )
    pc_qc_csv = (
        root
        / "data/interim/proteocast/proteocast_qc_final.csv"
    )

    output_dir = root / "data/processed/master"
    output_dir.mkdir(parents=True, exist_ok=True)

    master_csv = output_dir / "d2deep_plus_master.csv"
    summary_json = output_dir / "master_summary.json"
    duplicate_audit_csv = output_dir / "duplicate_mutation_audit.csv"

    for p in [d2deep_csv, phys_csv, pc_feat_csv, pc_qc_csv]:
        if not p.exists():
            raise FileNotFoundError(p)

    print("=" * 80)
    print("STEP 3 - MERGE MASTER DATASET")
    print("=" * 80)

    d2d = pd.read_csv(d2deep_csv)
    phys = pd.read_csv(phys_csv)
    pc_feat = pd.read_csv(pc_feat_csv)
    pc_qc = pd.read_csv(pc_qc_csv)

    n = len(d2d)

    print(f"D2Deep rows:          {len(d2d)}")
    print(f"Physicochemical rows: {len(phys)}")
    print(f"ProteoCast feat rows: {len(pc_feat)}")
    print(f"ProteoCast QC rows:   {len(pc_qc)}")
    print()

    # -----------------------------------------------------------------
    # Hard row-count checks
    # -----------------------------------------------------------------
    for name, df in [
        ("physicochemical", phys),
        ("ProteoCast features", pc_feat),
        ("ProteoCast QC", pc_qc),
    ]:
        if len(df) != n:
            raise ValueError(
                f"{name} row count={len(df)}, but D2Deep row count={n}"
            )

    # -----------------------------------------------------------------
    # d2deep_row_id integrity
    # -----------------------------------------------------------------
    expected_row_id = np.arange(n)

    for name, df in [
        ("physicochemical", phys),
        ("ProteoCast features", pc_feat),
        ("ProteoCast QC", pc_qc),
    ]:
        if "d2deep_row_id" not in df.columns:
            raise ValueError(f"{name} is missing d2deep_row_id")

        row_ids = pd.to_numeric(
            df["d2deep_row_id"], errors="raise"
        ).astype(int).to_numpy()

        if not np.array_equal(row_ids, expected_row_id):
            raise AssertionError(
                f"{name} d2deep_row_id is not exactly 0..{n-1}"
            )

    # -----------------------------------------------------------------
    # Identity checks before any merge
    # -----------------------------------------------------------------
    identity_cols = [
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
        "label",
    ]

    for col in identity_cols:
        if col in phys.columns:
            assert_same_series(d2d[col], phys[col], col)

    # ProteoCast feature table uses d2deep_uniprot and d2deep_position.
    if "d2deep_uniprot" in pc_feat.columns:
        assert_same_series(
            d2d["uniprot"],
            pc_feat["d2deep_uniprot"],
            "uniprot / d2deep_uniprot",
        )

    if "d2deep_position" in pc_feat.columns:
        assert_same_series(
            d2d["position"],
            pc_feat["d2deep_position"],
            "position / d2deep_position",
        )

    if "d2deep_uniprot" in pc_qc.columns:
        assert_same_series(
            d2d["uniprot"],
            pc_qc["d2deep_uniprot"],
            "uniprot / QC d2deep_uniprot",
        )

    print("[OK] Row identity and order are consistent across all inputs.")

    # -----------------------------------------------------------------
    # Build canonical master base from physicochemical table.
    # It already contains all original D2Deep columns + d2deep_row_id +
    # mutation_key + 15 physicochemical features.
    # -----------------------------------------------------------------
    master = phys.copy()

    # Check expected physicochemical fields.
    missing_phys = [
        c for c in PHYSICOCHEMICAL_FEATURES if c not in master.columns
    ]
    if missing_phys:
        raise ValueError(
            f"Physicochemical table missing features: {missing_phys}"
        )

    # -----------------------------------------------------------------
    # Add ProteoCast feature columns
    # -----------------------------------------------------------------
    missing_pc_feat = [
        c for c in PROTEOCAST_FEATURES if c not in pc_feat.columns
    ]
    if missing_pc_feat:
        raise ValueError(
            f"ProteoCast feature table missing columns: {missing_pc_feat}"
        )

    pc_feature_block = pc_feat[
        ["d2deep_row_id"] + PROTEOCAST_FEATURES
    ].copy()

    master = master.merge(
        pc_feature_block,
        on="d2deep_row_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    # -----------------------------------------------------------------
    # Add selected ProteoCast QC columns with pc_qc_ prefix
    # -----------------------------------------------------------------
    missing_qc = [
        c for c in PROTEOCAST_QC_COLUMNS if c not in pc_qc.columns
    ]
    if missing_qc:
        raise ValueError(
            f"ProteoCast QC table missing columns: {missing_qc}"
        )

    qc_block = pc_qc[
        ["d2deep_row_id"] + PROTEOCAST_QC_COLUMNS
    ].copy()

    qc_block = qc_block.rename(
        columns={
            c: f"pc_qc_{c}"
            for c in PROTEOCAST_QC_COLUMNS
        }
    )

    master = master.merge(
        qc_block,
        on="d2deep_row_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    # -----------------------------------------------------------------
    # Simple availability masks for later modelling
    # -----------------------------------------------------------------
    master["proteocast_core_available"] = (
        master["pc_qc_core_qc_pass"]
        .fillna(False)
        .astype(bool)
    )

    master["proteocast_structure_available"] = (
        master["pc_qc_structure_qc_pass"]
        .fillna(False)
        .astype(bool)
    )

    # Region availability is determined independently from core/structure.
    master["proteocast_region_available"] = (
        master["gemme_segment_mean"].notna()
        & master["plddt_segment_mean"].notna()
    )

    # -----------------------------------------------------------------
    # Final invariants
    # -----------------------------------------------------------------
    if len(master) != n:
        raise AssertionError(
            f"Master row count changed: expected {n}, got {len(master)}"
        )

    if not np.array_equal(
        master["d2deep_row_id"].to_numpy(),
        expected_row_id,
    ):
        raise AssertionError("Master row order changed after merge.")

    # Label distribution must be unchanged.
    original_label_counts = (
        d2d["label"]
        .value_counts(dropna=False)
        .sort_index()
        .to_dict()
    )
    master_label_counts = (
        master["label"]
        .value_counts(dropna=False)
        .sort_index()
        .to_dict()
    )

    if original_label_counts != master_label_counts:
        raise AssertionError("Label distribution changed after merge.")

    # -----------------------------------------------------------------
    # Duplicate mutation audit
    # -----------------------------------------------------------------
    duplicate_key = [
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
    ]

    dup_stats = (
        master
        .groupby(duplicate_key, dropna=False)
        .agg(
            duplicate_count=("label", "size"),
            label_nunique=("label", "nunique"),
            labels=("label", lambda x: ";".join(map(str, sorted(set(x))))),
            row_ids=(
                "d2deep_row_id",
                lambda x: ";".join(map(str, x.tolist()))
            ),
        )
        .reset_index()
    )

    duplicate_audit = dup_stats[
        dup_stats["duplicate_count"] > 1
    ].copy()

    duplicate_audit["conflicting_label"] = (
        duplicate_audit["label_nunique"] > 1
    )

    duplicate_audit.to_csv(
        duplicate_audit_csv,
        index=False,
    )

    # -----------------------------------------------------------------
    # Save master
    # -----------------------------------------------------------------
    master.to_csv(master_csv, index=False)

    summary = {
        "rows": int(len(master)),
        "columns": int(len(master.columns)),
        "unique_uniprot": int(master["uniprot"].nunique()),
        "label_counts": {
            str(k): int(v)
            for k, v in master["label"]
            .value_counts(dropna=False)
            .sort_index()
            .items()
        },
        "feature_groups": {
            "physicochemical_features": len(
                PHYSICOCHEMICAL_FEATURES
            ),
            "proteocast_feature_columns": len(
                PROTEOCAST_FEATURES
            ),
            "proteocast_qc_columns": len(
                PROTEOCAST_QC_COLUMNS
            ),
        },
        "proteocast_coverage": {
            "core_available_rows": int(
                master["proteocast_core_available"].sum()
            ),
            "core_missing_rows": int(
                (~master["proteocast_core_available"]).sum()
            ),
            "structure_available_rows": int(
                master["proteocast_structure_available"].sum()
            ),
            "region_available_rows": int(
                master["proteocast_region_available"].sum()
            ),
        },
        "duplicate_audit": {
            "duplicate_mutation_groups": int(
                len(duplicate_audit)
            ),
            "conflicting_label_groups": int(
                duplicate_audit["conflicting_label"].sum()
                if len(duplicate_audit)
                else 0
            ),
        },
        "outputs": {
            "master_csv": str(master_csv),
            "duplicate_audit_csv": str(
                duplicate_audit_csv
            ),
        },
    }

    summary_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print()
    print("=" * 80)
    print("RESULT")
    print("=" * 80)
    print(f"Rows preserved:                    {len(master)}")
    print(f"Final columns:                     {len(master.columns)}")
    print(f"Unique UniProt IDs:                {master['uniprot'].nunique()}")
    print()
    print("[ProteoCast coverage]")
    print(
        f"Core available:                    "
        f"{int(master['proteocast_core_available'].sum())} / {len(master)}"
    )
    print(
        f"Structure available:               "
        f"{int(master['proteocast_structure_available'].sum())} / {len(master)}"
    )
    print(
        f"Region available:                  "
        f"{int(master['proteocast_region_available'].sum())} / {len(master)}"
    )
    print()
    print("[Duplicate mutation audit]")
    print(
        f"Duplicate mutation groups:         "
        f"{len(duplicate_audit)}"
    )
    print(
        f"Conflicting-label groups:          "
        f"{int(duplicate_audit['conflicting_label'].sum()) if len(duplicate_audit) else 0}"
    )
    print()
    print("[OUTPUT]")
    print(master_csv)
    print(summary_json)
    print(duplicate_audit_csv)
    print()
    print("Next: review duplicate/conflicting labels, then build train/val/test splits.")


if __name__ == "__main__":
    main()
