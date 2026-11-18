#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
27a_audit_proteocast_training_features.py

Stage 27A — Audit ProteoCast-derived biological context before model fusion.

Purpose
-------
Before adding ProteoCast into BioPhys-D2Deep, verify:
1) which ProteoCast fields are present in the 6608-row training pool;
2) non-missing coverage of every field;
3) complete availability of each biological-context group;
4) coverage in Row / Mutation-grouped / Canonical-grouped train/val splits;
5) simple descriptive statistics for continuous fields;
6) categorical level counts.

No model training is performed.

Expected inputs
---------------
data/processed/training/d2deep_training_pool_2200.csv
data/processed/splits/d2deep_split_indices_seed42.npz

Outputs
-------
outputs/final/seed45/proteocast_stage0_audit/
    proteocast_field_coverage.csv
    proteocast_group_coverage.csv
    proteocast_split_coverage.csv
    proteocast_continuous_summary.csv
    proteocast_categorical_counts.csv
    proteocast_audit_summary.json

Run
---
python scripts/27a_audit_proteocast_training_features.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
POOL_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "training"
    / "d2deep_training_pool_2200.csv"
)
SPLIT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "splits"
    / "d2deep_split_indices_seed42.npz"
)

OUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "final"
    / "seed45"
    / "proteocast_stage0_audit"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_ROWS = 6608

# ---------------------------------------------------------------------
# ProteoCast fields already extracted into the master/training pool.
# ---------------------------------------------------------------------
FIELD_GROUPS = {
    "local_evolution_core": [
        "gemme_variant_score",
        "gemme_mean",
        "local_confidence",
    ],
    "evolution_classes": [
        "variant_class",
        "residue_class",
    ],
    "structure_core": [
        "rsa_raw",
        "burial_weight",
        "plddt",
        "aligned",
    ],
    "structure_derived": [
        "rsa_x_gemme",
        "structure_weight_from_output",
    ],
    "region_context": [
        "gemme_segment_mean",
        "gemme_segment_state",
        "plddt_segment_mean",
        "plddt_segment_state",
    ],
}

CONTINUOUS_FIELDS = [
    "gemme_variant_score",
    "gemme_mean",
    "rsa_raw",
    "burial_weight",
    "plddt",
    "rsa_x_gemme",
    "structure_weight_from_output",
    "gemme_segment_mean",
    "gemme_segment_state",
    "plddt_segment_mean",
    "plddt_segment_state",
]

CATEGORICAL_FIELDS = [
    "local_confidence",
    "variant_class",
    "residue_class",
    "aligned",
]

PROTOCOL_PREFIX = {
    "row_stratified": "row",
    "mutation_grouped": "mutation",
    "canonical_grouped": "canonical",
}


def usable_mask(series: pd.Series) -> pd.Series:
    """
    Generic "usable" mask:
    - numeric columns: finite numeric value
    - non-numeric columns: non-null and non-empty/non-placeholder string
    """
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() >= series.notna().sum() * 0.95:
        return pd.Series(np.isfinite(numeric.to_numpy(float)), index=series.index)

    s = series.astype("string")
    bad = s.isna() | s.str.strip().str.lower().isin(
        {"", "nan", "none", "na", "n/a", "<na>"}
    )
    return ~bad


def group_complete_mask(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for c in cols:
        if c not in df.columns:
            return pd.Series(False, index=df.index)
        mask &= usable_mask(df[c])
    return mask


def continuous_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in CONTINUOUS_FIELDS:
        if c not in df.columns:
            rows.append({
                "field": c,
                "present": False,
                "n": 0,
                "mean": np.nan,
                "std": np.nan,
                "min": np.nan,
                "q25": np.nan,
                "median": np.nan,
                "q75": np.nan,
                "max": np.nan,
            })
            continue

        x = pd.to_numeric(df[c], errors="coerce")
        x = x[np.isfinite(x)]
        if len(x) == 0:
            rows.append({
                "field": c,
                "present": True,
                "n": 0,
                "mean": np.nan,
                "std": np.nan,
                "min": np.nan,
                "q25": np.nan,
                "median": np.nan,
                "q75": np.nan,
                "max": np.nan,
            })
            continue

        rows.append({
            "field": c,
            "present": True,
            "n": int(len(x)),
            "mean": float(x.mean()),
            "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "min": float(x.min()),
            "q25": float(x.quantile(0.25)),
            "median": float(x.median()),
            "q75": float(x.quantile(0.75)),
            "max": float(x.max()),
        })
    return pd.DataFrame(rows)


def main():
    if not POOL_PATH.exists():
        raise FileNotFoundError(POOL_PATH)
    if not SPLIT_PATH.exists():
        raise FileNotFoundError(SPLIT_PATH)

    df = pd.read_csv(POOL_PATH).reset_index(drop=True)
    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} training rows, found {len(df)}."
        )

    print("=" * 110)
    print("STAGE 27A — PROTEOCAST TRAINING FEATURE AUDIT")
    print("=" * 110)
    print(f"Training pool: {POOL_PATH}")
    print(f"Rows         : {len(df)}")
    print()

    # -----------------------------------------------------------------
    # Field-level coverage
    # -----------------------------------------------------------------
    all_fields = []
    for cols in FIELD_GROUPS.values():
        for c in cols:
            if c not in all_fields:
                all_fields.append(c)

    field_rows = []
    for c in all_fields:
        present = c in df.columns
        if present:
            mask = usable_mask(df[c])
            n = int(mask.sum())
        else:
            n = 0

        field_rows.append({
            "field": c,
            "present": present,
            "available_n": n,
            "missing_n": int(len(df) - n),
            "coverage": float(n / len(df)),
        })

    field_cov = pd.DataFrame(field_rows)
    field_cov.to_csv(
        OUT_DIR / "proteocast_field_coverage.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -----------------------------------------------------------------
    # Group-level coverage
    # -----------------------------------------------------------------
    group_rows = []
    group_masks = {}
    for group, cols in FIELD_GROUPS.items():
        mask = group_complete_mask(df, cols)
        group_masks[group] = mask
        group_rows.append({
            "group": group,
            "fields": " | ".join(cols),
            "complete_n": int(mask.sum()),
            "incomplete_n": int((~mask).sum()),
            "complete_fraction": float(mask.mean()),
        })

    group_cov = pd.DataFrame(group_rows)
    group_cov.to_csv(
        OUT_DIR / "proteocast_group_coverage.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -----------------------------------------------------------------
    # Split-level coverage
    # -----------------------------------------------------------------
    splits = np.load(SPLIT_PATH)
    split_rows = []

    for protocol, prefix in PROTOCOL_PREFIX.items():
        train_idx = splits[f"{prefix}_train_idx"].astype(np.int64)
        val_idx = splits[f"{prefix}_val_idx"].astype(np.int64)

        for split_name, idx in [("train", train_idx), ("val", val_idx)]:
            for group, mask in group_masks.items():
                sub = mask.iloc[idx]
                split_rows.append({
                    "protocol": protocol,
                    "split": split_name,
                    "group": group,
                    "rows": int(len(idx)),
                    "complete_n": int(sub.sum()),
                    "complete_fraction": float(sub.mean()),
                })

    split_cov = pd.DataFrame(split_rows)
    split_cov.to_csv(
        OUT_DIR / "proteocast_split_coverage.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -----------------------------------------------------------------
    # Continuous summaries
    # -----------------------------------------------------------------
    cont = continuous_summary(df)
    cont.to_csv(
        OUT_DIR / "proteocast_continuous_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -----------------------------------------------------------------
    # Categorical counts
    # -----------------------------------------------------------------
    cat_rows = []
    for c in CATEGORICAL_FIELDS:
        if c not in df.columns:
            cat_rows.append({
                "field": c,
                "value": "<MISSING_COLUMN>",
                "count": 0,
                "fraction": 0.0,
            })
            continue

        s = df[c].astype("string").fillna("<NA>")
        vc = s.value_counts(dropna=False)
        for value, count in vc.items():
            cat_rows.append({
                "field": c,
                "value": str(value),
                "count": int(count),
                "fraction": float(count / len(df)),
            })

    cat = pd.DataFrame(cat_rows)
    cat.to_csv(
        OUT_DIR / "proteocast_categorical_counts.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -----------------------------------------------------------------
    # Key recommendation-ready summary
    # -----------------------------------------------------------------
    local_core = group_masks["local_evolution_core"]
    structure_core = group_masks["structure_core"]
    region_core = group_masks["region_context"]

    summary = {
        "rows": int(len(df)),
        "field_coverage": {
            r["field"]: {
                "available_n": int(r["available_n"]),
                "coverage": float(r["coverage"]),
            }
            for _, r in field_cov.iterrows()
        },
        "group_coverage": {
            r["group"]: {
                "complete_n": int(r["complete_n"]),
                "complete_fraction": float(r["complete_fraction"]),
            }
            for _, r in group_cov.iterrows()
        },
        "recommended_first_block": {
            "name": "local_evolution_core",
            "fields": FIELD_GROUPS["local_evolution_core"],
            "complete_n": int(local_core.sum()),
            "complete_fraction": float(local_core.mean()),
        },
        "later_blocks": {
            "structure_core_complete_n": int(structure_core.sum()),
            "region_context_complete_n": int(region_core.sum()),
        },
    }

    (OUT_DIR / "proteocast_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # -----------------------------------------------------------------
    # Console report
    # -----------------------------------------------------------------
    print("FIELD COVERAGE")
    print("-" * 110)
    print(field_cov.to_string(index=False))

    print("\nGROUP COVERAGE")
    print("-" * 110)
    print(group_cov.to_string(index=False))

    print("\nSPLIT COVERAGE")
    print("-" * 110)
    print(split_cov.to_string(index=False))

    print("\nRECOMMENDED FIRST FUSION BLOCK")
    print("-" * 110)
    print("gemme_variant_score + gemme_mean + local_confidence")
    print(
        f"Complete rows: {int(local_core.sum())}/{len(df)} "
        f"({local_core.mean()*100:.2f}%)"
    )

    print("\nOutputs:")
    for p in sorted(OUT_DIR.iterdir()):
        print(" ", p)

    print("=" * 110)


if __name__ == "__main__":
    main()
