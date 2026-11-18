#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
40a_audit_final_five_gene_biod2deep_readiness.py

Stage 40A — Final Five-Gene BioD2Deep Readiness Audit
======================================================

Purpose
-------
Before evaluating the FINAL frozen BioD2Deep model on the established
five-gene ClinVar development benchmark, verify that the same 594 mutations
have all biological-context fields required by the final model.

Established benchmark
---------------------
Genes:
    AR, BRAF, CHEK2, PTEN, TP53

Expected counts:
    AR    111
    BRAF   77
    CHEK2   9
    PTEN  164
    TP53  233
    TOTAL 594

Final BioD2Deep predictor requires
----------------------------------
D2Deep:
    official/reproduced 2200D external D2Deep features

PhysChem:
    WT/MUT/DELTA × five physicochemical properties = 15D

Local Evolution:
    gemme_variant_score
    gemme_mean
    local_confidence

Structure Core:
    burial_weight
    plddt

Evolution Semantic Expert:
    variant_class
    residue_class

Regional Context Expert:
    gemme_segment_mean
    gemme_segment_state
    plddt_segment_mean
    plddt_segment_state

Not required as predictors
--------------------------
rsa_raw
rsa_x_gemme
aligned
structure_weight_from_output
pdb_pos
mapping identifiers

These remain QC / interpretation fields.

What this script does
---------------------
1. Load and validate the established 594-row five-gene benchmark.
2. Validate external D2Deep 2200D features.
3. Find the existing external PhysChem table.
4. Search plausible project locations for a table containing five-gene
   ProteoCast/BioD2Deep biological context.
5. Merge biological context by mutation_key.
6. Report coverage by field and by gene.
7. Audit training-pool membership:
       seen protein + seen mutation
       seen protein + unseen mutation
       unseen protein + unseen mutation
   This is only descriptive here and prepares the later hierarchical
   generalization case study.
8. Save a final merged audit table when possible.

IMPORTANT
---------
This script performs NO model training and NO performance evaluation.
It is a data-readiness/QC stage only.

Run
---
python scripts/40a_audit_final_five_gene_biod2deep_readiness.py

Optional explicit context file
------------------------------
python scripts/40a_audit_final_five_gene_biod2deep_readiness.py \
    --context-file path/to/five_gene_proteocast_features.csv

Outputs
-------
outputs/final/five_gene_biod2deep/readiness/
    five_gene_biod2deep_readiness_rows.csv
    field_coverage.csv
    gene_coverage.csv
    generalization_membership.csv
    candidate_context_files.csv
    readiness_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# =============================================================================
# Frozen benchmark definition
# =============================================================================

GENE_ORDER = [
    "AR",
    "BRAF",
    "CHEK2",
    "PTEN",
    "TP53",
]

EXPECTED_COUNTS = {
    "AR": 111,
    "BRAF": 77,
    "CHEK2": 9,
    "PTEN": 164,
    "TP53": 233,
}

EXPECTED_TOTAL = sum(
    EXPECTED_COUNTS.values()
)

GENE_TO_UNIPROT = {
    "AR": "P10275",
    "BRAF": "P15056",
    "CHEK2": "O96017",
    "PTEN": "P60484",
    "TP53": "P04637",
}

PROPERTIES = [
    "steric_parameter",
    "polarizability",
    "volume",
    "hydrophobicity",
    "isoelectric_pt",
]

PHYS_COLS = []
for p in PROPERTIES:
    PHYS_COLS += [
        f"WT_{p}",
        f"MUT_{p}",
        f"DELTA_{p}",
    ]

LOCAL_EVOLUTION_FIELDS = [
    "gemme_variant_score",
    "gemme_mean",
    "local_confidence",
]

STRUCTURE_CORE_FIELDS = [
    "burial_weight",
    "plddt",
]

EVOLUTION_SEMANTIC_FIELDS = [
    "variant_class",
    "residue_class",
]

REGIONAL_FIELDS = [
    "gemme_segment_mean",
    "gemme_segment_state",
    "plddt_segment_mean",
    "plddt_segment_state",
]

FINAL_CONTEXT_FIELDS = (
    LOCAL_EVOLUTION_FIELDS
    + STRUCTURE_CORE_FIELDS
    + EVOLUTION_SEMANTIC_FIELDS
    + REGIONAL_FIELDS
)

QC_OPTIONAL_FIELDS = [
    "rsa_raw",
    "rsa_x_gemme",
    "aligned",
    "structure_weight_from_output",
    "pdb_pos",
    "proteocast_uniprot",
    "mapping_source",
    "proteocast_position",
    "proteocast_mutation_key",
]


# =============================================================================
# Helpers
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )

    p.add_argument(
        "--context-file",
        type=Path,
        default=None,
        help=(
            "Optional explicit five-gene ProteoCast/BioD2Deep context table. "
            "If omitted, the project is searched automatically."
        ),
    )

    return p.parse_args()


def normalize_mutation_key_series(
    df: pd.DataFrame,
) -> pd.Series:
    """
    Produce canonical key:
        UNIPROT_A123B
    """

    if "mutation_key" in df.columns:
        raw = (
            df["mutation_key"]
            .astype("string")
            .fillna("")
            .astype(str)
            .str.strip()
        )

        # If it already looks like P04637_R175H, keep it.
        if raw.str.contains("_", regex=False).mean() > 0.8:
            return raw

    if "proteocast_mutation_key" in df.columns:
        raw = (
            df["proteocast_mutation_key"]
            .astype("string")
            .fillna("")
            .astype(str)
            .str.strip()
        )

        if raw.str.contains("_", regex=False).mean() > 0.8:
            return raw

    # Common mutation text + explicit UniProt.
    mutation_col = None

    for c in [
        "Mutation",
        "mutation",
        "protein_change",
    ]:
        if c in df.columns:
            mutation_col = c
            break

    uniprot_col = None

    for c in [
        "uniprot",
        "proteocast_uniprot",
        "UniProt",
        "uniprot_id",
    ]:
        if c in df.columns:
            uniprot_col = c
            break

    if mutation_col is not None and uniprot_col is not None:
        mut = (
            df[mutation_col]
            .astype("string")
            .fillna("")
            .astype(str)
            .str.strip()
        )

        uid = (
            df[uniprot_col]
            .astype("string")
            .fillna("")
            .astype(str)
            .str.strip()
        )

        return uid + "_" + mut

    required = [
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
    ]

    if all(
        c in df.columns
        for c in required
    ):
        pos = (
            pd.to_numeric(
                df["position"],
                errors="coerce",
            )
            .fillna(-1)
            .astype(int)
            .astype(str)
        )

        return (
            df["uniprot"]
            .astype(str)
            .str.strip()
            + "_"
            + df["AA_orig"]
            .astype(str)
            .str.upper()
            .str.strip()
            + pos
            + df["AA_targ"]
            .astype(str)
            .str.upper()
            .str.strip()
        )

    raise ValueError(
        "Could not construct mutation_key from available columns."
    )


def load_benchmark(
    root: Path,
) -> Tuple[pd.DataFrame, Path]:

    candidates = [
        (
            root
            / "data/processed/external/five_gene_clinvar"
            / "five_gene_mutation_clean_binary_unique.csv"
        ),
        (
            root
            / "data/features/d2deep/external/five_gene_clinvar"
            / "five_gene_clean_features_with_official_outputs.csv"
        ),
        (
            root
            / "data/features/d2deep/external/five_gene_clinvar"
            / "five_gene_clean_feature_index.csv"
        ),
    ]

    existing = [
        p
        for p in candidates
        if p.exists()
    ]

    if not existing:
        raise FileNotFoundError(
            "Could not find established five-gene benchmark. Tried:\n"
            + "\n".join(
                str(p)
                for p in candidates
            )
        )

    path = existing[0]

    df = pd.read_csv(
        path
    ).reset_index(
        drop=True
    )

    required = [
        "source_gene",
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
        "binary_label",
    ]

    missing = [
        c
        for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Benchmark missing required columns: {missing}"
        )

    df = df.copy()

    df["source_gene"] = (
        df["source_gene"]
        .astype(str)
        .str.strip()
    )

    df["uniprot"] = (
        df["uniprot"]
        .astype(str)
        .str.strip()
    )

    df["AA_orig"] = (
        df["AA_orig"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    df["AA_targ"] = (
        df["AA_targ"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    df["position"] = pd.to_numeric(
        df["position"],
        errors="raise",
    ).astype(
        int
    )

    df["binary_label"] = pd.to_numeric(
        df["binary_label"],
        errors="raise",
    ).astype(
        int
    )

    df["mutation_key"] = normalize_mutation_key_series(
        df
    )

    if df["mutation_key"].duplicated().any():
        dups = df.loc[
            df["mutation_key"].duplicated(
                keep=False
            )
        ]

        raise ValueError(
            "Established five-gene benchmark is expected to contain unique "
            "mutations, but duplicate mutation_key values were found:\n"
            + dups[
                [
                    "source_gene",
                    "mutation_key",
                    "binary_label",
                ]
            ]
            .head(20)
            .to_string(
                index=False
            )
        )

    return df, path


def validate_established_benchmark(
    benchmark: pd.DataFrame,
) -> Dict:

    counts = (
        benchmark[
            "source_gene"
        ]
        .value_counts()
        .to_dict()
    )

    problems = []

    if len(
        benchmark
    ) != EXPECTED_TOTAL:
        problems.append(
            f"Expected total {EXPECTED_TOTAL}, got {len(benchmark)}"
        )

    for gene, expected in EXPECTED_COUNTS.items():
        observed = int(
            counts.get(
                gene,
                0,
            )
        )

        if observed != expected:
            problems.append(
                f"{gene}: expected {expected}, got {observed}"
            )

    for gene, uid in GENE_TO_UNIPROT.items():
        sub = benchmark.loc[
            benchmark[
                "source_gene"
            ].eq(
                gene
            )
        ]

        unexpected = sorted(
            set(
                sub[
                    "uniprot"
                ].astype(
                    str
                )
            )
            - {
                uid
            }
        )

        if unexpected:
            problems.append(
                f"{gene}: unexpected UniProt IDs {unexpected}"
            )

    if problems:
        raise ValueError(
            "Five-gene benchmark definition changed unexpectedly:\n"
            + "\n".join(
                problems
            )
        )

    return {
        "total_rows": int(
            len(
                benchmark
            )
        ),
        "gene_counts": {
            gene: int(
                counts.get(
                    gene,
                    0,
                )
            )
            for gene in GENE_ORDER
        },
        "label0": int(
            (
                benchmark[
                    "binary_label"
                ]
                == 0
            ).sum()
        ),
        "label1": int(
            (
                benchmark[
                    "binary_label"
                ]
                == 1
            ).sum()
        ),
    }


def validate_d2deep_external(
    root: Path,
    n_expected: int,
) -> Dict:

    npz_path = (
        root
        / "data/features/d2deep/external/five_gene_clinvar"
        / "five_gene_clean_2200.npz"
    )

    if not npz_path.exists():
        return {
            "ready": False,
            "path": str(
                npz_path
            ),
            "reason": "missing",
        }

    d = np.load(
        npz_path
    )

    if "X" not in d.files:
        return {
            "ready": False,
            "path": str(
                npz_path
            ),
            "reason": "X array missing",
        }

    X = d[
        "X"
    ]

    return {
        "ready": bool(
            X.shape
            == (
                n_expected,
                2200,
            )
        ),
        "path": str(
            npz_path
        ),
        "shape": [
            int(
                x
            )
            for x in X.shape
        ],
    }


def find_physchem_table(
    root: Path,
    benchmark: pd.DataFrame,
) -> Tuple[Optional[pd.DataFrame], Optional[Path]]:

    candidates = [
        (
            root
            / "outputs/external/five_gene_clinvar/physchem_gated"
            / "mutation_grouped_split42_model45"
            / "external_physchem_15d_raw_and_z.csv"
        ),
        (
            root
            / "outputs/external/five_gene_clinvar/physchem_gated"
            / "mutation_grouped_split42_model42"
            / "external_physchem_15d_raw_and_z.csv"
        ),
    ]

    # recursive fallback
    ext_root = (
        root
        / "outputs/external/five_gene_clinvar"
    )

    if ext_root.exists():
        candidates += list(
            ext_root.rglob(
                "external_physchem_15d_raw_and_z.csv"
            )
        )

    seen = set()

    for path in candidates:
        if path in seen:
            continue

        seen.add(
            path
        )

        if not path.exists():
            continue

        try:
            df = pd.read_csv(
                path
            ).reset_index(
                drop=True
            )

            if not all(
                c in df.columns
                for c in PHYS_COLS
            ):
                continue

            if len(
                df
            ) != len(
                benchmark
            ):
                continue

            return df, path

        except Exception:
            continue

    return None, None


def candidate_context_paths(
    root: Path,
) -> List[Path]:

    roots = [
        root
        / "data/processed/external/five_gene_clinvar",
        root
        / "data/interim/proteocast",
        root
        / "data/processed/master",
        root
        / "data/processed",
        root
        / "outputs/external/five_gene_clinvar",
    ]

    patterns = [
        "*five*gene*.csv",
        "*proteocast*.csv",
        "*master*.csv",
        "*context*.csv",
        "*feature*.csv",
    ]

    paths = []

    for r in roots:
        if not r.exists():
            continue

        for pattern in patterns:
            paths += list(
                r.rglob(
                    pattern
                )
            )

    # unique and avoid huge irrelevant training physchem tables when possible
    unique = []

    seen = set()

    for p in paths:
        try:
            rp = p.resolve()
        except Exception:
            rp = p

        if rp in seen:
            continue

        seen.add(
            rp
        )

        unique.append(
            p
        )

    return unique


def inspect_context_candidate(
    path: Path,
    benchmark_keys: set,
) -> Dict:

    result = {
        "path": str(
            path
        ),
        "read_ok": False,
        "n_rows": None,
        "n_final_fields_present": 0,
        "final_fields_present": "",
        "has_mutation_key": False,
        "benchmark_key_overlap": 0,
    }

    try:
        df = pd.read_csv(
            path
        )

        result[
            "read_ok"
        ] = True

        result[
            "n_rows"
        ] = int(
            len(
                df
            )
        )

        present = [
            c
            for c in FINAL_CONTEXT_FIELDS
            if c in df.columns
        ]

        result[
            "n_final_fields_present"
        ] = len(
            present
        )

        result[
            "final_fields_present"
        ] = ";".join(
            present
        )

        try:
            keys = normalize_mutation_key_series(
                df
            )

            result[
                "has_mutation_key"
            ] = True

            result[
                "benchmark_key_overlap"
            ] = int(
                len(
                    benchmark_keys
                    & set(
                        keys.astype(
                            str
                        )
                    )
                )
            )

        except Exception:
            pass

    except Exception as e:
        result[
            "error"
        ] = (
            f"{type(e).__name__}: {e}"
        )

    return result


def choose_context_file(
    root: Path,
    benchmark: pd.DataFrame,
    explicit: Optional[Path],
) -> Tuple[
    Optional[pd.DataFrame],
    Optional[Path],
    pd.DataFrame,
]:

    benchmark_keys = set(
        benchmark[
            "mutation_key"
        ].astype(
            str
        )
    )

    if explicit is not None:
        path = (
            explicit
            if explicit.is_absolute()
            else root
            / explicit
        )

        if not path.exists():
            raise FileNotFoundError(
                path
            )

        audit = inspect_context_candidate(
            path,
            benchmark_keys,
        )

        audit_df = pd.DataFrame(
            [
                audit
            ]
        )

        if not audit[
            "read_ok"
        ]:
            raise ValueError(
                f"Could not read explicit context file: {path}"
            )

        df = pd.read_csv(
            path
        )

        return (
            df,
            path,
            audit_df,
        )

    paths = candidate_context_paths(
        root
    )

    audits = [
        inspect_context_candidate(
            p,
            benchmark_keys,
        )
        for p in paths
    ]

    audit_df = pd.DataFrame(
        audits
    )

    if audit_df.empty:
        return (
            None,
            None,
            audit_df,
        )

    eligible = audit_df.loc[
        audit_df[
            "read_ok"
        ]
        & (
            audit_df[
                "n_final_fields_present"
            ]
            > 0
        )
        & (
            audit_df[
                "benchmark_key_overlap"
            ]
            > 0
        )
    ].copy()

    if eligible.empty:
        return (
            None,
            None,
            audit_df,
        )

    eligible = eligible.sort_values(
        [
            "benchmark_key_overlap",
            "n_final_fields_present",
        ],
        ascending=[
            False,
            False,
        ],
    )

    best_path = Path(
        eligible.iloc[
            0
        ][
            "path"
        ]
    )

    return (
        pd.read_csv(
            best_path
        ),
        best_path,
        audit_df,
    )


def merge_context(
    benchmark: pd.DataFrame,
    context: pd.DataFrame,
) -> pd.DataFrame:

    context = context.copy()

    context[
        "mutation_key"
    ] = normalize_mutation_key_series(
        context
    )

    keep_cols = [
        "mutation_key",
    ]

    for c in (
        FINAL_CONTEXT_FIELDS
        + QC_OPTIONAL_FIELDS
    ):
        if (
            c in context.columns
            and c not in keep_cols
        ):
            keep_cols.append(
                c
            )

    context = context[
        keep_cols
    ].copy()

    # Prefer first duplicate only for audit merge, but expose duplicate count.
    dup_counts = (
        context[
            "mutation_key"
        ]
        .value_counts()
    )

    context[
        "context_duplicate_count"
    ] = (
        context[
            "mutation_key"
        ]
        .map(
            dup_counts
        )
        .astype(
            int
        )
    )

    context = (
        context.sort_values(
            "context_duplicate_count"
        )
        .drop_duplicates(
            "mutation_key",
            keep="first",
        )
    )

    merged = benchmark.merge(
        context,
        on="mutation_key",
        how="left",
        validate="one_to_one",
    )

    return merged


def field_coverage_table(
    merged: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for field in FINAL_CONTEXT_FIELDS:
        if field not in merged.columns:
            n = 0
        else:
            s = merged[
                field
            ]

            if field in [
                "variant_class",
                "residue_class",
                "gemme_segment_state",
                "plddt_segment_state",
                "local_confidence",
            ]:
                n = int(
                    (
                        s.astype(
                            "string"
                        )
                        .notna()
                        & s.astype(
                            "string"
                        )
                        .str.strip()
                        .ne("")
                    ).sum()
                )
            else:
                n = int(
                    pd.to_numeric(
                        s,
                        errors="coerce",
                    )
                    .notna()
                    .sum()
                )

        rows.append({
            "field": field,
            "n_available": n,
            "n_total": int(
                len(
                    merged
                )
            ),
            "coverage": (
                n
                / len(
                    merged
                )
            ),
            "required_for_final_predictor": True,
        })

    return pd.DataFrame(
        rows
    )


def gene_coverage_table(
    merged: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for gene in GENE_ORDER:
        sub = merged.loc[
            merged[
                "source_gene"
            ].eq(
                gene
            )
        ].copy()

        row = {
            "gene": gene,
            "n": int(
                len(
                    sub
                )
            ),
        }

        all_ok = np.ones(
            len(
                sub
            ),
            dtype=bool,
        )

        for field in FINAL_CONTEXT_FIELDS:
            if field not in sub.columns:
                ok = np.zeros(
                    len(
                        sub
                    ),
                    dtype=bool,
                )
            elif field in [
                "variant_class",
                "residue_class",
                "gemme_segment_state",
                "plddt_segment_state",
                "local_confidence",
            ]:
                ok = (
                    sub[
                        field
                    ]
                    .astype(
                        "string"
                    )
                    .notna()
                    & sub[
                        field
                    ]
                    .astype(
                        "string"
                    )
                    .str.strip()
                    .ne("")
                ).to_numpy(
                    dtype=bool
                )
            else:
                ok = (
                    pd.to_numeric(
                        sub[
                            field
                        ],
                        errors="coerce",
                    )
                    .notna()
                    .to_numpy(
                        dtype=bool
                    )
                )

            all_ok &= ok

        row[
            "n_complete_final_context"
        ] = int(
            all_ok.sum()
        )

        row[
            "complete_context_coverage"
        ] = (
            float(
                all_ok.mean()
            )
            if len(
                sub
            )
            else np.nan
        )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def training_membership(
    root: Path,
    benchmark: pd.DataFrame,
) -> pd.DataFrame:

    train_path = (
        root
        / "data/processed/training"
        / "d2deep_training_pool_2200.csv"
    )

    if not train_path.exists():
        raise FileNotFoundError(
            train_path
        )

    train = pd.read_csv(
        train_path
    )

    train = train.copy()

    train[
        "mutation_key"
    ] = normalize_mutation_key_series(
        train
    )

    train_mutations = set(
        train[
            "mutation_key"
        ].astype(
            str
        )
    )

    # Protein identity for the later hierarchy:
    # prefer canonical ID, otherwise UniProt.
    if "uni_canonical" in train.columns:
        train_proteins = set(
            train[
                "uni_canonical"
            ]
            .astype(
                "string"
            )
            .dropna()
            .astype(
                str
            )
            .str.strip()
        )
    else:
        train_proteins = set(
            train[
                "uniprot"
            ]
            .astype(
                str
            )
            .str.strip()
        )

    out = benchmark[
        [
            "source_gene",
            "uniprot",
            "mutation_key",
            "binary_label",
        ]
    ].copy()

    out[
        "mutation_seen_in_training_pool"
    ] = out[
        "mutation_key"
    ].isin(
        train_mutations
    )

    # For the five-gene external benchmark, use mapped UniProt as protein-level
    # membership reference if canonical ID is not directly present.
    out[
        "protein_seen_in_training_pool"
    ] = out[
        "uniprot"
    ].astype(
        str
    ).isin(
        train_proteins
    )

    def category(r):
        p = bool(
            r[
                "protein_seen_in_training_pool"
            ]
        )
        m = bool(
            r[
                "mutation_seen_in_training_pool"
            ]
        )

        if p and m:
            return "seen_protein_seen_mutation"

        if p and not m:
            return "seen_protein_unseen_mutation"

        if not p and not m:
            return "unseen_protein_unseen_mutation"

        # Logically unusual but keep visible instead of silently collapsing.
        return "unseen_protein_seen_mutation_inconsistent"

    out[
        "generalization_membership"
    ] = out.apply(
        category,
        axis=1,
    )

    return out


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()

    root = args.project_root.resolve()

    out_dir = (
        root
        / "outputs/final/five_gene_biod2deep/readiness"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 150)
    print(
        "STAGE 40A — FINAL FIVE-GENE BIOD2DEEP READINESS AUDIT"
    )
    print("=" * 150)

    # -------------------------------------------------------------------------
    # Established benchmark
    # -------------------------------------------------------------------------

    benchmark, benchmark_path = load_benchmark(
        root
    )

    benchmark_info = validate_established_benchmark(
        benchmark
    )

    print()
    print(
        "ESTABLISHED BENCHMARK"
    )
    print(
        "-" * 150
    )
    print(
        f"path  : {benchmark_path}"
    )
    print(
        f"rows  : {len(benchmark)}"
    )
    print(
        benchmark[
            "source_gene"
        ]
        .value_counts()
        .reindex(
            GENE_ORDER
        )
        .to_string()
    )

    # -------------------------------------------------------------------------
    # D2Deep readiness
    # -------------------------------------------------------------------------

    d2deep_status = validate_d2deep_external(
        root,
        len(
            benchmark
        ),
    )

    # -------------------------------------------------------------------------
    # PhysChem readiness
    # -------------------------------------------------------------------------

    phys_df, phys_path = find_physchem_table(
        root,
        benchmark,
    )

    physchem_ready = (
        phys_df is not None
        and all(
            c in phys_df.columns
            for c in PHYS_COLS
        )
        and len(
            phys_df
        )
        == len(
            benchmark
        )
    )

    # -------------------------------------------------------------------------
    # ProteoCast / final context readiness
    # -------------------------------------------------------------------------

    context_df, context_path, candidate_audit = choose_context_file(
        root,
        benchmark,
        args.context_file,
    )

    candidate_audit.to_csv(
        out_dir
        / "candidate_context_files.csv",
        index=False,
    )

    if context_df is None:
        merged = benchmark.copy()

        for c in FINAL_CONTEXT_FIELDS:
            merged[
                c
            ] = np.nan

        context_selected = None

    else:
        merged = merge_context(
            benchmark,
            context_df,
        )

        context_selected = str(
            context_path
        )

    field_cov = field_coverage_table(
        merged
    )

    gene_cov = gene_coverage_table(
        merged
    )

    # -------------------------------------------------------------------------
    # Generalization membership
    # -------------------------------------------------------------------------

    membership = training_membership(
        root,
        benchmark,
    )

    membership_counts = (
        membership[
            "generalization_membership"
        ]
        .value_counts()
        .rename_axis(
            "generalization_membership"
        )
        .reset_index(
            name="n"
        )
    )

    membership = membership.merge(
        merged.drop(
            columns=[
                c
                for c in [
                    "source_gene",
                    "uniprot",
                    "binary_label",
                ]
                if c in merged.columns
            ]
        ),
        on="mutation_key",
        how="left",
        validate="one_to_one",
    )

    # -------------------------------------------------------------------------
    # Complete context mask
    # -------------------------------------------------------------------------

    complete = np.ones(
        len(
            merged
        ),
        dtype=bool,
    )

    for field in FINAL_CONTEXT_FIELDS:
        if field not in merged.columns:
            complete[:] = False
            continue

        if field in [
            "variant_class",
            "residue_class",
            "gemme_segment_state",
            "plddt_segment_state",
            "local_confidence",
        ]:
            ok = (
                merged[
                    field
                ]
                .astype(
                    "string"
                )
                .notna()
                & merged[
                    field
                ]
                .astype(
                    "string"
                )
                .str.strip()
                .ne("")
            ).to_numpy(
                dtype=bool
            )
        else:
            ok = (
                pd.to_numeric(
                    merged[
                        field
                    ],
                    errors="coerce",
                )
                .notna()
                .to_numpy(
                    dtype=bool
                )
            )

        complete &= ok

    merged[
        "complete_final_biod2deep_context"
    ] = complete.astype(
        int
    )

    # -------------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------------

    row_path = (
        out_dir
        / "five_gene_biod2deep_readiness_rows.csv"
    )

    field_path = (
        out_dir
        / "field_coverage.csv"
    )

    gene_path = (
        out_dir
        / "gene_coverage.csv"
    )

    membership_path = (
        out_dir
        / "generalization_membership.csv"
    )

    merged.to_csv(
        row_path,
        index=False,
    )

    field_cov.to_csv(
        field_path,
        index=False,
    )

    gene_cov.to_csv(
        gene_path,
        index=False,
    )

    membership.to_csv(
        membership_path,
        index=False,
    )

    context_complete_n = int(
        complete.sum()
    )

    final_ready = bool(
        d2deep_status.get(
            "ready",
            False,
        )
        and physchem_ready
        and context_complete_n
        == len(
            benchmark
        )
    )

    summary = {
        "experiment": (
            "Stage 40A - Final Five-Gene BioD2Deep Readiness Audit"
        ),
        "benchmark": {
            "path": str(
                benchmark_path
            ),
            **benchmark_info,
        },
        "d2deep_2200": d2deep_status,
        "physchem": {
            "ready": bool(
                physchem_ready
            ),
            "path": (
                str(
                    phys_path
                )
                if phys_path is not None
                else None
            ),
            "required_fields": PHYS_COLS,
        },
        "context": {
            "selected_file": context_selected,
            "required_fields": FINAL_CONTEXT_FIELDS,
            "n_complete_rows": context_complete_n,
            "coverage": float(
                context_complete_n
                / len(
                    benchmark
                )
            ),
        },
        "generalization_membership_counts": (
            membership_counts.to_dict(
                orient="records"
            )
        ),
        "ready_for_final_five_gene_biod2deep_inference": final_ready,
        "next_action": (
            "Run Stage 40B final five-gene multi-seed inference."
            if final_ready
            else (
                "Generate/merge missing ProteoCast biological-context fields "
                "for the established 594 five-gene mutations; do not change "
                "the benchmark definition."
            )
        ),
    }

    summary_path = (
        out_dir
        / "readiness_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # Console report
    # -------------------------------------------------------------------------

    print()
    print(
        "CORE INPUT READINESS"
    )
    print(
        "-" * 150
    )
    print(
        f"D2Deep 2200D : {'READY' if d2deep_status.get('ready') else 'NOT READY'}"
    )
    print(
        f"PhysChem 15D : {'READY' if physchem_ready else 'NOT READY'}"
    )
    print(
        f"Bio-context  : {context_complete_n}/{len(benchmark)} "
        f"({context_complete_n / len(benchmark):.2%}) complete"
    )
    print(
        f"Context file : {context_selected}"
    )

    print()
    print(
        "FINAL CONTEXT FIELD COVERAGE"
    )
    print(
        "-" * 150
    )
    print(
        field_cov.to_string(
            index=False
        )
    )

    print()
    print(
        "PER-GENE COMPLETE CONTEXT COVERAGE"
    )
    print(
        "-" * 150
    )
    print(
        gene_cov.to_string(
            index=False
        )
    )

    print()
    print(
        "GENERALIZATION MEMBERSHIP"
    )
    print(
        "-" * 150
    )
    print(
        membership_counts.to_string(
            index=False
        )
    )

    print()
    print(
        "FINAL READINESS"
    )
    print(
        "-" * 150
    )
    print(
        "READY FOR STAGE 40B"
        if final_ready
        else "NOT YET READY FOR STAGE 40B"
    )
    print(
        summary[
            "next_action"
        ]
    )

    print()
    print(
        "SAVED FILES"
    )
    print(
        "-" * 150
    )

    for p in [
        row_path,
        field_path,
        gene_path,
        membership_path,
        out_dir
        / "candidate_context_files.csv",
        summary_path,
    ]:
        print(
            p
        )

    print("=" * 150)


if __name__ == "__main__":
    main()
