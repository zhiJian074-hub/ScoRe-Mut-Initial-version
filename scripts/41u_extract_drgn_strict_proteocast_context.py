#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41U
Extract raw ProteoCast biological context for the final
strict context-ready DRGN subset.

IMPORTANT
---------
This script intentionally reuses the project's validated production
ProteoCast extractor implementation:

    04_extract_proteocast_features_final.py

Therefore DRGN external features use the SAME biological feature
definitions as the BioD2Deep training data.

No scaling / categorical encoding is performed here.

Inputs
------
1)
data/interim/drgn_proteocast_strict_manifest/
    drgn_proteocast_strict_ready.csv

2)
data/features/biod2deep/external/drgn/
    drgn_biod2deep_base_master.csv

3)
Existing ProteoCast job folders

Outputs
-------
data/features/biod2deep/external/drgn/

    drgn_proteocast_context_strict_raw.csv
    drgn_proteocast_context_strict_raw.npz
    drgn_proteocast_context_strict_qc.csv

    drgn_biod2deep_strict_master.csv

    drgn_proteocast_full_context_ready.csv
    drgn_proteocast_context_summary.json
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

STRICT_READY = (
    PROJECT_ROOT
    / "data/interim/drgn_proteocast_strict_manifest"
    / "drgn_proteocast_strict_ready.csv"
)

BASE_MASTER = (
    PROJECT_ROOT
    / "data/features/biod2deep/external/drgn"
    / "drgn_biod2deep_base_master.csv"
)

OUTDIR = (
    PROJECT_ROOT
    / "data/features/biod2deep/external/drgn"
)


EXTRACTOR_CANDIDATES = [
    PROJECT_ROOT
    / "scripts/data/04_extract_proteocast_features_final.py",

    PROJECT_ROOT
    / "scripts/04_extract_proteocast_features_final.py",
]


# ============================================================
# Frozen BioD2Deep feature groups
# ============================================================

LOCAL_EVO_COLS = [
    "gemme_variant_score",
    "gemme_mean",
    "local_confidence",
]

SEMANTIC_COLS = [
    "variant_class",
    "residue_class",
]

STRUCTURE_COLS = [
    "burial_weight",
    "plddt",
]

REGION_COLS = [
    "gemme_segment_mean",
    "gemme_segment_state",
    "plddt_segment_mean",
    "plddt_segment_state",
]

TRACEABILITY_COLS = [
    "proteocast_uniprot",
    "mapping_source",
    "proteocast_position",
    "proteocast_mutation_key",
    "pdb_pos",
]


# ============================================================
# Helpers
# ============================================================

def normalize_text(value):

    if pd.isna(value):
        return ""

    s = str(value).strip()

    if s.lower() in {
        "",
        "nan",
        "none",
        "null",
    }:
        return ""

    return s


def finite(value):

    try:
        return bool(
            np.isfinite(
                float(value)
            )
        )

    except Exception:
        return False


def bool_to_float(value):

    if pd.isna(value):
        return np.nan

    if isinstance(
        value,
        (bool, np.bool_),
    ):
        return float(
            value
        )

    s = str(
        value
    ).strip().lower()

    if s in {
        "true",
        "1",
        "yes",
        "y",
    }:
        return 1.0

    if s in {
        "false",
        "0",
        "no",
        "n",
    }:
        return 0.0

    return np.nan


# ============================================================
# Import validated training-time ProteoCast extractor
# ============================================================

def load_production_extractor():

    existing = [
        path
        for path
        in EXTRACTOR_CANDIDATES
        if path.exists()
    ]

    if not existing:

        searched = "\n".join(
            f"  - {x}"
            for x
            in EXTRACTOR_CANDIDATES
        )

        raise FileNotFoundError(
            "Validated ProteoCast production extractor "
            "was not found.\n"
            "Searched:\n"
            f"{searched}"
        )

    path = existing[0]

    print(
        "Production extractor:",
        path
    )

    spec = (
        importlib.util.spec_from_file_location(
            "biod2deep_proteocast_production",
            path,
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot import: {path}"
        )

    module = (
        importlib.util.module_from_spec(
            spec
        )
    )

    spec.loader.exec_module(
        module
    )

    required = [
        "ProteoCastJob",
        "safe_float",
        "to_bool",
        "norm_id",
    ]

    missing = [
        name
        for name
        in required
        if not hasattr(
            module,
            name,
        )
    ]

    if missing:

        raise RuntimeError(
            "Production extractor interface changed. "
            f"Missing: {missing}"
        )

    return module


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 116)
    print(
        "STAGE 41U — EXTRACT STRICT DRGN "
        "PROTEOCAST BIOLOGICAL CONTEXT"
    )
    print("=" * 116)

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for path in [
        STRICT_READY,
        BASE_MASTER,
    ]:

        if not path.exists():
            raise FileNotFoundError(
                path
            )

    pc_module = (
        load_production_extractor()
    )

    ProteoCastJob = (
        pc_module.ProteoCastJob
    )

    safe_float = (
        pc_module.safe_float
    )

    to_bool = (
        pc_module.to_bool
    )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    print()
    print(
        "[1/5] LOADING STRICT MANIFEST"
    )

    manifest = pd.read_csv(
        STRICT_READY
    ).reset_index(
        drop=True
    )

    master = pd.read_csv(
        BASE_MASTER
    ).reset_index(
        drop=True
    )

    if len(
        manifest
    ) != 2578:

        raise RuntimeError(
            f"Expected 2578 strict rows, "
            f"got {len(manifest)}"
        )

    if len(
        master
    ) != 3603:

        raise RuntimeError(
            f"Expected 3603 DRGN rows, "
            f"got {len(master)}"
        )

    if not manifest[
        "context_ready"
    ].astype(bool).all():

        raise RuntimeError(
            "Strict manifest contains "
            "context_ready=False rows."
        )

    print(
        "Strict mutations:",
        len(
            manifest
        )
    )

    print(
        "Strict proteins:",
        manifest[
            "uniprot"
        ].nunique()
    )

    print(
        "Exact:",
        int(
            manifest[
                "final_status"
            ]
            .eq(
                "STRICT_READY_EXACT"
            )
            .sum()
        )
    )

    print(
        "Base reuse:",
        int(
            manifest[
                "final_status"
            ]
            .eq(
                "STRICT_READY_BASE_REUSE"
            )
            .sum()
        )
    )

    # --------------------------------------------------------
    # Protein cache
    # --------------------------------------------------------

    print()
    print(
        "[2/5] EXTRACTING CONTEXT"
    )

    cache = {}

    feature_rows = []
    qc_rows = []

    for context_row, r in (
        manifest.iterrows()
    ):

        feature_row = int(
            r[
                "feature_row"
            ]
        )

        source_row = int(
            r[
                "source_row"
            ]
        )

        uid = normalize_text(
            r[
                "uniprot"
            ]
        ).upper()

        target_uid = normalize_text(
            r[
                "target_job_uniprot"
            ]
        ).upper()

        mutation_key = normalize_text(
            r[
                "proteocast_mutation"
            ]
        ).upper()

        position = int(
            r[
                "position"
            ]
        )

        aa_orig = normalize_text(
            r[
                "AA_orig"
            ]
        ).upper()

        aa_targ = normalize_text(
            r[
                "AA_targ"
            ]
        ).upper()

        source_csv_text = (
            normalize_text(
                r[
                    "source_csv"
                ]
            )
        )

        if not source_csv_text:

            raise RuntimeError(
                f"No source_csv for "
                f"{r['mutation_key']}"
            )

        source_csv = Path(
            source_csv_text
        )

        if not source_csv.exists():

            raise FileNotFoundError(
                source_csv
            )

        folder = (
            source_csv.parent
        )

        cache_key = str(
            folder.resolve()
        ).lower()

        if cache_key not in cache:

            cache[
                cache_key
            ] = ProteoCastJob(
                folder
            )

        job = cache[
            cache_key
        ]

        # ====================================================
        # Initialize output
        # ====================================================

        out = {
            "context_row":
                context_row,

            "feature_row":
                feature_row,

            "source_row":
                source_row,

            "mutation_key":
                r[
                    "mutation_key"
                ],

            "uniprot":
                uid,

            "proteocast_uniprot":
                target_uid,

            "mapping_source":
                (
                    "exact_accession"
                    if r[
                        "final_status"
                    ]
                    == "STRICT_READY_EXACT"
                    else
                    "base_reuse_exact_sequence"
                ),

            "proteocast_position":
                position,

            "proteocast_mutation_key":
                mutation_key,

            # Local evolution
            "gemme_variant_score":
                np.nan,

            "gemme_mean":
                np.nan,

            "local_confidence":
                np.nan,

            # Semantic
            "variant_class":
                "",

            "residue_class":
                "",

            # Structure
            "pdb_pos":
                np.nan,

            "rsa_raw":
                np.nan,

            "burial_weight":
                np.nan,

            "plddt":
                np.nan,

            # Region
            "gemme_segment_mean":
                np.nan,

            "gemme_segment_state":
                np.nan,

            "plddt_segment_mean":
                np.nan,

            "plddt_segment_state":
                np.nan,
        }

        qc = {
            "context_row":
                context_row,

            "feature_row":
                feature_row,

            "mutation_key":
                r[
                    "mutation_key"
                ],

            "uniprot":
                uid,

            "proteocast_uniprot":
                target_uid,

            "core_file_available":
                bool(
                    job.has_core
                ),

            "mutation_hit_count":
                0,

            "mutation_found_unique":
                False,

            "proteocast_residue_match":
                False,

            "residue_table_hit_count":
                0,

            "residue_table_found_unique":
                False,

            "structure_mapping_hit_count":
                0,

            "structure_mapped":
                False,

            "rsa_hit_count":
                0,

            "rsa_available":
                False,

            "rsa_aa_match":
                False,

            "plddt_available":
                False,

            "gemme_segment_hit_count":
                0,

            "plddt_segment_hit_count":
                0,

            "local_evo_qc_pass":
                False,

            "semantic_qc_pass":
                False,

            "structure_qc_pass":
                False,

            "region_qc_pass":
                False,

            "full_context_qc_pass":
                False,
        }

        # ====================================================
        # Mutation-level ProteoCast
        # ====================================================

        mut_row, mut_hits = (
            job.lookup_mutation(
                mutation_key
            )
        )

        qc[
            "mutation_hit_count"
        ] = int(
            mut_hits
        )

        qc[
            "mutation_found_unique"
        ] = (
            mut_row is not None
        )

        if mut_row is not None:

            out[
                "gemme_variant_score"
            ] = safe_float(
                mut_row.get(
                    "Variant_score",
                    np.nan,
                )
            )

            local_conf = to_bool(
                mut_row.get(
                    "LocalConfidence",
                    pd.NA,
                )
            )

            out[
                "local_confidence"
            ] = bool_to_float(
                local_conf
            )

            out[
                "variant_class"
            ] = (
                normalize_text(
                    mut_row.get(
                        "Variant_class",
                        "",
                    )
                )
                .lower()
            )

            out[
                "residue_class"
            ] = (
                normalize_text(
                    mut_row.get(
                        "Residue_class",
                        "",
                    )
                )
                .lower()
            )

            pc_residue = safe_float(
                mut_row.get(
                    "Residue",
                    np.nan,
                )
            )

            qc[
                "proteocast_residue_match"
            ] = bool(
                finite(
                    pc_residue
                )
                and
                int(
                    pc_residue
                )
                == position
            )

        # ====================================================
        # Residue-level GEMME mean + pLDDT
        # ====================================================

        res_row, res_hits = (
            job.lookup_residue(
                position
            )
        )

        qc[
            "residue_table_hit_count"
        ] = int(
            res_hits
        )

        qc[
            "residue_table_found_unique"
        ] = (
            res_row is not None
        )

        if res_row is not None:

            out[
                "gemme_mean"
            ] = safe_float(
                res_row.get(
                    "GEMME_mean",
                    np.nan,
                )
            )

            out[
                "plddt"
            ] = safe_float(
                res_row.get(
                    "pLDDT",
                    np.nan,
                )
            )

            qc[
                "plddt_available"
            ] = finite(
                out[
                    "plddt"
                ]
            )

        # ====================================================
        # FASTA position -> PDB position -> RSA
        # ====================================================

        pdb_pos, map_hits = (
            job.fasta_to_pdb(
                position
            )
        )

        qc[
            "structure_mapping_hit_count"
        ] = int(
            map_hits
        )

        if finite(
            pdb_pos
        ):

            out[
                "pdb_pos"
            ] = float(
                pdb_pos
            )

            qc[
                "structure_mapped"
            ] = True

            rsa_row, rsa_hits = (
                job.lookup_rsa(
                    pdb_pos
                )
            )

            qc[
                "rsa_hit_count"
            ] = int(
                rsa_hits
            )

            if rsa_row is not None:

                rsa_raw = safe_float(
                    rsa_row.get(
                        "rsa",
                        np.nan,
                    )
                )

                out[
                    "rsa_raw"
                ] = rsa_raw

                qc[
                    "rsa_available"
                ] = finite(
                    rsa_raw
                )

                if finite(
                    rsa_raw
                ):

                    out[
                        "burial_weight"
                    ] = float(
                        np.clip(
                            1.0
                            - rsa_raw
                            / 100.0,
                            0.0,
                            1.0,
                        )
                    )

                rsa_aa = (
                    normalize_text(
                        rsa_row.get(
                            "aa",
                            "",
                        )
                    )
                    .upper()
                )

                qc[
                    "rsa_aa_match"
                ] = (
                    bool(
                        rsa_aa
                    )
                    and
                    rsa_aa
                    == aa_orig
                )

        # ====================================================
        # Regional context
        # ====================================================

        (
            g_mean,
            g_state,
            g_hits,
        ) = job.lookup_segment(
            position,
            "GEMME",
        )

        out[
            "gemme_segment_mean"
        ] = g_mean

        out[
            "gemme_segment_state"
        ] = g_state

        qc[
            "gemme_segment_hit_count"
        ] = int(
            g_hits
        )

        (
            p_mean,
            p_state,
            p_hits,
        ) = job.lookup_segment(
            position,
            "pLDDT",
        )

        out[
            "plddt_segment_mean"
        ] = p_mean

        out[
            "plddt_segment_state"
        ] = p_state

        qc[
            "plddt_segment_hit_count"
        ] = int(
            p_hits
        )

        # ====================================================
        # Final QC
        # ====================================================

        qc[
            "local_evo_qc_pass"
        ] = bool(
            qc[
                "core_file_available"
            ]
            and
            qc[
                "mutation_found_unique"
            ]
            and
            qc[
                "proteocast_residue_match"
            ]
            and
            qc[
                "residue_table_found_unique"
            ]
            and
            finite(
                out[
                    "gemme_variant_score"
                ]
            )
            and
            finite(
                out[
                    "gemme_mean"
                ]
            )
            and
            finite(
                out[
                    "local_confidence"
                ]
            )
        )

        qc[
            "semantic_qc_pass"
        ] = bool(
            out[
                "variant_class"
            ]
            and
            out[
                "residue_class"
            ]
        )

        qc[
            "structure_qc_pass"
        ] = bool(
            qc[
                "structure_mapped"
            ]
            and
            qc[
                "rsa_available"
            ]
            and
            qc[
                "rsa_aa_match"
            ]
            and
            qc[
                "plddt_available"
            ]
            and
            finite(
                out[
                    "burial_weight"
                ]
            )
        )

        qc[
            "region_qc_pass"
        ] = bool(
            qc[
                "gemme_segment_hit_count"
            ]
            == 1
            and
            qc[
                "plddt_segment_hit_count"
            ]
            == 1
            and
            finite(
                out[
                    "gemme_segment_mean"
                ]
            )
            and
            finite(
                out[
                    "gemme_segment_state"
                ]
            )
            and
            finite(
                out[
                    "plddt_segment_mean"
                ]
            )
            and
            finite(
                out[
                    "plddt_segment_state"
                ]
            )
        )

        qc[
            "full_context_qc_pass"
        ] = bool(
            qc[
                "local_evo_qc_pass"
            ]
            and
            qc[
                "semantic_qc_pass"
            ]
            and
            qc[
                "structure_qc_pass"
            ]
            and
            qc[
                "region_qc_pass"
            ]
        )

        feature_rows.append(
            out
        )

        qc_rows.append(
            qc
        )

        if (
            context_row + 1
        ) % 500 == 0:

            print(
                f"[INFO] "
                f"{context_row + 1}/{len(manifest)} "
                f"| loaded jobs={len(cache)}"
            )

    # --------------------------------------------------------
    # DataFrames
    # --------------------------------------------------------

    print()
    print(
        "[3/5] STRICT QC"
    )

    features = pd.DataFrame(
        feature_rows
    )

    qc = pd.DataFrame(
        qc_rows
    )

    if len(
        features
    ) != 2578:

        raise RuntimeError(
            "Feature row count changed."
        )

    if len(
        qc
    ) != 2578:

        raise RuntimeError(
            "QC row count changed."
        )

    if not np.array_equal(
        features[
            "context_row"
        ].to_numpy(
            np.int64
        ),
        np.arange(
            2578,
            dtype=np.int64,
        ),
    ):

        raise RuntimeError(
            "context_row ordering changed."
        )

    if not np.array_equal(
        features[
            "feature_row"
        ].to_numpy(
            np.int64
        ),
        manifest[
            "feature_row"
        ].to_numpy(
            np.int64
        ),
    ):

        raise RuntimeError(
            "feature_row alignment changed."
        )

    # Stage41T guaranteed exact mutation readiness.
    # Therefore a local-evolution failure here means either
    # source data changed or extractor consistency broke.
    local_evo_pass = int(
        qc[
            "local_evo_qc_pass"
        ].sum()
    )

    semantic_pass = int(
        qc[
            "semantic_qc_pass"
        ].sum()
    )

    structure_pass = int(
        qc[
            "structure_qc_pass"
        ].sum()
    )

    region_pass = int(
        qc[
            "region_qc_pass"
        ].sum()
    )

    full_pass = int(
        qc[
            "full_context_qc_pass"
        ].sum()
    )

    print(
        "Local evolution PASS:",
        f"{local_evo_pass}/2578"
    )

    print(
        "Semantic PASS:",
        f"{semantic_pass}/2578"
    )

    print(
        "Structure PASS:",
        f"{structure_pass}/2578"
    )

    print(
        "Region PASS:",
        f"{region_pass}/2578"
    )

    print(
        "Full context PASS:",
        f"{full_pass}/2578"
    )

    if local_evo_pass != 2578:

        raise RuntimeError(
            "STOP: strict-ready rows failed "
            "local-evolution extraction."
        )

    if semantic_pass != 2578:

        raise RuntimeError(
            "STOP: strict-ready rows failed "
            "semantic extraction."
        )

    # --------------------------------------------------------
    # Save CSV / NPZ
    # --------------------------------------------------------

    print()
    print(
        "[4/5] SAVING RAW FEATURE BLOCKS"
    )

    feature_csv = (
        OUTDIR
        / "drgn_proteocast_context_strict_raw.csv"
    )

    qc_csv = (
        OUTDIR
        / "drgn_proteocast_context_strict_qc.csv"
    )

    npz_path = (
        OUTDIR
        / "drgn_proteocast_context_strict_raw.npz"
    )

    full_ready_csv = (
        OUTDIR
        / "drgn_proteocast_full_context_ready.csv"
    )

    features.to_csv(
        feature_csv,
        index=False,
    )

    qc.to_csv(
        qc_csv,
        index=False,
    )

    full_ready = features.loc[
        qc[
            "full_context_qc_pass"
        ].to_numpy(
            bool
        )
    ].copy()

    full_ready.to_csv(
        full_ready_csv,
        index=False,
    )

    X_local_evo = (
        features[
            LOCAL_EVO_COLS
        ]
        .to_numpy(
            dtype=np.float32
        )
    )

    X_structure = (
        features[
            STRUCTURE_COLS
        ]
        .to_numpy(
            dtype=np.float32
        )
    )

    X_region = (
        features[
            REGION_COLS
        ]
        .to_numpy(
            dtype=np.float32
        )
    )

    variant_class = (
        features[
            "variant_class"
        ]
        .astype(str)
        .to_numpy(
            dtype=str
        )
    )

    residue_class = (
        features[
            "residue_class"
        ]
        .astype(str)
        .to_numpy(
            dtype=str
        )
    )

    np.savez_compressed(
        npz_path,

        X_local_evo_raw=
            X_local_evo,

        X_structure_raw=
            X_structure,

        X_region_raw=
            X_region,

        variant_class=
            variant_class,

        residue_class=
            residue_class,

        local_evo_mask=
            qc[
                "local_evo_qc_pass"
            ]
            .to_numpy(
                dtype=bool
            ),

        semantic_mask=
            qc[
                "semantic_qc_pass"
            ]
            .to_numpy(
                dtype=bool
            ),

        structure_mask=
            qc[
                "structure_qc_pass"
            ]
            .to_numpy(
                dtype=bool
            ),

        region_mask=
            qc[
                "region_qc_pass"
            ]
            .to_numpy(
                dtype=bool
            ),

        full_context_mask=
            qc[
                "full_context_qc_pass"
            ]
            .to_numpy(
                dtype=bool
            ),

        feature_rows=
            features[
                "feature_row"
            ]
            .to_numpy(
                dtype=np.int64
            ),

        source_rows=
            features[
                "source_row"
            ]
            .to_numpy(
                dtype=np.int64
            ),
    )

    # --------------------------------------------------------
    # Build strict BioD2Deep master
    # --------------------------------------------------------

    strict_master_path = (
        OUTDIR
        / "drgn_biod2deep_strict_master.csv"
    )

    context_feature_cols = (
        TRACEABILITY_COLS
        +
        LOCAL_EVO_COLS
        +
        SEMANTIC_COLS
        +
        [
            "rsa_raw",
        ]
        +
        STRUCTURE_COLS
        +
        REGION_COLS
    )

    context_merge = (
        features[
            [
                "feature_row",
            ]
            +
            context_feature_cols
        ]
        .copy()
    )

    strict_master = (
        master.merge(
            context_merge,
            on="feature_row",
            how="inner",
            validate="one_to_one",
        )
        .sort_values(
            "feature_row"
        )
        .reset_index(
            drop=True
        )
    )

    if len(
        strict_master
    ) != 2578:

        raise RuntimeError(
            "Strict master row count mismatch."
        )

    strict_master.to_csv(
        strict_master_path,
        index=False,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print(
        "[5/5] SUMMARY"
    )

    summary = {
        "stage":
            "41U",

        "strict_mutations":
            2578,

        "strict_proteins":
            int(
                features[
                    "uniprot"
                ].nunique()
            ),

        "local_evolution_pass":
            local_evo_pass,

        "semantic_pass":
            semantic_pass,

        "structure_pass":
            structure_pass,

        "region_pass":
            region_pass,

        "full_context_pass":
            full_pass,

        "feature_blocks": {
            "local_evolution":
                LOCAL_EVO_COLS,

            "semantic":
                SEMANTIC_COLS,

            "structure":
                STRUCTURE_COLS,

            "region":
                REGION_COLS,
        },

        "normalization":
            (
                "NONE. External inference must reuse "
                "training-fitted preprocessing."
            ),

        "categorical_encoding":
            (
                "NONE. External inference must reuse "
                "training-fitted semantic encoders."
            ),

        "production_extractor":
            str(
                pc_module.__file__
            ),

        "outputs": {
            "context_csv":
                str(
                    feature_csv
                ),

            "context_npz":
                str(
                    npz_path
                ),

            "qc_csv":
                str(
                    qc_csv
                ),

            "full_context_ready":
                str(
                    full_ready_csv
                ),

            "strict_master":
                str(
                    strict_master_path
                ),
        },
    }

    summary_path = (
        OUTDIR
        / "drgn_proteocast_context_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 116)
    print(
        "STAGE 41U SUMMARY"
    )
    print("=" * 116)

    print(
        "Strict mutations:",
        2578
    )

    print(
        "Strict proteins:",
        features[
            "uniprot"
        ].nunique()
    )

    print(
        "Local evolution:",
        f"{local_evo_pass}/2578"
    )

    print(
        "Semantic:",
        f"{semantic_pass}/2578"
    )

    print(
        "Structure:",
        f"{structure_pass}/2578"
    )

    print(
        "Region:",
        f"{region_pass}/2578"
    )

    print(
        "Full context:",
        f"{full_pass}/2578"
    )

    print()
    print(
        "Local evo shape:",
        X_local_evo.shape
    )

    print(
        "Structure shape:",
        X_structure.shape
    )

    print(
        "Region shape:",
        X_region.shape
    )

    print()
    print(
        "Strict master:",
        strict_master_path
    )

    print(
        "NPZ:",
        npz_path
    )

    print(
        "QC:",
        qc_csv
    )

    print(
        "Summary:",
        summary_path
    )

    print()
    print(
        "STAGE 41U: COMPLETE"
    )

    print("=" * 116)


if __name__ == "__main__":

    main()