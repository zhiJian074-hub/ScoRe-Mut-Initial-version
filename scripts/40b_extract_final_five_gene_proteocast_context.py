#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
40b_extract_final_five_gene_proteocast_context.py

Stage 40B — Extract Final BioD2Deep Context for the Five-Gene Benchmark
=======================================================================

Scientific purpose
------------------
Stage 40A showed:

    D2Deep 2200D : READY
    PhysChem 15D : READY
    Bio-context  : 133 / 594 complete

Importantly, all 594 benchmark variants belong to proteins already seen in
the D2Deep training pool:

    seen protein + seen mutation   = 133
    seen protein + unseen mutation = 461

Therefore the 22.39% coverage observed from d2deep_plus_master.csv does NOT
necessarily mean ProteoCast biological context is unavailable for the other
461 variants. The master table is indexed by the original D2Deep training
rows, whereas each existing ProteoCast protein job contains a full
mutation/residue/region landscape.

This script directly reuses the EXISTING ProteoCast job folders for the five
proteins and extracts final BioD2Deep context for all 594 benchmark mutations.

No model training occurs.
No benchmark rows are dropped.
No label information is used to generate features.

Five genes
----------
AR     P10275    111
BRAF   P15056     77
CHEK2  O96017      9
PTEN   P60484    164
TP53   P04637    233
TOTAL             594

Required final BioD2Deep context
--------------------------------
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

Additional QC / interpretation fields are also extracted:
    pdb_pos
    rsa_raw
    rsa_x_gemme
    structure_weight_from_output
    aligned

Key safety rule
---------------
Even though the external benchmark uses the same UniProt accession as the
ProteoCast job, the script does NOT blindly assume the requested mutation is
valid. Every mutation is checked against the ProteoCast mutation landscape:

    benchmark AA_orig + position + AA_targ
        -> exact ProteoCast Mutation key
        -> unique hit
        -> ProteoCast Residue matches requested position

This gives us a direct position/mutation consistency check.

Inputs
------
data/processed/external/five_gene_clinvar/
    five_gene_mutation_clean_binary_unique.csv

data/raw/proteocast/proteocast_jobs/
    P10275/
    P15056/
    O96017/
    P60484/
    P04637/

Optional:
data/processed/master/d2deep_plus_master.csv
    used ONLY for agreement QC on the 133 already-seen mutations.

Outputs
-------
data/processed/external/five_gene_clinvar/
    five_gene_proteocast_context_final.csv
    five_gene_biod2deep_final_input_table.csv

outputs/final/five_gene_biod2deep/context_preparation/
    five_gene_proteocast_qc.csv
    field_coverage.csv
    gene_coverage.csv
    master_overlap_agreement.csv
    missing_context_rows.csv
    context_preparation_summary.json

Run
---
python scripts/40b_extract_final_five_gene_proteocast_context.py

Optional custom jobs folder
---------------------------
python scripts/40b_extract_final_five_gene_proteocast_context.py `
    --jobs-dir "D:/path/to/proteocast_jobs"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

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

NUMERIC_FINAL_FIELDS = {
    "gemme_variant_score",
    "gemme_mean",
    "burial_weight",
    "plddt",
    "gemme_segment_mean",
    "gemme_segment_state",
    "plddt_segment_mean",
    "plddt_segment_state",
}

CATEGORICAL_FINAL_FIELDS = {
    "local_confidence",
    "variant_class",
    "residue_class",
}

OPTIONAL_QC_FEATURE_FIELDS = [
    "pdb_pos",
    "rsa_raw",
    "rsa_x_gemme",
    "structure_weight_from_output",
    "aligned",
]

MASTER_COMPARE_NUMERIC = [
    "gemme_variant_score",
    "gemme_mean",
    "burial_weight",
    "plddt",
    "gemme_segment_mean",
    "gemme_segment_state",
    "plddt_segment_mean",
    "plddt_segment_state",
]

MASTER_COMPARE_CATEGORICAL = [
    "local_confidence",
    "variant_class",
    "residue_class",
]


# =============================================================================
# Basic helpers
# =============================================================================

def norm_id(value: Any) -> str:
    if pd.isna(value):
        return ""

    s = str(value).strip()

    if s.lower() in {"", "nan", "none", "null"}:
        return ""

    return s


def to_bool(value: Any):
    if pd.isna(value):
        return pd.NA

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    s = str(value).strip().lower()

    if s in {"true", "1", "yes", "y", "t"}:
        return True

    if s in {"false", "0", "no", "n", "f"}:
        return False

    return pd.NA


def safe_float(value: Any) -> float:
    try:
        if pd.isna(value):
            return np.nan

        return float(value)

    except Exception:
        return np.nan


def first_match(folder: Path, pattern: str) -> Optional[Path]:
    hits = sorted(folder.glob(pattern))
    return hits[0] if hits else None


def mutation_key(uid: str, aa0: str, pos: int, aa1: str) -> str:
    return f"{uid}_{aa0}{int(pos)}{aa1}"


def local_mutation_key(aa0: str, pos: int, aa1: str) -> str:
    return f"{aa0}{int(pos)}{aa1}"


def value_available(series: pd.Series, field: str) -> pd.Series:
    if field in NUMERIC_FINAL_FIELDS:
        return pd.to_numeric(
            series,
            errors="coerce",
        ).notna()

    s = series.astype("string")

    return (
        s.notna()
        & s.str.strip().ne("")
        & s.str.lower().ne("nan")
        & s.str.lower().ne("none")
    )


# =============================================================================
# ProteoCast protein job
# =============================================================================

class ProteoCastJob:
    """
    Load one ProteoCast protein folder once and reuse it for all mutations.

    This follows the same feature semantics used in the training-set
    production extractor.
    """

    def __init__(self, folder: Path):
        self.folder = folder

        self.main_path = first_match(
            folder,
            "*ProteoCast.csv",
        )

        self.gemme_plddt_path = first_match(
            folder,
            "*GEMME_pLDDT.csv",
        )

        self.segmentation_path = first_match(
            folder,
            "*Segmentation.csv",
        )

        self.mapping_path = first_match(
            folder,
            "mapping_fasta_pdb.csv",
        )

        self.rsa_path = first_match(
            folder,
            "rsa_values.csv",
        )

        self.main = self._read(
            self.main_path
        )

        self.gemme_plddt = self._read(
            self.gemme_plddt_path
        )

        self.segmentation = self._read(
            self.segmentation_path
        )

        self.mapping = self._read(
            self.mapping_path
        )

        self.rsa = self._read(
            self.rsa_path
        )

        self._prepare()

    @staticmethod
    def _read(path: Optional[Path]):
        if path is None or not path.exists():
            return None

        try:
            return pd.read_csv(
                path
            )

        except Exception:
            return None

    def _prepare(self):
        if self.main is not None:
            if "Mutation" in self.main.columns:
                self.main["Mutation"] = (
                    self.main[
                        "Mutation"
                    ]
                    .astype(str)
                    .str.strip()
                )

            if "Residue" in self.main.columns:
                self.main["Residue"] = pd.to_numeric(
                    self.main[
                        "Residue"
                    ],
                    errors="coerce",
                ).astype(
                    "Int64"
                )

        if self.gemme_plddt is not None:
            gp = self.gemme_plddt

            unnamed = [
                c
                for c in gp.columns
                if str(c).lower().startswith(
                    "unnamed"
                )
            ]

            if unnamed:
                gp.drop(
                    columns=unnamed,
                    inplace=True,
                )

            if "Residue" not in gp.columns:
                gp.insert(
                    0,
                    "Residue",
                    np.arange(
                        1,
                        len(gp) + 1,
                    ),
                )

            gp["Residue"] = pd.to_numeric(
                gp[
                    "Residue"
                ],
                errors="coerce",
            ).astype(
                "Int64"
            )

        if self.mapping is not None:
            if "fasta_pos" in self.mapping.columns:
                self.mapping["fasta_pos"] = pd.to_numeric(
                    self.mapping[
                        "fasta_pos"
                    ],
                    errors="coerce",
                ).astype(
                    "Int64"
                )

            if "pdb_pos" in self.mapping.columns:
                self.mapping["pdb_pos"] = pd.to_numeric(
                    self.mapping[
                        "pdb_pos"
                    ],
                    errors="coerce",
                )

        if self.rsa is not None:
            if "residue" in self.rsa.columns:
                self.rsa["residue"] = pd.to_numeric(
                    self.rsa[
                        "residue"
                    ],
                    errors="coerce",
                )

            if "aligned" in self.rsa.columns:
                self.rsa["_aligned_bool"] = self.rsa[
                    "aligned"
                ].map(
                    to_bool
                )

        if self.segmentation is not None:
            for col in [
                "start",
                "end",
                "mean",
                "state",
            ]:
                if col in self.segmentation.columns:
                    self.segmentation[col] = pd.to_numeric(
                        self.segmentation[
                            col
                        ],
                        errors="coerce",
                    )

    @property
    def has_core(self) -> bool:
        return (
            self.main is not None
            and {
                "Mutation",
                "Variant_score",
                "Residue",
            }.issubset(
                self.main.columns
            )
        )

    def lookup_mutation(
        self,
        key: str,
    ):
        if not self.has_core:
            return None, 0

        hits = self.main[
            self.main[
                "Mutation"
            ]
            == key
        ]

        return (
            hits.iloc[
                0
            ]
            if len(
                hits
            )
            == 1
            else None,
            int(
                len(
                    hits
                )
            ),
        )

    def lookup_residue(
        self,
        position: int,
    ):
        if (
            self.gemme_plddt is None
            or "Residue"
            not in self.gemme_plddt.columns
        ):
            return (
                None,
                0,
            )

        hits = self.gemme_plddt[
            self.gemme_plddt[
                "Residue"
            ]
            == int(
                position
            )
        ]

        return (
            hits.iloc[
                0
            ]
            if len(
                hits
            )
            == 1
            else None,
            int(
                len(
                    hits
                )
            ),
        )

    def fasta_to_pdb(
        self,
        position: int,
    ):
        if (
            self.mapping is None
            or "fasta_pos"
            not in self.mapping.columns
            or "pdb_pos"
            not in self.mapping.columns
        ):
            return (
                np.nan,
                0,
            )

        hits = self.mapping[
            self.mapping[
                "fasta_pos"
            ]
            == int(
                position
            )
        ]

        if len(
            hits
        ) != 1:
            return (
                np.nan,
                int(
                    len(
                        hits
                    )
                ),
            )

        return (
            safe_float(
                hits.iloc[
                    0
                ][
                    "pdb_pos"
                ]
            ),
            1,
        )

    def lookup_rsa(
        self,
        pdb_pos: float,
    ):
        if (
            self.rsa is None
            or pd.isna(
                pdb_pos
            )
            or "residue"
            not in self.rsa.columns
        ):
            return (
                None,
                0,
            )

        hits = self.rsa[
            self.rsa[
                "residue"
            ]
            == float(
                pdb_pos
            )
        ]

        if "_aligned_bool" in hits.columns:
            aligned_hits = hits[
                hits[
                    "_aligned_bool"
                ]
                == True
            ]

            if not aligned_hits.empty:
                hits = aligned_hits

        return (
            hits.iloc[
                0
            ]
            if len(
                hits
            )
            >= 1
            else None,
            int(
                len(
                    hits
                )
            ),
        )

    def lookup_segment(
        self,
        position: int,
        kind: str,
    ):
        if self.segmentation is None:
            return (
                np.nan,
                np.nan,
                0,
            )

        required = {
            "start",
            "end",
            "mean",
            "state",
            "type",
        }

        if not required.issubset(
            self.segmentation.columns
        ):
            return (
                np.nan,
                np.nan,
                0,
            )

        hits = self.segmentation[
            (
                self.segmentation[
                    "type"
                ]
                .astype(str)
                .str.upper()
                == kind.upper()
            )
            & (
                self.segmentation[
                    "start"
                ]
                <= position
            )
            & (
                self.segmentation[
                    "end"
                ]
                >= position
            )
        ]

        if len(
            hits
        ) != 1:
            return (
                np.nan,
                np.nan,
                int(
                    len(
                        hits
                    )
                ),
            )

        row = hits.iloc[
            0
        ]

        return (
            safe_float(
                row[
                    "mean"
                ]
            ),
            safe_float(
                row[
                    "state"
                ]
            ),
            1,
        )


# =============================================================================
# Benchmark
# =============================================================================

def load_benchmark(
    root: Path,
) -> Tuple[
    pd.DataFrame,
    Path,
]:

    path = (
        root
        / "data/processed/external/five_gene_clinvar"
        / "five_gene_mutation_clean_binary_unique.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            path
        )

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
            f"Benchmark missing columns: {missing}"
        )

    df["source_gene"] = (
        df[
            "source_gene"
        ]
        .astype(str)
        .str.strip()
    )

    df["uniprot"] = (
        df[
            "uniprot"
        ]
        .astype(str)
        .str.strip()
    )

    df["AA_orig"] = (
        df[
            "AA_orig"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    df["AA_targ"] = (
        df[
            "AA_targ"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    df["position"] = pd.to_numeric(
        df[
            "position"
        ],
        errors="raise",
    ).astype(
        int
    )

    df["binary_label"] = pd.to_numeric(
        df[
            "binary_label"
        ],
        errors="raise",
    ).astype(
        int
    )

    df["mutation_key"] = [
        mutation_key(
            uid,
            aa0,
            pos,
            aa1,
        )
        for uid, aa0, pos, aa1
        in zip(
            df[
                "uniprot"
            ],
            df[
                "AA_orig"
            ],
            df[
                "position"
            ],
            df[
                "AA_targ"
            ],
        )
    ]

    # Hard benchmark invariants.
    if len(
        df
    ) != EXPECTED_TOTAL:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL} rows, got {len(df)}"
        )

    if df[
        "mutation_key"
    ].duplicated().any():
        raise ValueError(
            "Benchmark mutation_key values are not unique."
        )

    counts = (
        df[
            "source_gene"
        ]
        .value_counts()
        .to_dict()
    )

    for gene, expected in EXPECTED_COUNTS.items():
        observed = int(
            counts.get(
                gene,
                0,
            )
        )

        if observed != expected:
            raise ValueError(
                f"{gene}: expected {expected}, got {observed}"
            )

        ids = set(
            df.loc[
                df[
                    "source_gene"
                ]
                == gene,
                "uniprot",
            ]
            .astype(str)
        )

        if ids != {
            GENE_TO_UNIPROT[
                gene
            ]
        }:
            raise ValueError(
                f"{gene}: unexpected UniProt IDs {sorted(ids)}"
            )

    return (
        df,
        path,
    )


# =============================================================================
# Feature extraction
# =============================================================================

def extract_one_row(
    row: pd.Series,
    job: Optional[ProteoCastJob],
    folder: Path,
) -> Tuple[
    Dict[str, Any],
    Dict[str, Any],
]:

    gene = norm_id(
        row[
            "source_gene"
        ]
    )

    uid = norm_id(
        row[
            "uniprot"
        ]
    )

    aa0 = norm_id(
        row[
            "AA_orig"
        ]
    ).upper()

    aa1 = norm_id(
        row[
            "AA_targ"
        ]
    ).upper()

    pos = int(
        row[
            "position"
        ]
    )

    local_key = local_mutation_key(
        aa0,
        pos,
        aa1,
    )

    full_key = mutation_key(
        uid,
        aa0,
        pos,
        aa1,
    )

    feature = {
        "source_gene": gene,
        "uniprot": uid,
        "AA_orig": aa0,
        "position": pos,
        "AA_targ": aa1,
        "binary_label": int(
            row[
                "binary_label"
            ]
        ),
        "mutation_key": full_key,
        "proteocast_mutation_key": local_key,

        # Final predictor context.
        "gemme_variant_score": np.nan,
        "gemme_mean": np.nan,
        "local_confidence": pd.NA,
        "burial_weight": np.nan,
        "plddt": np.nan,
        "variant_class": "",
        "residue_class": "",
        "gemme_segment_mean": np.nan,
        "gemme_segment_state": np.nan,
        "plddt_segment_mean": np.nan,
        "plddt_segment_state": np.nan,

        # QC / interpretation.
        "pdb_pos": np.nan,
        "rsa_raw": np.nan,
        "rsa_x_gemme": np.nan,
        "structure_weight_from_output": np.nan,
        "aligned": pd.NA,
    }

    qc = {
        "source_gene": gene,
        "uniprot": uid,
        "mutation_key": full_key,
        "proteocast_mutation_key": local_key,

        "job_folder": str(
            folder
        ),
        "job_folder_exists": bool(
            folder.is_dir()
        ),
        "core_file_available": False,

        "mutation_hit_count": 0,
        "mutation_found_unique": False,
        "proteocast_residue_match": False,

        "residue_table_hit_count": 0,
        "residue_table_found_unique": False,
        "plddt_available": False,

        "structure_mapping_hit_count": 0,
        "structure_mapped": False,
        "rsa_hit_count": 0,
        "rsa_available": False,
        "rsa_aa_match": False,

        "gemme_segment_hit_count": 0,
        "plddt_segment_hit_count": 0,

        "core_qc_pass": False,
        "structure_qc_pass": False,
        "final_context_complete": False,
    }

    if job is None:
        return (
            feature,
            qc,
        )

    qc[
        "core_file_available"
    ] = bool(
        job.has_core
    )

    # -------------------------------------------------------------------------
    # Mutation-level ProteoCast row
    # -------------------------------------------------------------------------

    mut_row, mut_hits = job.lookup_mutation(
        local_key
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
        feature[
            "gemme_variant_score"
        ] = safe_float(
            mut_row.get(
                "Variant_score",
                np.nan,
            )
        )

        feature[
            "local_confidence"
        ] = to_bool(
            mut_row.get(
                "LocalConfidence",
                pd.NA,
            )
        )

        feature[
            "variant_class"
        ] = norm_id(
            mut_row.get(
                "Variant_class",
                "",
            )
        )

        feature[
            "residue_class"
        ] = norm_id(
            mut_row.get(
                "Residue_class",
                "",
            )
        )

        feature[
            "aligned"
        ] = to_bool(
            mut_row.get(
                "aligned",
                pd.NA,
            )
        )

        feature[
            "rsa_x_gemme"
        ] = safe_float(
            mut_row.get(
                "RSA*Variant_score",
                np.nan,
            )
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
            not pd.isna(
                pc_residue
            )
            and int(
                pc_residue
            )
            == pos
        )

        score = feature[
            "gemme_variant_score"
        ]

        product = feature[
            "rsa_x_gemme"
        ]

        if (
            not pd.isna(
                score
            )
            and not pd.isna(
                product
            )
            and abs(
                score
            )
            > 1e-12
        ):
            feature[
                "structure_weight_from_output"
            ] = (
                product
                / score
            )

    # -------------------------------------------------------------------------
    # Residue-level evolutionary + structure-confidence profile
    # -------------------------------------------------------------------------

    res_row, res_hits = job.lookup_residue(
        pos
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
        feature[
            "gemme_mean"
        ] = safe_float(
            res_row.get(
                "GEMME_mean",
                np.nan,
            )
        )

        feature[
            "plddt"
        ] = safe_float(
            res_row.get(
                "pLDDT",
                np.nan,
            )
        )

        qc[
            "plddt_available"
        ] = bool(
            not pd.isna(
                feature[
                    "plddt"
                ]
            )
        )

    # -------------------------------------------------------------------------
    # FASTA position -> PDB -> RSA
    # -------------------------------------------------------------------------

    pdb_pos, mapping_hits = job.fasta_to_pdb(
        pos
    )

    qc[
        "structure_mapping_hit_count"
    ] = int(
        mapping_hits
    )

    if not pd.isna(
        pdb_pos
    ):
        feature[
            "pdb_pos"
        ] = pdb_pos

        qc[
            "structure_mapped"
        ] = True

        rsa_row, rsa_hits = job.lookup_rsa(
            pdb_pos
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

            feature[
                "rsa_raw"
            ] = rsa_raw

            qc[
                "rsa_available"
            ] = bool(
                not pd.isna(
                    rsa_raw
                )
            )

            if not pd.isna(
                rsa_raw
            ):
                feature[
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

            rsa_aa = norm_id(
                rsa_row.get(
                    "aa",
                    "",
                )
            ).upper()

            qc[
                "rsa_aa_match"
            ] = bool(
                rsa_aa
                and rsa_aa
                == aa0
            )

    # -------------------------------------------------------------------------
    # Regional context
    # -------------------------------------------------------------------------

    g_mean, g_state, g_hits = job.lookup_segment(
        pos,
        "GEMME",
    )

    feature[
        "gemme_segment_mean"
    ] = g_mean

    feature[
        "gemme_segment_state"
    ] = g_state

    qc[
        "gemme_segment_hit_count"
    ] = int(
        g_hits
    )

    p_mean, p_state, p_hits = job.lookup_segment(
        pos,
        "pLDDT",
    )

    feature[
        "plddt_segment_mean"
    ] = p_mean

    feature[
        "plddt_segment_state"
    ] = p_state

    qc[
        "plddt_segment_hit_count"
    ] = int(
        p_hits
    )

    # -------------------------------------------------------------------------
    # QC
    # -------------------------------------------------------------------------

    qc[
        "core_qc_pass"
    ] = bool(
        qc[
            "core_file_available"
        ]
        and qc[
            "mutation_found_unique"
        ]
        and qc[
            "proteocast_residue_match"
        ]
        and qc[
            "residue_table_found_unique"
        ]
    )

    qc[
        "structure_qc_pass"
    ] = bool(
        qc[
            "core_qc_pass"
        ]
        and qc[
            "structure_mapped"
        ]
        and qc[
            "rsa_available"
        ]
        and qc[
            "rsa_aa_match"
        ]
        and qc[
            "plddt_available"
        ]
    )

    return (
        feature,
        qc,
    )


# =============================================================================
# Coverage and agreement
# =============================================================================

def complete_mask(
    df: pd.DataFrame,
) -> np.ndarray:

    mask = np.ones(
        len(
            df
        ),
        dtype=bool,
    )

    for field in FINAL_CONTEXT_FIELDS:
        if field not in df.columns:
            mask[:] = False
            continue

        mask &= value_available(
            df[
                field
            ],
            field,
        ).to_numpy(
            dtype=bool
        )

    return mask


def build_field_coverage(
    df: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for field in FINAL_CONTEXT_FIELDS:
        if field not in df.columns:
            n = 0
        else:
            n = int(
                value_available(
                    df[
                        field
                    ],
                    field,
                ).sum()
            )

        rows.append({
            "field": field,
            "n_available": n,
            "n_total": int(
                len(
                    df
                )
            ),
            "coverage": float(
                n
                / len(
                    df
                )
            ),
        })

    return pd.DataFrame(
        rows
    )


def build_gene_coverage(
    df: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    for gene in GENE_ORDER:
        sub = df.loc[
            df[
                "source_gene"
            ]
            == gene
        ].copy()

        mask = complete_mask(
            sub
        )

        rows.append({
            "gene": gene,
            "n": int(
                len(
                    sub
                )
            ),
            "n_complete_final_context": int(
                mask.sum()
            ),
            "complete_context_coverage": float(
                mask.mean()
            )
            if len(
                sub
            )
            else np.nan,
        })

    return pd.DataFrame(
        rows
    )


def master_mutation_key(
    df: pd.DataFrame,
) -> pd.Series:

    required = [
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
    ]

    if not all(
        c in df.columns
        for c in required
    ):
        raise ValueError(
            "Master table does not have mutation identity columns."
        )

    pos = pd.to_numeric(
        df[
            "position"
        ],
        errors="coerce",
    ).fillna(
        -1
    ).astype(
        int
    ).astype(
        str
    )

    return (
        df[
            "uniprot"
        ]
        .astype(str)
        .str.strip()
        + "_"
        + df[
            "AA_orig"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
        + pos
        + df[
            "AA_targ"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )


def compare_with_master(
    root: Path,
    extracted: pd.DataFrame,
) -> pd.DataFrame:

    master_path = (
        root
        / "data/processed/master"
        / "d2deep_plus_master.csv"
    )

    if not master_path.exists():
        return pd.DataFrame()

    master = pd.read_csv(
        master_path
    )

    master = master.copy()

    master[
        "mutation_key"
    ] = master_mutation_key(
        master
    )

    benchmark_keys = set(
        extracted[
            "mutation_key"
        ]
    )

    master = master.loc[
        master[
            "mutation_key"
        ].isin(
            benchmark_keys
        )
    ].copy()

    # Multiple D2Deep rows may share the same mutation. We only compare a field
    # when all nonmissing master values for that mutation agree.
    collapsed_rows = []

    compare_fields = (
        MASTER_COMPARE_NUMERIC
        + MASTER_COMPARE_CATEGORICAL
    )

    for key, group in master.groupby(
        "mutation_key",
        sort=False,
    ):
        row = {
            "mutation_key": key,
            "master_row_count": int(
                len(
                    group
                )
            ),
        }

        for field in compare_fields:
            if field not in group.columns:
                row[
                    field
                ] = np.nan
                continue

            vals = group[
                field
            ].dropna()

            if len(
                vals
            ) == 0:
                row[
                    field
                ] = np.nan
                continue

            if field in MASTER_COMPARE_NUMERIC:
                nums = pd.to_numeric(
                    vals,
                    errors="coerce",
                ).dropna()

                if len(
                    nums
                ) == 0:
                    row[
                        field
                    ] = np.nan

                elif np.nanmax(
                    nums
                ) - np.nanmin(
                    nums
                ) <= 1e-10:
                    row[
                        field
                    ] = float(
                        nums.iloc[
                            0
                        ]
                    )

                else:
                    row[
                        field
                    ] = np.nan

            else:
                strs = (
                    vals
                    .astype(str)
                    .str.strip()
                    .unique()
                )

                if len(
                    strs
                ) == 1:
                    row[
                        field
                    ] = strs[
                        0
                    ]

                else:
                    row[
                        field
                    ] = np.nan

        collapsed_rows.append(
            row
        )

    collapsed = pd.DataFrame(
        collapsed_rows
    )

    if collapsed.empty:
        return pd.DataFrame()

    merged = extracted[
        [
            "source_gene",
            "mutation_key",
            *compare_fields,
        ]
    ].merge(
        collapsed,
        on="mutation_key",
        how="inner",
        suffixes=(
            "_new",
            "_master",
        ),
    )

    result_rows = []

    for field in compare_fields:
        new_col = f"{field}_new"
        master_col = f"{field}_master"

        if (
            new_col not in merged.columns
            or master_col not in merged.columns
        ):
            continue

        pair = merged[
            [
                "source_gene",
                "mutation_key",
                new_col,
                master_col,
            ]
        ].copy()

        if field in MASTER_COMPARE_NUMERIC:
            a = pd.to_numeric(
                pair[
                    new_col
                ],
                errors="coerce",
            )

            b = pd.to_numeric(
                pair[
                    master_col
                ],
                errors="coerce",
            )

            valid = (
                a.notna()
                & b.notna()
            )

            agree = np.isclose(
                a[
                    valid
                ],
                b[
                    valid
                ],
                rtol=1e-7,
                atol=1e-8,
            )

        else:
            a = (
                pair[
                    new_col
                ]
                .astype("string")
                .str.strip()
            )

            b = (
                pair[
                    master_col
                ]
                .astype("string")
                .str.strip()
            )

            valid = (
                a.notna()
                & b.notna()
            )

            agree = (
                a[
                    valid
                ].astype(
                    str
                ).to_numpy()
                == b[
                    valid
                ].astype(
                    str
                ).to_numpy()
            )

        n_compared = int(
            valid.sum()
        )

        n_agree = int(
            np.sum(
                agree
            )
        )

        result_rows.append({
            "field": field,
            "n_compared": n_compared,
            "n_agree": n_agree,
            "agreement_rate": (
                float(
                    n_agree
                    / n_compared
                )
                if n_compared
                else np.nan
            ),
        })

    return pd.DataFrame(
        result_rows
    )


# =============================================================================
# Training membership
# =============================================================================

def add_training_membership(
    root: Path,
    df: pd.DataFrame,
) -> pd.DataFrame:

    train_path = (
        root
        / "data/processed/training"
        / "d2deep_training_pool_2200.csv"
    )

    if not train_path.exists():
        return df

    train = pd.read_csv(
        train_path
    )

    train[
        "mutation_key"
    ] = master_mutation_key(
        train
    )

    seen_mutations = set(
        train[
            "mutation_key"
        ].astype(
            str
        )
    )

    seen_proteins = set(
        train[
            "uniprot"
        ]
        .astype(str)
        .str.strip()
    )

    out = df.copy()

    out[
        "protein_seen_in_training_pool"
    ] = out[
        "uniprot"
    ].astype(
        str
    ).isin(
        seen_proteins
    )

    out[
        "mutation_seen_in_training_pool"
    ] = out[
        "mutation_key"
    ].isin(
        seen_mutations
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

        return "inconsistent_unseen_protein_seen_mutation"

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
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(
            __file__
        ).resolve().parents[
            1
        ],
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
        else (
            root
            / "data/raw/proteocast/proteocast_jobs"
        )
    )

    if not jobs_dir.exists():
        raise FileNotFoundError(
            jobs_dir
        )

    benchmark, benchmark_path = load_benchmark(
        root
    )

    out_data_dir = (
        root
        / "data/processed/external/five_gene_clinvar"
    )

    out_data_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    out_dir = (
        root
        / "outputs/final/five_gene_biod2deep/context_preparation"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 160)
    print(
        "STAGE 40B — EXTRACT FINAL FIVE-GENE PROTEOCAST CONTEXT"
    )
    print("=" * 160)

    print()
    print(
        f"Benchmark : {benchmark_path}"
    )
    print(
        f"Rows      : {len(benchmark)}"
    )
    print(
        f"Jobs dir  : {jobs_dir}"
    )

    # -------------------------------------------------------------------------
    # Load only five protein jobs.
    # -------------------------------------------------------------------------

    jobs: Dict[
        str,
        Optional[
            ProteoCastJob
        ],
    ] = {}

    print()
    print(
        "PROTEOCAST JOB AVAILABILITY"
    )
    print(
        "-" * 160
    )

    for gene in GENE_ORDER:
        uid = GENE_TO_UNIPROT[
            gene
        ]

        folder = jobs_dir / uid

        if folder.is_dir():
            job = ProteoCastJob(
                folder
            )

            jobs[
                uid
            ] = job

            print(
                f"{gene:6s} {uid:8s} | folder=YES | "
                f"core={'YES' if job.has_core else 'NO'} | "
                f"main={job.main_path.name if job.main_path else None}"
            )

        else:
            jobs[
                uid
            ] = None

            print(
                f"{gene:6s} {uid:8s} | folder=NO"
            )

    # -------------------------------------------------------------------------
    # Extract all 594 mutations.
    # -------------------------------------------------------------------------

    features = []
    qcs = []

    for i, row in benchmark.iterrows():
        uid = norm_id(
            row[
                "uniprot"
            ]
        )

        folder = jobs_dir / uid

        feature, qc = extract_one_row(
            row,
            jobs.get(
                uid
            ),
            folder,
        )

        features.append(
            feature
        )

        qcs.append(
            qc
        )

        if (
            (i + 1)
            % 100
            == 0
            or (
                i + 1
                == len(
                    benchmark
                )
            )
        ):
            print(
                f"[INFO] extracted {i + 1}/{len(benchmark)} mutations"
            )

    feature_df = pd.DataFrame(
        features
    )

    qc_df = pd.DataFrame(
        qcs
    )

    # Exact order/identity invariants.
    if len(
        feature_df
    ) != len(
        benchmark
    ):
        raise AssertionError(
            "Feature extraction changed row count."
        )

    if not np.array_equal(
        feature_df[
            "mutation_key"
        ].to_numpy(
            dtype=str
        ),
        benchmark[
            "mutation_key"
        ].to_numpy(
            dtype=str
        ),
    ):
        raise AssertionError(
            "Feature extraction changed benchmark row order."
        )

    complete = complete_mask(
        feature_df
    )

    feature_df[
        "complete_final_biod2deep_context"
    ] = complete.astype(
        int
    )

    qc_df[
        "final_context_complete"
    ] = complete

    # Add generalization membership for future case study.
    feature_df = add_training_membership(
        root,
        feature_df,
    )

    # -------------------------------------------------------------------------
    # Coverage
    # -------------------------------------------------------------------------

    field_cov = build_field_coverage(
        feature_df
    )

    gene_cov = build_gene_coverage(
        feature_df
    )

    # -------------------------------------------------------------------------
    # Compare against master-derived values for already-seen mutations.
    # -------------------------------------------------------------------------

    agreement = compare_with_master(
        root,
        feature_df,
    )

    # -------------------------------------------------------------------------
    # Missing rows
    # -------------------------------------------------------------------------

    missing_rows = feature_df.loc[
        ~complete
    ].copy()

    for field in FINAL_CONTEXT_FIELDS:
        missing_rows[
            f"missing_{field}"
        ] = (
            ~value_available(
                missing_rows[
                    field
                ],
                field,
            )
        ).astype(
            int
        )

    # -------------------------------------------------------------------------
    # Build final input table.
    # -------------------------------------------------------------------------

    final_input = benchmark.copy()

    context_cols = [
        "mutation_key",
        *FINAL_CONTEXT_FIELDS,
        *OPTIONAL_QC_FEATURE_FIELDS,
        "complete_final_biod2deep_context",
        "protein_seen_in_training_pool",
        "mutation_seen_in_training_pool",
        "generalization_membership",
    ]

    # Context table has benchmark identity columns too; merge only new context.
    context_block = feature_df[
        context_cols
    ].copy()

    final_input = final_input.drop(
        columns=[
            c
            for c in [
                "mutation_key",
            ]
            if c in final_input.columns
        ]
    )

    final_input[
        "mutation_key"
    ] = [
        mutation_key(
            uid,
            aa0,
            pos,
            aa1,
        )
        for uid, aa0, pos, aa1
        in zip(
            final_input[
                "uniprot"
            ],
            final_input[
                "AA_orig"
            ],
            final_input[
                "position"
            ],
            final_input[
                "AA_targ"
            ],
        )
    ]

    final_input = final_input.merge(
        context_block,
        on="mutation_key",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if len(
        final_input
    ) != EXPECTED_TOTAL:
        raise AssertionError(
            "Final input table changed benchmark row count."
        )

    # -------------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------------

    feature_path = (
        out_data_dir
        / "five_gene_proteocast_context_final.csv"
    )

    final_input_path = (
        out_data_dir
        / "five_gene_biod2deep_final_input_table.csv"
    )

    qc_path = (
        out_dir
        / "five_gene_proteocast_qc.csv"
    )

    field_path = (
        out_dir
        / "field_coverage.csv"
    )

    gene_path = (
        out_dir
        / "gene_coverage.csv"
    )

    agreement_path = (
        out_dir
        / "master_overlap_agreement.csv"
    )

    missing_path = (
        out_dir
        / "missing_context_rows.csv"
    )

    summary_path = (
        out_dir
        / "context_preparation_summary.json"
    )

    feature_df.to_csv(
        feature_path,
        index=False,
    )

    final_input.to_csv(
        final_input_path,
        index=False,
    )

    qc_df.to_csv(
        qc_path,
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

    agreement.to_csv(
        agreement_path,
        index=False,
    )

    missing_rows.to_csv(
        missing_path,
        index=False,
    )

    membership_counts = (
        feature_df[
            "generalization_membership"
        ]
        .value_counts(
            dropna=False
        )
        .rename_axis(
            "generalization_membership"
        )
        .reset_index(
            name="n"
        )
    )

    summary = {
        "experiment": (
            "Stage 40B - Extract Final Five-Gene ProteoCast Context"
        ),
        "benchmark": {
            "path": str(
                benchmark_path
            ),
            "rows": int(
                len(
                    benchmark
                )
            ),
            "gene_counts": {
                gene: int(
                    (
                        benchmark[
                            "source_gene"
                        ]
                        == gene
                    ).sum()
                )
                for gene in GENE_ORDER
            },
        },
        "jobs_dir": str(
            jobs_dir
        ),
        "protein_jobs": {
            gene: {
                "uniprot": GENE_TO_UNIPROT[
                    gene
                ],
                "folder_exists": bool(
                    (
                        jobs_dir
                        / GENE_TO_UNIPROT[
                            gene
                        ]
                    ).is_dir()
                ),
                "core_available": bool(
                    jobs[
                        GENE_TO_UNIPROT[
                            gene
                        ]
                    ].has_core
                )
                if jobs.get(
                    GENE_TO_UNIPROT[
                        gene
                    ]
                ) is not None
                else False,
            }
            for gene in GENE_ORDER
        },
        "final_context_fields": FINAL_CONTEXT_FIELDS,
        "complete_rows": int(
            complete.sum()
        ),
        "total_rows": int(
            len(
                feature_df
            )
        ),
        "complete_coverage": float(
            complete.mean()
        ),
        "ready_for_final_five_gene_inference": bool(
            complete.all()
        ),
        "generalization_membership": (
            membership_counts.to_dict(
                orient="records"
            )
        ),
        "outputs": {
            "context": str(
                feature_path
            ),
            "final_input_table": str(
                final_input_path
            ),
            "qc": str(
                qc_path
            ),
            "field_coverage": str(
                field_path
            ),
            "gene_coverage": str(
                gene_path
            ),
            "master_overlap_agreement": str(
                agreement_path
            ),
            "missing_rows": str(
                missing_path
            ),
        },
        "next_action": (
            "Run final five-gene BioD2Deep multi-seed inference."
            if complete.all()
            else (
                "Inspect missing_context_rows.csv. Missingness is now tied "
                "to specific ProteoCast job outputs rather than to the "
                "training-row-indexed master table."
            )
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

    # -------------------------------------------------------------------------
    # Console
    # -------------------------------------------------------------------------

    print()
    print(
        "FINAL CONTEXT FIELD COVERAGE"
    )
    print(
        "-" * 160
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
        "-" * 160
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
        "-" * 160
    )
    print(
        membership_counts.to_string(
            index=False
        )
    )

    print()
    print(
        "MASTER OVERLAP AGREEMENT"
    )
    print(
        "-" * 160
    )

    if agreement.empty:
        print(
            "No comparable master overlap was found."
        )
    else:
        print(
            agreement.to_string(
                index=False
            )
        )

    print()
    print(
        "FINAL READINESS"
    )
    print(
        "-" * 160
    )
    print(
        f"Complete final context: "
        f"{int(complete.sum())}/{len(feature_df)} "
        f"({complete.mean():.2%})"
    )

    if complete.all():
        print(
            "READY FOR FINAL FIVE-GENE BIOD2DEEP INFERENCE"
        )
    else:
        print(
            "NOT YET READY — inspect missing_context_rows.csv"
        )

    print()
    print(
        "SAVED FILES"
    )
    print(
        "-" * 160
    )

    for p in [
        feature_path,
        final_input_path,
        qc_path,
        field_path,
        gene_path,
        agreement_path,
        missing_path,
        summary_path,
    ]:
        print(
            p
        )

    print("=" * 160)


if __name__ == "__main__":
    main()
