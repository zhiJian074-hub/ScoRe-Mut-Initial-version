#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 2D: Final ProteoCast feature extraction using sequence-resolved positions.

This is the production extractor for the data stage.

Inputs
------
data/raw/d2deep/Balanced_training_set.csv
data/interim/proteocast/d2deep_proteocast_position_mapping.csv
data/raw/proteocast/proteocast_jobs/<ProteoCast_ID>/

Outputs
-------
data/interim/proteocast/
├── proteocast_features_final.csv
├── proteocast_qc_final.csv
└── proteocast_feature_summary_final.json

Key principle
-------------
Never assume D2Deep residue position == ProteoCast residue position.

The extractor uses:
    d2deep_position
        -> sequence alignment mapping
        -> proteocast_position
        -> ProteoCast mutation key

Failed/missing ProteoCast rows are preserved as NaN + QC flags.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Any

import numpy as np
import pandas as pd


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
    if s in {"true", "1", "yes", "y"}:
        return True
    if s in {"false", "0", "no", "n"}:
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


class ProteoCastJob:
    """Load one protein folder once and reuse across all D2Deep mutations."""

    def __init__(self, folder: Path):
        self.folder = folder

        self.main_path = first_match(folder, "*ProteoCast.csv")
        self.gemme_plddt_path = first_match(folder, "*GEMME_pLDDT.csv")
        self.segmentation_path = first_match(folder, "*Segmentation.csv")
        self.mapping_path = first_match(folder, "mapping_fasta_pdb.csv")
        self.rsa_path = first_match(folder, "rsa_values.csv")

        self.main = self._read(self.main_path)
        self.gemme_plddt = self._read(self.gemme_plddt_path)
        self.segmentation = self._read(self.segmentation_path)
        self.mapping = self._read(self.mapping_path)
        self.rsa = self._read(self.rsa_path)

        self._prepare()

    @staticmethod
    def _read(path: Optional[Path]):
        if path is None or not path.exists():
            return None
        try:
            return pd.read_csv(path)
        except Exception:
            return None

    def _prepare(self):
        if self.main is not None:
            if "Mutation" in self.main.columns:
                self.main["Mutation"] = (
                    self.main["Mutation"].astype(str).str.strip()
                )
            if "Residue" in self.main.columns:
                self.main["Residue"] = pd.to_numeric(
                    self.main["Residue"], errors="coerce"
                ).astype("Int64")

        if self.gemme_plddt is not None:
            gp = self.gemme_plddt
            unnamed = [
                c for c in gp.columns
                if str(c).lower().startswith("unnamed")
            ]
            if unnamed:
                gp.drop(columns=unnamed, inplace=True)

            if "Residue" not in gp.columns:
                gp.insert(0, "Residue", np.arange(1, len(gp) + 1))

            gp["Residue"] = pd.to_numeric(
                gp["Residue"], errors="coerce"
            ).astype("Int64")

        if self.mapping is not None:
            if "fasta_pos" in self.mapping.columns:
                self.mapping["fasta_pos"] = pd.to_numeric(
                    self.mapping["fasta_pos"], errors="coerce"
                ).astype("Int64")
            if "pdb_pos" in self.mapping.columns:
                self.mapping["pdb_pos"] = pd.to_numeric(
                    self.mapping["pdb_pos"], errors="coerce"
                )

        if self.rsa is not None:
            if "residue" in self.rsa.columns:
                self.rsa["residue"] = pd.to_numeric(
                    self.rsa["residue"], errors="coerce"
                )
            if "aligned" in self.rsa.columns:
                self.rsa["_aligned_bool"] = self.rsa["aligned"].map(to_bool)

        if self.segmentation is not None:
            for col in ["start", "end", "mean", "state"]:
                if col in self.segmentation.columns:
                    self.segmentation[col] = pd.to_numeric(
                        self.segmentation[col], errors="coerce"
                    )

    @property
    def has_core(self) -> bool:
        return (
            self.main is not None
            and {"Mutation", "Variant_score", "Residue"}.issubset(
                self.main.columns
            )
        )

    def lookup_mutation(self, key: str):
        if not self.has_core:
            return None, 0
        hits = self.main[self.main["Mutation"] == key]
        return (hits.iloc[0] if len(hits) == 1 else None), int(len(hits))

    def lookup_residue(self, position: int):
        if self.gemme_plddt is None or "Residue" not in self.gemme_plddt.columns:
            return None, 0
        hits = self.gemme_plddt[
            self.gemme_plddt["Residue"] == int(position)
        ]
        return (hits.iloc[0] if len(hits) == 1 else None), int(len(hits))

    def fasta_to_pdb(self, position: int):
        if (
            self.mapping is None
            or "fasta_pos" not in self.mapping.columns
            or "pdb_pos" not in self.mapping.columns
        ):
            return np.nan, 0

        hits = self.mapping[
            self.mapping["fasta_pos"] == int(position)
        ]
        if len(hits) != 1:
            return np.nan, int(len(hits))

        return safe_float(hits.iloc[0]["pdb_pos"]), 1

    def lookup_rsa(self, pdb_pos: float):
        if (
            self.rsa is None
            or pd.isna(pdb_pos)
            or "residue" not in self.rsa.columns
        ):
            return None, 0

        hits = self.rsa[
            self.rsa["residue"] == float(pdb_pos)
        ]

        if "_aligned_bool" in hits.columns:
            aligned_hits = hits[hits["_aligned_bool"] == True]
            if not aligned_hits.empty:
                hits = aligned_hits

        return (
            hits.iloc[0] if len(hits) >= 1 else None
        ), int(len(hits))

    def lookup_segment(self, position: int, kind: str):
        if self.segmentation is None:
            return np.nan, np.nan, 0

        required = {"start", "end", "mean", "state", "type"}
        if not required.issubset(self.segmentation.columns):
            return np.nan, np.nan, 0

        hits = self.segmentation[
            (
                self.segmentation["type"]
                .astype(str)
                .str.upper()
                == kind.upper()
            )
            & (self.segmentation["start"] <= position)
            & (self.segmentation["end"] >= position)
        ]

        if len(hits) != 1:
            return np.nan, np.nan, int(len(hits))

        row = hits.iloc[0]
        return (
            safe_float(row["mean"]),
            safe_float(row["state"]),
            1,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root; default assumes scripts/data/04_extract_proteocast_features_final.py",
    )
    args = ap.parse_args()
    root = args.project_root.resolve()

    d2deep_csv = root / "data/raw/d2deep/Balanced_training_set.csv"
    position_map_csv = (
        root
        / "data/interim/proteocast/d2deep_proteocast_position_mapping.csv"
    )
    jobs_dir = root / "data/raw/proteocast/proteocast_jobs"

    out_dir = root / "data/interim/proteocast"
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_csv = out_dir / "proteocast_features_final.csv"
    qc_csv = out_dir / "proteocast_qc_final.csv"
    summary_json = out_dir / "proteocast_feature_summary_final.json"

    for p in [d2deep_csv, position_map_csv, jobs_dir]:
        if not p.exists():
            raise FileNotFoundError(p)

    d2d = pd.read_csv(d2deep_csv)
    posmap = pd.read_csv(position_map_csv)

    if len(d2d) != len(posmap):
        raise ValueError(
            f"Row mismatch: D2Deep={len(d2d)}, position_map={len(posmap)}"
        )

    if "d2deep_row_id" not in posmap.columns:
        raise ValueError("Position mapping file is missing d2deep_row_id.")

    if not np.array_equal(
        posmap["d2deep_row_id"].to_numpy(),
        np.arange(len(d2d))
    ):
        raise ValueError("Position mapping row order does not match D2Deep.")

    print("=" * 80)
    print("STEP 2D - FINAL PROTEOCAST FEATURE EXTRACTION")
    print("=" * 80)
    print(f"D2Deep rows: {len(d2d)}")
    print()

    cache: dict[str, ProteoCastJob] = {}
    features = []
    qcs = []

    for idx, row in d2d.iterrows():
        pm = posmap.iloc[idx]

        raw_uid = norm_id(row["uniprot"])
        pc_uid = norm_id(pm["proteocast_uniprot"])
        mapping_source = norm_id(pm["mapping_source"])

        aa0 = str(row["AA_orig"]).strip().upper()
        aa1 = str(row["AA_targ"]).strip().upper()
        d2d_pos = int(row["position"])

        pc_pos = safe_float(pm["proteocast_position"])
        if not pd.isna(pc_pos):
            pc_pos = int(pc_pos)

        d2d_key = f"{aa0}{d2d_pos}{aa1}"
        pc_key = norm_id(pm["proteocast_mutation_key"])

        feature = {
            "d2deep_row_id": int(idx),
            "d2deep_uniprot": raw_uid,
            "proteocast_uniprot": pc_uid,
            "mapping_source": mapping_source,

            "d2deep_position": d2d_pos,
            "proteocast_position": pc_pos,
            "d2deep_mutation_key": d2d_key,
            "proteocast_mutation_key": pc_key,

            # Mutation-level evolutionary context
            "gemme_variant_score": np.nan,
            "local_confidence": pd.NA,

            # Optional categorical derivatives
            "variant_class": "",
            "residue_class": "",

            # Residue-level evolutionary context
            "gemme_mean": np.nan,

            # Structural context
            "pdb_pos": np.nan,
            "rsa_raw": np.nan,
            "burial_weight": np.nan,
            "plddt": np.nan,
            "rsa_x_gemme": np.nan,
            "structure_weight_from_output": np.nan,
            "aligned": pd.NA,

            # Regional context
            "gemme_segment_mean": np.nan,
            "gemme_segment_state": np.nan,
            "plddt_segment_mean": np.nan,
            "plddt_segment_state": np.nan,
        }

        qc = {
            "d2deep_row_id": int(idx),
            "d2deep_uniprot": raw_uid,
            "proteocast_uniprot": pc_uid,
            "mapping_source": mapping_source,
            "d2deep_mutation_key": d2d_key,
            "proteocast_mutation_key": pc_key,

            "query_sequence_available": bool(
                pm["query_sequence_available"]
            ),
            "sequence_equal": bool(pm["sequence_equal"]),
            "sequence_mapping_method": norm_id(
                pm["sequence_mapping_method"]
            ),
            "position_mapped": bool(pm["position_mapped"]),
            "position_residue_match": bool(pm["residue_match"]),
            "position_mutation_found": bool(
                pm["proteocast_mutation_found"]
            ),
            "position_qc_pass": bool(pm["position_qc_pass"]),

            "core_file_available": False,
            "mutation_hit_count": 0,
            "mutation_found_unique": False,
            "proteocast_residue_match": False,

            "residue_table_hit_count": 0,
            "residue_table_found_unique": False,

            "structure_mapping_hit_count": 0,
            "structure_mapped": False,
            "rsa_hit_count": 0,
            "rsa_available": False,
            "rsa_aa_match": False,
            "plddt_available": False,

            "gemme_segment_hit_count": 0,
            "plddt_segment_hit_count": 0,

            "core_qc_pass": False,
            "structure_qc_pass": False,
        }

        # If sequence/position mapping failed, preserve row but do not force lookup.
        if (
            pc_uid
            and not pd.isna(pc_pos)
            and pc_key
            and bool(pm["position_qc_pass"])
        ):
            folder = jobs_dir / pc_uid

            if folder.is_dir():
                if pc_uid not in cache:
                    cache[pc_uid] = ProteoCastJob(folder)

                job = cache[pc_uid]
                qc["core_file_available"] = job.has_core

                # -----------------------------------------------------
                # Mutation level
                # -----------------------------------------------------
                mut_row, mut_hits = job.lookup_mutation(pc_key)
                qc["mutation_hit_count"] = int(mut_hits)
                qc["mutation_found_unique"] = mut_row is not None

                if mut_row is not None:
                    feature["gemme_variant_score"] = safe_float(
                        mut_row.get("Variant_score", np.nan)
                    )
                    feature["local_confidence"] = to_bool(
                        mut_row.get("LocalConfidence", pd.NA)
                    )
                    feature["variant_class"] = norm_id(
                        mut_row.get("Variant_class", "")
                    )
                    feature["residue_class"] = norm_id(
                        mut_row.get("Residue_class", "")
                    )
                    feature["aligned"] = to_bool(
                        mut_row.get("aligned", pd.NA)
                    )

                    feature["rsa_x_gemme"] = safe_float(
                        mut_row.get("RSA*Variant_score", np.nan)
                    )

                    pc_residue = safe_float(
                        mut_row.get("Residue", np.nan)
                    )
                    qc["proteocast_residue_match"] = (
                        not pd.isna(pc_residue)
                        and int(pc_residue) == int(pc_pos)
                    )

                    score = feature["gemme_variant_score"]
                    product = feature["rsa_x_gemme"]

                    if (
                        not pd.isna(score)
                        and not pd.isna(product)
                        and abs(score) > 1e-12
                    ):
                        feature["structure_weight_from_output"] = (
                            product / score
                        )

                # -----------------------------------------------------
                # Residue-level GEMME mean + pLDDT
                # -----------------------------------------------------
                res_row, res_hits = job.lookup_residue(pc_pos)
                qc["residue_table_hit_count"] = int(res_hits)
                qc["residue_table_found_unique"] = res_row is not None

                if res_row is not None:
                    feature["gemme_mean"] = safe_float(
                        res_row.get("GEMME_mean", np.nan)
                    )
                    feature["plddt"] = safe_float(
                        res_row.get("pLDDT", np.nan)
                    )
                    qc["plddt_available"] = not pd.isna(
                        feature["plddt"]
                    )

                # -----------------------------------------------------
                # ProteoCast query FASTA position -> PDB -> RSA
                # -----------------------------------------------------
                pdb_pos, map_hits = job.fasta_to_pdb(pc_pos)
                qc["structure_mapping_hit_count"] = int(map_hits)

                if not pd.isna(pdb_pos):
                    feature["pdb_pos"] = pdb_pos
                    qc["structure_mapped"] = True

                    rsa_row, rsa_hits = job.lookup_rsa(pdb_pos)
                    qc["rsa_hit_count"] = int(rsa_hits)

                    if rsa_row is not None:
                        rsa_raw = safe_float(
                            rsa_row.get("rsa", np.nan)
                        )
                        feature["rsa_raw"] = rsa_raw
                        qc["rsa_available"] = not pd.isna(rsa_raw)

                        if not pd.isna(rsa_raw):
                            feature["burial_weight"] = float(
                                np.clip(
                                    1.0 - rsa_raw / 100.0,
                                    0.0,
                                    1.0,
                                )
                            )

                        rsa_aa = norm_id(
                            rsa_row.get("aa", "")
                        ).upper()
                        qc["rsa_aa_match"] = (
                            bool(rsa_aa) and rsa_aa == aa0
                        )

                # -----------------------------------------------------
                # Region level - MUST use ProteoCast position
                # -----------------------------------------------------
                g_mean, g_state, g_hits = job.lookup_segment(
                    pc_pos, "GEMME"
                )
                feature["gemme_segment_mean"] = g_mean
                feature["gemme_segment_state"] = g_state
                qc["gemme_segment_hit_count"] = int(g_hits)

                p_mean, p_state, p_hits = job.lookup_segment(
                    pc_pos, "pLDDT"
                )
                feature["plddt_segment_mean"] = p_mean
                feature["plddt_segment_state"] = p_state
                qc["plddt_segment_hit_count"] = int(p_hits)

        # Core evolutionary feature QC does not require structure.
        qc["core_qc_pass"] = bool(
            qc["position_qc_pass"]
            and qc["core_file_available"]
            and qc["mutation_found_unique"]
            and qc["proteocast_residue_match"]
        )

        qc["structure_qc_pass"] = bool(
            qc["core_qc_pass"]
            and qc["structure_mapped"]
            and qc["rsa_available"]
            and qc["rsa_aa_match"]
            and qc["plddt_available"]
        )

        features.append(feature)
        qcs.append(qc)

        if (idx + 1) % 500 == 0:
            print(
                f"[INFO] processed {idx + 1}/{len(d2d)} rows; "
                f"loaded {len(cache)} ProteoCast jobs"
            )

    feature_df = pd.DataFrame(features)
    qc_df = pd.DataFrame(qcs)

    if len(feature_df) != len(d2d):
        raise AssertionError("Feature row count changed.")
    if len(qc_df) != len(d2d):
        raise AssertionError("QC row count changed.")
    if not np.array_equal(
        feature_df["d2deep_row_id"].to_numpy(),
        np.arange(len(d2d))
    ):
        raise AssertionError("D2Deep row order changed.")

    feature_df.to_csv(feature_csv, index=False)
    qc_df.to_csv(qc_csv, index=False)

    direct = qc_df["mapping_source"] == "uniprot"
    canonical = qc_df["mapping_source"] == "uni_canonical"

    summary = {
        "rows": int(len(d2d)),
        "position_qc_pass_rows": int(qc_df["position_qc_pass"].sum()),
        "core_qc_pass_rows": int(qc_df["core_qc_pass"].sum()),
        "structure_qc_pass_rows": int(
            qc_df["structure_qc_pass"].sum()
        ),
        "mapping_source": {
            "direct_rows": int(direct.sum()),
            "direct_core_pass": int(
                (direct & qc_df["core_qc_pass"]).sum()
            ),
            "canonical_rows": int(canonical.sum()),
            "canonical_core_pass": int(
                (canonical & qc_df["core_qc_pass"]).sum()
            ),
        },
        "feature_nonmissing": {
            col: int(feature_df[col].notna().sum())
            for col in [
                "gemme_variant_score",
                "gemme_mean",
                "plddt",
                "rsa_raw",
                "burial_weight",
                "rsa_x_gemme",
                "gemme_segment_mean",
                "plddt_segment_mean",
            ]
        },
        "outputs": {
            "feature_csv": str(feature_csv),
            "qc_csv": str(qc_csv),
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
    print(f"Rows preserved:                 {len(feature_df)}")
    print(f"Position QC pass:               {int(qc_df['position_qc_pass'].sum())}")
    print(f"Core QC pass:                   {int(qc_df['core_qc_pass'].sum())}")
    print(f"Structure QC pass:              {int(qc_df['structure_qc_pass'].sum())}")
    print()
    print("[By mapping source]")
    print(
        f"Direct UniProt core pass:       "
        f"{int((direct & qc_df['core_qc_pass']).sum())} / {int(direct.sum())}"
    )
    print(
        f"uni_canonical core pass:        "
        f"{int((canonical & qc_df['core_qc_pass']).sum())} / {int(canonical.sum())}"
    )
    print()
    print("[Non-missing features]")
    for col in [
        "gemme_variant_score",
        "gemme_mean",
        "plddt",
        "rsa_raw",
        "burial_weight",
        "rsa_x_gemme",
        "gemme_segment_mean",
        "plddt_segment_mean",
    ]:
        print(
            f"{col:30s}: "
            f"{int(feature_df[col].notna().sum())}"
        )

    print()
    print("[OUTPUT]")
    print(feature_csv)
    print(qc_csv)
    print(summary_json)
    print()
    print("Next: merge D2Deep + physicochemical + final ProteoCast features.")


if __name__ == "__main__":
    main()
