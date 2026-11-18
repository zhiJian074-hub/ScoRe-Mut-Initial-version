    #!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 2B: Extract ProteoCast features for every D2Deep mutation.

This script intentionally keeps ProteoCast as a separate interim feature table.
It DOES NOT merge physicochemical features yet.

Inputs
------
data/raw/d2deep/Balanced_training_set.csv
data/interim/proteocast/d2deep_proteocast_id_mapping.csv
data/raw/proteocast/proteocast_jobs/<UNIPROT>/

Outputs
-------
data/interim/proteocast/
├── proteocast_features.csv
├── proteocast_qc.csv
└── proteocast_feature_summary.json

Important rules
---------------
1. One output row per original D2Deep mutation row.
2. Never silently drop ProteoCast failures or missing structural annotations.
3. Use the Step-2A mapping table to resolve raw UniProt -> ProteoCast UniProt.
4. Mutation lookup is exact: AA_orig + position + AA_targ (e.g. R175H).
5. For uni_canonical mappings, mutation/residue compatibility is re-checked here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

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


def first_match(folder: Path, pattern: str) -> Optional[Path]:
    hits = sorted(folder.glob(pattern))
    return hits[0] if hits else None


def mutation_key(aa_orig: str, position: int, aa_targ: str) -> str:
    return f"{aa_orig.strip().upper()}{int(position)}{aa_targ.strip().upper()}"


def safe_float(value: Any) -> float:
    try:
        if pd.isna(value):
            return np.nan
        return float(value)
    except Exception:
        return np.nan


# ---------------------------------------------------------------------
# ProteoCast job loading
# ---------------------------------------------------------------------

class ProteoCastJob:
    """Load one ProteoCast protein folder once and reuse it for all mutations."""

    def __init__(self, folder: Path):
        self.folder = folder

        self.main_path = first_match(folder, "*ProteoCast.csv")
        self.gemme_plddt_path = first_match(folder, "*GEMME_pLDDT.csv")
        self.segmentation_path = first_match(folder, "*Segmentation.csv")
        self.mapping_path = first_match(folder, "mapping_fasta_pdb.csv")
        self.rsa_path = first_match(folder, "rsa_values.csv")

        self.main = self._read_csv(self.main_path)
        self.gemme_plddt = self._read_csv(self.gemme_plddt_path)
        self.segmentation = self._read_csv(self.segmentation_path)
        self.mapping = self._read_csv(self.mapping_path)
        self.rsa = self._read_csv(self.rsa_path)

        self._prepare()

    @staticmethod
    def _read_csv(path: Optional[Path]) -> Optional[pd.DataFrame]:
        if path is None or not path.exists():
            return None
        try:
            return pd.read_csv(path)
        except Exception:
            return None

    def _prepare(self):
        # Main mutation landscape
        if self.main is not None:
            if "Mutation" in self.main.columns:
                self.main["Mutation"] = self.main["Mutation"].astype(str).str.strip()
            if "Residue" in self.main.columns:
                self.main["Residue"] = pd.to_numeric(
                    self.main["Residue"], errors="coerce"
                ).astype("Int64")

        # Residue-level GEMME mean / pLDDT
        if self.gemme_plddt is not None:
            gp = self.gemme_plddt

            # Defensive handling of accidental index columns.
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

        # FASTA -> PDB map
        if self.mapping is not None:
            if "fasta_pos" in self.mapping.columns:
                self.mapping["fasta_pos"] = pd.to_numeric(
                    self.mapping["fasta_pos"], errors="coerce"
                ).astype("Int64")
            if "pdb_pos" in self.mapping.columns:
                self.mapping["pdb_pos"] = pd.to_numeric(
                    self.mapping["pdb_pos"], errors="coerce"
                )

        # RSA table
        if self.rsa is not None:
            if "residue" in self.rsa.columns:
                self.rsa["residue"] = pd.to_numeric(
                    self.rsa["residue"], errors="coerce"
                )
            if "aligned" in self.rsa.columns:
                self.rsa["_aligned_bool"] = self.rsa["aligned"].map(to_bool)

        # Segmentation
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
            and {"Mutation", "Variant_score", "Residue"}.issubset(self.main.columns)
        )

    def lookup_mutation(self, key: str):
        if not self.has_core:
            return None, 0

        hits = self.main[self.main["Mutation"] == key]
        return (hits.iloc[0] if len(hits) == 1 else None), len(hits)

    def lookup_residue(self, position: int):
        if self.gemme_plddt is None or "Residue" not in self.gemme_plddt.columns:
            return None, 0

        hits = self.gemme_plddt[self.gemme_plddt["Residue"] == int(position)]
        return (hits.iloc[0] if len(hits) == 1 else None), len(hits)

    def fasta_to_pdb(self, position: int):
        if (
            self.mapping is None
            or "fasta_pos" not in self.mapping.columns
            or "pdb_pos" not in self.mapping.columns
        ):
            return np.nan, 0

        hits = self.mapping[self.mapping["fasta_pos"] == int(position)]
        if len(hits) != 1:
            return np.nan, len(hits)

        value = hits.iloc[0]["pdb_pos"]
        return safe_float(value), 1

    def lookup_rsa(self, pdb_pos: float):
        if (
            self.rsa is None
            or pd.isna(pdb_pos)
            or "residue" not in self.rsa.columns
        ):
            return None, 0

        hits = self.rsa[self.rsa["residue"] == float(pdb_pos)]

        # Prefer aligned residue when available.
        if "_aligned_bool" in hits.columns:
            aligned_hits = hits[hits["_aligned_bool"] == True]
            if not aligned_hits.empty:
                hits = aligned_hits

        return (hits.iloc[0] if len(hits) >= 1 else None), len(hits)

    def lookup_segment(self, position: int, kind: str):
        if self.segmentation is None:
            return np.nan, np.nan, 0

        required = {"start", "end", "mean", "state", "type"}
        if not required.issubset(self.segmentation.columns):
            return np.nan, np.nan, 0

        hits = self.segmentation[
            (self.segmentation["type"].astype(str).str.upper() == kind.upper())
            & (self.segmentation["start"] <= position)
            & (self.segmentation["end"] >= position)
        ]

        if len(hits) != 1:
            return np.nan, np.nan, len(hits)

        r = hits.iloc[0]
        return safe_float(r["mean"]), safe_float(r["state"]), 1


# ---------------------------------------------------------------------
# Main extraction
# ---------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Extract ProteoCast features for all D2Deep mutation rows."
    )
    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root; default assumes scripts/data/03_extract_proteocast_features.py",
    )
    args = ap.parse_args()
    root = args.project_root.resolve()

    d2deep_csv = root / "data/raw/d2deep/Balanced_training_set.csv"
    mapping_csv = (
        root
        / "data/interim/proteocast/d2deep_proteocast_id_mapping.csv"
    )
    jobs_dir = root / "data/raw/proteocast/proteocast_jobs"

    out_dir = root / "data/interim/proteocast"
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_csv = out_dir / "proteocast_features.csv"
    qc_csv = out_dir / "proteocast_qc.csv"
    summary_json = out_dir / "proteocast_feature_summary.json"

    for p in [d2deep_csv, mapping_csv, jobs_dir]:
        if not p.exists():
            raise FileNotFoundError(p)

    d2d = pd.read_csv(d2deep_csv)
    id_map = pd.read_csv(mapping_csv)

    required_d2d = {
        "uniprot", "AA_orig", "position", "AA_targ",
        "WT_sequence", "mut_sequence", "label",
    }
    missing_d2d = required_d2d - set(d2d.columns)
    if missing_d2d:
        raise ValueError(f"D2Deep table missing columns: {sorted(missing_d2d)}")

    required_map = {
        "d2deep_uniprot", "proteocast_uniprot",
        "mapping_source", "listed_success",
        "extractable_core",
    }
    missing_map = required_map - set(id_map.columns)
    if missing_map:
        raise ValueError(
            f"ID mapping table missing columns: {sorted(missing_map)}"
        )

    id_map["d2deep_uniprot"] = id_map["d2deep_uniprot"].map(norm_id)
    id_map["proteocast_uniprot"] = id_map["proteocast_uniprot"].map(norm_id)

    if id_map["d2deep_uniprot"].duplicated().any():
        dup = id_map.loc[
            id_map["d2deep_uniprot"].duplicated(keep=False),
            "d2deep_uniprot"
        ].unique()
        raise ValueError(
            f"ID mapping table has duplicate D2Deep IDs: {dup[:20]}"
        )

    map_lookup = id_map.set_index("d2deep_uniprot")

    print("=" * 78)
    print("STEP 2B - PROTEOCAST FEATURE EXTRACTION")
    print("=" * 78)
    print(f"D2Deep rows: {len(d2d)}")
    print(f"ProteoCast jobs: {jobs_dir}")
    print()

    # Cache one loaded job per ProteoCast ID.
    cache: dict[str, ProteoCastJob] = {}

    features = []
    qcs = []

    for idx, row in d2d.iterrows():
        raw_uid = norm_id(row["uniprot"])
        aa0 = str(row["AA_orig"]).strip().upper()
        aa1 = str(row["AA_targ"]).strip().upper()
        pos = int(row["position"])
        key = mutation_key(aa0, pos, aa1)

        # Original D2Deep sequence QC.
        wt = str(row["WT_sequence"]).strip().upper()
        mut = str(row["mut_sequence"]).strip().upper()

        wt_sequence_match = (
            1 <= pos <= len(wt) and wt[pos - 1] == aa0
        )
        mut_sequence_match = (
            1 <= pos <= len(mut) and mut[pos - 1] == aa1
        )

        # Mapping lookup.
        if raw_uid not in map_lookup.index:
            pc_uid = ""
            mapping_source = "unmapped"
            listed_success = False
            mapping_core_flag = False
        else:
            m = map_lookup.loc[raw_uid]
            pc_uid = norm_id(m["proteocast_uniprot"])
            mapping_source = str(m["mapping_source"])
            listed_success = bool(m["listed_success"])
            mapping_core_flag = bool(m["extractable_core"])

        feature = {
            "d2deep_row_id": int(idx),
            "d2deep_uniprot": raw_uid,
            "proteocast_uniprot": pc_uid,
            "mapping_source": mapping_source,
            "mutation_key": key,
            "AA_orig": aa0,
            "position": pos,
            "AA_targ": aa1,

            # Mutation-level evolutionary context
            "gemme_variant_score": np.nan,
            "local_confidence": pd.NA,
            "variant_class": "",
            "residue_class": "",

            # Residue-level context
            "gemme_mean": np.nan,

            # Structure-level context
            "pdb_pos": np.nan,
            "rsa_raw": np.nan,
            "burial_weight": np.nan,
            "plddt": np.nan,
            "rsa_x_gemme": np.nan,
            "structure_weight_from_output": np.nan,
            "aligned": pd.NA,

            # Region-level context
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
            "mutation_key": key,

            "listed_success": listed_success,
            "mapping_core_flag": mapping_core_flag,
            "job_folder_exists": False,
            "core_file_available": False,

            "wt_sequence_match": wt_sequence_match,
            "mut_sequence_match": mut_sequence_match,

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

        if pc_uid:
            folder = jobs_dir / pc_uid
            qc["job_folder_exists"] = folder.is_dir()

            if folder.is_dir():
                if pc_uid not in cache:
                    cache[pc_uid] = ProteoCastJob(folder)
                job = cache[pc_uid]

                qc["core_file_available"] = job.has_core

                # -------- mutation-level --------
                mut_row, mut_hits = job.lookup_mutation(key)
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
                        and int(pc_residue) == pos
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

                # -------- residue-level --------
                res_row, res_hits = job.lookup_residue(pos)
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

                # -------- FASTA -> PDB -> RSA --------
                pdb_pos, map_hits = job.fasta_to_pdb(pos)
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
                            # Keep this as a derived feature, separate from raw RSA.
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

                # -------- regional context --------
                g_mean, g_state, g_hits = job.lookup_segment(
                    pos, "GEMME"
                )
                feature["gemme_segment_mean"] = g_mean
                feature["gemme_segment_state"] = g_state
                qc["gemme_segment_hit_count"] = int(g_hits)

                p_mean, p_state, p_hits = job.lookup_segment(
                    pos, "pLDDT"
                )
                feature["plddt_segment_mean"] = p_mean
                feature["plddt_segment_state"] = p_state
                qc["plddt_segment_hit_count"] = int(p_hits)

        # Core QC does NOT require structure.
        qc["core_qc_pass"] = bool(
            pc_uid
            and qc["job_folder_exists"]
            and qc["core_file_available"]
            and qc["wt_sequence_match"]
            and qc["mut_sequence_match"]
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
                f"loaded {len(cache)} unique ProteoCast jobs"
            )

    feature_df = pd.DataFrame(features)
    qc_df = pd.DataFrame(qcs)

    # -----------------------------------------------------------------
    # Hard invariants
    # -----------------------------------------------------------------
    if len(feature_df) != len(d2d):
        raise AssertionError("ProteoCast feature table changed D2Deep row count.")

    if len(qc_df) != len(d2d):
        raise AssertionError("ProteoCast QC table changed D2Deep row count.")

    if not np.array_equal(
        feature_df["d2deep_row_id"].to_numpy(),
        np.arange(len(d2d))
    ):
        raise AssertionError("d2deep_row_id order is not preserved.")

    feature_df.to_csv(feature_csv, index=False)
    qc_df.to_csv(qc_csv, index=False)

    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------
    core_pass = int(qc_df["core_qc_pass"].sum())
    structure_pass = int(qc_df["structure_qc_pass"].sum())

    canonical_mask = qc_df["mapping_source"] == "uni_canonical"
    direct_mask = qc_df["mapping_source"] == "uniprot"

    nonmissing_counts = {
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
    }

    summary = {
        "rows": int(len(d2d)),
        "unique_d2deep_uniprot": int(d2d["uniprot"].nunique()),
        "unique_proteocast_jobs_loaded": int(len(cache)),
        "mapping_source_row_counts": {
            str(k): int(v)
            for k, v in qc_df["mapping_source"]
            .value_counts(dropna=False)
            .to_dict()
            .items()
        },
        "core_extraction": {
            "listed_success_rows": int(qc_df["listed_success"].sum()),
            "mapping_core_flag_rows": int(qc_df["mapping_core_flag"].sum()),
            "core_file_available_rows": int(qc_df["core_file_available"].sum()),
            "mutation_found_unique_rows": int(qc_df["mutation_found_unique"].sum()),
            "proteocast_residue_match_rows": int(qc_df["proteocast_residue_match"].sum()),
            "core_qc_pass_rows": core_pass,
            "core_qc_fail_rows": int(len(d2d) - core_pass),
        },
        "structure_extraction": {
            "structure_mapped_rows": int(qc_df["structure_mapped"].sum()),
            "rsa_available_rows": int(qc_df["rsa_available"].sum()),
            "rsa_aa_match_rows": int(qc_df["rsa_aa_match"].sum()),
            "plddt_available_rows": int(qc_df["plddt_available"].sum()),
            "structure_qc_pass_rows": structure_pass,
        },
        "mapping_source_qc": {
            "direct_uniprot_rows": int(direct_mask.sum()),
            "direct_uniprot_core_pass_rows": int(
                (direct_mask & qc_df["core_qc_pass"]).sum()
            ),
            "canonical_rows": int(canonical_mask.sum()),
            "canonical_core_pass_rows": int(
                (canonical_mask & qc_df["core_qc_pass"]).sum()
            ),
            "canonical_mutation_lookup_fail_rows": int(
                (canonical_mask & ~qc_df["mutation_found_unique"]).sum()
            ),
        },
        "nonmissing_feature_counts": nonmissing_counts,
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
    print("=" * 78)
    print("RESULT")
    print("=" * 78)
    print(f"Rows preserved:                 {len(feature_df)}")
    print(f"Unique ProteoCast jobs loaded:  {len(cache)}")
    print()
    print("[Core]")
    print(f"Listed-success rows:            {int(qc_df['listed_success'].sum())}")
    print(f"Core-file-available rows:       {int(qc_df['core_file_available'].sum())}")
    print(f"Unique mutation hits:           {int(qc_df['mutation_found_unique'].sum())}")
    print(f"Residue-position matches:       {int(qc_df['proteocast_residue_match'].sum())}")
    print(f"CORE QC PASS:                   {core_pass} / {len(d2d)}")
    print()
    print("[By mapping source]")
    print(
        f"Direct uniprot core pass:       "
        f"{int((direct_mask & qc_df['core_qc_pass']).sum())} / {int(direct_mask.sum())}"
    )
    print(
        f"uni_canonical core pass:        "
        f"{int((canonical_mask & qc_df['core_qc_pass']).sum())} / {int(canonical_mask.sum())}"
    )
    print(
        f"uni_canonical lookup failures:  "
        f"{int((canonical_mask & ~qc_df['mutation_found_unique']).sum())}"
    )
    print()
    print("[Structure]")
    print(f"Structure mapped:               {int(qc_df['structure_mapped'].sum())}")
    print(f"RSA available:                  {int(qc_df['rsa_available'].sum())}")
    print(f"RSA amino-acid match:           {int(qc_df['rsa_aa_match'].sum())}")
    print(f"pLDDT available:                {int(qc_df['plddt_available'].sum())}")
    print(f"STRUCTURE QC PASS:              {structure_pass} / {len(d2d)}")
    print()
    print("[OUTPUT]")
    print(feature_csv)
    print(qc_csv)
    print(summary_json)
    print()
    print("Next step after reviewing this report: merge D2Deep + PhysChem + ProteoCast.")


if __name__ == "__main__":
    main()
