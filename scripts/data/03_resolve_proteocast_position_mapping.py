#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 2C: Resolve D2Deep residue positions onto ProteoCast query sequences.

Why this is necessary
---------------------
Protein-level UniProt/canonical mapping is not enough. For isoforms/canonical
mappings, D2Deep position N may correspond to a different ProteoCast query
position. This script builds an explicit sequence-position map before the
final ProteoCast feature extraction.

Inputs
------
data/raw/d2deep/Balanced_training_set.csv
data/interim/proteocast/d2deep_proteocast_id_mapping.csv
data/raw/proteocast/proteocast_jobs/<ProteoCast_ID>/

Outputs
-------
data/interim/proteocast/
├── d2deep_proteocast_position_mapping.csv
├── position_mapping_failures.csv
└── position_mapping_summary.json

Dependency
----------
Biopython is required only when non-identical sequences need alignment:
    pip install biopython
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd


def norm_id(value: Any) -> str:
    if pd.isna(value):
        return ""
    s = str(value).strip()
    if s.lower() in {"", "nan", "none", "null"}:
        return ""
    return s


def first_match(folder: Path, pattern: str) -> Optional[Path]:
    hits = sorted(folder.glob(pattern))
    return hits[0] if hits else None


def read_first_fasta_record(path: Path) -> tuple[str, str]:
    header = ""
    seq_parts = []
    started = False

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if started:
                    break
                header = line[1:].strip()
                started = True
            elif started:
                seq_parts.append(line)

    return header, "".join(seq_parts)


def clean_a3m_query(seq: str) -> str:
    """
    A3M lowercase letters represent insertions in non-query sequences.
    Query records are usually uppercase, but clean defensively.
    """
    seq = re.sub(r"[a-z]", "", seq)
    seq = seq.replace(".", "")
    seq = seq.replace("-", "")
    return seq.strip().upper()


def load_query_sequence(folder: Path) -> tuple[str, str]:
    """
    Prefer the ProteoCast/AlphaFoldDB A3M query because it is directly tied to
    the MSA/GEMME computation.
    """
    a3m = first_match(folder, "*.a3m")
    if a3m is not None:
        header, seq = read_first_fasta_record(a3m)
        return clean_a3m_query(seq), str(a3m)

    # Fallback: try obvious query FASTA files.
    fasta_patterns = [
        "*query*.fasta",
        "1*.fasta",
        "*.fa",
        "*.fasta",
    ]
    for pattern in fasta_patterns:
        p = first_match(folder, pattern)
        if p is not None:
            header, seq = read_first_fasta_record(p)
            seq = seq.replace("-", "").replace(".", "").upper()
            if seq:
                return seq, str(p)

    return "", ""


def exact_or_substring_mapping(d2d_seq: str, pc_seq: str):
    """
    Fast, deterministic cases before using pairwise alignment.

    Returns:
        mapping dict (1-based d2deep position -> 1-based ProteoCast position)
        method string
    """
    if d2d_seq == pc_seq:
        return {i: i for i in range(1, len(d2d_seq) + 1)}, "exact"

    # D2Deep sequence is a contiguous subsequence of the ProteoCast query.
    start = pc_seq.find(d2d_seq)
    if start >= 0:
        offset = start
        return {
            i: i + offset
            for i in range(1, len(d2d_seq) + 1)
        }, "d2deep_substring_of_proteocast"

    # ProteoCast query is a contiguous subsequence of D2Deep sequence.
    start = d2d_seq.find(pc_seq)
    if start >= 0:
        mapping = {}
        for pc_pos in range(1, len(pc_seq) + 1):
            d2d_pos = pc_pos + start
            mapping[d2d_pos] = pc_pos
        return mapping, "proteocast_substring_of_d2deep"

    return None, ""


def global_alignment_mapping(d2d_seq: str, pc_seq: str):
    try:
        from Bio.Align import PairwiseAligner, substitution_matrices
    except ImportError as exc:
        raise RuntimeError(
            "Biopython is required for non-identical sequence mapping. "
            "Install it with: pip install biopython"
        ) from exc

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5

    alignment = aligner.align(d2d_seq, pc_seq)[0]

    # aligned[0] are D2Deep blocks, aligned[1] are ProteoCast blocks.
    d_blocks, p_blocks = alignment.aligned

    mapping = {}
    aligned_pairs = 0
    identical_pairs = 0

    for (d_start, d_end), (p_start, p_end) in zip(d_blocks, p_blocks):
        # PairwiseAligner aligned blocks should be equal length.
        block_len = min(d_end - d_start, p_end - p_start)
        for k in range(block_len):
            d0 = int(d_start + k)
            p0 = int(p_start + k)
            mapping[d0 + 1] = p0 + 1
            aligned_pairs += 1
            if d2d_seq[d0] == pc_seq[p0]:
                identical_pairs += 1

    identity = (
        identical_pairs / aligned_pairs
        if aligned_pairs else 0.0
    )
    d2d_coverage = (
        len(mapping) / len(d2d_seq)
        if d2d_seq else 0.0
    )
    pc_mapped_positions = len(set(mapping.values()))
    pc_coverage = (
        pc_mapped_positions / len(pc_seq)
        if pc_seq else 0.0
    )

    return mapping, {
        "method": "global_blosum62",
        "alignment_identity": identity,
        "d2deep_coverage": d2d_coverage,
        "proteocast_coverage": pc_coverage,
        "alignment_score": float(alignment.score),
    }


def load_mutation_set(folder: Path) -> set[str]:
    p = first_match(folder, "*ProteoCast.csv")
    if p is None:
        return set()
    try:
        df = pd.read_csv(p, usecols=["Mutation"])
        return set(df["Mutation"].astype(str).str.strip())
    except Exception:
        return set()


def main():
    ap = argparse.ArgumentParser(
        description="Map D2Deep sequence positions to ProteoCast query positions."
    )
    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root; default assumes scripts/data/03_resolve_proteocast_position_mapping.py",
    )
    args = ap.parse_args()
    root = args.project_root.resolve()

    d2deep_csv = root / "data/raw/d2deep/Balanced_training_set.csv"
    id_mapping_csv = (
        root
        / "data/interim/proteocast/d2deep_proteocast_id_mapping.csv"
    )
    jobs_dir = root / "data/raw/proteocast/proteocast_jobs"

    out_dir = root / "data/interim/proteocast"
    out_dir.mkdir(parents=True, exist_ok=True)

    output_csv = out_dir / "d2deep_proteocast_position_mapping.csv"
    failure_csv = out_dir / "position_mapping_failures.csv"
    summary_json = out_dir / "position_mapping_summary.json"

    for p in [d2deep_csv, id_mapping_csv, jobs_dir]:
        if not p.exists():
            raise FileNotFoundError(p)

    d2d = pd.read_csv(d2deep_csv)
    id_map = pd.read_csv(id_mapping_csv)

    required = {
        "uniprot", "WT_sequence", "AA_orig", "position", "AA_targ"
    }
    missing = required - set(d2d.columns)
    if missing:
        raise ValueError(f"D2Deep missing columns: {sorted(missing)}")

    id_map["d2deep_uniprot"] = id_map["d2deep_uniprot"].map(norm_id)
    id_map["proteocast_uniprot"] = id_map["proteocast_uniprot"].map(norm_id)

    if id_map["d2deep_uniprot"].duplicated().any():
        raise ValueError("ID mapping table contains duplicate d2deep_uniprot rows.")

    id_lookup = id_map.set_index("d2deep_uniprot")

    d2d["uniprot"] = d2d["uniprot"].map(norm_id)
    d2d["WT_sequence"] = d2d["WT_sequence"].astype(str).str.strip().str.upper()
    d2d["AA_orig"] = d2d["AA_orig"].astype(str).str.strip().str.upper()
    d2d["AA_targ"] = d2d["AA_targ"].astype(str).str.strip().str.upper()
    d2d["position"] = pd.to_numeric(d2d["position"], errors="raise").astype(int)

    print("=" * 80)
    print("STEP 2C - D2Deep ↔ ProteoCast POSITION MAPPING")
    print("=" * 80)
    print(f"D2Deep rows: {len(d2d)}")
    print()

    # Cache mapping by (raw D2Deep UniProt, exact WT sequence, ProteoCast ID).
    sequence_map_cache = {}
    query_cache = {}
    mutation_cache = {}

    records = []

    for idx, row in d2d.iterrows():
        raw_uid = row["uniprot"]
        d2d_seq = row["WT_sequence"]
        d2d_pos = int(row["position"])
        aa0 = row["AA_orig"]
        aa1 = row["AA_targ"]

        if raw_uid not in id_lookup.index:
            pc_uid = ""
            mapping_source = "unmapped"
        else:
            im = id_lookup.loc[raw_uid]
            pc_uid = norm_id(im["proteocast_uniprot"])
            mapping_source = str(im["mapping_source"])

        rec = {
            "d2deep_row_id": int(idx),
            "d2deep_uniprot": raw_uid,
            "proteocast_uniprot": pc_uid,
            "mapping_source": mapping_source,
            "AA_orig": aa0,
            "d2deep_position": d2d_pos,
            "AA_targ": aa1,
            "d2deep_mutation_key": f"{aa0}{d2d_pos}{aa1}",
            "proteocast_position": np.nan,
            "proteocast_query_residue": "",
            "proteocast_mutation_key": "",
            "query_sequence_available": False,
            "query_sequence_source": "",
            "sequence_equal": False,
            "d2deep_sequence_length": len(d2d_seq),
            "proteocast_sequence_length": np.nan,
            "sequence_mapping_method": "",
            "alignment_identity": np.nan,
            "d2deep_coverage": np.nan,
            "proteocast_coverage": np.nan,
            "alignment_score": np.nan,
            "position_mapped": False,
            "residue_match": False,
            "proteocast_mutation_found": False,
            "position_qc_pass": False,
        }

        if not pc_uid:
            records.append(rec)
            continue

        folder = jobs_dir / pc_uid
        if not folder.is_dir():
            records.append(rec)
            continue

        if pc_uid not in query_cache:
            query_cache[pc_uid] = load_query_sequence(folder)

        pc_seq, query_source = query_cache[pc_uid]
        rec["query_sequence_available"] = bool(pc_seq)
        rec["query_sequence_source"] = query_source

        if not pc_seq:
            records.append(rec)
            continue

        rec["proteocast_sequence_length"] = len(pc_seq)
        rec["sequence_equal"] = d2d_seq == pc_seq

        cache_key = (raw_uid, d2d_seq, pc_uid)

        if cache_key not in sequence_map_cache:
            mapping, method = exact_or_substring_mapping(d2d_seq, pc_seq)

            if mapping is not None:
                sequence_map_cache[cache_key] = {
                    "mapping": mapping,
                    "method": method,
                    "alignment_identity": 1.0,
                    "d2deep_coverage": len(mapping) / len(d2d_seq),
                    "proteocast_coverage": (
                        len(set(mapping.values())) / len(pc_seq)
                    ),
                    "alignment_score": np.nan,
                }
            else:
                mapping, stats = global_alignment_mapping(d2d_seq, pc_seq)
                sequence_map_cache[cache_key] = {
                    "mapping": mapping,
                    **stats,
                }

        sm = sequence_map_cache[cache_key]

        rec["sequence_mapping_method"] = sm["method"]
        rec["alignment_identity"] = sm["alignment_identity"]
        rec["d2deep_coverage"] = sm["d2deep_coverage"]
        rec["proteocast_coverage"] = sm["proteocast_coverage"]
        rec["alignment_score"] = sm["alignment_score"]

        pc_pos = sm["mapping"].get(d2d_pos)

        if pc_pos is not None and 1 <= pc_pos <= len(pc_seq):
            rec["proteocast_position"] = int(pc_pos)
            rec["position_mapped"] = True
            pc_residue = pc_seq[pc_pos - 1]
            rec["proteocast_query_residue"] = pc_residue
            rec["residue_match"] = pc_residue == aa0
            rec["proteocast_mutation_key"] = f"{aa0}{pc_pos}{aa1}"

            if pc_uid not in mutation_cache:
                mutation_cache[pc_uid] = load_mutation_set(folder)

            rec["proteocast_mutation_found"] = (
                rec["proteocast_mutation_key"] in mutation_cache[pc_uid]
            )

        rec["position_qc_pass"] = bool(
            rec["position_mapped"]
            and rec["residue_match"]
            and rec["proteocast_mutation_found"]
        )

        records.append(rec)

        if (idx + 1) % 500 == 0:
            print(
                f"[INFO] processed {idx + 1}/{len(d2d)} rows; "
                f"unique sequence maps={len(sequence_map_cache)}"
            )

    out = pd.DataFrame(records)

    if len(out) != len(d2d):
        raise AssertionError("Row count changed during position mapping.")

    if not np.array_equal(
        out["d2deep_row_id"].to_numpy(),
        np.arange(len(d2d))
    ):
        raise AssertionError("D2Deep row order was not preserved.")

    out.to_csv(output_csv, index=False)

    failures = out[~out["position_qc_pass"]].copy()
    failures.to_csv(failure_csv, index=False)

    direct = out["mapping_source"] == "uniprot"
    canonical = out["mapping_source"] == "uni_canonical"

    summary = {
        "rows": int(len(out)),
        "query_sequence_available_rows": int(
            out["query_sequence_available"].sum()
        ),
        "sequence_equal_rows": int(out["sequence_equal"].sum()),
        "position_mapped_rows": int(out["position_mapped"].sum()),
        "residue_match_rows": int(out["residue_match"].sum()),
        "proteocast_mutation_found_rows": int(
            out["proteocast_mutation_found"].sum()
        ),
        "position_qc_pass_rows": int(out["position_qc_pass"].sum()),
        "position_qc_fail_rows": int((~out["position_qc_pass"]).sum()),
        "mapping_method_counts": {
            str(k): int(v)
            for k, v in out["sequence_mapping_method"]
            .value_counts(dropna=False)
            .to_dict()
            .items()
        },
        "direct_uniprot": {
            "rows": int(direct.sum()),
            "position_qc_pass": int(
                (direct & out["position_qc_pass"]).sum()
            ),
        },
        "uni_canonical": {
            "rows": int(canonical.sum()),
            "position_qc_pass": int(
                (canonical & out["position_qc_pass"]).sum()
            ),
            "position_qc_fail": int(
                (canonical & ~out["position_qc_pass"]).sum()
            ),
        },
        "outputs": {
            "position_mapping_csv": str(output_csv),
            "failures_csv": str(failure_csv),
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
    print(f"Rows preserved:                 {len(out)}")
    print(f"Query sequence available:       {int(out['query_sequence_available'].sum())}")
    print(f"Sequence exactly equal:         {int(out['sequence_equal'].sum())}")
    print(f"Position mapped:                {int(out['position_mapped'].sum())}")
    print(f"Residue matches after mapping:  {int(out['residue_match'].sum())}")
    print(f"Mutation found after mapping:   {int(out['proteocast_mutation_found'].sum())}")
    print(f"POSITION QC PASS:               {int(out['position_qc_pass'].sum())} / {len(out)}")
    print()
    print("[Direct UniProt]")
    print(
        f"Pass: {int((direct & out['position_qc_pass']).sum())} / {int(direct.sum())}"
    )
    print()
    print("[uni_canonical]")
    print(
        f"Pass: {int((canonical & out['position_qc_pass']).sum())} / {int(canonical.sum())}"
    )
    print(
        f"Fail: {int((canonical & ~out['position_qc_pass']).sum())}"
    )
    print()
    print("[Mapping methods]")
    print(out["sequence_mapping_method"].value_counts(dropna=False))
    print()
    print("[OUTPUT]")
    print(output_csv)
    print(failure_csv)
    print(summary_json)
    print()
    print("Next: use `proteocast_position` instead of raw D2Deep position in the final ProteoCast extractor.")


if __name__ == "__main__":
    main()
