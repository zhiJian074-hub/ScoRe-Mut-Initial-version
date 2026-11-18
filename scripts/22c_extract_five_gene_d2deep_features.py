#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 22c — Extract official D2Deep protein-landscape features for the
five-gene mutation-clean ClinVar benchmark.

Inputs
------
1) data/processed/external/five_gene_clinvar/
   five_gene_mutation_clean_binary_unique.csv
2) data/processed/external/five_gene_clinvar/official_d2deep_alignment/
   five_gene_clean_aligned_official_d2deep.csv
3) data/raw/d2deep/features/protein_landscapes/

Outputs
-------
- five_gene_clean_2200.npz                  : all extracted 2200D vectors
- five_gene_clean_feature_index.csv         : row-aligned metadata
- five_gene_feature_extraction_audit.csv    : QC for every mutation
- official_d2deep_semantics_check.json      : verifies 0.5 threshold / correct_label semantics
- five_gene_feature_summary.json

This step does NOT load our local checkpoint yet.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


MAX_LEN = 2200

GENE_TO_UNIPROT = {
    "TP53": "P04637",
    "BRAF": "P15056",
    "CHEK2": "O96017",
    "AR": "P10275",
    "PTEN": "P60484",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--clean",
        type=Path,
        default=Path(
            "data/processed/external/five_gene_clinvar/"
            "five_gene_mutation_clean_binary_unique.csv"
        ),
    )
    p.add_argument(
        "--aligned-official",
        type=Path,
        default=Path(
            "data/processed/external/five_gene_clinvar/"
            "official_d2deep_alignment/"
            "five_gene_clean_aligned_official_d2deep.csv"
        ),
    )
    p.add_argument(
        "--landscapes",
        type=Path,
        default=Path("data/raw/d2deep/features/protein_landscapes"),
    )
    p.add_argument(
        "--outdir",
        type=Path,
        default=Path("data/features/d2deep/external/five_gene_clinvar"),
    )
    return p.parse_args()


def find_landscape(root: Path, uniprot: str) -> Path:
    candidates = [
        root / f"log_probWT_MUT_{uniprot}_2200AA_57_maxpool.csv",
        root / f"log_probWT_MUT_{uniprot}_2200AA_57maxpool.csv",
    ]
    existing = [p for p in candidates if p.exists()]
    if len(existing) == 1:
        return existing[0]
    if len(existing) > 1:
        raise RuntimeError(f"Multiple landscape files for {uniprot}: {existing}")

    matches = list(root.glob(f"log_probWT_MUT_{uniprot}_2200AA_57*maxpool.csv"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(
        f"Expected exactly one landscape for {uniprot}; found {matches}"
    )


def parse_vector(text: str) -> np.ndarray:
    obj = ast.literal_eval(text)
    if not isinstance(obj, (list, tuple)):
        raise ValueError(f"Expected list/tuple, got {type(obj)}")
    arr = np.asarray(obj, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D vector, got {arr.shape}")
    if len(arr) > MAX_LEN:
        raise ValueError(f"Vector length {len(arr)} > {MAX_LEN}")
    if not np.isfinite(arr).all():
        raise ValueError("Vector contains NaN/Inf")
    return arr


def pad_right(arr: np.ndarray) -> np.ndarray:
    out = np.zeros(MAX_LEN, dtype=np.float32)
    out[: len(arr)] = arr
    return out


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    if not args.clean.exists():
        raise FileNotFoundError(args.clean)
    if not args.landscapes.exists():
        raise FileNotFoundError(args.landscapes)

    clean = pd.read_csv(args.clean)

    required = [
        "source_gene", "uniprot", "AA_orig", "position",
        "AA_targ", "mutation_key", "binary_label"
    ]
    missing = [c for c in required if c not in clean.columns]
    if missing:
        raise ValueError(f"Clean benchmark missing columns: {missing}")

    clean = clean.copy()
    clean["uniprot"] = clean["uniprot"].astype(str).str.strip()
    clean["AA_orig"] = clean["AA_orig"].astype(str).str.upper()
    clean["AA_targ"] = clean["AA_targ"].astype(str).str.upper()
    clean["position"] = pd.to_numeric(clean["position"]).astype(int)
    clean["binary_label"] = pd.to_numeric(clean["binary_label"]).astype(int)
    clean["mutation_key"] = clean["mutation_key"].astype(str).str.strip()

    # Strong consistency check against fixed gene->UniProt mapping.
    for gene, uid in GENE_TO_UNIPROT.items():
        sub = clean.loc[clean["source_gene"].eq(gene)]
        bad = sub.loc[~sub["uniprot"].eq(uid)]
        if len(bad):
            raise ValueError(
                f"{gene}: found rows with unexpected UniProt IDs: "
                f"{bad['uniprot'].unique().tolist()}"
            )

    # Need only mutation keys present in clean benchmark.
    wanted_by_uniprot = defaultdict(dict)
    for i, r in clean.iterrows():
        wanted_by_uniprot[r["uniprot"]][r["mutation_key"]] = i

    vectors = {}
    audit_rows = []

    print("=" * 108)
    print("STEP 22c — EXTRACT FIVE-GENE D2DEEP LANDSCAPE FEATURES")
    print("=" * 108)

    for gene in ["TP53", "BRAF", "CHEK2", "AR", "PTEN"]:
        uid = GENE_TO_UNIPROT[gene]
        path = find_landscape(args.landscapes, uid)
        wanted = wanted_by_uniprot.get(uid, {})
        found = set()

        print(f"{gene:5s} {uid}: targets={len(wanted):4d}  file={path.name}")

        # Headerless CSV: mutation key + Python-style vector list.
        with open(path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            for row in reader:
                if len(row) < 2:
                    continue

                key = row[0].strip()
                if key not in wanted:
                    continue

                vec_text = row[1] if len(row) == 2 else ",".join(row[1:])
                idx = wanted[key]

                try:
                    arr = parse_vector(vec_text)
                    vec2200 = pad_right(arr)
                    vectors[idx] = vec2200
                    found.add(key)
                    status = "ok"
                    raw_len = len(arr)
                except Exception as e:
                    status = f"parse_or_pad_error:{type(e).__name__}"
                    raw_len = np.nan

                rr = clean.loc[idx]
                audit_rows.append(
                    {
                        "clean_row_index": int(idx),
                        "source_gene": gene,
                        "uniprot": uid,
                        "mutation_key": key,
                        "AA_orig": rr["AA_orig"],
                        "position": int(rr["position"]),
                        "AA_targ": rr["AA_targ"],
                        "binary_label": int(rr["binary_label"]),
                        "raw_vector_length": raw_len,
                        "status": status,
                        "landscape_file": path.name,
                    }
                )

        missing_keys = sorted(set(wanted) - found)
        for key in missing_keys:
            idx = wanted[key]
            rr = clean.loc[idx]
            audit_rows.append(
                {
                    "clean_row_index": int(idx),
                    "source_gene": gene,
                    "uniprot": uid,
                    "mutation_key": key,
                    "AA_orig": rr["AA_orig"],
                    "position": int(rr["position"]),
                    "AA_targ": rr["AA_targ"],
                    "binary_label": int(rr["binary_label"]),
                    "raw_vector_length": np.nan,
                    "status": "mutation_not_found",
                    "landscape_file": path.name,
                }
            )

    audit = pd.DataFrame(audit_rows)
    audit = audit.sort_values("clean_row_index").reset_index(drop=True)

    # One audit row should exist per clean mutation.
    if audit["clean_row_index"].duplicated().any():
        dups = audit.loc[audit["clean_row_index"].duplicated(False)]
        raise RuntimeError(
            "Duplicate extraction audit rows detected:\n"
            + dups[["mutation_key", "status"]].to_string(index=False)
        )

    ok_indices = sorted(vectors.keys())
    feature_index = clean.loc[ok_indices].copy()
    feature_index.insert(0, "feature_row", range(len(feature_index)))
    feature_index["clean_row_index"] = ok_indices

    X = (
        np.stack([vectors[i] for i in ok_indices]).astype(np.float32)
        if ok_indices
        else np.empty((0, MAX_LEN), dtype=np.float32)
    )

    np.savez_compressed(args.outdir / "five_gene_clean_2200.npz", X=X)
    feature_index.to_csv(
        args.outdir / "five_gene_clean_feature_index.csv", index=False
    )
    audit.to_csv(
        args.outdir / "five_gene_feature_extraction_audit.csv", index=False
    )

    # ------------------------------------------------------------------
    # Align the official five-gene D2Deep result columns to extracted rows.
    # ------------------------------------------------------------------
    semantics = {
        "aligned_official_file_exists": bool(args.aligned_official.exists()),
        "n_feature_rows": int(len(feature_index)),
    }

    official_aligned_out = feature_index.copy()

    if args.aligned_official.exists():
        aligned = pd.read_csv(args.aligned_official)
        aligned["mutation_key"] = aligned["mutation_key"].astype(str).str.strip()

        official_cols = [
            c for c in aligned.columns
            if c.startswith("official_") or c == "official_combined_match"
        ]

        official_sub = aligned[["mutation_key"] + official_cols].copy()
        official_aligned_out = feature_index.merge(
            official_sub,
            on="mutation_key",
            how="left",
            validate="one_to_one",
        )

        # Verify likely semantics:
        # D2D_prediction should be a continuous pathogenic probability,
        # thresholded at 0.5 against official_clinvar_label.
        if (
            "official_D2D_prediction" in official_aligned_out.columns
            and "official_clinvar_label" in official_aligned_out.columns
        ):
            p = pd.to_numeric(
                official_aligned_out["official_D2D_prediction"], errors="coerce"
            )
            y = pd.to_numeric(
                official_aligned_out["official_clinvar_label"], errors="coerce"
            )
            mask = p.notna() & y.notna()

            pred05 = (p[mask] >= 0.5).astype(int)
            y_int = y[mask].astype(int)
            correct05 = pred05.eq(y_int)

            semantics["official_probability_rows_compared"] = int(mask.sum())
            semantics["official_prediction_min"] = float(p[mask].min()) if mask.any() else None
            semantics["official_prediction_max"] = float(p[mask].max()) if mask.any() else None
            semantics["official_threshold_0p5_accuracy"] = (
                float(correct05.mean()) if mask.any() else None
            )

            # Does author-provided correct_label literally mean prediction correctness?
            if "official_correct_label" in official_aligned_out.columns:
                c = pd.to_numeric(
                    official_aligned_out.loc[mask, "official_correct_label"],
                    errors="coerce",
                )
                cmask = c.notna()
                semantics["correct_label_rows_checked"] = int(cmask.sum())
                semantics["correct_label_matches_threshold_correctness"] = (
                    float(
                        (
                            c[cmask].astype(int).to_numpy()
                            == correct05.loc[c.index[cmask]].astype(int).to_numpy()
                        ).mean()
                    )
                    if cmask.any()
                    else None
                )

        # Compare our independently derived binary labels with official labels.
        if "official_clinvar_label" in official_aligned_out.columns:
            oy = pd.to_numeric(
                official_aligned_out["official_clinvar_label"], errors="coerce"
            )
            yy = pd.to_numeric(
                official_aligned_out["binary_label"], errors="coerce"
            )
            m = oy.notna() & yy.notna()
            semantics["our_vs_official_label_rows"] = int(m.sum())
            semantics["our_vs_official_label_agreement"] = (
                float((oy[m].astype(int) == yy[m].astype(int)).mean())
                if m.any()
                else None
            )

    official_aligned_out.to_csv(
        args.outdir / "five_gene_clean_features_with_official_outputs.csv",
        index=False,
    )

    with open(
        args.outdir / "official_d2deep_semantics_check.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(semantics, f, ensure_ascii=False, indent=2)

    status_counts = {
        str(k): int(v)
        for k, v in audit["status"].value_counts(dropna=False).items()
    }

    gene_summary = {}
    for gene in ["TP53", "BRAF", "CHEK2", "AR", "PTEN"]:
        sub = feature_index.loc[feature_index["source_gene"].eq(gene)]
        gene_summary[gene] = {
            "n": int(len(sub)),
            "label_0": int((sub["binary_label"] == 0).sum()),
            "label_1": int((sub["binary_label"] == 1).sum()),
        }

    summary = {
        "requested_clean_mutations": int(len(clean)),
        "successful_feature_rows": int(len(feature_index)),
        "feature_shape": list(X.shape),
        "status_counts": status_counts,
        "per_gene": gene_summary,
        "official_semantics": semantics,
    }

    with open(
        args.outdir / "five_gene_feature_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("-" * 108)
    print("EXTRACTION SUMMARY")
    print(f"Requested clean mutations:             {len(clean)}")
    print(f"Successfully extracted:                {len(feature_index)}")
    print(f"Feature matrix shape:                  {X.shape}")
    print(f"Status counts:                         {status_counts}")
    print("-" * 108)
    print("PER-GENE EXTRACTED COUNTS")
    for gene, s in gene_summary.items():
        print(
            f"{gene:5s}: n={s['n']:4d}  "
            f"label0={s['label_0']:3d}  label1={s['label_1']:3d}"
        )
    print("-" * 108)
    print("OFFICIAL D2DEEP SEMANTICS CHECK")
    for k, v in semantics.items():
        print(f"{k:50s}: {v}")
    print("-" * 108)
    print(f"Outputs: {args.outdir}")
    print("")
    print("NEXT STEP:")
    print("If extraction is ~594/594 and official D2D_prediction behaves as a")
    print("0-1 pathogenic probability thresholded at 0.5, we can run our frozen")
    print("Original-V2 checkpoint on this exact 2200D matrix and compare:")
    print("  official D2Deep  vs  reproduced local D2Deep.")
    print("=" * 108)


if __name__ == "__main__":
    main()
