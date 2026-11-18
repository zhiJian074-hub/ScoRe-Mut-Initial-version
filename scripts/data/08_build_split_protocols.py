#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 08: Build reproducible train/validation split protocols for the exact
6608-row D2Deep training pool.

This step does NOT train a model.

Inputs
------
data/processed/training/d2deep_training_pool_2200.csv
data/features/d2deep/d2deep_official_feature_index.csv
data/features/d2deep/d2deep_official_2200.npz

Outputs
-------
data/processed/splits/
├── split_row_stratified_seed42.csv
├── split_mutation_grouped_seed42.csv
├── split_canonical_grouped_seed42.csv
├── d2deep_split_indices_seed42.npz
└── split_summary_seed42.json

Protocols
---------
1) row_stratified
   - 90/10 stratified row-level split.
   - Closest to a conventional paper-style internal validation split.
   - WARNING: duplicate mutations can appear in both train and validation.

2) mutation_grouped
   - 90/10 split while keeping every identical mutation key in exactly one side.
   - Prevents duplicate-mutation leakage.
   - Conflicting labels for the same mutation remain together; nothing is deleted.

3) canonical_grouped
   - 90/10 split grouped by `uni_canonical` when available.
   - Prevents the same canonical protein/gene from appearing in both sides.
   - This is the strictest internal generalization protocol here.

Notes
-----
- The script does NOT claim that seed=42 reproduces the exact unpublished
  row identities used by the original D2Deep authors.
- All three protocols use the same exact 6608 rows and labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd


VAL_FRACTION = 0.10
DEFAULT_SEED = 42
GROUP_SEARCH_TRIALS = 2000


def build_mutation_key(row: pd.Series) -> str:
    return (
        f"{str(row['uniprot']).strip()}_"
        f"{str(row['AA_orig']).strip().upper()}"
        f"{int(row['position'])}"
        f"{str(row['AA_targ']).strip().upper()}"
    )


def stratified_row_split(
    y: np.ndarray,
    val_fraction: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deterministic stratified row-level split without requiring scikit-learn.
    """
    rng = np.random.default_rng(seed)

    train_parts = []
    val_parts = []

    for label in sorted(np.unique(y)):
        idx = np.where(y == label)[0].copy()
        rng.shuffle(idx)

        n_val = int(round(len(idx) * val_fraction))
        n_val = max(1, min(n_val, len(idx) - 1))

        val_parts.append(idx[:n_val])
        train_parts.append(idx[n_val:])

    train_idx = np.sort(np.concatenate(train_parts))
    val_idx = np.sort(np.concatenate(val_parts))
    return train_idx, val_idx


def grouped_candidate_split(
    groups: np.ndarray,
    y: np.ndarray,
    val_fraction: float,
    seed: int,
    trials: int = GROUP_SEARCH_TRIALS,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Search many random group assignments and choose the split that best
    matches both:
      - requested validation row fraction
      - global positive-label fraction

    Groups are indivisible, so exact 10% may not always be possible.
    """
    groups = np.asarray(groups, dtype=object)
    y = np.asarray(y, dtype=int)

    unique_groups, inverse = np.unique(groups, return_inverse=True)
    n_groups = len(unique_groups)

    group_rows = []
    group_n = np.zeros(n_groups, dtype=int)
    group_pos = np.zeros(n_groups, dtype=int)

    for g_idx in range(n_groups):
        rows = np.where(inverse == g_idx)[0]
        group_rows.append(rows)
        group_n[g_idx] = len(rows)
        group_pos[g_idx] = int(y[rows].sum())

    total_n = len(y)
    global_pos_rate = float(y.mean())
    target_n = total_n * val_fraction

    best = None
    best_score = float("inf")

    base_rng = np.random.default_rng(seed)

    for trial in range(trials):
        # Derive a deterministic independent seed per trial.
        trial_seed = int(base_rng.integers(0, 2**32 - 1))
        rng = np.random.default_rng(trial_seed)

        order = np.arange(n_groups)
        rng.shuffle(order)

        selected = []
        val_n = 0

        for g_idx in order:
            # Add groups until we are around the target.
            if val_n < target_n:
                selected.append(g_idx)
                val_n += group_n[g_idx]
            else:
                break

        # Also evaluate removing the final selected group if that is closer.
        candidates = [selected]
        if len(selected) > 1:
            candidates.append(selected[:-1])

        for chosen in candidates:
            if not chosen or len(chosen) == n_groups:
                continue

            chosen = np.asarray(chosen, dtype=int)
            cand_n = int(group_n[chosen].sum())
            cand_pos = int(group_pos[chosen].sum())
            cand_rate = cand_pos / cand_n if cand_n else 0.0

            size_error = abs(cand_n / total_n - val_fraction)
            rate_error = abs(cand_rate - global_pos_rate)

            # Size is primary; label balance is secondary but important.
            score = size_error + rate_error

            if score < best_score:
                best_score = score
                best = {
                    "chosen_groups": chosen.copy(),
                    "val_rows": cand_n,
                    "val_pos_rate": cand_rate,
                    "size_error": size_error,
                    "rate_error": rate_error,
                    "score": score,
                }

    if best is None:
        raise RuntimeError("Could not construct a valid grouped split.")

    val_group_set = set(best["chosen_groups"].tolist())

    is_val = np.array(
        [g_idx in val_group_set for g_idx in inverse],
        dtype=bool,
    )

    val_idx = np.where(is_val)[0]
    train_idx = np.where(~is_val)[0]

    stats = {
        "score": float(best["score"]),
        "size_error": float(best["size_error"]),
        "label_rate_error": float(best["rate_error"]),
        "unique_groups_total": int(n_groups),
        "unique_groups_val": int(len(val_group_set)),
    }

    return np.sort(train_idx), np.sort(val_idx), stats


def split_frame(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    protocol: str,
) -> pd.DataFrame:
    out = df[
        [
            "training_row_index",
            "d2deep_row_id",
            "uniprot",
            "uni_canonical",
            "mutation_key",
            "label",
        ]
    ].copy()

    split = np.full(len(out), "", dtype=object)
    split[train_idx] = "train"
    split[val_idx] = "val"

    if np.any(split == ""):
        raise AssertionError(f"{protocol}: unassigned rows detected.")

    out["split"] = split
    out["protocol"] = protocol
    return out


def overlap_count(
    frame: pd.DataFrame,
    group_col: str,
) -> int:
    """
    Number of group identities that occur in both train and validation.
    """
    train_groups = set(
        frame.loc[frame["split"] == "train", group_col]
        .dropna()
        .astype(str)
    )
    val_groups = set(
        frame.loc[frame["split"] == "val", group_col]
        .dropna()
        .astype(str)
    )
    return len(train_groups & val_groups)


def summarize_split(
    frame: pd.DataFrame,
) -> Dict:
    train = frame[frame["split"] == "train"]
    val = frame[frame["split"] == "val"]

    def block(x: pd.DataFrame) -> Dict:
        counts = x["label"].value_counts().sort_index().to_dict()
        return {
            "rows": int(len(x)),
            "fraction": float(len(x) / len(frame)),
            "label_0": int(counts.get(0, 0)),
            "label_1": int(counts.get(1, 0)),
            "positive_rate": float(x["label"].mean()),
            "unique_mutations": int(x["mutation_key"].nunique()),
            "unique_raw_uniprot": int(x["uniprot"].nunique()),
            "unique_canonical": int(x["uni_canonical"].nunique()),
        }

    return {
        "train": block(train),
        "val": block(val),
        "mutation_overlap_train_val": int(
            overlap_count(frame, "mutation_key")
        ),
        "raw_uniprot_overlap_train_val": int(
            overlap_count(frame, "uniprot")
        ),
        "canonical_overlap_train_val": int(
            overlap_count(frame, "uni_canonical")
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root; default assumes scripts/data/08_build_split_protocols.py",
    )
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument(
        "--val-fraction",
        type=float,
        default=VAL_FRACTION,
    )
    args = ap.parse_args()

    root = args.project_root.resolve()
    seed = int(args.seed)
    val_fraction = float(args.val_fraction)

    if not (0.0 < val_fraction < 0.5):
        raise ValueError("val-fraction must be between 0 and 0.5.")

    pool_csv = (
        root / "data/processed/training/d2deep_training_pool_2200.csv"
    )
    feature_index_csv = (
        root / "data/features/d2deep/d2deep_official_feature_index.csv"
    )
    feature_npz = (
        root / "data/features/d2deep/d2deep_official_2200.npz"
    )

    out_dir = root / "data/processed/splits"
    out_dir.mkdir(parents=True, exist_ok=True)

    for path in [pool_csv, feature_index_csv, feature_npz]:
        if not path.exists():
            raise FileNotFoundError(path)

    pool = pd.read_csv(pool_csv).reset_index(drop=True)
    index_df = pd.read_csv(feature_index_csv).reset_index(drop=True)

    npz = np.load(feature_npz)
    X = npz["X"]
    y_npz = npz["y"]
    row_ids_npz = npz["row_ids"]

    if len(pool) != 6608:
        raise ValueError(f"Expected 6608 pool rows, got {len(pool)}.")

    if X.shape != (6608, 2200):
        raise ValueError(f"Expected X shape (6608, 2200), got {X.shape}.")

    if len(index_df) != len(pool):
        raise ValueError("Feature index row count does not match training pool.")

    y_pool = pd.to_numeric(pool["label"], errors="raise").astype(int).to_numpy()
    row_ids_pool = pd.to_numeric(
        pool["d2deep_row_id"], errors="raise"
    ).astype(int).to_numpy()

    if not np.array_equal(y_pool, y_npz):
        raise AssertionError("NPZ labels do not match training-pool labels.")

    if not np.array_equal(row_ids_pool, row_ids_npz):
        raise AssertionError("NPZ row_ids do not match training pool.")

    # Use the feature-index key when available, otherwise reconstruct it.
    if "feature_key" in index_df.columns:
        mutation_key = index_df["feature_key"].astype(str).to_numpy()
    else:
        mutation_key = pool.apply(
            build_mutation_key, axis=1
        ).astype(str).to_numpy()

    pool = pool.copy()
    pool.insert(0, "training_row_index", np.arange(len(pool)))
    pool["mutation_key"] = mutation_key

    # Strict grouping identity. If uni_canonical is missing, fallback to raw ID.
    if "uni_canonical" not in pool.columns:
        pool["uni_canonical"] = pool["uniprot"].astype(str)
    else:
        pool["uni_canonical"] = (
            pool["uni_canonical"]
            .where(pool["uni_canonical"].notna(), pool["uniprot"])
            .astype(str)
        )

    y = y_pool

    print("=" * 84)
    print("STEP 08 - BUILD TRAIN / VALIDATION SPLIT PROTOCOLS")
    print("=" * 84)
    print(f"Rows:                         {len(pool)}")
    print(f"Validation target:            {val_fraction:.1%}")
    print(f"Seed:                         {seed}")
    print(f"Unique mutation keys:         {pool['mutation_key'].nunique()}")
    print(f"Unique raw UniProt IDs:       {pool['uniprot'].nunique()}")
    print(f"Unique canonical IDs:         {pool['uni_canonical'].nunique()}")
    print()

    # ------------------------------------------------------------
    # Protocol 1: row-stratified 90/10
    # ------------------------------------------------------------
    row_train, row_val = stratified_row_split(
        y, val_fraction, seed
    )

    row_frame = split_frame(
        pool, row_train, row_val, "row_stratified"
    )

    # ------------------------------------------------------------
    # Protocol 2: mutation-grouped
    # ------------------------------------------------------------
    mut_train, mut_val, mut_search_stats = grouped_candidate_split(
        groups=pool["mutation_key"].astype(str).to_numpy(),
        y=y,
        val_fraction=val_fraction,
        seed=seed,
    )

    mut_frame = split_frame(
        pool, mut_train, mut_val, "mutation_grouped"
    )

    # ------------------------------------------------------------
    # Protocol 3: canonical-protein grouped
    # ------------------------------------------------------------
    can_train, can_val, can_search_stats = grouped_candidate_split(
        groups=pool["uni_canonical"].astype(str).to_numpy(),
        y=y,
        val_fraction=val_fraction,
        seed=seed,
    )

    can_frame = split_frame(
        pool, can_train, can_val, "canonical_grouped"
    )

    # ------------------------------------------------------------
    # Hard invariants
    # ------------------------------------------------------------
    for name, train_idx, val_idx in [
        ("row_stratified", row_train, row_val),
        ("mutation_grouped", mut_train, mut_val),
        ("canonical_grouped", can_train, can_val),
    ]:
        if len(set(train_idx) & set(val_idx)) != 0:
            raise AssertionError(f"{name}: train/val row overlap.")
        if len(train_idx) + len(val_idx) != len(pool):
            raise AssertionError(f"{name}: rows lost or duplicated.")

    if overlap_count(mut_frame, "mutation_key") != 0:
        raise AssertionError(
            "mutation_grouped: mutation leakage detected."
        )

    if overlap_count(can_frame, "uni_canonical") != 0:
        raise AssertionError(
            "canonical_grouped: canonical leakage detected."
        )

    # ------------------------------------------------------------
    # Save CSV assignments
    # ------------------------------------------------------------
    row_csv = out_dir / f"split_row_stratified_seed{seed}.csv"
    mut_csv = out_dir / f"split_mutation_grouped_seed{seed}.csv"
    can_csv = out_dir / f"split_canonical_grouped_seed{seed}.csv"

    row_frame.to_csv(row_csv, index=False)
    mut_frame.to_csv(mut_csv, index=False)
    can_frame.to_csv(can_csv, index=False)

    # Convenient integer indices for training scripts.
    indices_npz = (
        out_dir / f"d2deep_split_indices_seed{seed}.npz"
    )
    np.savez_compressed(
        indices_npz,
        row_train_idx=row_train,
        row_val_idx=row_val,
        mutation_train_idx=mut_train,
        mutation_val_idx=mut_val,
        canonical_train_idx=can_train,
        canonical_val_idx=can_val,
    )

    row_summary = summarize_split(row_frame)
    mut_summary = summarize_split(mut_frame)
    can_summary = summarize_split(can_frame)

    summary = {
        "rows": int(len(pool)),
        "seed": seed,
        "target_val_fraction": val_fraction,
        "global_label_0": int((y == 0).sum()),
        "global_label_1": int((y == 1).sum()),
        "global_positive_rate": float(y.mean()),
        "protocols": {
            "row_stratified": row_summary,
            "mutation_grouped": {
                **mut_summary,
                "search_stats": mut_search_stats,
            },
            "canonical_grouped": {
                **can_summary,
                "search_stats": can_search_stats,
            },
        },
        "outputs": {
            "row_stratified_csv": str(row_csv),
            "mutation_grouped_csv": str(mut_csv),
            "canonical_grouped_csv": str(can_csv),
            "indices_npz": str(indices_npz),
        },
    }

    summary_json = out_dir / f"split_summary_seed{seed}.json"
    summary_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("[Protocol A] row_stratified")
    print(
        f"Train / Val:                  "
        f"{len(row_train)} / {len(row_val)}"
    )
    print(
        f"Val positive rate:            "
        f"{row_summary['val']['positive_rate']:.4f}"
    )
    print(
        f"Mutation overlap:             "
        f"{row_summary['mutation_overlap_train_val']}"
    )
    print(
        f"Canonical overlap:            "
        f"{row_summary['canonical_overlap_train_val']}"
    )
    print()

    print("[Protocol B] mutation_grouped")
    print(
        f"Train / Val:                  "
        f"{len(mut_train)} / {len(mut_val)}"
    )
    print(
        f"Val positive rate:            "
        f"{mut_summary['val']['positive_rate']:.4f}"
    )
    print(
        f"Mutation overlap:             "
        f"{mut_summary['mutation_overlap_train_val']}"
    )
    print(
        f"Canonical overlap:            "
        f"{mut_summary['canonical_overlap_train_val']}"
    )
    print()

    print("[Protocol C] canonical_grouped")
    print(
        f"Train / Val:                  "
        f"{len(can_train)} / {len(can_val)}"
    )
    print(
        f"Val positive rate:            "
        f"{can_summary['val']['positive_rate']:.4f}"
    )
    print(
        f"Mutation overlap:             "
        f"{can_summary['mutation_overlap_train_val']}"
    )
    print(
        f"Canonical overlap:            "
        f"{can_summary['canonical_overlap_train_val']}"
    )
    print()

    print("[OUTPUT]")
    print(row_csv)
    print(mut_csv)
    print(can_csv)
    print(indices_npz)
    print(summary_json)
    print()
    print(
        "Next: choose the primary protocol for the first Original D2Deep "
        "baseline training run."
    )


if __name__ == "__main__":
    main()
