#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41Y.1
Recover the exact historical semantic preprocessing schema.

NO TRAINING.
NO INFERENCE.
NO FILE MODIFICATION.

Goal
----
Frozen checkpoint requires:

    evolution_semantics = 13D
    regional_context    = 18D

Current external reconstruction gives:

    evolution_semantics = 9D
    regional_context    = 14D

This script determines which historical training population
reproduces the frozen checkpoint dimensions and feature ordering.
"""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    PROJECT_ROOT
    / "scripts"
    / "37a_validate_compact_semantic_architecture.py"
)

FROZEN_POOL = (
    PROJECT_ROOT
    / "data/processed/training"
    / "d2deep_training_pool_2200.csv"
)

MASTER = (
    PROJECT_ROOT
    / "data/processed/master"
    / "d2deep_plus_master.csv"
)

SPLIT_NPZ = (
    PROJECT_ROOT
    / "data/processed/splits"
    / "d2deep_split_indices_seed42.npz"
)

SEMANTIC_CKPT = (
    PROJECT_ROOT
    / "outputs/final/seed45"
    / "compact_semantic_architecture"
    / "mutation_grouped_split42_model45"
    / "compact_two_expert_adaptive"
    / "seed45"
    / "best_model.pt"
)

EXPECTED_EVO_DIM = 13
EXPECTED_REGION_DIM = 18

CATEGORICAL_COLS = [
    "variant_class",
    "residue_class",
    "gemme_segment_state",
    "plddt_segment_state",
]


# ============================================================
# Import original Stage37A
# ============================================================

def import_stage37a():

    spec = importlib.util.spec_from_file_location(
        "stage37a_schema_recovery",
        SOURCE,
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot import {SOURCE}"
        )

    mod = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        mod
    )

    return mod


# ============================================================
# Strict alignment 7510 -> frozen 6608
# ============================================================

def align_master(
    frozen,
    master,
):

    if "d2deep_row_id" not in frozen.columns:
        raise RuntimeError(
            "Frozen pool missing d2deep_row_id."
        )

    if "d2deep_row_id" not in master.columns:
        raise RuntimeError(
            "Master missing d2deep_row_id."
        )

    if not frozen["d2deep_row_id"].is_unique:
        raise RuntimeError(
            "Frozen d2deep_row_id not unique."
        )

    if not master["d2deep_row_id"].is_unique:
        raise RuntimeError(
            "Master d2deep_row_id not unique."
        )

    idx = master.set_index(
        "d2deep_row_id",
        drop=False,
    )

    missing = (
        set(
            frozen["d2deep_row_id"]
        )
        -
        set(
            master["d2deep_row_id"]
        )
    )

    if missing:
        raise RuntimeError(
            f"Missing frozen IDs in master: "
            f"{len(missing)}"
        )

    aligned = (
        idx.loc[
            frozen[
                "d2deep_row_id"
            ].tolist()
        ]
        .reset_index(
            drop=True
        )
    )

    if len(aligned) != 6608:
        raise RuntimeError(
            f"Aligned rows={len(aligned)}"
        )

    return aligned


# ============================================================
# Print category values
# ============================================================

def print_categories(
    name,
    pool,
    train_idx,
):

    print()
    print(
        f"Categorical values — {name}"
    )

    for col in CATEGORICAL_COLS:

        if col not in pool.columns:

            print(
                f"  {col}: MISSING COLUMN"
            )

            continue

        raw = (
            pool[
                col
            ]
            .astype("string")
            .fillna(
                "__MISSING__"
            )
            .astype(str)
            .to_numpy()
        )

        vals = sorted(
            set(
                raw[
                    train_idx
                ].tolist()
            )
        )

        print(
            f"  {col:<24}"
            f"n={len(vals):<3} "
            f"{vals}"
        )


# ============================================================
# Evaluate one candidate schema
# ============================================================

def evaluate_candidate(
    mod,
    name,
    pool,
    train_idx,
):

    print()
    print(
        "=" * 118
    )

    print(
        f"CANDIDATE: {name}"
    )

    print(
        "=" * 118
    )

    if len(train_idx) == 0:
        raise RuntimeError(
            f"{name}: empty train_idx"
        )

    if int(
        np.max(
            train_idx
        )
    ) >= len(
        pool
    ):
        raise RuntimeError(
            f"{name}: train_idx out of bounds. "
            f"max={np.max(train_idx)}, "
            f"rows={len(pool)}"
        )

    (
        matrices,
        names,
    ) = mod.build_group_matrices(
        pool,
        train_idx,
    )

    dims = {
        key:
            int(
                value.shape[
                    1
                ]
            )
        for key, value
        in matrices.items()
    }

    print(
        "Rows:",
        len(
            pool
        )
    )

    print(
        "Train rows:",
        len(
            train_idx
        )
    )

    print(
        "Dimensions:",
        dims
    )

    print_categories(
        name,
        pool,
        train_idx,
    )

    print()
    print(
        "EVOLUTION FEATURE NAMES"
    )

    for i, feature in enumerate(
        names[
            "evolution_semantics"
        ]
    ):

        print(
            f"  {i:02d}: {feature}"
        )

    print()
    print(
        "REGIONAL FEATURE NAMES"
    )

    for i, feature in enumerate(
        names[
            "regional_context"
        ]
    ):

        print(
            f"  {i:02d}: {feature}"
        )

    exact = (
        dims.get(
            "evolution_semantics"
        )
        ==
        EXPECTED_EVO_DIM
        and
        dims.get(
            "regional_context"
        )
        ==
        EXPECTED_REGION_DIM
    )

    print()
    print(
        "FROZEN DIMENSION MATCH:",
        "YES"
        if exact
        else "NO"
    )

    return {
        "name":
            name,

        "evolution_dim":
            dims.get(
                "evolution_semantics"
            ),

        "region_dim":
            dims.get(
                "regional_context"
            ),

        "exact_match":
            exact,

        "evolution_features":
            names[
                "evolution_semantics"
            ],

        "region_features":
            names[
                "regional_context"
            ],
    }


# ============================================================
# Inspect original 37A source
# ============================================================

def inspect_original_main(
    mod,
):

    print()
    print(
        "=" * 118
    )

    print(
        "ORIGINAL STAGE37A TRAINING SOURCE"
    )

    print(
        "=" * 118
    )

    # --------------------------------------------------------
    # Useful module path-like globals
    # --------------------------------------------------------

    print()
    print(
        "PATH-LIKE GLOBALS:"
    )

    for key, value in vars(
        mod
    ).items():

        upper = key.upper()

        if not any(
            token in upper
            for token in [
                "MASTER",
                "POOL",
                "SPLIT",
                "DATA",
            ]
        ):
            continue

        if isinstance(
            value,
            (
                str,
                Path,
            )
        ):

            print(
                f"  {key:<35} {value}"
            )

    # --------------------------------------------------------
    # Extract important lines from main()
    # --------------------------------------------------------

    try:

        source = inspect.getsource(
            mod.main
        )

    except Exception as exc:

        print(
            "Cannot inspect main():",
            exc
        )

        return

    lines = source.splitlines()

    keywords = [
        "read_csv",
        "pool",
        "master",
        "split",
        "train_idx",
        "val_idx",
        "build_group_matrices",
    ]

    print()
    print(
        "RELEVANT main() LINES:"
    )

    shown = set()

    for i, line in enumerate(
        lines
    ):

        if not any(
            key.lower()
            in line.lower()
            for key in keywords
        ):

            continue

        start = max(
            0,
            i - 3,
        )

        end = min(
            len(lines),
            i + 5,
        )

        block_key = (
            start,
            end,
        )

        if block_key in shown:
            continue

        shown.add(
            block_key
        )

        print()
        print(
            "-" * 90
        )

        for j in range(
            start,
            end,
        ):

            print(
                f"{j+1:04d}: "
                f"{lines[j]}"
            )


# ============================================================
# Main
# ============================================================

def main():

    print(
        "=" * 118
    )

    print(
        "STAGE 41Y.1 — RECOVER "
        "FROZEN SEMANTIC SCHEMA"
    )

    print(
        "=" * 118
    )

    for path in [
        SOURCE,
        FROZEN_POOL,
        MASTER,
        SPLIT_NPZ,
        SEMANTIC_CKPT,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )

    mod = import_stage37a()

    frozen = (
        pd.read_csv(
            FROZEN_POOL
        )
        .reset_index(
            drop=True
        )
    )

    master = (
        pd.read_csv(
            MASTER
        )
        .reset_index(
            drop=True
        )
    )

    aligned = align_master(
        frozen,
        master,
    )

    split = np.load(
        SPLIT_NPZ,
        allow_pickle=False,
    )

    train_idx = (
        split[
            "mutation_train_idx"
        ]
        .astype(
            np.int64
        )
    )

    val_idx = (
        split[
            "mutation_val_idx"
        ]
        .astype(
            np.int64
        )
    )

    print()
    print(
        "Frozen rows:",
        len(
            frozen
        )
    )

    print(
        "Master rows:",
        len(
            master
        )
    )

    print(
        "Aligned rows:",
        len(
            aligned
        )
    )

    print(
        "Frozen train:",
        len(
            train_idx
        )
    )

    print(
        "Frozen val:",
        len(
            val_idx
        )
    )

    # ========================================================
    # Checkpoint target dimensions
    # ========================================================

    ckpt = torch.load(
        SEMANTIC_CKPT,
        map_location="cpu",
        weights_only=False,
    )

    state = ckpt[
        "model_state_dict"
    ]

    target_evo = int(
        state[
            "experts.evolution_semantics.encoder.weight"
        ].shape[
            1
        ]
    )

    target_region = int(
        state[
            "experts.regional_context.encoder.weight"
        ].shape[
            1
        ]
    )

    print()
    print(
        "CHECKPOINT TARGET:"
    )

    print(
        "  evolution_semantics:",
        target_evo
    )

    print(
        "  regional_context:",
        target_region
    )

    if (
        target_evo
        != EXPECTED_EVO_DIM
        or
        target_region
        != EXPECTED_REGION_DIM
    ):

        raise RuntimeError(
            "Unexpected checkpoint dimensions."
        )

    # ========================================================
    # Original source inspection
    # ========================================================

    inspect_original_main(
        mod
    )

    # ========================================================
    # Candidate A
    # Current strict alignment approach
    # ========================================================

    results = []

    results.append(
        evaluate_candidate(
            mod,
            "A_ALIGNED_6608_FROZEN_TRAIN",
            aligned,
            train_idx,
        )
    )

    # ========================================================
    # Candidate B
    # Historical positional interpretation:
    # apply the same numeric split indices directly to
    # the current 7510-row master.
    # ========================================================

    results.append(
        evaluate_candidate(
            mod,
            "B_RAW_7510_POSITIONAL_TRAIN",
            master,
            train_idx,
        )
    )

    # ========================================================
    # Candidate C
    # Match actual frozen TRAIN row IDs into the 7510 master.
    # ========================================================

    train_ids = (
        frozen.iloc[
            train_idx
        ][
            "d2deep_row_id"
        ]
        .tolist()
    )

    master_id_to_pos = {
        value:
            i
        for i, value
        in enumerate(
            master[
                "d2deep_row_id"
            ].tolist()
        )
    }

    missing_ids = [
        value
        for value in train_ids
        if value
        not in master_id_to_pos
    ]

    if missing_ids:

        raise RuntimeError(
            f"Missing train IDs in master: "
            f"{len(missing_ids)}"
        )

    mapped_train_idx = np.asarray(
        [
            master_id_to_pos[
                value
            ]
            for value
            in train_ids
        ],
        dtype=np.int64,
    )

    results.append(
        evaluate_candidate(
            mod,
            "C_RAW_7510_ID_MAPPED_TRAIN",
            master,
            mapped_train_idx,
        )
    )

    # ========================================================
    # Candidate D — diagnostic only
    # ========================================================

    results.append(
        evaluate_candidate(
            mod,
            "D_RAW_7510_ALL_ROWS_VOCAB_DIAGNOSTIC_ONLY",
            master,
            np.arange(
                len(
                    master
                ),
                dtype=np.int64,
            ),
        )
    )

    # ========================================================
    # Final
    # ========================================================

    print()
    print(
        "=" * 118
    )

    print(
        "STAGE 41Y.1 SUMMARY"
    )

    print(
        "=" * 118
    )

    exact = []

    for result in results:

        print(
            f"{result['name']:<44} "
            f"evo={result['evolution_dim']:<3} "
            f"region={result['region_dim']:<3} "
            f"match={result['exact_match']}"
        )

        if result[
            "exact_match"
        ]:

            exact.append(
                result[
                    "name"
                ]
            )

    print()
    print(
        "Exact 13D/18D candidates:",
        exact
    )

    if len(
        exact
    ) == 1:

        print()
        print(
            "SCHEMA RECOVERY:"
            " UNIQUE CANDIDATE FOUND"
        )

        print(
            "Selected:",
            exact[
                0
            ]
        )

    elif len(
        exact
    ) == 0:

        print()
        print(
            "SCHEMA RECOVERY:"
            " NO CURRENT-DATA CANDIDATE "
            "REPRODUCES CHECKPOINT"
        )

        print(
            "This indicates the semantic "
            "checkpoint was trained with an "
            "older/different categorical master "
            "or a saved schema must be recovered."
        )

    else:

        print()
        print(
            "SCHEMA RECOVERY:"
            " MULTIPLE CANDIDATES MATCH."
        )

        print(
            "Need source-code contract "
            "to choose safely."
        )

    print(
        "=" * 118
    )


if __name__ == "__main__":
    main()