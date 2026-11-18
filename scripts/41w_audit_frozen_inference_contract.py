#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41W
Audit the frozen BioD2Deep inference/preprocessing contract.

NO training.
NO inference.
NO checkpoint modification.

Purpose
-------
Before external DRGN inference, determine exactly:

1. Which source scripts define each frozen component.
2. Which checkpoints exist.
3. What preprocessing-related information is stored in checkpoints.
4. Where scalers / means / stds / categorical mappings are defined.
5. Whether external inference can reuse training-time preprocessing
   without fitting anything on DRGN.

Frozen external protocol
------------------------
protocol    = mutation_grouped
split_seed  = 42
model_seed  = 45
refiner_seed = 45
semantic_seed = 45

Outputs
-------
data/interim/drgn_inference_contract/
    source_preprocessing_audit.csv
    checkpoint_contract_audit.json
    checkpoint_inventory.csv
    stage41w_summary.json
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTDIR = (
    PROJECT_ROOT
    / "data/interim/drgn_inference_contract"
)

PROTOCOL = "mutation_grouped"
SPLIT_SEED = 42
MODEL_SEED = 45
REFINER_SEED = 45
SEMANTIC_SEED = 45

TAG = (
    f"{PROTOCOL}_"
    f"split{SPLIT_SEED}_"
    f"model{MODEL_SEED}"
)


# ============================================================
# Frozen source scripts
# ============================================================

SCRIPT_NAMES = [
    "17a_train_original_d2deep_v2.py",
    "23c_train_physchem_linear_residual_v3.py",
    "27b_train_local_evolution_conditioner.py",
    "28b_train_structure_reliability_conditioner.py",
    "33a_compare_pairwise_fusion_multiseed.py",
    "37a_validate_compact_semantic_architecture.py",
]


# ============================================================
# Keywords relevant to external preprocessing
# ============================================================

PATTERN = re.compile(
    r"""
    StandardScaler|
    RobustScaler|
    MinMaxScaler|
    fit_transform|
    transform\(
    |\.fit\(
    |mean_
    |scale_
    |std
    |mu
    |sigma
    |normaliz
    |standardiz
    |variant_class
    |residue_class
    |semantic
    |category
    |categorical
    |encoder
    |mapping
    |vocab
    |feature_cols
    |phys_cols
    |evo_cols
    |struct_cols
    |region_cols
    |torch\.save
    |state_dict
    """,
    re.IGNORECASE | re.VERBOSE,
)


PREPROCESS_KEY_PATTERN = re.compile(
    r"""
    scaler|
    mean|
    std|
    scale|
    norm|
    preprocess|
    encoder|
    vocab|
    category|
    categories|
    class|
    mapping|
    feature|
    phys|
    evo|
    struct|
    region|
    semantic
    """,
    re.IGNORECASE | re.VERBOSE,
)


def find_script(name: str):

    matches = sorted(
        PROJECT_ROOT.rglob(name)
    )

    return (
        matches[0]
        if matches
        else None
    )


def context_lines(
    lines,
    line_idx,
    radius=2,
):

    start = max(
        0,
        line_idx - radius,
    )

    end = min(
        len(lines),
        line_idx + radius + 1,
    )

    return "\n".join(
        f"{i + 1}: {lines[i].rstrip()}"
        for i in range(
            start,
            end,
        )
    )


def summarize_object(
    obj: Any,
    depth=0,
    max_depth=3,
):

    if depth > max_depth:
        return {
            "type":
                type(obj).__name__,
            "truncated":
                True,
        }

    if isinstance(
        obj,
        torch.Tensor,
    ):

        return {
            "type":
                "Tensor",

            "shape":
                list(
                    obj.shape
                ),

            "dtype":
                str(
                    obj.dtype
                ),
        }

    if isinstance(
        obj,
        np.ndarray,
    ):

        return {
            "type":
                "ndarray",

            "shape":
                list(
                    obj.shape
                ),

            "dtype":
                str(
                    obj.dtype
                ),
        }

    if isinstance(
        obj,
        dict,
    ):

        output = {}

        for i, (k, v) in enumerate(
            obj.items()
        ):

            if i >= 100:

                output[
                    "__truncated__"
                ] = (
                    f"{len(obj) - 100} "
                    "more keys"
                )

                break

            key = str(
                k
            )

            # State dicts can contain thousands of tensors.
            if (
                key.lower()
                in {
                    "state_dict",
                    "model_state_dict",
                    "optimizer_state_dict",
                }
                and
                isinstance(
                    v,
                    dict,
                )
            ):

                output[
                    key
                ] = {
                    "type":
                        "state_dict",

                    "n_keys":
                        len(
                            v
                        ),

                    "example_keys":
                        list(
                            map(
                                str,
                                list(
                                    v.keys()
                                )[:20],
                            )
                        ),
                }

            else:

                output[
                    key
                ] = summarize_object(
                    v,
                    depth + 1,
                    max_depth,
                )

        return {
            "type":
                "dict",

            "n_keys":
                len(
                    obj
                ),

            "items":
                output,
        }

    if isinstance(
        obj,
        (list, tuple),
    ):

        return {
            "type":
                type(
                    obj
                ).__name__,

            "length":
                len(
                    obj
                ),

            "items":
                [
                    summarize_object(
                        x,
                        depth + 1,
                        max_depth,
                    )
                    for x
                    in obj[:20]
                ],
        }

    if isinstance(
        obj,
        (
            str,
            int,
            float,
            bool,
        ),
    ) or obj is None:

        return {
            "type":
                type(
                    obj
                ).__name__,

            "value":
                obj,
        }

    return {
        "type":
            type(
                obj
            ).__name__,

        "repr":
            repr(
                obj
            )[:500],
    }


def collect_preprocess_keys(
    obj,
    prefix="",
    depth=0,
    max_depth=5,
):

    hits = []

    if depth > max_depth:
        return hits

    if isinstance(
        obj,
        dict,
    ):

        for key, value in (
            obj.items()
        ):

            key_s = str(
                key
            )

            full = (
                f"{prefix}.{key_s}"
                if prefix
                else key_s
            )

            if PREPROCESS_KEY_PATTERN.search(
                key_s
            ):

                hits.append(
                    {
                        "path":
                            full,

                        "type":
                            type(
                                value
                            ).__name__,

                        "summary":
                            (
                                repr(
                                    value
                                )[:300]
                                if not isinstance(
                                    value,
                                    (
                                        dict,
                                        torch.Tensor,
                                        np.ndarray,
                                    ),
                                )
                                else (
                                    f"shape={list(value.shape)}"
                                    if hasattr(
                                        value,
                                        "shape"
                                    )
                                    else (
                                        f"dict_keys="
                                        f"{list(value.keys())[:20]}"
                                    )
                                )
                            ),
                    }
                )

            hits.extend(
                collect_preprocess_keys(
                    value,
                    prefix=full,
                    depth=depth + 1,
                    max_depth=max_depth,
                )
            )

    return hits


def discover_checkpoints():

    ckpts = []

    expected = {
        "d2deep": (
            PROJECT_ROOT
            / "outputs/training_v2/original_d2deep"
            / TAG
            / "best_model.pt"
        ),

        "physchem": (
            PROJECT_ROOT
            / "outputs/training_v3/physchem_linear_residual"
            / TAG
            / "best_model.pt"
        ),

        "local_evolution": (
            PROJECT_ROOT
            / "outputs/final"
            / f"seed{MODEL_SEED}"
            / "proteocast_local_evolution"
            / TAG
            / "best_evolution_conditioner.pt"
        ),

        "structure": (
            PROJECT_ROOT
            / "outputs/final"
            / f"seed{MODEL_SEED}"
            / "proteocast_structure_v2"
            / TAG
            / "best_structure_reliability_conditioner.pt"
        ),

        "no_pairwise_core": (
            PROJECT_ROOT
            / "outputs/final"
            / f"seed{MODEL_SEED}"
            / "fusion_architecture_multiseed"
            / f"{PROTOCOL}_split{SPLIT_SEED}"
            / "no_pairwise"
            / f"refiner_seed{REFINER_SEED}"
            / "best_model.pt"
        ),
    }

    for component, path in (
        expected.items()
    ):

        ckpts.append(
            {
                "component":
                    component,

                "path":
                    path,

                "expected":
                    True,
            }
        )

    semantic_dir = (
        PROJECT_ROOT
        / "outputs/final"
        / f"seed{MODEL_SEED}"
        / "compact_semantic_architecture"
        / TAG
        / "compact_two_expert_adaptive"
        / f"seed{SEMANTIC_SEED}"
    )

    semantic_pts = (
        sorted(
            semantic_dir.glob(
                "*.pt"
            )
        )
        if semantic_dir.exists()
        else []
    )

    for path in semantic_pts:

        ckpts.append(
            {
                "component":
                    "compact_semantic",

                "path":
                    path,

                "expected":
                    False,
            }
        )

    return ckpts


def main():

    print("=" * 122)
    print(
        "STAGE 41W — FROZEN INFERENCE "
        "CONTRACT AUDIT"
    )
    print("=" * 122)

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # 1. Source-code audit
    # ========================================================

    print()
    print("[1/4] SOURCE PREPROCESSING AUDIT")

    source_rows = []
    script_inventory = []

    for name in SCRIPT_NAMES:

        path = find_script(
            name
        )

        script_inventory.append(
            {
                "script":
                    name,

                "found":
                    path is not None,

                "path":
                    str(
                        path
                    )
                    if path
                    else "",
            }
        )

        print(
            f"{name:<55}",
            (
                str(
                    path
                )
                if path
                else "MISSING"
            ),
        )

        if path is None:
            continue

        text = path.read_text(
            encoding="utf-8",
            errors="ignore",
        )

        lines = (
            text.splitlines()
        )

        for i, line in enumerate(
            lines
        ):

            if PATTERN.search(
                line
            ):

                source_rows.append(
                    {
                        "script":
                            name,

                        "path":
                            str(
                                path
                            ),

                        "line_number":
                            i + 1,

                        "line":
                            line.strip(),

                        "context":
                            context_lines(
                                lines,
                                i,
                                radius=2,
                            ),
                    }
                )

    source_df = pd.DataFrame(
        source_rows
    )

    source_path = (
        OUTDIR
        / "source_preprocessing_audit.csv"
    )

    source_df.to_csv(
        source_path,
        index=False,
    )

    # ========================================================
    # 2. Checkpoint inventory
    # ========================================================

    print()
    print("[2/4] CHECKPOINT INVENTORY")

    checkpoint_specs = (
        discover_checkpoints()
    )

    inventory_rows = []

    checkpoint_contract = {}

    for spec in checkpoint_specs:

        component = spec[
            "component"
        ]

        path = spec[
            "path"
        ]

        exists = (
            path.exists()
        )

        print(
            f"{component:<24}",
            (
                str(
                    path
                )
                if exists
                else f"MISSING: {path}"
            ),
        )

        inventory_rows.append(
            {
                "component":
                    component,

                "path":
                    str(
                        path
                    ),

                "exists":
                    exists,

                "size_bytes":
                    (
                        int(
                            path.stat().st_size
                        )
                        if exists
                        else np.nan
                    ),
            }
        )

        if not exists:
            continue

        try:

            obj = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )

            contract = {
                "load_ok":
                    True,

                "structure":
                    summarize_object(
                        obj
                    ),

                "preprocessing_key_hits":
                    collect_preprocess_keys(
                        obj
                    ),
            }

        except Exception as exc:

            contract = {
                "load_ok":
                    False,

                "error":
                    (
                        f"{type(exc).__name__}: "
                        f"{exc}"
                    ),
            }

        checkpoint_contract[
            f"{component}::{path.name}"
        ] = contract

    inventory_df = pd.DataFrame(
        inventory_rows
    )

    inventory_path = (
        OUTDIR
        / "checkpoint_inventory.csv"
    )

    inventory_df.to_csv(
        inventory_path,
        index=False,
    )

    # ========================================================
    # 3. Save checkpoint contract
    # ========================================================

    print()
    print("[3/4] PREPROCESSING KEY HITS")

    for name, contract in (
        checkpoint_contract.items()
    ):

        print()
        print(
            name
        )

        if not contract.get(
            "load_ok",
            False,
        ):

            print(
                "  LOAD FAILED:",
                contract.get(
                    "error"
                ),
            )

            continue

        hits = contract.get(
            "preprocessing_key_hits",
            [],
        )

        if not hits:

            print(
                "  no preprocessing-like "
                "checkpoint keys detected"
            )

        for hit in hits[:50]:

            print(
                " ",
                hit[
                    "path"
                ],
                "|",
                hit[
                    "type"
                ],
                "|",
                hit[
                    "summary"
                ],
            )

    contract_path = (
        OUTDIR
        / "checkpoint_contract_audit.json"
    )

    contract_path.write_text(
        json.dumps(
            checkpoint_contract,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ========================================================
    # 4. Summary
    # ========================================================

    print()
    print("[4/4] SUMMARY")

    scripts_found = sum(
        x[
            "found"
        ]
        for x
        in script_inventory
    )

    ckpt_found = int(
        inventory_df[
            "exists"
        ].sum()
    )

    ckpt_total = len(
        inventory_df
    )

    ckpt_with_preprocess_keys = 0

    for contract in (
        checkpoint_contract.values()
    ):

        if (
            contract.get(
                "load_ok",
                False,
            )
            and
            len(
                contract.get(
                    "preprocessing_key_hits",
                    [],
                )
            )
            > 0
        ):

            ckpt_with_preprocess_keys += 1

    summary = {
        "stage":
            "41W",

        "external_protocol": {
            "protocol":
                PROTOCOL,

            "split_seed":
                SPLIT_SEED,

            "model_seed":
                MODEL_SEED,

            "refiner_seed":
                REFINER_SEED,

            "semantic_seed":
                SEMANTIC_SEED,
        },

        "scripts_found":
            int(
                scripts_found
            ),

        "scripts_expected":
            len(
                SCRIPT_NAMES
            ),

        "source_preprocessing_hits":
            int(
                len(
                    source_df
                )
            ),

        "checkpoints_found":
            ckpt_found,

        "checkpoint_inventory_rows":
            ckpt_total,

        "checkpoints_with_preprocessing_keys":
            int(
                ckpt_with_preprocess_keys
            ),

        "outputs": {
            "source_audit":
                str(
                    source_path
                ),

            "checkpoint_inventory":
                str(
                    inventory_path
                ),

            "checkpoint_contract":
                str(
                    contract_path
                ),
        },
    }

    summary_path = (
        OUTDIR
        / "stage41w_summary.json"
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
    print("=" * 122)
    print(
        "STAGE 41W SUMMARY"
    )
    print("=" * 122)

    print(
        "Protocol:",
        PROTOCOL
    )

    print(
        "Split seed:",
        SPLIT_SEED
    )

    print(
        "Model seed:",
        MODEL_SEED
    )

    print(
        "Scripts:",
        f"{scripts_found}/{len(SCRIPT_NAMES)}"
    )

    print(
        "Source preprocessing hits:",
        len(
            source_df
        )
    )

    print(
        "Checkpoint files:",
        f"{ckpt_found}/{ckpt_total}"
    )

    print(
        "Checkpoints with "
        "preprocessing-like keys:",
        ckpt_with_preprocess_keys
    )

    print()
    print(
        "Source audit:",
        source_path
    )

    print(
        "Checkpoint inventory:",
        inventory_path
    )

    print(
        "Checkpoint contract:",
        contract_path
    )

    print(
        "Summary:",
        summary_path
    )

    print("=" * 122)


if __name__ == "__main__":
    main()