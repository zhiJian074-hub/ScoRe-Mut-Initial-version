#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41Y-0

Inspect the exact runtime API of the frozen BioD2Deep models.

PURPOSE
-------
We already froze:
    - DRGN data
    - D2Deep 2200D
    - PhysChem15
    - ProteoCast context
    - evaluation subsets
    - preprocessing rules

This script only determines the exact Python model-class names
and function signatures required for external inference.

NO training.
NO prediction.
NO data modification.
"""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]


SOURCE_FILES = {
    "fusion":
        PROJECT_ROOT
        / "scripts"
        / "33a_compare_pairwise_fusion_multiseed.py",

    "semantic":
        PROJECT_ROOT
        / "scripts"
        / "37a_validate_compact_semantic_architecture.py",
}


CHECKPOINTS = {
    "no_pairwise":
        PROJECT_ROOT
        / "outputs/final/seed45"
        / "fusion_architecture_multiseed"
        / "mutation_grouped_split42"
        / "no_pairwise"
        / "refiner_seed45"
        / "best_model.pt",

    "compact_semantic":
        PROJECT_ROOT
        / "outputs/final/seed45"
        / "compact_semantic_architecture"
        / "mutation_grouped_split42_model45"
        / "compact_two_expert_adaptive"
        / "seed45"
        / "best_model.pt",
}


def import_module(
    name: str,
    path: Path,
):

    if not path.exists():
        raise FileNotFoundError(
            path
        )

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot import {path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


def print_classes(
    module,
    module_name,
):

    print()
    print(
        "=" * 110
    )
    print(
        f"NN.MODULE CLASSES — {module_name}"
    )
    print(
        "=" * 110
    )

    classes = []

    for name, obj in vars(
        module
    ).items():

        if not inspect.isclass(
            obj
        ):
            continue

        try:
            is_module = issubclass(
                obj,
                nn.Module,
            )

        except Exception:
            is_module = False

        if not is_module:
            continue

        # Ignore imported torch classes.
        if obj.__module__ != module.__name__:
            continue

        classes.append(
            (
                name,
                obj,
            )
        )

    for name, cls in classes:

        print()
        print(
            f"[CLASS] {name}"
        )

        try:
            print(
                "  __init__:",
                inspect.signature(
                    cls.__init__
                ),
            )

        except Exception as exc:
            print(
                "  __init__: ERROR",
                exc,
            )

        try:
            print(
                "  forward :",
                inspect.signature(
                    cls.forward
                ),
            )

        except Exception as exc:
            print(
                "  forward: ERROR",
                exc,
            )

    return [
        name
        for name, _
        in classes
    ]


def print_functions(
    module,
    module_name,
):

    print()
    print(
        "=" * 110
    )
    print(
        f"RELEVANT FUNCTIONS — {module_name}"
    )
    print(
        "=" * 110
    )

    keywords = [
        "build",
        "infer",
        "extract",
        "evolution",
        "structure",
        "group",
        "metric",
        "sigmoid",
        "normalize",
        "split",
        "feature",
    ]

    for name, obj in vars(
        module
    ).items():

        if not inspect.isfunction(
            obj
        ):
            continue

        if obj.__module__ != module.__name__:
            continue

        if not any(
            key in name.lower()
            for key in keywords
        ):
            continue

        try:
            signature = (
                inspect.signature(
                    obj
                )
            )

        except Exception:
            signature = "?"

        print(
            f"{name:<50} {signature}"
        )


def print_checkpoint(
    name,
    path,
):

    print()
    print(
        "=" * 110
    )
    print(
        f"CHECKPOINT — {name}"
    )
    print(
        "=" * 110
    )

    print(
        "Path:",
        path
    )

    if not path.exists():

        print(
            "MISSING"
        )
        return

    obj = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    print(
        "Top-level keys:",
        list(
            obj.keys()
        )
        if isinstance(
            obj,
            dict,
        )
        else type(
            obj
        ),
    )

    if not isinstance(
        obj,
        dict,
    ):
        return

    state = (
        obj.get(
            "model_state_dict"
        )
        or
        obj.get(
            "state_dict"
        )
    )

    if state is None:

        print(
            "No model_state_dict."
        )
        return

    print()
    print(
        "State dict:"
    )

    for key, value in (
        state.items()
    ):

        if isinstance(
            value,
            torch.Tensor,
        ):

            print(
                f"  {key:<70} "
                f"{tuple(value.shape)}"
            )

        else:

            print(
                f"  {key:<70} "
                f"{type(value).__name__}"
            )


def main():

    print(
        "=" * 110
    )
    print(
        "STAGE 41Y-0 — FROZEN RUNTIME API"
    )
    print(
        "=" * 110
    )

    modules = {}

    for name, path in (
        SOURCE_FILES.items()
    ):

        print()
        print(
            "Importing:",
            path
        )

        modules[
            name
        ] = import_module(
            f"stage41y0_{name}",
            path,
        )

    class_summary = {}

    for name, module in (
        modules.items()
    ):

        class_summary[
            name
        ] = print_classes(
            module,
            name,
        )

        print_functions(
            module,
            name,
        )

    for name, path in (
        CHECKPOINTS.items()
    ):

        print_checkpoint(
            name,
            path,
        )

    print()
    print(
        "=" * 110
    )
    print(
        "STAGE 41Y-0 SUMMARY"
    )
    print(
        "=" * 110
    )

    print(
        "Fusion module classes:"
    )

    for name in class_summary[
        "fusion"
    ]:
        print(
            "  ",
            name
        )

    print()

    print(
        "Semantic module classes:"
    )

    for name in class_summary[
        "semantic"
    ]:
        print(
            "  ",
            name
        )

    print()

    print(
        "STAGE 41Y-0: COMPLETE"
    )

    print(
        "=" * 110
    )


if __name__ == "__main__":
    main()