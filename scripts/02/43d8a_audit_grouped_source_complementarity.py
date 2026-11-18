#!/usr/bin/env python3
# -*- coding: utf-8 -*-

r"""
================================================================================
Stage 43D-8A — Grouped Source Ablation & Complementarity Audit
================================================================================

Purpose
-------
NO TRAINING.

The goal is to answer the source-level BioD2Deep question directly:

    1) Does the frozen PhysChem branch add value over D2Deep?
    2) Does the grouped ProteoCast branch add value over D2Deep?
    3) Does ProteoCast add incremental value ON TOP OF PhysChem?
    4) Does PhysChem add incremental value ON TOP OF ProteoCast?

This stage intentionally groups ProteoCast information by SOURCE rather than
requiring every individual field/component to improve every metric.

Frozen source decomposition
---------------------------
PhysChem branch:
    r_phys

Grouped ProteoCast branch:
    r_pc =
        r_evo
        + r_struct
        + delta_core
        + delta_semantic

Frozen full CurrentBio context:
    r_full =
        r_phys
        + r_pc

Hard reconstruction checks:
    r_core =
        r_phys
        + r_evo
        + r_struct
        + delta_core

    r_full =
        r_core
        + delta_semantic

    z_full =
        z_d2
        + 0.2 * tanh(r_full)

Four frozen arms
----------------
A. D2Deep:
       z_d2

B. PhysChemOnly:
       z_d2 + 0.2*tanh(r_phys)

C. ProteoCastOnly:
       z_d2 + 0.2*tanh(r_pc)

D. FullFrozenBio:
       z_d2 + 0.2*tanh(r_phys + r_pc)

Important
---------
These are SOURCE ABLATIONS of the existing frozen BioD2Deep correction.

They are NOT newly trained standalone experts.

Therefore:
- If ProteoCastOnly is weak, that does NOT prove ProteoCast information is useless.
- It means the CURRENT scalar grouped representation is not yet a strong
  standalone source.
- If FullFrozenBio > PhysChemOnly, that is direct evidence that the current
  ProteoCast branch adds incremental value when combined with PhysChem.
- If FullFrozenBio <= PhysChemOnly, the next justified stage is a learned
  Grouped ProteoCast Context Expert rather than more per-field gates.

Evaluation
----------
Internal:
    canonical_grouped validation, CONTEXT-COMPLETE rows only.
    This keeps all four arms comparable because ProteoCast context is required.

External development:
    Five-Gene:
        all_594
        unseen_mutation_461

    DRGN:
        context_ready_full_2578
        mutation_unseen_1662
        exact_mutation_seen_916

External labels are POST-HOC evaluation only.
No model/hyperparameter/checkpoint selection occurs in this script.

Core metrics
------------
    AUROC
    AUPRC
    F1
    MCC

Key comparisons
---------------
    PhysChemOnly - D2Deep

    ProteoCastOnly - D2Deep

    FullFrozenBio - D2Deep

    FullFrozenBio - PhysChemOnly
        = incremental ProteoCast value

    FullFrozenBio - ProteoCastOnly
        = incremental PhysChem value

Run
---
cd D:\1\D2Deep-PLUS\pythonProject

python .\scripts\02\43d8a_audit_grouped_source_complementarity.py

Outputs
-------
outputs/final/stage43d8a_grouped_source_complementarity/
    reconstruction_qc.csv
    per_seed_metrics.csv
    paired_deltas.csv
    aggregate_metrics.csv
    aggregate_deltas.csv
    source_support_summary.csv
    stage43d8a_summary.json

SVG
---
svg/
    stage43d8a_grouped_source_core_metrics.svg
    stage43d8a_incremental_proteocast_value.svg
================================================================================
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


SEEDS = [42, 43, 44, 45, 46]
SPLIT_SEED = 42
PROTOCOL = "canonical_grouped"
STRENGTH = 0.2

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662
EXPECTED_DRGN_SEEN = 916

CORE_METRICS = [
    "roc_auc",
    "pr_auc",
    "f1",
    "mcc",
]

DISPLAY_METRICS = {
    "roc_auc": "AUROC",
    "pr_auc": "AUPRC",
    "f1": "F1",
    "mcc": "MCC",
}


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )

    ap.add_argument(
        "--model-seeds",
        nargs="+",
        type=int,
        default=SEEDS,
    )

    ap.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    ap.add_argument(
        "--reconstruction-tolerance",
        type=float,
        default=3e-5,
    )

    return ap.parse_args()


def import_module_from_path(
    name: str,
    path: Path,
):
    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot import module: {path}"
        )

    mod = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        mod
    )

    return mod


def sigmoid_np(
    z: np.ndarray,
) -> np.ndarray:
    z = np.asarray(
        z,
        dtype=np.float64,
    )

    return 1.0 / (
        1.0
        + np.exp(
            -np.clip(
                z,
                -60.0,
                60.0,
            )
        )
    )


def safe_metrics(
    y: np.ndarray,
    p: np.ndarray,
) -> Dict[str, float]:
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    p = np.clip(
        np.asarray(
            p,
            dtype=np.float64,
        ),
        1e-8,
        1.0 - 1e-8,
    )

    pred = (
        p >= 0.5
    ).astype(
        np.int64
    )

    return {
        "bce_loss": float(
            log_loss(
                y,
                p,
                labels=[0, 1],
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y,
                p,
            )
        ),
        "pr_auc": float(
            average_precision_score(
                y,
                p,
            )
        ),
        "f1": float(
            f1_score(
                y,
                pred,
                zero_division=0,
            )
        ),
        "mcc": float(
            matthews_corrcoef(
                y,
                pred,
            )
        ),
        "recall": float(
            recall_score(
                y,
                pred,
                zero_division=0,
            )
        ),
        "precision": float(
            precision_score(
                y,
                pred,
                zero_division=0,
            )
        ),
        "accuracy": float(
            accuracy_score(
                y,
                pred,
            )
        ),
    }


def extract_component(
    *,
    name: str,
    result: dict,
    raw_frame: pd.DataFrame,
) -> np.ndarray:
    """
    Prefer a frozen-pipeline result key.
    Fall back to Stage43B raw Gate-frame columns.
    """
    if name in result:
        arr = np.asarray(
            result[name],
            dtype=np.float64,
        )

    elif name in raw_frame.columns:
        arr = pd.to_numeric(
            raw_frame[name],
            errors="raise",
        ).to_numpy(
            np.float64
        )

    else:
        raise KeyError(
            f"Cannot locate component '{name}'. "
            f"result_keys={sorted(result.keys())}"
        )

    if (
        arr.ndim != 1
        or len(arr) != len(raw_frame)
    ):
        raise RuntimeError(
            f"Invalid component shape for {name}: {arr.shape}; "
            f"expected ({len(raw_frame)},)"
        )

    if not np.all(
        np.isfinite(
            arr
        )
    ):
        raise RuntimeError(
            f"Non-finite values in {name}."
        )

    return arr


def build_grouped_sources(
    *,
    seed: int,
    benchmark: str,
    result: dict,
    raw_frame: pd.DataFrame,
    tolerance: float,
) -> Tuple[
    Dict[str, np.ndarray],
    Dict[str, float],
]:
    """
    Build:
        r_phys
        r_pc = r_evo + r_struct + delta_core + delta_semantic
        r_full = r_phys + r_pc

    and hard-check exact reconstruction.
    """
    names = [
        "r_phys",
        "r_evo",
        "r_struct",
        "delta_core",
        "delta_semantic",
    ]

    comp = {
        name: extract_component(
            name=name,
            result=result,
            raw_frame=raw_frame,
        )
        for name in names
    }

    r_core_stored = np.asarray(
        result["r_core"],
        dtype=np.float64,
    )

    z_d2 = np.asarray(
        result["z_d2"],
        dtype=np.float64,
    )

    z_final = np.asarray(
        result["z_final"],
        dtype=np.float64,
    )

    r_core_reconstructed = (
        comp["r_phys"]
        + comp["r_evo"]
        + comp["r_struct"]
        + comp["delta_core"]
    )

    core_error = float(
        np.max(
            np.abs(
                r_core_reconstructed
                - r_core_stored
            )
        )
    )

    r_pc = (
        comp["r_evo"]
        + comp["r_struct"]
        + comp["delta_core"]
        + comp["delta_semantic"]
    )

    r_full = (
        comp["r_phys"]
        + r_pc
    )

    r_full_reference = (
        r_core_stored
        + comp["delta_semantic"]
    )

    source_error = float(
        np.max(
            np.abs(
                r_full
                - r_full_reference
            )
        )
    )

    z_full_formula = (
        z_d2
        + STRENGTH
        * np.tanh(
            r_full
        )
    )

    final_error = float(
        np.max(
            np.abs(
                z_full_formula
                - z_final
            )
        )
    )

    for (
        error_name,
        error_value,
    ) in [
        (
            "core_reconstruction",
            core_error,
        ),
        (
            "source_reconstruction",
            source_error,
        ),
        (
            "final_logit_reconstruction",
            final_error,
        ),
    ]:
        if error_value > tolerance:
            raise AssertionError(
                f"{error_name} failed: "
                f"seed={seed} benchmark={benchmark} "
                f"error={error_value:.6e} > tolerance={tolerance:.6e}"
            )

    sources = {
        "r_phys": comp["r_phys"],
        "r_proteocast": r_pc,
        "r_full": r_full,
        "z_d2": z_d2,
        "z_full": z_final,
    }

    qc = {
        "seed": int(seed),
        "benchmark": benchmark,
        "n": int(len(raw_frame)),
        "core_reconstruction_max_abs_error": core_error,
        "source_reconstruction_max_abs_error": source_error,
        "final_logit_reconstruction_max_abs_error": final_error,
    }

    return (
        sources,
        qc,
    )


def arm_logits(
    sources: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    z_d2 = np.asarray(
        sources["z_d2"],
        dtype=np.float64,
    )

    r_phys = np.asarray(
        sources["r_phys"],
        dtype=np.float64,
    )

    r_pc = np.asarray(
        sources["r_proteocast"],
        dtype=np.float64,
    )

    return {
        "D2Deep": z_d2,
        "PhysChemOnly": (
            z_d2
            + STRENGTH
            * np.tanh(
                r_phys
            )
        ),
        "ProteoCastOnly": (
            z_d2
            + STRENGTH
            * np.tanh(
                r_pc
            )
        ),
        "FullFrozenBio": (
            z_d2
            + STRENGTH
            * np.tanh(
                r_phys
                + r_pc
            )
        ),
    }


def add_metric_rows(
    rows: list,
    *,
    seed: int,
    benchmark: str,
    scope: str,
    y: np.ndarray,
    logits: Dict[str, np.ndarray],
    mask: np.ndarray | None = None,
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    if mask is None:
        mask = np.ones(
            len(y),
            dtype=bool,
        )

    mask = np.asarray(
        mask,
        dtype=bool,
    )

    if int(
        mask.sum()
    ) <= 0:
        raise RuntimeError(
            f"Empty evaluation scope: {benchmark}/{scope}"
        )

    for model, z in logits.items():
        z = np.asarray(
            z,
            dtype=np.float64,
        )

        if len(z) != len(y):
            raise RuntimeError(
                f"Length mismatch: {benchmark}/{scope}/{model}"
            )

        p = sigmoid_np(
            z[mask]
        )

        m = safe_metrics(
            y[mask],
            p,
        )

        rows.append({
            "seed": int(seed),
            "benchmark": benchmark,
            "scope": scope,
            "model": model,
            "n": int(
                mask.sum()
            ),
            **m,
        })


def build_paired_deltas(
    metric_df: pd.DataFrame,
) -> pd.DataFrame:
    comparisons = [
        (
            "PhysChemOnly_minus_D2Deep",
            "PhysChemOnly",
            "D2Deep",
        ),
        (
            "ProteoCastOnly_minus_D2Deep",
            "ProteoCastOnly",
            "D2Deep",
        ),
        (
            "FullFrozenBio_minus_D2Deep",
            "FullFrozenBio",
            "D2Deep",
        ),
        (
            "FullFrozenBio_minus_PhysChemOnly",
            "FullFrozenBio",
            "PhysChemOnly",
        ),
        (
            "FullFrozenBio_minus_ProteoCastOnly",
            "FullFrozenBio",
            "ProteoCastOnly",
        ),
    ]

    metric_names = [
        "bce_loss",
        "roc_auc",
        "pr_auc",
        "f1",
        "mcc",
        "recall",
        "precision",
        "accuracy",
    ]

    rows = []

    for (
        seed,
        benchmark,
        scope,
    ), sub in metric_df.groupby(
        [
            "seed",
            "benchmark",
            "scope",
        ],
        sort=False,
    ):
        lookup = {
            row["model"]: row
            for _, row
            in sub.iterrows()
        }

        for (
            comparison,
            left,
            right,
        ) in comparisons:
            if (
                left not in lookup
                or right not in lookup
            ):
                continue

            out = {
                "seed": int(seed),
                "benchmark": benchmark,
                "scope": scope,
                "comparison": comparison,
                "left_model": left,
                "right_model": right,
                "n": int(
                    lookup[left]["n"]
                ),
            }

            for metric in metric_names:
                out[
                    f"delta_{metric}"
                ] = (
                    float(
                        lookup[left][metric]
                    )
                    - float(
                        lookup[right][metric]
                    )
                )

            rows.append(
                out
            )

    return pd.DataFrame(
        rows
    )


def aggregate_metrics(
    metric_df: pd.DataFrame,
) -> pd.DataFrame:
    metrics = [
        "bce_loss",
        "roc_auc",
        "pr_auc",
        "f1",
        "mcc",
        "recall",
        "precision",
        "accuracy",
    ]

    agg_map = {}

    for metric in metrics:
        agg_map[
            f"{metric}_mean"
        ] = (
            metric,
            "mean",
        )
        agg_map[
            f"{metric}_std"
        ] = (
            metric,
            "std",
        )

    out = (
        metric_df
        .groupby(
            [
                "benchmark",
                "scope",
                "model",
            ],
            as_index=False,
        )
        .agg(
            seed_count=(
                "seed",
                "nunique",
            ),
            n=(
                "n",
                "first",
            ),
            **agg_map,
        )
    )

    return out


def aggregate_deltas(
    delta_df: pd.DataFrame,
) -> pd.DataFrame:
    metric_names = [
        "bce_loss",
        "roc_auc",
        "pr_auc",
        "f1",
        "mcc",
        "recall",
        "precision",
        "accuracy",
    ]

    rows = []

    for (
        benchmark,
        scope,
        comparison,
    ), sub in delta_df.groupby(
        [
            "benchmark",
            "scope",
            "comparison",
        ],
        sort=False,
    ):
        row = {
            "benchmark": benchmark,
            "scope": scope,
            "comparison": comparison,
            "seed_count": int(
                sub["seed"].nunique()
            ),
            "n": int(
                sub["n"].iloc[0]
            ),
        }

        for metric in metric_names:
            col = f"delta_{metric}"

            values = pd.to_numeric(
                sub[col],
                errors="raise",
            ).to_numpy(
                np.float64
            )

            row[
                f"{col}_mean"
            ] = float(
                np.mean(
                    values
                )
            )

            row[
                f"{col}_std"
            ] = (
                float(
                    np.std(
                        values,
                        ddof=1,
                    )
                )
                if len(values) > 1
                else np.nan
            )

            # For BCE, lower is better.
            if metric == "bce_loss":
                improved = (
                    values < 0.0
                )
            else:
                improved = (
                    values > 0.0
                )

            row[
                f"{col}_improved_seeds"
            ] = int(
                improved.sum()
            )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def build_source_support_summary(
    aggregate_delta_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Descriptive support table.
    This is NOT used to select a model.
    """
    rows = []

    target_comparisons = {
        "PhysChem standalone value":
            "PhysChemOnly_minus_D2Deep",

        "ProteoCast standalone value":
            "ProteoCastOnly_minus_D2Deep",

        "Full Bio value":
            "FullFrozenBio_minus_D2Deep",

        "Incremental ProteoCast value":
            "FullFrozenBio_minus_PhysChemOnly",

        "Incremental PhysChem value":
            "FullFrozenBio_minus_ProteoCastOnly",
    }

    for (
        support_name,
        comparison,
    ) in target_comparisons.items():
        sub = aggregate_delta_df[
            aggregate_delta_df[
                "comparison"
            ]
            == comparison
        ]

        for _, row in sub.iterrows():
            core_values = {
                metric: float(
                    row[
                        f"delta_{metric}_mean"
                    ]
                )
                for metric in CORE_METRICS
            }

            positive_count = int(
                sum(
                    value > 0.0
                    for value
                    in core_values.values()
                )
            )

            nonnegative_count = int(
                sum(
                    value >= 0.0
                    for value
                    in core_values.values()
                )
            )

            rows.append({
                "benchmark": row["benchmark"],
                "scope": row["scope"],
                "support_type": support_name,
                "comparison": comparison,
                "delta_auroc": (
                    core_values["roc_auc"]
                ),
                "delta_auprc": (
                    core_values["pr_auc"]
                ),
                "delta_f1": (
                    core_values["f1"]
                ),
                "delta_mcc": (
                    core_values["mcc"]
                ),
                "positive_core_metrics": (
                    positive_count
                ),
                "nonnegative_core_metrics": (
                    nonnegative_count
                ),
                "all_four_core_positive": bool(
                    positive_count == 4
                ),
                "all_four_core_nonnegative": bool(
                    nonnegative_count == 4
                ),
            })

    return pd.DataFrame(
        rows
    )


def save_grouped_source_figure(
    aggregate_delta_df: pd.DataFrame,
    svg_dir: Path,
):
    scopes = [
        (
            "internal",
            "canonical_val_context_complete",
            "Internal",
        ),
        (
            "five_gene",
            "unseen_mutation_461",
            "Five-Gene",
        ),
        (
            "drgn",
            "mutation_unseen_1662",
            "DRGN",
        ),
    ]

    comparisons = [
        (
            "PhysChemOnly_minus_D2Deep",
            "PhysChem",
        ),
        (
            "ProteoCastOnly_minus_D2Deep",
            "ProteoCast",
        ),
        (
            "FullFrozenBio_minus_D2Deep",
            "Full",
        ),
    ]

    fig, ax = plt.subplots(
        figsize=(10.5, 5.2)
    )

    x_positions = []
    x_labels = []
    cursor = 0.0

    for (
        benchmark,
        scope,
        scope_label,
    ) in scopes:
        sub = aggregate_delta_df[
            (
                aggregate_delta_df[
                    "benchmark"
                ]
                == benchmark
            )
            & (
                aggregate_delta_df[
                    "scope"
                ]
                == scope
            )
        ]

        if sub.empty:
            continue

        local_x = []

        for (
            comparison,
            comparison_label,
        ) in comparisons:
            row = sub[
                sub[
                    "comparison"
                ]
                == comparison
            ]

            if row.empty:
                continue

            row = row.iloc[0]

            for metric_idx, metric in enumerate(
                CORE_METRICS
            ):
                xpos = (
                    cursor
                    + metric_idx * 0.18
                )

                ax.scatter(
                    xpos,
                    float(
                        row[
                            f"delta_{metric}_mean"
                        ]
                    ),
                    s=42,
                    marker=[
                        "o",
                        "s",
                        "^",
                    ][
                        [
                            c[0]
                            for c in comparisons
                        ].index(
                            comparison
                        )
                    ],
                    label=(
                        comparison_label
                        if (
                            scope_label == "Internal"
                            and metric_idx == 0
                        )
                        else None
                    ),
                )

                local_x.append(
                    xpos
                )

            cursor += 0.92

        if local_x:
            x_positions.append(
                float(
                    np.mean(
                        local_x
                    )
                )
            )
            x_labels.append(
                scope_label
            )

        cursor += 0.45

    ax.axhline(
        0.0,
        linewidth=1.0,
    )

    ax.set_xticks(
        x_positions
    )
    ax.set_xticklabels(
        x_labels
    )

    ax.set_ylabel(
        "Core-metric delta vs D2Deep"
    )

    ax.set_title(
        "Stage43D-8A · Grouped Source Contributions"
    )

    ax.legend(
        frameon=False,
        ncol=3,
    )

    ax.grid(
        axis="y",
        alpha=0.22,
    )

    for spine in [
        "top",
        "right",
    ]:
        ax.spines[
            spine
        ].set_visible(
            False
        )

    fig.tight_layout()

    fig.savefig(
        svg_dir
        / "stage43d8a_grouped_source_core_metrics.svg",
        format="svg",
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


def save_incremental_pc_figure(
    aggregate_delta_df: pd.DataFrame,
    svg_dir: Path,
):
    target = aggregate_delta_df[
        aggregate_delta_df[
            "comparison"
        ]
        == "FullFrozenBio_minus_PhysChemOnly"
    ].copy()

    desired = [
        (
            "internal",
            "canonical_val_context_complete",
            "Internal",
        ),
        (
            "five_gene",
            "unseen_mutation_461",
            "Five-Gene",
        ),
        (
            "drgn",
            "mutation_unseen_1662",
            "DRGN",
        ),
    ]

    fig, ax = plt.subplots(
        figsize=(8.8, 5.0)
    )

    x = np.arange(
        len(desired)
    )

    width = 0.18

    for metric_idx, metric in enumerate(
        CORE_METRICS
    ):
        values = []

        for (
            benchmark,
            scope,
            _,
        ) in desired:
            row = target[
                (
                    target[
                        "benchmark"
                    ]
                    == benchmark
                )
                & (
                    target[
                        "scope"
                    ]
                    == scope
                )
            ]

            values.append(
                (
                    float(
                        row.iloc[0][
                            f"delta_{metric}_mean"
                        ]
                    )
                    if not row.empty
                    else np.nan
                )
            )

        ax.bar(
            x
            + (
                metric_idx
                - 1.5
            )
            * width,
            values,
            width=width,
            label=DISPLAY_METRICS[
                metric
            ],
        )

    ax.axhline(
        0.0,
        linewidth=1.0,
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        [
            item[2]
            for item in desired
        ]
    )

    ax.set_ylabel(
        "Full − PhysChemOnly"
    )

    ax.set_title(
        "Stage43D-8A · Incremental ProteoCast Value"
    )

    ax.legend(
        frameon=False,
        ncol=4,
    )

    ax.grid(
        axis="y",
        alpha=0.22,
    )

    for spine in [
        "top",
        "right",
    ]:
        ax.spines[
            spine
        ].set_visible(
            False
        )

    fig.tight_layout()

    fig.savefig(
        svg_dir
        / "stage43d8a_incremental_proteocast_value.svg",
        format="svg",
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


def main():
    args = parse_args()

    root = args.project_root.resolve()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "=" * 168
    )
    print(
        "STAGE 43D-8A — GROUPED SOURCE ABLATION & COMPLEMENTARITY AUDIT"
    )
    print(
        "=" * 168
    )
    print(
        "Training: NONE"
    )
    print(
        f"Device: {device}"
    )
    print(
        f"Protocol: {PROTOCOL}"
    )
    print(
        f"Seeds: {args.model_seeds}"
    )
    print(
        "Sources: PhysChem | grouped ProteoCast | Full"
    )
    print(
        "External labels: POST-HOC evaluation only"
    )

    stage43d6_path = (
        root
        / "scripts"
        / "02"
        / "43d6_train_componentwise_signed_mixer.py"
    )

    stage43d6 = import_module_from_path(
        "stage43d6_parent",
        stage43d6_path,
    )

    mod43b, stage43b_path = (
        stage43d6.import_stage43b(
            root
        )
    )

    (
        reference,
        helper,
        stage40d_path,
        stage41y_path,
    ) = mod43b.import_references(
        root
    )

    reference.PROTOCOL = (
        PROTOCOL
    )

    print(
        "\n[1/7] LOAD FROZEN CONTRACTS"
    )
    print(
        "Stage43D-6:",
        stage43d6_path,
    )
    print(
        "Stage43B:",
        stage43b_path,
    )

    training_pool_path = (
        root
        / "data/processed/training"
        / "d2deep_training_pool_2200.csv"
    )

    training_npz_path = (
        root
        / "data/features/d2deep"
        / "d2deep_official_2200.npz"
    )

    split_path = (
        root
        / "data/processed/splits"
        / f"d2deep_split_indices_seed{SPLIT_SEED}.npz"
    )

    prosite_path = (
        root
        / "data/raw/prositehunter"
        / "labeled_features_meiler2001new.csv"
    )

    for path in [
        training_pool_path,
        training_npz_path,
        split_path,
        prosite_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    training_pool = pd.read_csv(
        training_pool_path
    ).reset_index(
        drop=True
    )

    if len(
        training_pool
    ) != EXPECTED_TRAINING_ROWS:
        raise RuntimeError(
            f"Training rows mismatch: {len(training_pool)}"
        )

    d = np.load(
        training_npz_path,
        allow_pickle=False,
    )

    X_training = d[
        "X"
    ].astype(
        np.float32
    )

    y_training = d[
        "y"
    ].astype(
        np.int64
    )

    splits = np.load(
        split_path,
        allow_pickle=False,
    )

    train_idx, val_idx = (
        mod43b.get_canonical_indices(
            splits
        )
    )

    complete_mask = (
        mod43b.complete_context_mask(
            training_pool
        )
    )

    complete_indices = np.where(
        complete_mask
    )[0].astype(
        np.int64
    )

    # ------------------------------------------------------------------
    # External frozen inputs.
    # ------------------------------------------------------------------
    (
        X_five,
        five_df,
        _,
        _,
    ) = reference.load_external_inputs(
        root
    )

    if len(
        five_df
    ) != EXPECTED_FIVE:
        raise RuntimeError(
            "Five-Gene row mismatch."
        )

    prosite = reference.load_prositehunter_table(
        prosite_path
    )

    five_phys_raw = (
        reference.build_physchem_raw(
            five_df,
            prosite,
        )
    )

    y_five = pd.to_numeric(
        five_df[
            "binary_label"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    five_membership = (
        five_df[
            "generalization_membership"
        ]
        .astype(
            str
        )
        .str.strip()
    )

    five_scopes = {
        "all_594": np.ones(
            len(five_df),
            dtype=bool,
        ),
        "unseen_mutation_461": (
            five_membership
            == "seen_protein_unseen_mutation"
        ).to_numpy(
            bool
        ),
        "seen_mutation_133": (
            five_membership
            == "seen_protein_seen_mutation"
        ).to_numpy(
            bool
        ),
    }

    if int(
        five_scopes[
            "unseen_mutation_461"
        ].sum()
    ) != EXPECTED_FIVE_UNSEEN:
        raise RuntimeError(
            "Five-Gene unseen mismatch."
        )

    drgn = helper.load_drgn_inputs(
        root,
        reference,
    )

    X_drgn = drgn[
        "X_external"
    ]

    drgn_df = drgn[
        "external_df"
    ]

    drgn_phys_raw = drgn[
        "external_phys_raw"
    ]

    y_drgn = pd.to_numeric(
        drgn_df[
            "binary_label"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    drgn_scopes = helper.evaluation_scopes(
        drgn_df
    )

    if len(
        drgn_df
    ) != EXPECTED_DRGN_READY:
        raise RuntimeError(
            "DRGN ready mismatch."
        )

    if int(
        drgn_scopes[
            "mutation_unseen_1662"
        ].sum()
    ) != EXPECTED_DRGN_UNSEEN:
        raise RuntimeError(
            "DRGN unseen mismatch."
        )

    if int(
        drgn_scopes[
            "exact_mutation_seen_916"
        ].sum()
    ) != EXPECTED_DRGN_SEEN:
        raise RuntimeError(
            "DRGN seen mismatch."
        )

    out_root = (
        root
        / "outputs/final"
        / "stage43d8a_grouped_source_complementarity"
    )

    svg_dir = (
        root
        / "svg"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    svg_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    qc_rows = []
    metric_rows = []

    print(
        "\n[2/7] FOUR-ARM FROZEN SOURCE EVALUATION"
    )

    for seed in [
        int(x)
        for x in args.model_seeds
    ]:
        print(
            "\n"
            + "#" * 168
        )
        print(
            f"SEED {seed}"
        )
        print(
            "#" * 168
        )

        reference.PROTOCOL = (
            PROTOCOL
        )

        # ==============================================================
        # INTERNAL CONTEXT-COMPLETE
        # ==============================================================

        internal_df = (
            training_pool
            .iloc[
                complete_indices
            ]
            .copy()
            .reset_index()
            .rename(
                columns={
                    "index":
                    "training_row_index"
                }
            )
        )

        internal_global = (
            internal_df[
                "training_row_index"
            ]
            .to_numpy(
                np.int64
            )
        )

        X_internal = X_training[
            complete_indices
        ]

        internal_phys_raw = (
            training_pool
            .iloc[
                complete_indices
            ][
                reference.PHYS_COLS
            ]
            .apply(
                pd.to_numeric,
                errors="raise",
            )
            .to_numpy(
                np.float64
            )
        )

        result_internal = (
            reference.compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=training_pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=X_internal,
                external_df=internal_df,
                external_phys_raw=internal_phys_raw,
                device=device,
                batch_size=args.batch_size,
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        (
            raw_internal,
            plddt_mode,
        ) = mod43b.build_gate_raw_frame(
            internal_df,
            result_internal,
            plddt_mode=None,
        )

        (
            sources_internal,
            qc_internal,
        ) = build_grouped_sources(
            seed=seed,
            benchmark="internal_context_complete",
            result=result_internal,
            raw_frame=raw_internal,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        qc_rows.append(
            qc_internal
        )

        internal_val_mask = np.isin(
            internal_global,
            val_idx,
        )

        y_internal_complete = (
            y_training[
                internal_global
            ]
        )

        internal_arms = arm_logits(
            sources_internal
        )

        add_metric_rows(
            metric_rows,
            seed=seed,
            benchmark="internal",
            scope=(
                "canonical_val_context_complete"
            ),
            y=y_internal_complete,
            logits=internal_arms,
            mask=internal_val_mask,
        )

        internal_n = int(
            internal_val_mask.sum()
        )

        # ==============================================================
        # FIVE-GENE
        # ==============================================================

        result_five = (
            reference.compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=training_pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=X_five,
                external_df=five_df,
                external_phys_raw=five_phys_raw,
                device=device,
                batch_size=args.batch_size,
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        (
            raw_five,
            _,
        ) = mod43b.build_gate_raw_frame(
            five_df,
            result_five,
            plddt_mode=plddt_mode,
        )

        (
            sources_five,
            qc_five,
        ) = build_grouped_sources(
            seed=seed,
            benchmark="five_gene",
            result=result_five,
            raw_frame=raw_five,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        qc_rows.append(
            qc_five
        )

        five_arms = arm_logits(
            sources_five
        )

        for (
            scope_name,
            scope_mask,
        ) in five_scopes.items():
            add_metric_rows(
                metric_rows,
                seed=seed,
                benchmark="five_gene",
                scope=scope_name,
                y=y_five,
                logits=five_arms,
                mask=scope_mask,
            )

        # ==============================================================
        # DRGN
        # ==============================================================

        result_drgn = (
            reference.compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=training_pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=X_drgn,
                external_df=drgn_df,
                external_phys_raw=drgn_phys_raw,
                device=device,
                batch_size=args.batch_size,
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        (
            raw_drgn,
            _,
        ) = mod43b.build_gate_raw_frame(
            drgn_df,
            result_drgn,
            plddt_mode=plddt_mode,
        )

        (
            sources_drgn,
            qc_drgn,
        ) = build_grouped_sources(
            seed=seed,
            benchmark="drgn",
            result=result_drgn,
            raw_frame=raw_drgn,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        qc_rows.append(
            qc_drgn
        )

        drgn_arms = arm_logits(
            sources_drgn
        )

        for scope_name in [
            "context_ready_full_2578",
            "mutation_unseen_1662",
            "exact_mutation_seen_916",
        ]:
            add_metric_rows(
                metric_rows,
                seed=seed,
                benchmark="drgn",
                scope=scope_name,
                y=y_drgn,
                logits=drgn_arms,
                mask=drgn_scopes[
                    scope_name
                ],
            )

        print(
            "QC PASS | "
            f"Internal val context-complete={internal_n} | "
            f"Five-Gene unseen={int(five_scopes['unseen_mutation_461'].sum())} | "
            f"DRGN unseen={int(drgn_scopes['mutation_unseen_1662'].sum())}"
        )

    print(
        "\n[3/7] BUILD PAIRED SOURCE DELTAS"
    )

    qc_df = pd.DataFrame(
        qc_rows
    )

    metric_df = pd.DataFrame(
        metric_rows
    )

    delta_df = build_paired_deltas(
        metric_df
    )

    aggregate_metric_df = aggregate_metrics(
        metric_df
    )

    aggregate_delta_df = aggregate_deltas(
        delta_df
    )

    support_df = build_source_support_summary(
        aggregate_delta_df
    )

    print(
        "\n[4/7] SAVE TABLES"
    )

    qc_df.to_csv(
        out_root
        / "reconstruction_qc.csv",
        index=False,
    )

    metric_df.to_csv(
        out_root
        / "per_seed_metrics.csv",
        index=False,
    )

    delta_df.to_csv(
        out_root
        / "paired_deltas.csv",
        index=False,
    )

    aggregate_metric_df.to_csv(
        out_root
        / "aggregate_metrics.csv",
        index=False,
    )

    aggregate_delta_df.to_csv(
        out_root
        / "aggregate_deltas.csv",
        index=False,
    )

    support_df.to_csv(
        out_root
        / "source_support_summary.csv",
        index=False,
    )

    print(
        "\n[5/7] PRIMARY SOURCE-LEVEL HEADLINES"
    )

    primary_scopes = [
        (
            "internal",
            "canonical_val_context_complete",
        ),
        (
            "five_gene",
            "unseen_mutation_461",
        ),
        (
            "drgn",
            "mutation_unseen_1662",
        ),
    ]

    primary = support_df[
        pd.Series(
            [
                (
                    benchmark,
                    scope,
                )
                in primary_scopes
                for (
                    benchmark,
                    scope,
                )
                in zip(
                    support_df[
                        "benchmark"
                    ],
                    support_df[
                        "scope"
                    ],
                )
            ],
            index=support_df.index,
        )
    ].copy()

    print(
        primary[
            [
                "benchmark",
                "scope",
                "support_type",
                "delta_auroc",
                "delta_auprc",
                "delta_f1",
                "delta_mcc",
                "positive_core_metrics",
            ]
        ].to_string(
            index=False
        )
    )

    # --------------------------------------------------------------
    # Descriptive diagnosis only.
    # --------------------------------------------------------------
    incremental_pc = primary[
        primary[
            "support_type"
        ]
        == "Incremental ProteoCast value"
    ].copy()

    standalone_pc = primary[
        primary[
            "support_type"
        ]
        == "ProteoCast standalone value"
    ].copy()

    def scope_record(
        df: pd.DataFrame,
        benchmark: str,
        scope: str,
    ):
        row = df[
            (
                df[
                    "benchmark"
                ]
                == benchmark
            )
            & (
                df[
                    "scope"
                ]
                == scope
            )
        ]

        if row.empty:
            return None

        row = row.iloc[0]

        return {
            "delta_auroc": float(
                row[
                    "delta_auroc"
                ]
            ),
            "delta_auprc": float(
                row[
                    "delta_auprc"
                ]
            ),
            "delta_f1": float(
                row[
                    "delta_f1"
                ]
            ),
            "delta_mcc": float(
                row[
                    "delta_mcc"
                ]
            ),
            "positive_core_metrics": int(
                row[
                    "positive_core_metrics"
                ]
            ),
        }

    summary = {
        "stage": "43D-8A",
        "experiment": (
            "Grouped Source Ablation & Complementarity Audit"
        ),
        "training": False,
        "protocol": PROTOCOL,
        "seeds": [
            int(x)
            for x in args.model_seeds
        ],
        "source_definition": {
            "physchem": "r_phys",
            "proteocast": (
                "r_evo + r_struct + delta_core + delta_semantic"
            ),
            "full": (
                "r_phys + r_evo + r_struct + "
                "delta_core + delta_semantic"
            ),
        },
        "important_interpretation_rule": (
            "This audit evaluates frozen source ablations. "
            "Weak ProteoCastOnly does not imply the raw ProteoCast information "
            "is useless; it indicates the current scalar grouped representation "
            "does not yet provide a strong standalone source."
        ),
        "incremental_proteocast_value": {
            "internal": scope_record(
                incremental_pc,
                "internal",
                "canonical_val_context_complete",
            ),
            "five_gene_unseen": scope_record(
                incremental_pc,
                "five_gene",
                "unseen_mutation_461",
            ),
            "drgn_unseen": scope_record(
                incremental_pc,
                "drgn",
                "mutation_unseen_1662",
            ),
        },
        "proteocast_standalone_value": {
            "internal": scope_record(
                standalone_pc,
                "internal",
                "canonical_val_context_complete",
            ),
            "five_gene_unseen": scope_record(
                standalone_pc,
                "five_gene",
                "unseen_mutation_461",
            ),
            "drgn_unseen": scope_record(
                standalone_pc,
                "drgn",
                "mutation_unseen_1662",
            ),
        },
        "next_stage_rule": (
            "If grouped ProteoCast has consistent positive incremental value "
            "over PhysChem, preserve the grouped source and proceed to a compact "
            "expert fusion. If incremental value is weak/mixed, train a Grouped "
            "ProteoCast Context Expert using internal-only supervision rather "
            "than adding more per-field gates."
        ),
        "external_labels_usage": (
            "post-hoc repeated development evaluation only"
        ),
    }

    (
        out_root
        / "stage43d8a_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        "\n[6/7] SAVE SVG"
    )

    save_grouped_source_figure(
        aggregate_delta_df,
        svg_dir,
    )

    save_incremental_pc_figure(
        aggregate_delta_df,
        svg_dir,
    )

    print(
        "\n[7/7] COMPLETE"
    )
    print(
        "Output:",
        out_root,
    )

    print(
        "\nKEY QUESTION FOR NEXT STEP:"
    )
    print(
        "Does FullFrozenBio - PhysChemOnly show positive "
        "AUROC/AUPRC/F1/MCC across Internal, Five-Gene and DRGN?"
    )


if __name__ == "__main__":
    main()
