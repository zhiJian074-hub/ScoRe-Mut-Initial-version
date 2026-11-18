#!/usr/bin/env python3
# -*- coding: utf-8 -*-

r"""
Stage 43D-7A — Fine-Grained Core Attribution Audit
===================================================

NO TRAINING.

Purpose
-------
Stage43D-6 showed that the coarse Core and Semantic context branches learn
different reliability policies, but DRGN Mutation-Unseen AUROC/AUPRC remain
slightly below D2Deep.

This audit asks a narrower question before introducing more trainable gates:

    Which frozen sub-component inside r_core is associated with the remaining
    cross-domain ranking harm?

Frozen decomposition tested
----------------------------
    r_core
        = r_phys
        + r_evo
        + r_struct
        + delta_core

and the full CurrentBio context is:

    total_context
        = r_core
        + delta_semantic

The script first HARD-CHECKS this decomposition numerically. If it does not
reconstruct r_core, the audit stops rather than silently using a wrong formula.

For each seed and benchmark it computes:
1) CurrentBio / D2Deep metrics.
2) Leave-one-component-out counterfactuals:
       z_minus_j = z_d2 + 0.2*tanh(total_context - component_j)
3) Metric change caused by removing each component.
4) Exact per-sample true-margin effect:
       margin_effect_j = (2y-1) * (z_current - z_minus_j)
   Positive -> the component helps the true-class margin.
   Negative -> the component hurts the true-class margin.
5) DRGN/Five-Gene transition summaries for the already-trained Stage43D-6:
       stable_correct
       stable_wrong
       FN_to_TP
       FP_to_TN
       TN_to_FP
       TP_to_FN
6) Stage43D-6 Core/Semantic coefficient behavior is joined from the frozen
   prediction CSVs, but NO model is retrained.

External labels are used POST-HOC for diagnosis only.
They are NOT used for hyperparameter selection or checkpoint selection.

Run location
------------
Save as:
    pythonProject/scripts/02/43d7a_audit_finegrained_core_attribution.py

Run:
    cd D:\1\D2Deep-PLUS\pythonProject
    python .\scripts\02\43d7a_audit_finegrained_core_attribution.py

Outputs
-------
outputs/final/stage43d7a_finegrained_core_attribution/
    component_reconstruction_qc.csv
    leave_one_component_out_metrics.csv
    leave_one_component_out_deltas.csv
    per_mutation_component_effects.csv
    transition_component_summary.csv
    component_domain_summary.csv
    stage43d7a_summary.json

SVG
---
svg/
    stage43d7a_drgn_leaveoneout_ranking.svg
    stage43d7a_transition_component_effect.svg
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    recall_score,
    precision_score,
    accuracy_score,
    log_loss,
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

CORE_COMPONENTS = [
    "r_phys",
    "r_evo",
    "r_struct",
    "delta_core",
]

ALL_COMPONENTS = CORE_COMPONENTS + [
    "delta_semantic",
]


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

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import {path}"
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

    return (
        1.0
        / (
            1.0
            + np.exp(
                -np.clip(
                    z,
                    -60.0,
                    60.0,
                )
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


def append_metric_row(
    rows: list,
    *,
    seed: int,
    benchmark: str,
    scope: str,
    model: str,
    y: np.ndarray,
    p: np.ndarray,
):
    m = safe_metrics(
        y,
        p,
    )

    rows.append({
        "seed": int(seed),
        "benchmark": benchmark,
        "scope": scope,
        "model": model,
        "n": int(len(y)),
        **m,
    })


def classify_transition(
    y: np.ndarray,
    p_before: np.ndarray,
    p_after: np.ndarray,
) -> np.ndarray:
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    before = (
        np.asarray(
            p_before,
            dtype=np.float64,
        )
        >= 0.5
    ).astype(
        np.int64
    )

    after = (
        np.asarray(
            p_after,
            dtype=np.float64,
        )
        >= 0.5
    ).astype(
        np.int64
    )

    out = np.full(
        len(y),
        "stable_wrong",
        dtype=object,
    )

    stable = (
        before == after
    )

    out[
        stable
        & (
            before == y
        )
    ] = "stable_correct"

    out[
        stable
        & (
            before != y
        )
    ] = "stable_wrong"

    out[
        (y == 1)
        & (before == 0)
        & (after == 1)
    ] = "FN_to_TP"

    out[
        (y == 0)
        & (before == 1)
        & (after == 0)
    ] = "FP_to_TN"

    out[
        (y == 0)
        & (before == 0)
        & (after == 1)
    ] = "TN_to_FP"

    out[
        (y == 1)
        & (before == 1)
        & (after == 0)
    ] = "TP_to_FN"

    return out


def extract_component(
    *,
    name: str,
    result: dict,
    raw_frame: pd.DataFrame,
) -> np.ndarray:
    """
    Prefer frozen-pipeline result keys.
    Fall back to Stage43B raw Gate frame columns.
    """
    if name in result:
        values = np.asarray(
            result[
                name
            ],
            dtype=np.float64,
        )

    elif name in raw_frame.columns:
        values = pd.to_numeric(
            raw_frame[
                name
            ],
            errors="raise",
        ).to_numpy(
            np.float64
        )

    else:
        raise KeyError(
            f"Cannot locate component '{name}'. "
            f"result_keys={sorted(result.keys())}; "
            f"raw_columns={list(raw_frame.columns)}"
        )

    if (
        values.ndim != 1
        or len(values) != len(raw_frame)
    ):
        raise RuntimeError(
            f"Invalid shape for {name}: "
            f"{values.shape}; expected ({len(raw_frame)},)"
        )

    if not np.all(
        np.isfinite(
            values
        )
    ):
        raise RuntimeError(
            f"Non-finite values in {name}."
        )

    return values


def extract_components_and_qc(
    *,
    seed: int,
    benchmark: str,
    result: dict,
    raw_frame: pd.DataFrame,
    tolerance: float,
):
    components = {
        name: extract_component(
            name=name,
            result=result,
            raw_frame=raw_frame,
        )
        for name in ALL_COMPONENTS
    }

    r_core = np.asarray(
        result[
            "r_core"
        ],
        dtype=np.float64,
    )

    reconstructed_core = sum(
        components[
            name
        ]
        for name in CORE_COMPONENTS
    )

    core_error = float(
        np.max(
            np.abs(
                reconstructed_core
                - r_core
            )
        )
    )

    total_context = (
        r_core
        + components[
            "delta_semantic"
        ]
    )

    z_d2 = np.asarray(
        result[
            "z_d2"
        ],
        dtype=np.float64,
    )

    z_current_formula = (
        z_d2
        + STRENGTH
        * np.tanh(
            total_context
        )
    )

    z_current_stored = np.asarray(
        result[
            "z_final"
        ],
        dtype=np.float64,
    )

    final_error = float(
        np.max(
            np.abs(
                z_current_formula
                - z_current_stored
            )
        )
    )

    qc = {
        "seed": int(seed),
        "benchmark": benchmark,
        "n": int(len(raw_frame)),
        "core_decomposition_max_abs_error": core_error,
        "currentbio_formula_max_abs_error": final_error,
    }

    if core_error > tolerance:
        raise AssertionError(
            "r_core decomposition failed: "
            f"seed={seed} benchmark={benchmark} "
            f"error={core_error:.6e} > tolerance={tolerance:.6e}"
        )

    if final_error > tolerance:
        raise AssertionError(
            "CurrentBio reconstruction failed: "
            f"seed={seed} benchmark={benchmark} "
            f"error={final_error:.6e} > tolerance={tolerance:.6e}"
        )

    return (
        components,
        total_context,
        qc,
    )


def counterfactual_logits(
    *,
    z_d2: np.ndarray,
    total_context: np.ndarray,
    components: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    out = {
        "D2Deep": np.asarray(
            z_d2,
            dtype=np.float64,
        ),
        "CurrentBioD2Deep": (
            np.asarray(
                z_d2,
                dtype=np.float64,
            )
            + STRENGTH
            * np.tanh(
                total_context
            )
        ),
    }

    for name in ALL_COMPONENTS:
        out[
            f"minus_{name}"
        ] = (
            np.asarray(
                z_d2,
                dtype=np.float64,
            )
            + STRENGTH
            * np.tanh(
                total_context
                - components[
                    name
                ]
            )
        )

    return out


def build_component_effect_table(
    *,
    seed: int,
    benchmark: str,
    scope: str,
    row_ids: np.ndarray,
    y: np.ndarray,
    p_d2: np.ndarray,
    p_stage: np.ndarray,
    z_current: np.ndarray,
    total_context: np.ndarray,
    components: Dict[str, np.ndarray],
    s_core: np.ndarray | None = None,
    s_semantic: np.ndarray | None = None,
) -> pd.DataFrame:
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    row_ids = np.asarray(
        row_ids,
        dtype=object,
    )

    transition = classify_transition(
        y,
        p_d2,
        p_stage,
    )

    y_sign = (
        2.0 * y
        - 1.0
    )

    data = {
        "seed": np.full(
            len(y),
            int(seed),
        ),
        "benchmark": np.full(
            len(y),
            benchmark,
            dtype=object,
        ),
        "scope": np.full(
            len(y),
            scope,
            dtype=object,
        ),
        "row_id": row_ids,
        "label": y,
        "transition_d2_to_stage43d6": transition,
        "d2deep_probability": np.asarray(
            p_d2,
            dtype=np.float64,
        ),
        "stage43d6_probability": np.asarray(
            p_stage,
            dtype=np.float64,
        ),
        "total_context": np.asarray(
            total_context,
            dtype=np.float64,
        ),
    }

    if s_core is not None:
        data[
            "stage43d6_s_core"
        ] = np.asarray(
            s_core,
            dtype=np.float64,
        )

    if s_semantic is not None:
        data[
            "stage43d6_s_semantic"
        ] = np.asarray(
            s_semantic,
            dtype=np.float64,
        )

    for name in ALL_COMPONENTS:
        comp = components[
            name
        ]

        z_minus = (
            np.asarray(
                z_current,
                dtype=np.float64,
            )
            * 0.0
        )

        # Exact nonlinear leave-one-out effect.
        z_minus = (
            np.log(
                np.clip(
                    p_d2,
                    1e-8,
                    1.0 - 1e-8,
                )
                / np.clip(
                    1.0 - p_d2,
                    1e-8,
                    1.0,
                )
            )
            + STRENGTH
            * np.tanh(
                total_context
                - comp
            )
        )

        margin_effect = (
            y_sign
            * (
                np.asarray(
                    z_current,
                    dtype=np.float64,
                )
                - z_minus
            )
        )

        data[
            name
        ] = comp

        data[
            f"{name}_abs"
        ] = np.abs(
            comp
        )

        data[
            f"{name}_true_margin_effect"
        ] = margin_effect

        data[
            f"{name}_hurts_true_margin"
        ] = (
            margin_effect
            < 0.0
        ).astype(
            int
        )

    return pd.DataFrame(
        data
    )


def metric_delta_table(
    metric_df: pd.DataFrame,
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

    group_cols = [
        "seed",
        "benchmark",
        "scope",
    ]

    for keys, sub in metric_df.groupby(
        group_cols,
        sort=False,
    ):
        lookup = {
            row[
                "model"
            ]: row
            for _, row
            in sub.iterrows()
        }

        if (
            "D2Deep"
            not in lookup
            or "CurrentBioD2Deep"
            not in lookup
        ):
            continue

        d2 = lookup[
            "D2Deep"
        ]

        current = lookup[
            "CurrentBioD2Deep"
        ]

        for component in ALL_COMPONENTS:
            model = (
                f"minus_{component}"
            )

            if model not in lookup:
                continue

            row = lookup[
                model
            ]

            out = {
                "seed": keys[0],
                "benchmark": keys[1],
                "scope": keys[2],
                "component_removed": component,
            }

            for metric in metric_names:
                out[
                    f"delta_{metric}_minus_vs_current"
                ] = (
                    float(
                        row[
                            metric
                        ]
                    )
                    - float(
                        current[
                            metric
                        ]
                    )
                )

                out[
                    f"delta_{metric}_minus_vs_d2"
                ] = (
                    float(
                        row[
                            metric
                        ]
                    )
                    - float(
                        d2[
                            metric
                        ]
                    )
                )

            rows.append(
                out
            )

    return pd.DataFrame(
        rows
    )


def save_drgn_leaveoneout_svg(
    delta_df: pd.DataFrame,
    svg_dir: Path,
):
    sub = delta_df[
        (
            delta_df[
                "benchmark"
            ]
            == "drgn"
        )
        & (
            delta_df[
                "scope"
            ]
            == "mutation_unseen_1662"
        )
    ].copy()

    if sub.empty:
        return

    summary = (
        sub
        .groupby(
            "component_removed",
            as_index=False,
        )
        .agg(
            delta_auroc=(
                "delta_roc_auc_minus_vs_current",
                "mean",
            ),
            delta_auprc=(
                "delta_pr_auc_minus_vs_current",
                "mean",
            ),
        )
    )

    order = ALL_COMPONENTS
    summary[
        "order"
    ] = summary[
        "component_removed"
    ].map({
        name: i
        for i, name
        in enumerate(
            order
        )
    })

    summary = summary.sort_values(
        "order"
    )

    x = np.arange(
        len(
            summary
        )
    )

    fig, ax = plt.subplots(
        figsize=(8.2, 4.8)
    )

    width = 0.34

    ax.bar(
        x - width / 2,
        summary[
            "delta_auroc"
        ],
        width=width,
        label="ΔAUROC after removal",
    )

    ax.bar(
        x + width / 2,
        summary[
            "delta_auprc"
        ],
        width=width,
        label="ΔAUPRC after removal",
    )

    ax.axhline(
        0.0,
        linewidth=1.0,
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        summary[
            "component_removed"
        ],
        rotation=20,
        ha="right",
    )

    ax.set_ylabel(
        "Metric change vs CurrentBioD2Deep"
    )

    ax.set_title(
        "Stage43D-7A · DRGN Unseen Leave-One-Component-Out"
    )

    ax.legend(
        frameon=False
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
        / "stage43d7a_drgn_leaveoneout_ranking.svg",
        format="svg",
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


def save_transition_svg(
    transition_df: pd.DataFrame,
    svg_dir: Path,
):
    sub = transition_df[
        (
            transition_df[
                "benchmark"
            ]
            == "drgn"
        )
        & (
            transition_df[
                "scope"
            ]
            == "mutation_unseen_1662"
        )
        & (
            transition_df[
                "transition_d2_to_stage43d6"
            ].isin(
                [
                    "FN_to_TP",
                    "TN_to_FP",
                ]
            )
        )
    ].copy()

    if sub.empty:
        return

    pivot = (
        sub
        .pivot_table(
            index="component",
            columns=(
                "transition_d2_to_stage43d6"
            ),
            values=(
                "mean_true_margin_effect"
            ),
        )
        .reindex(
            ALL_COMPONENTS
        )
    )

    fig, ax = plt.subplots(
        figsize=(8.2, 4.8)
    )

    x = np.arange(
        len(
            pivot
        )
    )

    width = 0.34

    if "FN_to_TP" in pivot.columns:
        ax.bar(
            x - width / 2,
            pivot[
                "FN_to_TP"
            ],
            width=width,
            label="FN→TP rescue",
        )

    if "TN_to_FP" in pivot.columns:
        ax.bar(
            x + width / 2,
            pivot[
                "TN_to_FP"
            ],
            width=width,
            label="TN→FP harm",
        )

    ax.axhline(
        0.0,
        linewidth=1.0,
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        pivot.index,
        rotation=20,
        ha="right",
    )

    ax.set_ylabel(
        "Mean exact true-margin effect"
    )

    ax.set_title(
        "Stage43D-7A · DRGN Rescue/Harm Component Effects"
    )

    ax.legend(
        frameon=False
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
        / "stage43d7a_transition_component_effect.svg",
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
        "=" * 160
    )
    print(
        "STAGE 43D-7A — FINE-GRAINED CORE ATTRIBUTION AUDIT"
    )
    print(
        "=" * 160
    )
    print(
        "Training: NONE"
    )
    print(
        f"Device: {device}"
    )
    print(
        f"Seeds: {args.model_seeds}"
    )
    print(
        "External labels: POST-HOC diagnosis only"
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
        "\n[1/6] LOAD FROZEN CONTRACTS"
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

    # External frozen inputs.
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

    out_root = (
        root
        / "outputs/final"
        / "stage43d7a_finegrained_core_attribution"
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
    mutation_tables = []

    print(
        "\n[2/6] RECOMPUTE FROZEN COMPONENTS + HARD QC"
    )

    for seed in [
        int(x)
        for x in args.model_seeds
    ]:
        print(
            f"\nSEED {seed}"
        )

        reference.PROTOCOL = (
            PROTOCOL
        )

        paths = reference.checkpoint_paths(
            root,
            seed,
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
            components_internal,
            total_internal,
            qc_internal,
        ) = extract_components_and_qc(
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

        # Full 662 validation metric counterfactuals:
        (
            z_d2_val_all,
            z_current_val_all,
            y_val_all,
        ) = mod43b.load_stored_validation(
            paths,
            val_idx,
            y_training,
        )

        complete_val_local = np.isin(
            internal_global,
            val_idx,
        )

        val_pos = {
            int(global_idx): pos
            for pos, global_idx
            in enumerate(
                val_idx.tolist()
            )
        }

        complete_val_positions = np.where(
            complete_val_local
        )[0]

        for model_name in [
            "D2Deep",
            "CurrentBioD2Deep",
        ] + [
            f"minus_{name}"
            for name in ALL_COMPONENTS
        ]:
            if model_name == "D2Deep":
                z_full_val = np.asarray(
                    z_d2_val_all,
                    dtype=np.float64,
                ).copy()

            elif model_name == "CurrentBioD2Deep":
                z_full_val = np.asarray(
                    z_current_val_all,
                    dtype=np.float64,
                ).copy()

            else:
                component = model_name[
                    len("minus_"):
                ]

                z_cf_complete = (
                    np.asarray(
                        result_internal[
                            "z_d2"
                        ],
                        dtype=np.float64,
                    )
                    + STRENGTH
                    * np.tanh(
                        total_internal
                        - components_internal[
                            component
                        ]
                    )
                )

                z_full_val = np.asarray(
                    z_current_val_all,
                    dtype=np.float64,
                ).copy()

                for local_pos in complete_val_positions:
                    global_idx = int(
                        internal_global[
                            local_pos
                        ]
                    )

                    z_full_val[
                        val_pos[
                            global_idx
                        ]
                    ] = z_cf_complete[
                        local_pos
                    ]

            append_metric_row(
                metric_rows,
                seed=seed,
                benchmark="internal",
                scope="canonical_val_662",
                model=model_name,
                y=y_val_all,
                p=sigmoid_np(
                    z_full_val
                ),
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
            components_five,
            total_five,
            qc_five,
        ) = extract_components_and_qc(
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

        stage43d6_five_path = (
            root
            / "outputs/final"
            / "stage43d6_componentwise_signed_mixer"
            / f"seed{seed}"
            / "five_gene_predictions.csv"
        )

        if not stage43d6_five_path.exists():
            raise FileNotFoundError(
                stage43d6_five_path
            )

        five_pred = pd.read_csv(
            stage43d6_five_path
        )

        if len(
            five_pred
        ) != len(
            five_df
        ):
            raise RuntimeError(
                f"Five-Gene prediction row mismatch seed={seed}"
            )

        p_d2_five = sigmoid_np(
            result_five[
                "z_d2"
            ]
        )

        d2_qc = float(
            np.max(
                np.abs(
                    p_d2_five
                    - pd.to_numeric(
                        five_pred[
                            "d2deep_probability"
                        ],
                        errors="raise",
                    ).to_numpy(
                        np.float64
                    )
                )
            )
        )

        if d2_qc > args.reconstruction_tolerance:
            raise AssertionError(
                f"Five-Gene prediction alignment failed seed={seed}: {d2_qc:.3e}"
            )

        cf_five = counterfactual_logits(
            z_d2=result_five[
                "z_d2"
            ],
            total_context=total_five,
            components=components_five,
        )

        for scope_name, mask in five_scopes.items():
            for model_name, logits in cf_five.items():
                append_metric_row(
                    metric_rows,
                    seed=seed,
                    benchmark="five_gene",
                    scope=scope_name,
                    model=model_name,
                    y=y_five[
                        mask
                    ],
                    p=sigmoid_np(
                        logits[
                            mask
                        ]
                    ),
                )

        unseen_five = five_scopes[
            "unseen_mutation_461"
        ]

        row_id_five = (
            five_df[
                "mutation_key"
            ].astype(
                str
            ).to_numpy(
                object
            )
            if "mutation_key" in five_df.columns
            else np.arange(
                len(five_df),
                dtype=np.int64,
            ).astype(
                object
            )
        )

        five_mut = build_component_effect_table(
            seed=seed,
            benchmark="five_gene",
            scope="unseen_mutation_461",
            row_ids=row_id_five[
                unseen_five
            ],
            y=y_five[
                unseen_five
            ],
            p_d2=p_d2_five[
                unseen_five
            ],
            p_stage=pd.to_numeric(
                five_pred[
                    "componentmixer43d6_probability"
                ],
                errors="raise",
            ).to_numpy(
                np.float64
            )[
                unseen_five
            ],
            z_current=np.asarray(
                result_five[
                    "z_final"
                ],
                dtype=np.float64,
            )[
                unseen_five
            ],
            total_context=total_five[
                unseen_five
            ],
            components={
                name: values[
                    unseen_five
                ]
                for name, values
                in components_five.items()
            },
            s_core=pd.to_numeric(
                five_pred[
                    "componentmixer43d6_core_coefficient"
                ],
                errors="raise",
            ).to_numpy(
                np.float64
            )[
                unseen_five
            ],
            s_semantic=pd.to_numeric(
                five_pred[
                    "componentmixer43d6_semantic_coefficient"
                ],
                errors="raise",
            ).to_numpy(
                np.float64
            )[
                unseen_five
            ],
        )

        mutation_tables.append(
            five_mut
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
            components_drgn,
            total_drgn,
            qc_drgn,
        ) = extract_components_and_qc(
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

        stage43d6_drgn_path = (
            root
            / "outputs/final"
            / "stage43d6_componentwise_signed_mixer"
            / f"seed{seed}"
            / "drgn_predictions.csv"
        )

        if not stage43d6_drgn_path.exists():
            raise FileNotFoundError(
                stage43d6_drgn_path
            )

        drgn_pred = pd.read_csv(
            stage43d6_drgn_path
        )

        if len(
            drgn_pred
        ) != len(
            drgn_df
        ):
            raise RuntimeError(
                f"DRGN prediction row mismatch seed={seed}"
            )

        p_d2_drgn = sigmoid_np(
            result_drgn[
                "z_d2"
            ]
        )

        d2_qc_drgn = float(
            np.max(
                np.abs(
                    p_d2_drgn
                    - pd.to_numeric(
                        drgn_pred[
                            "d2deep_probability"
                        ],
                        errors="raise",
                    ).to_numpy(
                        np.float64
                    )
                )
            )
        )

        if d2_qc_drgn > args.reconstruction_tolerance:
            raise AssertionError(
                f"DRGN prediction alignment failed seed={seed}: {d2_qc_drgn:.3e}"
            )

        cf_drgn = counterfactual_logits(
            z_d2=result_drgn[
                "z_d2"
            ],
            total_context=total_drgn,
            components=components_drgn,
        )

        for scope_name in [
            "context_ready_full_2578",
            "mutation_unseen_1662",
            "exact_mutation_seen_916",
        ]:
            mask = drgn_scopes[
                scope_name
            ]

            for model_name, logits in cf_drgn.items():
                append_metric_row(
                    metric_rows,
                    seed=seed,
                    benchmark="drgn",
                    scope=scope_name,
                    model=model_name,
                    y=y_drgn[
                        mask
                    ],
                    p=sigmoid_np(
                        logits[
                            mask
                        ]
                    ),
                )

        unseen_drgn = drgn_scopes[
            "mutation_unseen_1662"
        ]

        row_id_drgn = (
            drgn_df[
                "mutation_key"
            ].astype(
                str
            ).to_numpy(
                object
            )
            if "mutation_key" in drgn_df.columns
            else np.arange(
                len(drgn_df),
                dtype=np.int64,
            ).astype(
                object
            )
        )

        drgn_mut = build_component_effect_table(
            seed=seed,
            benchmark="drgn",
            scope="mutation_unseen_1662",
            row_ids=row_id_drgn[
                unseen_drgn
            ],
            y=y_drgn[
                unseen_drgn
            ],
            p_d2=p_d2_drgn[
                unseen_drgn
            ],
            p_stage=pd.to_numeric(
                drgn_pred[
                    "componentmixer43d6_probability"
                ],
                errors="raise",
            ).to_numpy(
                np.float64
            )[
                unseen_drgn
            ],
            z_current=np.asarray(
                result_drgn[
                    "z_final"
                ],
                dtype=np.float64,
            )[
                unseen_drgn
            ],
            total_context=total_drgn[
                unseen_drgn
            ],
            components={
                name: values[
                    unseen_drgn
                ]
                for name, values
                in components_drgn.items()
            },
            s_core=pd.to_numeric(
                drgn_pred[
                    "componentmixer43d6_core_coefficient"
                ],
                errors="raise",
            ).to_numpy(
                np.float64
            )[
                unseen_drgn
            ],
            s_semantic=pd.to_numeric(
                drgn_pred[
                    "componentmixer43d6_semantic_coefficient"
                ],
                errors="raise",
            ).to_numpy(
                np.float64
            )[
                unseen_drgn
            ],
        )

        mutation_tables.append(
            drgn_mut
        )

        print(
            "  QC PASS | "
            f"core_decomp internal={qc_internal['core_decomposition_max_abs_error']:.2e} "
            f"five={qc_five['core_decomposition_max_abs_error']:.2e} "
            f"drgn={qc_drgn['core_decomposition_max_abs_error']:.2e}"
        )

    print(
        "\n[3/6] AGGREGATE LEAVE-ONE-COMPONENT-OUT METRICS"
    )

    qc_df = pd.DataFrame(
        qc_rows
    )

    metric_df = pd.DataFrame(
        metric_rows
    )

    delta_df = metric_delta_table(
        metric_df
    )

    mutation_df = pd.concat(
        mutation_tables,
        ignore_index=True,
    )

    transition_rows = []

    for (
        benchmark,
        scope,
        transition,
    ), sub in mutation_df.groupby(
        [
            "benchmark",
            "scope",
            "transition_d2_to_stage43d6",
        ],
        sort=False,
    ):
        for component in ALL_COMPONENTS:
            values = pd.to_numeric(
                sub[
                    f"{component}_true_margin_effect"
                ],
                errors="raise",
            ).to_numpy(
                np.float64
            )

            transition_rows.append({
                "benchmark": benchmark,
                "scope": scope,
                "transition_d2_to_stage43d6": transition,
                "component": component,
                "n": int(
                    len(sub)
                ),
                "mean_true_margin_effect": float(
                    np.mean(
                        values
                    )
                ),
                "median_true_margin_effect": float(
                    np.median(
                        values
                    )
                ),
                "frac_component_hurts_true_margin": float(
                    np.mean(
                        values
                        < 0.0
                    )
                ),
                "mean_abs_component": float(
                    np.mean(
                        np.abs(
                            pd.to_numeric(
                                sub[
                                    component
                                ],
                                errors="raise",
                            ).to_numpy(
                                np.float64
                            )
                        )
                    )
                ),
            })

    transition_df = pd.DataFrame(
        transition_rows
    )

    domain_rows = []

    for (
        benchmark,
        scope,
    ), sub in mutation_df.groupby(
        [
            "benchmark",
            "scope",
        ],
        sort=False,
    ):
        for component in ALL_COMPONENTS:
            effect = pd.to_numeric(
                sub[
                    f"{component}_true_margin_effect"
                ],
                errors="raise",
            ).to_numpy(
                np.float64
            )

            domain_rows.append({
                "benchmark": benchmark,
                "scope": scope,
                "component": component,
                "n": int(
                    len(sub)
                ),
                "mean_true_margin_effect": float(
                    np.mean(
                        effect
                    )
                ),
                "median_true_margin_effect": float(
                    np.median(
                        effect
                    )
                ),
                "frac_harmful": float(
                    np.mean(
                        effect
                        < 0.0
                    )
                ),
                "mean_abs_component": float(
                    np.mean(
                        np.abs(
                            pd.to_numeric(
                                sub[
                                    component
                                ],
                                errors="raise",
                            ).to_numpy(
                                np.float64
                            )
                        )
                    )
                ),
            })

    domain_df = pd.DataFrame(
        domain_rows
    )

    print(
        "\n[4/6] SAVE TABLES"
    )

    qc_df.to_csv(
        out_root
        / "component_reconstruction_qc.csv",
        index=False,
    )

    metric_df.to_csv(
        out_root
        / "leave_one_component_out_metrics.csv",
        index=False,
    )

    delta_df.to_csv(
        out_root
        / "leave_one_component_out_deltas.csv",
        index=False,
    )

    mutation_df.to_csv(
        out_root
        / "per_mutation_component_effects.csv",
        index=False,
    )

    transition_df.to_csv(
        out_root
        / "transition_component_summary.csv",
        index=False,
    )

    domain_df.to_csv(
        out_root
        / "component_domain_summary.csv",
        index=False,
    )

    print(
        "\n[5/6] HEADLINE DIAGNOSIS"
    )

    headline = (
        delta_df[
            (
                delta_df[
                    "benchmark"
                ]
                == "drgn"
            )
            & (
                delta_df[
                    "scope"
                ]
                == "mutation_unseen_1662"
            )
        ]
        .groupby(
            "component_removed",
            as_index=False,
        )
        .agg(
            delta_auroc_minus_vs_current=(
                "delta_roc_auc_minus_vs_current",
                "mean",
            ),
            delta_auprc_minus_vs_current=(
                "delta_pr_auc_minus_vs_current",
                "mean",
            ),
            delta_f1_minus_vs_current=(
                "delta_f1_minus_vs_current",
                "mean",
            ),
            delta_mcc_minus_vs_current=(
                "delta_mcc_minus_vs_current",
                "mean",
            ),
        )
        .sort_values(
            [
                "delta_auroc_minus_vs_current",
                "delta_auprc_minus_vs_current",
            ],
            ascending=False,
        )
    )

    print(
        "\nDRGN Mutation-Unseen · remove one component vs CurrentBio:"
    )

    print(
        headline.to_string(
            index=False
        )
    )

    drgn_trans = transition_df[
        (
            transition_df[
                "benchmark"
            ]
            == "drgn"
        )
        & (
            transition_df[
                "scope"
            ]
            == "mutation_unseen_1662"
        )
        & (
            transition_df[
                "transition_d2_to_stage43d6"
            ].isin(
                [
                    "FN_to_TP",
                    "TN_to_FP",
                ]
            )
        )
    ].copy()

    print(
        "\nDRGN rescue/harm component effects:"
    )

    if not drgn_trans.empty:
        print(
            drgn_trans[
                [
                    "transition_d2_to_stage43d6",
                    "component",
                    "n",
                    "mean_true_margin_effect",
                    "frac_component_hurts_true_margin",
                ]
            ].to_string(
                index=False
            )
        )

    # Automated diagnosis is deliberately descriptive, not a model selector.
    components_ranking_helpful_to_remove = (
        headline[
            (
                headline[
                    "delta_auroc_minus_vs_current"
                ]
                > 0.0
            )
            & (
                headline[
                    "delta_auprc_minus_vs_current"
                ]
                > 0.0
            )
        ][
            "component_removed"
        ]
        .astype(
            str
        )
        .tolist()
    )

    if components_ranking_helpful_to_remove:
        verdict = (
            "FINE_GRAINED_COMPONENT_RELIABILITY_SUPPORTED"
        )

        interpretation = (
            "At least one frozen context component shows a consistent post-hoc "
            "DRGN ranking improvement when removed. The next model should test "
            "selective reliability at the implicated component level, using "
            "internal-only training and without external hyperparameter tuning."
        )

    else:
        verdict = (
            "NO_SINGLE_COMPONENT_DOMINATES_RANKING_HARM"
        )

        interpretation = (
            "No individual context component cleanly explains the DRGN ranking "
            "gap by leave-one-out analysis. A larger multi-gate decomposition "
            "would have weak causal support; the next step should instead revisit "
            "the correction envelope / D2Deep ranking-preservation mechanism."
        )

    summary = {
        "stage": "43D-7A",
        "experiment": (
            "Fine-Grained Core Attribution Audit"
        ),
        "training": False,
        "seeds": [
            int(x)
            for x in args.model_seeds
        ],
        "components": ALL_COMPONENTS,
        "verdict": verdict,
        "interpretation": interpretation,
        "components_whose_removal_improves_drgn_auroc_and_auprc": (
            components_ranking_helpful_to_remove
        ),
        "external_labels_usage": (
            "post-hoc diagnosis only; no training or model selection"
        ),
    }

    (
        out_root
        / "stage43d7a_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        "\nDIAGNOSIS"
    )
    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(
        "\n[6/6] SAVE SVG"
    )

    save_drgn_leaveoneout_svg(
        delta_df,
        svg_dir,
    )

    save_transition_svg(
        transition_df,
        svg_dir,
    )

    print(
        "\nCOMPLETE"
    )
    print(
        "Output:",
        out_root,
    )


if __name__ == "__main__":
    main()
