#!/usr/bin/env python3
# -*- coding: utf-8 -*-

r"""
================================================================================
Stage 43D-8B — ProteoCast-Anchored Boundary-Local PhysChem Audit
================================================================================

NO TRAINING.
NO NEW HYPERPARAMETER GRID.

Motivation
----------
Stage43D-8A established a source-level complementarity pattern:

1) ProteoCast-only is a stronger external ranking source than PhysChem-only.
2) FullFrozenBio - PhysChemOnly is positive on all four core metrics for
   Five-Gene Mutation-Unseen and DRGN Mutation-Unseen.
3) Adding PhysChem on top of ProteoCast tends to improve threshold metrics
   (F1/MCC), but can reduce external AUROC/AUPRC.

This suggests a simple mechanistic hypothesis:

    ProteoCast acts as a global context / ranking anchor.
    PhysChem acts as a high-amplitude local decision correction.

Therefore Stage43D-8B keeps the grouped ProteoCast branch ALWAYS active and
applies PhysChem most strongly only where the ProteoCast-anchored prediction
is uncertain.

Frozen source definitions
-------------------------
    r_phys

    r_pc =
        r_evo
        + r_struct
        + delta_core
        + delta_semantic

ProteoCast anchor:
    z_pc =
        z_d2
        + 0.2*tanh(r_pc)

    p_pc = sigmoid(z_pc)

Fixed uncertainty envelope:
    u_pc =
        4 * p_pc * (1 - p_pc)

Properties:
    0 < u_pc <= 1
    u_pc = 1 at p_pc = 0.5
    u_pc -> 0 as prediction becomes confident

No threshold.
No temperature.
No tunable coefficient.

Boundary-local BioD2Deep:
    z_boundary =
        z_d2
        + 0.2*tanh(
            r_pc
            + u_pc * r_phys
        )

Interpretation
--------------
- ProteoCast is never suppressed.
- PhysChem is retained near the decision boundary.
- PhysChem is automatically attenuated on confident ProteoCast predictions.
- The envelope is fixed from probability uncertainty and has no fitted
  parameter.

Arms
----
    D2Deep
    PhysChemOnly
    ProteoCastOnly
    FullFrozenBio
    BoundaryBio43D8B

Evaluation
----------
Internal:
    canonical validation context-complete rows only.

Five-Gene:
    unseen_mutation_461

DRGN:
    mutation_unseen_1662

This script reports:
1) per-seed metrics
2) five-seed aggregate metrics
3) fair mean-logit ensemble metrics
4) uncertainty-envelope behavior

The fair mean-logit ensemble is the primary multi-seed summary:
    z_bar = mean_s(z_s)
    p_bar = sigmoid(z_bar)

External labels are post-hoc evaluation only.

Primary success target vs D2Deep
--------------------------------
For Internal, Five-Gene unseen and DRGN unseen:

    ΔAUROC >= 0
    ΔAUPRC >= 0
    ΔF1 > 0
    ΔMCC > 0

Secondary comparison:
    BoundaryBio43D8B should preserve/improve ranking relative to FullFrozenBio
    without losing the PhysChem-driven F1/MCC advantage.

Run
---
cd D:\1\D2Deep-PLUS\pythonProject

python .\scripts\02\43d8b_audit_pc_anchored_boundary_physchem.py

Outputs
-------
outputs/final/stage43d8b_pc_anchored_boundary_physchem/
    reconstruction_qc.csv
    per_seed_metrics.csv
    aggregate_metrics.csv
    paired_deltas.csv
    aggregate_deltas.csv
    ensemble_metrics.csv
    ensemble_deltas.csv
    uncertainty_behavior.csv
    stage43d8b_summary.json

SVG
---
svg/
    stage43d8b_ensemble_core_metric_delta.svg
    stage43d8b_uncertainty_envelope.svg
================================================================================
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt


SEEDS = [42, 43, 44, 45, 46]
SPLIT_SEED = 42
PROTOCOL = "canonical_grouped"
STRENGTH = 0.2

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662

CORE_METRICS = [
    "roc_auc",
    "pr_auc",
    "f1",
    "mcc",
]

MODEL_ORDER = [
    "D2Deep",
    "PhysChemOnly",
    "ProteoCastOnly",
    "FullFrozenBio",
    "BoundaryBio43D8B",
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

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot import: {path}"
        )

    mod = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        mod
    )

    return mod


def boundary_arm(
    *,
    z_d2: np.ndarray,
    r_phys: np.ndarray,
    r_pc: np.ndarray,
):
    z_d2 = np.asarray(
        z_d2,
        dtype=np.float64,
    )

    r_phys = np.asarray(
        r_phys,
        dtype=np.float64,
    )

    r_pc = np.asarray(
        r_pc,
        dtype=np.float64,
    )

    z_pc = (
        z_d2
        + STRENGTH
        * np.tanh(
            r_pc
        )
    )

    p_pc = (
        1.0
        / (
            1.0
            + np.exp(
                -np.clip(
                    z_pc,
                    -60.0,
                    60.0,
                )
            )
        )
    )

    u_pc = (
        4.0
        * p_pc
        * (
            1.0
            - p_pc
        )
    )

    if (
        np.any(
            u_pc < -1e-12
        )
        or np.any(
            u_pc > 1.0 + 1e-12
        )
    ):
        raise AssertionError(
            "Uncertainty envelope left [0,1]."
        )

    u_pc = np.clip(
        u_pc,
        0.0,
        1.0,
    )

    z_boundary = (
        z_d2
        + STRENGTH
        * np.tanh(
            r_pc
            + u_pc
            * r_phys
        )
    )

    return (
        z_pc,
        p_pc,
        u_pc,
        z_boundary,
    )


def add_metric_rows(
    rows: list,
    *,
    audit,
    seed: int,
    benchmark: str,
    scope: str,
    y: np.ndarray,
    logits: Dict[str, np.ndarray],
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    for model in MODEL_ORDER:
        z = np.asarray(
            logits[model],
            dtype=np.float64,
        )

        if len(z) != len(y):
            raise RuntimeError(
                f"Length mismatch {benchmark}/{scope}/{model}"
            )

        p = audit.sigmoid_np(
            z
        )

        m = audit.safe_metrics(
            y,
            p,
        )

        rows.append({
            "seed": int(seed),
            "benchmark": benchmark,
            "scope": scope,
            "model": model,
            "n": int(
                len(y)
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
            "BoundaryBio43D8B_minus_D2Deep",
            "BoundaryBio43D8B",
            "D2Deep",
        ),
        (
            "BoundaryBio43D8B_minus_FullFrozenBio",
            "BoundaryBio43D8B",
            "FullFrozenBio",
        ),
        (
            "BoundaryBio43D8B_minus_ProteoCastOnly",
            "BoundaryBio43D8B",
            "ProteoCastOnly",
        ),
    ]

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

            for metric in metrics:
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

    named = {}

    for metric in metrics:
        named[
            f"{metric}_mean"
        ] = (
            metric,
            "mean",
        )

        named[
            f"{metric}_std"
        ] = (
            metric,
            "std",
        )

    return (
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
            **named,
        )
    )


def aggregate_deltas(
    delta_df: pd.DataFrame,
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

        for metric in metrics:
            values = pd.to_numeric(
                sub[
                    f"delta_{metric}"
                ],
                errors="raise",
            ).to_numpy(
                np.float64
            )

            row[
                f"delta_{metric}_mean"
            ] = float(
                np.mean(
                    values
                )
            )

            row[
                f"delta_{metric}_std"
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

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def ensemble_metrics_from_logits(
    *,
    audit,
    ensemble_store: dict,
) -> pd.DataFrame:
    rows = []

    for key, payload in ensemble_store.items():
        benchmark, scope = key

        y_ref = payload[
            "y"
        ]

        for model in MODEL_ORDER:
            z_stack = np.stack(
                payload[
                    "logits"
                ][model],
                axis=0,
            )

            z_bar = np.mean(
                z_stack,
                axis=0,
            )

            p_bar = audit.sigmoid_np(
                z_bar
            )

            m = audit.safe_metrics(
                y_ref,
                p_bar,
            )

            rows.append({
                "benchmark": benchmark,
                "scope": scope,
                "model": model,
                "n": int(
                    len(y_ref)
                ),
                "ensemble_protocol": (
                    "mean_logit"
                ),
                **m,
            })

    return pd.DataFrame(
        rows
    )


def ensemble_deltas(
    ensemble_metric_df: pd.DataFrame,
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
            "BoundaryBio43D8B_minus_D2Deep",
            "BoundaryBio43D8B",
            "D2Deep",
        ),
        (
            "BoundaryBio43D8B_minus_FullFrozenBio",
            "BoundaryBio43D8B",
            "FullFrozenBio",
        ),
        (
            "BoundaryBio43D8B_minus_ProteoCastOnly",
            "BoundaryBio43D8B",
            "ProteoCastOnly",
        ),
    ]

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

    rows = []

    for (
        benchmark,
        scope,
    ), sub in ensemble_metric_df.groupby(
        [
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
            out = {
                "benchmark": benchmark,
                "scope": scope,
                "comparison": comparison,
                "left_model": left,
                "right_model": right,
                "n": int(
                    lookup[left]["n"]
                ),
                "ensemble_protocol": (
                    "mean_logit"
                ),
            }

            for metric in metrics:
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


def save_delta_figure(
    ensemble_delta_df: pd.DataFrame,
    svg_dir: Path,
):
    target = ensemble_delta_df[
        ensemble_delta_df[
            "comparison"
        ]
        == "BoundaryBio43D8B_minus_D2Deep"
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

    x = np.arange(
        len(desired)
    )

    width = 0.18

    fig, ax = plt.subplots(
        figsize=(8.8, 5.0)
    )

    labels = {
        "roc_auc": "AUROC",
        "pr_auc": "AUPRC",
        "f1": "F1",
        "mcc": "MCC",
    }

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
                            f"delta_{metric}"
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
            label=labels[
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
        "Mean-logit ensemble Δ vs D2Deep"
    )
    ax.set_title(
        "Stage43D-8B · Boundary-Local PhysChem"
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
        / "stage43d8b_ensemble_core_metric_delta.svg",
        format="svg",
        bbox_inches="tight",
    )

    plt.close(fig)


def save_uncertainty_figure(
    uncertainty_df: pd.DataFrame,
    svg_dir: Path,
):
    target = uncertainty_df[
        uncertainty_df[
            "scope"
        ].isin(
            [
                "canonical_val_context_complete",
                "unseen_mutation_461",
                "mutation_unseen_1662",
            ]
        )
    ].copy()

    if target.empty:
        return

    summary = (
        target
        .groupby(
            [
                "benchmark",
                "scope",
            ],
            as_index=False,
        )
        .agg(
            uncertainty_mean=(
                "uncertainty_mean",
                "mean",
            ),
            uncertainty_q25=(
                "uncertainty_q25",
                "mean",
            ),
            uncertainty_q75=(
                "uncertainty_q75",
                "mean",
            ),
        )
    )

    labels = []
    means = []
    lower = []
    upper = []

    for _, row in summary.iterrows():
        if row["benchmark"] == "internal":
            label = "Internal"
        elif row["benchmark"] == "five_gene":
            label = "Five-Gene"
        else:
            label = "DRGN"

        labels.append(label)
        means.append(
            float(
                row[
                    "uncertainty_mean"
                ]
            )
        )
        lower.append(
            float(
                row[
                    "uncertainty_mean"
                ]
                - row[
                    "uncertainty_q25"
                ]
            )
        )
        upper.append(
            float(
                row[
                    "uncertainty_q75"
                ]
                - row[
                    "uncertainty_mean"
                ]
            )
        )

    x = np.arange(
        len(labels)
    )

    fig, ax = plt.subplots(
        figsize=(7.5, 4.7)
    )

    ax.errorbar(
        x,
        means,
        yerr=np.vstack(
            [
                lower,
                upper,
            ]
        ),
        fmt="o",
        capsize=4,
    )

    ax.set_xticks(
        x
    )
    ax.set_xticklabels(
        labels
    )
    ax.set_ylim(
        0.0,
        1.02,
    )
    ax.set_ylabel(
        "ProteoCast-anchor uncertainty envelope"
    )
    ax.set_title(
        "Stage43D-8B · Fixed PhysChem Activation Envelope"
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
        / "stage43d8b_uncertainty_envelope.svg",
        format="svg",
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    args = parse_args()

    root = args.project_root.resolve()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "=" * 172
    )
    print(
        "STAGE 43D-8B — PROTEOCAST-ANCHORED BOUNDARY-LOCAL PHYSCHEM AUDIT"
    )
    print(
        "=" * 172
    )
    print(
        "Training: NONE"
    )
    print(
        "New hyperparameters: NONE"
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
        "Primary multi-seed protocol: mean-logit ensemble"
    )

    stage43d8a_path = (
        root
        / "scripts"
        / "02"
        / "43d8a_audit_grouped_source_complementarity.py"
    )

    audit = import_module_from_path(
        "stage43d8a_parent",
        stage43d8a_path,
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
        "Stage43D-8A:",
        stage43d8a_path,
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
        .astype(str)
        .str.strip()
    )

    five_unseen = (
        five_membership
        == "seen_protein_unseen_mutation"
    ).to_numpy(
        bool
    )

    if int(
        five_unseen.sum()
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

    drgn_unseen = drgn_scopes[
        "mutation_unseen_1662"
    ]

    if len(
        drgn_df
    ) != EXPECTED_DRGN_READY:
        raise RuntimeError(
            "DRGN ready mismatch."
        )

    if int(
        drgn_unseen.sum()
    ) != EXPECTED_DRGN_UNSEEN:
        raise RuntimeError(
            "DRGN unseen mismatch."
        )

    out_root = (
        root
        / "outputs/final"
        / "stage43d8b_pc_anchored_boundary_physchem"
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
    uncertainty_rows = []

    ensemble_store = {}

    print(
        "\n[2/7] RECOMPUTE FIVE-SEED FROZEN SOURCE ARMS"
    )

    for seed in [
        int(x)
        for x in args.model_seeds
    ]:
        print(
            "\n"
            + "#" * 172
        )
        print(
            f"SEED {seed}"
        )
        print(
            "#" * 172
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
        ) = audit.build_grouped_sources(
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

        y_internal_all = y_training[
            internal_global
        ]

        y_internal = y_internal_all[
            internal_val_mask
        ]

        base_internal = audit.arm_logits(
            sources_internal
        )

        (
            _,
            _,
            u_internal,
            z_boundary_internal,
        ) = boundary_arm(
            z_d2=sources_internal[
                "z_d2"
            ],
            r_phys=sources_internal[
                "r_phys"
            ],
            r_pc=sources_internal[
                "r_proteocast"
            ],
        )

        logits_internal = {
            model: np.asarray(
                base_internal[model],
                dtype=np.float64,
            )[
                internal_val_mask
            ]
            for model in [
                "D2Deep",
                "PhysChemOnly",
                "ProteoCastOnly",
                "FullFrozenBio",
            ]
        }

        logits_internal[
            "BoundaryBio43D8B"
        ] = z_boundary_internal[
            internal_val_mask
        ]

        add_metric_rows(
            metric_rows,
            audit=audit,
            seed=seed,
            benchmark="internal",
            scope=(
                "canonical_val_context_complete"
            ),
            y=y_internal,
            logits=logits_internal,
        )

        key_internal = (
            "internal",
            "canonical_val_context_complete",
        )

        if key_internal not in ensemble_store:
            ensemble_store[
                key_internal
            ] = {
                "y": y_internal.copy(),
                "logits": {
                    model: []
                    for model in MODEL_ORDER
                },
            }

        for model in MODEL_ORDER:
            ensemble_store[
                key_internal
            ][
                "logits"
            ][model].append(
                logits_internal[
                    model
                ].copy()
            )

        u_val = u_internal[
            internal_val_mask
        ]

        uncertainty_rows.append({
            "seed": int(seed),
            "benchmark": "internal",
            "scope": (
                "canonical_val_context_complete"
            ),
            "n": int(
                len(u_val)
            ),
            "uncertainty_mean": float(
                np.mean(u_val)
            ),
            "uncertainty_std": float(
                np.std(
                    u_val,
                    ddof=1,
                )
            ),
            "uncertainty_q25": float(
                np.quantile(
                    u_val,
                    0.25,
                )
            ),
            "uncertainty_median": float(
                np.median(
                    u_val
                )
            ),
            "uncertainty_q75": float(
                np.quantile(
                    u_val,
                    0.75,
                )
            ),
            "frac_u_lt_025": float(
                np.mean(
                    u_val < 0.25
                )
            ),
            "frac_u_gt_075": float(
                np.mean(
                    u_val > 0.75
                )
            ),
        })

        # ==============================================================
        # FIVE-GENE UNSEEN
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
        ) = audit.build_grouped_sources(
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

        base_five = audit.arm_logits(
            sources_five
        )

        (
            _,
            _,
            u_five,
            z_boundary_five,
        ) = boundary_arm(
            z_d2=sources_five[
                "z_d2"
            ],
            r_phys=sources_five[
                "r_phys"
            ],
            r_pc=sources_five[
                "r_proteocast"
            ],
        )

        logits_five = {
            model: np.asarray(
                base_five[model],
                dtype=np.float64,
            )[
                five_unseen
            ]
            for model in [
                "D2Deep",
                "PhysChemOnly",
                "ProteoCastOnly",
                "FullFrozenBio",
            ]
        }

        logits_five[
            "BoundaryBio43D8B"
        ] = z_boundary_five[
            five_unseen
        ]

        y_five_unseen = y_five[
            five_unseen
        ]

        add_metric_rows(
            metric_rows,
            audit=audit,
            seed=seed,
            benchmark="five_gene",
            scope="unseen_mutation_461",
            y=y_five_unseen,
            logits=logits_five,
        )

        key_five = (
            "five_gene",
            "unseen_mutation_461",
        )

        if key_five not in ensemble_store:
            ensemble_store[
                key_five
            ] = {
                "y": y_five_unseen.copy(),
                "logits": {
                    model: []
                    for model in MODEL_ORDER
                },
            }

        for model in MODEL_ORDER:
            ensemble_store[
                key_five
            ][
                "logits"
            ][model].append(
                logits_five[
                    model
                ].copy()
            )

        u_five_unseen = u_five[
            five_unseen
        ]

        uncertainty_rows.append({
            "seed": int(seed),
            "benchmark": "five_gene",
            "scope": "unseen_mutation_461",
            "n": int(
                len(
                    u_five_unseen
                )
            ),
            "uncertainty_mean": float(
                np.mean(
                    u_five_unseen
                )
            ),
            "uncertainty_std": float(
                np.std(
                    u_five_unseen,
                    ddof=1,
                )
            ),
            "uncertainty_q25": float(
                np.quantile(
                    u_five_unseen,
                    0.25,
                )
            ),
            "uncertainty_median": float(
                np.median(
                    u_five_unseen
                )
            ),
            "uncertainty_q75": float(
                np.quantile(
                    u_five_unseen,
                    0.75,
                )
            ),
            "frac_u_lt_025": float(
                np.mean(
                    u_five_unseen
                    < 0.25
                )
            ),
            "frac_u_gt_075": float(
                np.mean(
                    u_five_unseen
                    > 0.75
                )
            ),
        })

        # ==============================================================
        # DRGN UNSEEN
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
        ) = audit.build_grouped_sources(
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

        base_drgn = audit.arm_logits(
            sources_drgn
        )

        (
            _,
            _,
            u_drgn,
            z_boundary_drgn,
        ) = boundary_arm(
            z_d2=sources_drgn[
                "z_d2"
            ],
            r_phys=sources_drgn[
                "r_phys"
            ],
            r_pc=sources_drgn[
                "r_proteocast"
            ],
        )

        logits_drgn = {
            model: np.asarray(
                base_drgn[model],
                dtype=np.float64,
            )[
                drgn_unseen
            ]
            for model in [
                "D2Deep",
                "PhysChemOnly",
                "ProteoCastOnly",
                "FullFrozenBio",
            ]
        }

        logits_drgn[
            "BoundaryBio43D8B"
        ] = z_boundary_drgn[
            drgn_unseen
        ]

        y_drgn_unseen = y_drgn[
            drgn_unseen
        ]

        add_metric_rows(
            metric_rows,
            audit=audit,
            seed=seed,
            benchmark="drgn",
            scope="mutation_unseen_1662",
            y=y_drgn_unseen,
            logits=logits_drgn,
        )

        key_drgn = (
            "drgn",
            "mutation_unseen_1662",
        )

        if key_drgn not in ensemble_store:
            ensemble_store[
                key_drgn
            ] = {
                "y": y_drgn_unseen.copy(),
                "logits": {
                    model: []
                    for model in MODEL_ORDER
                },
            }

        for model in MODEL_ORDER:
            ensemble_store[
                key_drgn
            ][
                "logits"
            ][model].append(
                logits_drgn[
                    model
                ].copy()
            )

        u_drgn_unseen = u_drgn[
            drgn_unseen
        ]

        uncertainty_rows.append({
            "seed": int(seed),
            "benchmark": "drgn",
            "scope": "mutation_unseen_1662",
            "n": int(
                len(
                    u_drgn_unseen
                )
            ),
            "uncertainty_mean": float(
                np.mean(
                    u_drgn_unseen
                )
            ),
            "uncertainty_std": float(
                np.std(
                    u_drgn_unseen,
                    ddof=1,
                )
            ),
            "uncertainty_q25": float(
                np.quantile(
                    u_drgn_unseen,
                    0.25,
                )
            ),
            "uncertainty_median": float(
                np.median(
                    u_drgn_unseen
                )
            ),
            "uncertainty_q75": float(
                np.quantile(
                    u_drgn_unseen,
                    0.75,
                )
            ),
            "frac_u_lt_025": float(
                np.mean(
                    u_drgn_unseen
                    < 0.25
                )
            ),
            "frac_u_gt_075": float(
                np.mean(
                    u_drgn_unseen
                    > 0.75
                )
            ),
        })

        print(
            "QC PASS | "
            f"Internal={len(y_internal)} | "
            f"Five-Gene unseen={len(y_five_unseen)} | "
            f"DRGN unseen={len(y_drgn_unseen)}"
        )

    print(
        "\n[3/7] AGGREGATE PER-SEED METRICS"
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

    uncertainty_df = pd.DataFrame(
        uncertainty_rows
    )

    print(
        "\n[4/7] FAIR MEAN-LOGIT ENSEMBLE"
    )

    ensemble_metric_df = ensemble_metrics_from_logits(
        audit=audit,
        ensemble_store=ensemble_store,
    )

    ensemble_delta_df = ensemble_deltas(
        ensemble_metric_df
    )

    headline = ensemble_delta_df[
        ensemble_delta_df[
            "comparison"
        ]
        == "BoundaryBio43D8B_minus_D2Deep"
    ][
        [
            "benchmark",
            "scope",
            "delta_roc_auc",
            "delta_pr_auc",
            "delta_f1",
            "delta_mcc",
        ]
    ].copy()

    print(
        "\nMEAN-LOGIT ENSEMBLE · BoundaryBio43D8B vs D2Deep"
    )

    print(
        headline.to_string(
            index=False
        )
    )

    versus_full = ensemble_delta_df[
        ensemble_delta_df[
            "comparison"
        ]
        == "BoundaryBio43D8B_minus_FullFrozenBio"
    ][
        [
            "benchmark",
            "scope",
            "delta_roc_auc",
            "delta_pr_auc",
            "delta_f1",
            "delta_mcc",
        ]
    ].copy()

    print(
        "\nMEAN-LOGIT ENSEMBLE · BoundaryBio43D8B vs FullFrozenBio"
    )

    print(
        versus_full.to_string(
            index=False
        )
    )

    print(
        "\n[5/7] SAVE TABLES"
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

    aggregate_metric_df.to_csv(
        out_root
        / "aggregate_metrics.csv",
        index=False,
    )

    delta_df.to_csv(
        out_root
        / "paired_deltas.csv",
        index=False,
    )

    aggregate_delta_df.to_csv(
        out_root
        / "aggregate_deltas.csv",
        index=False,
    )

    ensemble_metric_df.to_csv(
        out_root
        / "ensemble_metrics.csv",
        index=False,
    )

    ensemble_delta_df.to_csv(
        out_root
        / "ensemble_deltas.csv",
        index=False,
    )

    uncertainty_df.to_csv(
        out_root
        / "uncertainty_behavior.csv",
        index=False,
    )

    # Descriptive automated verdict.
    primary_ok = []

    for (
        benchmark,
        scope,
    ) in [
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
    ]:
        row = headline[
            (
                headline[
                    "benchmark"
                ]
                == benchmark
            )
            & (
                headline[
                    "scope"
                ]
                == scope
            )
        ]

        if row.empty:
            primary_ok.append(
                False
            )
            continue

        r = row.iloc[0]

        ok = bool(
            float(
                r[
                    "delta_roc_auc"
                ]
            ) >= 0.0
            and float(
                r[
                    "delta_pr_auc"
                ]
            ) >= 0.0
            and float(
                r[
                    "delta_f1"
                ]
            ) > 0.0
            and float(
                r[
                    "delta_mcc"
                ]
            ) > 0.0
        )

        primary_ok.append(
            ok
        )

    if all(
        primary_ok
    ):
        verdict = (
            "BOUNDARY_LOCAL_SOURCE_FUSION_SUPPORTED"
        )
        interpretation = (
            "The fixed ProteoCast-anchored uncertainty envelope satisfies the "
            "four-core-metric target on Internal, Five-Gene and DRGN under the "
            "fair mean-logit ensemble. This is a strong simple final-candidate "
            "mechanism and should be frozen before broader protocol validation."
        )
    else:
        verdict = (
            "BOUNDARY_LOCAL_SOURCE_FUSION_NOT_YET_SUFFICIENT"
        )
        interpretation = (
            "The fixed no-parameter boundary-local PhysChem envelope does not "
            "satisfy all three development settings. Preserve the source-level "
            "Stage43D-8A finding and proceed to a compact grouped-source expert "
            "fusion trained with internal-only selection."
        )

    summary = {
        "stage": "43D-8B",
        "experiment": (
            "ProteoCast-Anchored Boundary-Local PhysChem Audit"
        ),
        "training": False,
        "new_hyperparameters": False,
        "formula": (
            "z_d2 + 0.2*tanh(r_proteocast + "
            "[4*p_pc*(1-p_pc)]*r_phys)"
        ),
        "primary_multiseed_protocol": (
            "mean_logit"
        ),
        "verdict": verdict,
        "interpretation": interpretation,
        "external_labels_usage": (
            "post-hoc repeated development evaluation only"
        ),
    }

    (
        out_root
        / "stage43d8b_summary.json"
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

    save_delta_figure(
        ensemble_delta_df,
        svg_dir,
    )

    save_uncertainty_figure(
        uncertainty_df,
        svg_dir,
    )

    print(
        "\n[7/7] COMPLETE"
    )
    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )
    print(
        "Output:",
        out_root,
    )


if __name__ == "__main__":
    main()
