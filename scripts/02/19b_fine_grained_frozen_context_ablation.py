#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage19B — Fine-Grained Frozen BioD2Deep Component Ablation
===========================================================

Purpose
-------
Perform a finer-grained FUNCTIONAL ablation of the frozen CurrentBio
biological-context correction.

This is NOT model optimization and does NOT modify Stage12H.

Correct scientific interpretation
---------------------------------
ProteoCast outputs are context features, NOT labels.

Frozen CurrentBio formula:

    r_core =
        r_phys
        + r_evo
        + r_struct
        + delta_core

    context_total =
        r_core
        + delta_semantic

    z_current =
        z_d2
        + 0.2 * tanh(context_total)

The following inference-time counterfactuals are evaluated:

    D2Deep
    FullCurrentBio

    w/o PhysChem
    w/o LocalEvolution
    w/o Structure
    w/o CoreRefiner
    w/o SemanticRegional

    PhysChemOnly
    ProteoCastOnly

Interpretation of components
----------------------------
r_phys:
    learned physicochemical residual.

r_evo:
    local evolutionary conditioner, associated with ProteoCast evolutionary
    context such as GEMME mutation/local signals.

r_struct:
    structure reliability conditioner, associated with burial/structure
    confidence context.

delta_core:
    frozen no-pairwise core refinement output. This is a learned refinement
    component, NOT a single raw ProteoCast field group.

delta_semantic:
    frozen semantic/regional expert correction. In the current frozen
    artifacts, semantic and regional raw fields are already fused into this
    expert output and cannot be cleanly separated by simple subtraction.

Important limitation
--------------------
This script is a COMPONENT-OUTPUT ablation, not a raw-input causal feature
ablation. Example: removing r_evo while retaining delta_core can still retain
some downstream information that was learned when evolution context existed.

Therefore:
- suitable for paper functional/component ablation;
- NOT sufficient to claim that an individual raw field (e.g. pLDDT or
  variant_class) is causally necessary.

If needed later, a second-level leave-one-feature-group-out RETRAINING study
should be done with fixed Internal-only training settings:
    - w/o Evolution raw group
    - w/o Structure raw group
    - w/o Semantic raw group
    - w/o Regional raw group

Five-Gene / DRGN must remain evaluation-only.

Why Stage12H is not applied to these ablated variants
-----------------------------------------------------
Stage12H was trained on the FULL CurrentBio state. Applying the same refiner
to counterfactually ablated CurrentBio logits would mix two effects:
    1) removal of a context component
    2) distribution shift into a refiner trained on the full model

Therefore the fine-grained context ablation is evaluated at CurrentBio level.
Stage12H remains a separate final-refinement ablation in Stage19A.

Main scopes
-----------
Internal canonical:
    662 rows. Component changes are applied only to context-complete validation
    rows; context-incomplete rows retain their original frozen CurrentBio
    fallback. This keeps the final evaluation scope at N=662.

Five-Gene:
    unseen mutation subset, N=461.

DRGN:
    mutation-unseen subset, N=1662.

Seeds:
    42, 43, 44, 45, 46

Outputs
-------
outputs/final/stage19b_fine_grained_context_ablation/
    per_seed_component_ablation.csv
    mean_logit_component_ablation.csv
    component_contribution_vs_full.csv
    paired_component_contribution_summary.csv
    reconstruction_qc.csv
    FINAL_FINE_GRAINED_ABLATION.md
    summary.json

No training.
No external fitting.
No threshold tuning.
No checkpoint selection.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROTOCOL = "canonical_grouped"
SPLIT_SEED = 42
SEEDS = [42, 43, 44, 45, 46]
STRENGTH = 0.2

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_CANONICAL_VAL = 662
EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662

COMPONENTS = [
    "r_phys",
    "r_evo",
    "r_struct",
    "delta_core",
    "delta_semantic",
]

ABLATION_ARMS = [
    "D2Deep",
    "FullCurrentBio",
    "w/o PhysChem",
    "w/o LocalEvolution",
    "w/o Structure",
    "w/o CoreRefiner",
    "w/o SemanticRegional",
    "PhysChemOnly",
    "ProteoCastOnly",
]

PRIMARY = [
    "auroc",
    "auprc",
    "f1",
    "mcc",
]


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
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


def import_module_from_path(name, path):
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


def import_stage43b(root):
    candidates = [
        root
        / "scripts"
        / "43b_train_conservative_safegate.py",

        root
        / "scripts"
        / "02"
        / "43b_train_conservative_safegate.py",
    ]

    path = next(
        (
            p
            for p in candidates
            if p.exists()
        ),
        None,
    )

    if path is None:
        raise FileNotFoundError(
            "Cannot find 43b_train_conservative_safegate.py "
            "under scripts/ or scripts/02/."
        )

    mod = import_module_from_path(
        "stage43b_base",
        path,
    )

    required = [
        "import_references",
        "get_canonical_indices",
        "complete_context_mask",
        "load_stored_validation",
    ]

    missing = [
        x
        for x in required
        if not hasattr(
            mod,
            x,
        )
    ]

    if missing:
        raise RuntimeError(
            f"Stage43B interface changed; missing={missing}"
        )

    return mod, path


def sigmoid(z):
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


def logit(p):
    p = np.asarray(
        p,
        dtype=np.float64,
    )

    p = np.clip(
        p,
        1e-8,
        1.0 - 1e-8,
    )

    return np.log(
        p / (
            1.0 - p
        )
    )


def metrics(y, z):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    z = np.asarray(
        z,
        dtype=np.float64,
    )

    p = sigmoid(
        z
    )

    pred = (
        z >= 0.0
    ).astype(
        np.int64
    )

    out = {
        "auroc": float(
            roc_auc_score(
                y,
                p,
            )
        ),
        "auprc": float(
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
        "accuracy": float(
            accuracy_score(
                y,
                pred,
            )
        ),
        "precision": float(
            precision_score(
                y,
                pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y,
                pred,
                zero_division=0,
            )
        ),
        "specificity": float(
            (
                (
                    (pred == 0)
                    & (y == 0)
                ).sum()
            )
            / max(
                1,
                int(
                    (
                        y == 0
                    ).sum()
                ),
            )
        ),
    }

    return out


def extract_stored_final_logit(result):
    for key in [
        "z_final",
        "z_current",
        "z_bio",
    ]:
        if key in result:
            return np.asarray(
                result[
                    key
                ],
                dtype=np.float64,
            )

    if "p_final" in result:
        return logit(
            result[
                "p_final"
            ]
        )

    raise RuntimeError(
        "Frozen pipeline result contains no recognized final "
        "logit/probability key."
    )


def validate_components(result, where):
    missing = [
        key
        for key in (
            [
                "z_d2",
                "r_core",
            ]
            + COMPONENTS
        )
        if key not in result
    ]

    if missing:
        raise RuntimeError(
            f"{where}: frozen pipeline missing {missing}. "
            f"Available keys={sorted(result.keys())}"
        )


def component_logits(result):
    validate_components(
        result,
        "component_logits",
    )

    z_d2 = np.asarray(
        result[
            "z_d2"
        ],
        dtype=np.float64,
    )

    comp = {
        key: np.asarray(
            result[
                key
            ],
            dtype=np.float64,
        )
        for key in COMPONENTS
    }

    r_core_rebuilt = (
        comp[
            "r_phys"
        ]
        + comp[
            "r_evo"
        ]
        + comp[
            "r_struct"
        ]
        + comp[
            "delta_core"
        ]
    )

    r_core_stored = np.asarray(
        result[
            "r_core"
        ],
        dtype=np.float64,
    )

    r_core_error = float(
        np.max(
            np.abs(
                r_core_rebuilt
                - r_core_stored
            )
        )
    )

    full_context = (
        r_core_rebuilt
        + comp[
            "delta_semantic"
        ]
    )

    contexts = {
        "FullCurrentBio":
            full_context,

        "w/o PhysChem":
            full_context
            - comp[
                "r_phys"
            ],

        "w/o LocalEvolution":
            full_context
            - comp[
                "r_evo"
            ],

        "w/o Structure":
            full_context
            - comp[
                "r_struct"
            ],

        "w/o CoreRefiner":
            full_context
            - comp[
                "delta_core"
            ],

        "w/o SemanticRegional":
            full_context
            - comp[
                "delta_semantic"
            ],

        "PhysChemOnly":
            comp[
                "r_phys"
            ],

        "ProteoCastOnly":
            (
                comp[
                    "r_evo"
                ]
                + comp[
                    "r_struct"
                ]
                + comp[
                    "delta_core"
                ]
                + comp[
                    "delta_semantic"
                ]
            ),
    }

    logits = {
        "D2Deep":
            z_d2,
    }

    for name, context in (
        contexts.items()
    ):
        logits[
            name
        ] = (
            z_d2
            + STRENGTH
            * np.tanh(
                context
            )
        )

    z_stored = (
        extract_stored_final_logit(
            result
        )
    )

    full_error = float(
        np.max(
            np.abs(
                logits[
                    "FullCurrentBio"
                ]
                - z_stored
            )
        )
    )

    return (
        logits,
        {
            "r_core_reconstruction_error":
                r_core_error,
            "full_current_reconstruction_error":
                full_error,
        },
    )


def load_assets(
    root,
    mod43b,
    reference,
    helper,
):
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

    for p in [
        training_pool_path,
        training_npz_path,
        split_path,
        prosite_path,
    ]:
        if not p.exists():
            raise FileNotFoundError(
                p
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

    (
        train_idx,
        val_idx,
    ) = (
        mod43b
        .get_canonical_indices(
            splits
        )
    )

    complete_mask = (
        mod43b
        .complete_context_mask(
            training_pool
        )
    )

    complete_indices = np.where(
        complete_mask
    )[0].astype(
        np.int64
    )

    complete_val = np.intersect1d(
        complete_indices,
        val_idx,
    )

    if len(
        val_idx
    ) != EXPECTED_CANONICAL_VAL:
        raise RuntimeError(
            "Canonical validation count mismatch."
        )

    # Five-Gene
    (
        X_five,
        five_df,
        _,
        _,
    ) = (
        reference
        .load_external_inputs(
            root
        )
    )

    if len(
        five_df
    ) != EXPECTED_FIVE:
        raise RuntimeError(
            "Five-Gene row mismatch."
        )

    prosite = (
        reference
        .load_prositehunter_table(
            prosite_path
        )
    )

    five_phys_raw = (
        reference
        .build_physchem_raw(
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
            "Five-Gene unseen count mismatch."
        )

    # DRGN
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

    drgn_scopes = (
        helper
        .evaluation_scopes(
            drgn_df
        )
    )

    drgn_unseen = np.asarray(
        drgn_scopes[
            "mutation_unseen_1662"
        ],
        dtype=bool,
    )

    if len(
        drgn_df
    ) != EXPECTED_DRGN_READY:
        raise RuntimeError(
            "DRGN context-ready count mismatch."
        )

    if int(
        drgn_unseen.sum()
    ) != EXPECTED_DRGN_UNSEEN:
        raise RuntimeError(
            "DRGN unseen count mismatch."
        )

    return {
        "training_pool":
            training_pool,
        "X_training":
            X_training,
        "y_training":
            y_training,
        "train_idx":
            train_idx,
        "val_idx":
            val_idx,
        "complete_indices":
            complete_indices,
        "complete_val":
            complete_val,

        "X_five":
            X_five,
        "five_df":
            five_df,
        "five_phys_raw":
            five_phys_raw,
        "y_five":
            y_five,
        "five_unseen":
            five_unseen,

        "X_drgn":
            X_drgn,
        "drgn_df":
            drgn_df,
        "drgn_phys_raw":
            drgn_phys_raw,
        "y_drgn":
            y_drgn,
        "drgn_unseen":
            drgn_unseen,
    }


def infer_frozen(
    reference,
    *,
    seed,
    root,
    assets,
    X_external,
    external_df,
    external_phys_raw,
    device,
    batch_size,
    tolerance,
):
    return (
        reference
        .compute_frozen_pipeline(
            seed=seed,
            root=root,
            training_pool=(
                assets[
                    "training_pool"
                ]
            ),
            X_training=(
                assets[
                    "X_training"
                ]
            ),
            y_training=(
                assets[
                    "y_training"
                ]
            ),
            train_idx=(
                assets[
                    "train_idx"
                ]
            ),
            val_idx=(
                assets[
                    "val_idx"
                ]
            ),
            X_external=(
                X_external
            ),
            external_df=(
                external_df
            ),
            external_phys_raw=(
                external_phys_raw
            ),
            device=device,
            batch_size=(
                batch_size
            ),
            tolerance=(
                tolerance
            ),
        )
    )


def internal_seed_arms(
    *,
    reference,
    mod43b,
    seed,
    root,
    assets,
    device,
    batch_size,
    tolerance,
):
    pool = assets[
        "training_pool"
    ]

    complete_indices = assets[
        "complete_indices"
    ]

    internal_df = (
        pool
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

    internal_phys_raw = (
        pool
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

    result = infer_frozen(
        reference,
        seed=seed,
        root=root,
        assets=assets,
        X_external=(
            assets[
                "X_training"
            ][
                complete_indices
            ]
        ),
        external_df=(
            internal_df
        ),
        external_phys_raw=(
            internal_phys_raw
        ),
        device=device,
        batch_size=batch_size,
        tolerance=tolerance,
    )

    logits_complete, qc = (
        component_logits(
            result
        )
    )

    paths = (
        reference
        .checkpoint_paths(
            root,
            seed,
        )
    )

    (
        z_d2_val,
        z_current_val,
        y_val,
    ) = (
        mod43b
        .load_stored_validation(
            paths,
            assets[
                "val_idx"
            ],
            assets[
                "y_training"
            ],
        )
    )

    z_d2_val = np.asarray(
        z_d2_val,
        dtype=np.float64,
    )

    z_current_val = np.asarray(
        z_current_val,
        dtype=np.float64,
    )

    y_val = np.asarray(
        y_val,
        dtype=np.int64,
    )

    val_idx = np.asarray(
        assets[
            "val_idx"
        ],
        dtype=np.int64,
    )

    internal_global = (
        internal_df[
            "training_row_index"
        ]
        .to_numpy(
            np.int64
        )
    )

    result_pos = {
        int(
            g
        ): int(
            i
        )
        for i, g
        in enumerate(
            internal_global
        )
    }

    val_pos = {
        int(
            g
        ): int(
            i
        )
        for i, g
        in enumerate(
            val_idx
        )
    }

    complete_val = assets[
        "complete_val"
    ]

    arms = {
        "D2Deep":
            z_d2_val.copy(),
    }

    for name in ABLATION_ARMS:
        if name == "D2Deep":
            continue

        base = (
            z_current_val
            .copy()
        )

        source = (
            logits_complete[
                name
            ]
        )

        for g in complete_val:
            base[
                val_pos[
                    int(
                        g
                    )
                ]
            ] = source[
                result_pos[
                    int(
                        g
                    )
                ]
            ]

        arms[
            name
        ] = base

    qc[
        "internal_full_scope_error"
    ] = float(
        np.max(
            np.abs(
                arms[
                    "FullCurrentBio"
                ]
                - z_current_val
            )
        )
    )

    return (
        y_val,
        arms,
        qc,
    )


def external_seed_arms(
    *,
    result,
    y,
    mask,
):
    logits, qc = (
        component_logits(
            result
        )
    )

    y = np.asarray(
        y,
        dtype=np.int64,
    )[
        mask
    ]

    arms = {
        name:
            np.asarray(
                z,
                dtype=np.float64,
            )[
                mask
            ]
        for name, z
        in logits.items()
    }

    return (
        y,
        arms,
        qc,
    )


def mean_logit_metrics(
    seed_store,
):
    rows = []

    for benchmark, info in (
        seed_store.items()
    ):
        y = info[
            "y"
        ]

        for arm in ABLATION_ARMS:
            z = np.mean(
                np.stack(
                    info[
                        "logits"
                    ][
                        arm
                    ],
                    axis=0,
                ),
                axis=0,
            )

            m = metrics(
                y,
                z,
            )

            rows.append({
                "benchmark":
                    benchmark,
                "n":
                    len(
                        y
                    ),
                "arm":
                    arm,
                **m,
            })

    return pd.DataFrame(
        rows
    )


def per_seed_metrics(
    seed_store,
):
    rows = []

    for benchmark, info in (
        seed_store.items()
    ):
        y = info[
            "y"
        ]

        for seed_i, seed in enumerate(
            SEEDS
        ):
            for arm in ABLATION_ARMS:
                z = info[
                    "logits"
                ][
                    arm
                ][
                    seed_i
                ]

                m = metrics(
                    y,
                    z,
                )

                rows.append({
                    "benchmark":
                        benchmark,
                    "seed":
                        seed,
                    "arm":
                        arm,
                    **m,
                })

    return pd.DataFrame(
        rows
    )


def component_contribution(
    mean_df,
):
    """
    Contribution is:
        FullCurrentBio - AblatedArm

    Positive:
        keeping the component improves the metric.

    Negative:
        removing the component is better for that metric.

    D2Deep / PhysChemOnly / ProteoCastOnly are not treated as simple
    one-component knockouts here.
    """

    mapping = {
        "PhysChem":
            "w/o PhysChem",
        "LocalEvolution":
            "w/o LocalEvolution",
        "Structure":
            "w/o Structure",
        "CoreRefiner":
            "w/o CoreRefiner",
        "SemanticRegional":
            "w/o SemanticRegional",
    }

    rows = []

    for benchmark in mean_df[
        "benchmark"
    ].drop_duplicates():
        part = (
            mean_df.loc[
                mean_df[
                    "benchmark"
                ]
                == benchmark
            ]
            .set_index(
                "arm"
            )
        )

        full = part.loc[
            "FullCurrentBio"
        ]

        for component, arm in (
            mapping.items()
        ):
            ablated = part.loc[
                arm
            ]

            row = {
                "benchmark":
                    benchmark,
                "component":
                    component,
                "contrast":
                    f"FullCurrentBio - {arm}",
            }

            for metric in [
                "auroc",
                "auprc",
                "f1",
                "mcc",
                "recall",
            ]:
                row[
                    f"delta_{metric}"
                ] = (
                    float(
                        full[
                            metric
                        ]
                    )
                    - float(
                        ablated[
                            metric
                        ]
                    )
                )

            rows.append(
                row
            )

    return pd.DataFrame(
        rows
    )


def paired_contribution(
    per_seed_df,
):
    mapping = {
        "PhysChem":
            "w/o PhysChem",
        "LocalEvolution":
            "w/o LocalEvolution",
        "Structure":
            "w/o Structure",
        "CoreRefiner":
            "w/o CoreRefiner",
        "SemanticRegional":
            "w/o SemanticRegional",
    }

    rows = []

    for benchmark in per_seed_df[
        "benchmark"
    ].drop_duplicates():
        part = per_seed_df.loc[
            per_seed_df[
                "benchmark"
            ]
            == benchmark
        ]

        for component, arm in (
            mapping.items()
        ):
            full = (
                part.loc[
                    part[
                        "arm"
                    ]
                    == "FullCurrentBio"
                ]
                .set_index(
                    "seed"
                )
            )

            ablated = (
                part.loc[
                    part[
                        "arm"
                    ]
                    == arm
                ]
                .set_index(
                    "seed"
                )
            )

            row = {
                "benchmark":
                    benchmark,
                "component":
                    component,
                "seed_count":
                    len(
                        SEEDS
                    ),
            }

            for metric in [
                "auroc",
                "auprc",
                "f1",
                "mcc",
                "recall",
            ]:
                vals = (
                    full.loc[
                        SEEDS,
                        metric,
                    ].to_numpy(
                        np.float64
                    )
                    - ablated.loc[
                        SEEDS,
                        metric,
                    ].to_numpy(
                        np.float64
                    )
                )

                row[
                    f"delta_{metric}_mean"
                ] = float(
                    np.mean(
                        vals
                    )
                )

                row[
                    f"delta_{metric}_sd"
                ] = float(
                    np.std(
                        vals,
                        ddof=1,
                    )
                )

                row[
                    f"{metric}_helpful_seeds"
                ] = int(
                    (
                        vals
                        > 0
                    ).sum()
                )

            rows.append(
                row
            )

    return pd.DataFrame(
        rows
    )


def build_markdown(
    mean_df,
    contribution_df,
    paired_df,
    qc_df,
):
    lines = [
        "# Stage19B — Fine-Grained Frozen Context Ablation",
        "",
        "## Scientific scope",
        "",
        "This is a frozen component-output ablation of CurrentBio. "
        "It does not retrain Stage12H and does not use external labels "
        "for fitting or selection.",
        "",
        "ProteoCast fields are biological context features, not labels.",
        "",
        "## Main mean-logit ablation",
        "",
        "| Benchmark | Arm | AUROC | AUPRC | F1 | MCC | Recall |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for _, row in (
        mean_df.iterrows()
    ):
        lines.append(
            f"| {row['benchmark']} | {row['arm']} | "
            f"{row['auroc']:.6f} | "
            f"{row['auprc']:.6f} | "
            f"{row['f1']:.6f} | "
            f"{row['mcc']:.6f} | "
            f"{row['recall']:.6f} |"
        )

    lines += [
        "",
        "## Component contribution: FullCurrentBio - ablated arm",
        "",
        "Positive delta means keeping the component improves the metric.",
        "",
        "| Benchmark | Component | ΔAUROC | ΔAUPRC | ΔF1 | ΔMCC | ΔRecall |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for _, row in (
        contribution_df.iterrows()
    ):
        lines.append(
            f"| {row['benchmark']} | {row['component']} | "
            f"{row['delta_auroc']:+.6f} | "
            f"{row['delta_auprc']:+.6f} | "
            f"{row['delta_f1']:+.6f} | "
            f"{row['delta_mcc']:+.6f} | "
            f"{row['delta_recall']:+.6f} |"
        )

    lines += [
        "",
        "## Interpretation guardrail",
        "",
        "These results quantify the functional contribution of learned "
        "residual components. They do not establish causal importance of "
        "individual raw ProteoCast fields because downstream residuals may "
        "contain information learned from multiple upstream context groups.",
        "",
        "A second-level leave-one-raw-group-out retraining experiment is only "
        "needed if the paper must separately claim Evolution vs Structure vs "
        "Semantic vs Regional raw-feature necessity.",
    ]

    return "\n".join(
        lines
    )


def main():
    args = parse_args()

    root = (
        args.project_root
        .resolve()
    )

    print("=" * 152)
    print(
        "STAGE19B — FINE-GRAINED FROZEN BIOD2DEEP CONTEXT ABLATION"
    )
    print("=" * 152)
    print(
        f"Project root: {root}"
    )
    print(
        "Training: NONE"
    )
    print(
        "Model modification: NONE"
    )
    print(
        "Stage12H modification: NONE"
    )
    print(
        "Ablation level: frozen CurrentBio residual components"
    )
    print()

    mod43b, stage43b_path = (
        import_stage43b(
            root
        )
    )

    (
        reference,
        helper,
        stage40d_path,
        stage41y_path,
    ) = (
        mod43b
        .import_references(
            root
        )
    )

    reference.PROTOCOL = (
        PROTOCOL
    )

    print(
        "Stage43B:",
        stage43b_path,
    )
    print(
        "Stage40D:",
        stage40d_path,
    )
    print(
        "Stage41Y:",
        stage41y_path,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device,
    )

    assets = load_assets(
        root,
        mod43b,
        reference,
        helper,
    )

    print(
        "Internal canonical:",
        len(
            assets[
                "val_idx"
            ]
        ),
        "| context-complete validation:",
        len(
            assets[
                "complete_val"
            ]
        ),
    )

    print(
        "Five-Gene unseen:",
        int(
            assets[
                "five_unseen"
            ].sum()
        ),
    )

    print(
        "DRGN mutation-unseen:",
        int(
            assets[
                "drgn_unseen"
            ].sum()
        ),
    )

    out_dir = (
        root
        / "outputs/final"
        / "stage19b_fine_grained_context_ablation"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    seed_store = {
        "Internal canonical": {
            "y": None,
            "logits": {
                arm: []
                for arm in ABLATION_ARMS
            },
        },
        "Five-Gene unseen": {
            "y": None,
            "logits": {
                arm: []
                for arm in ABLATION_ARMS
            },
        },
        "DRGN mutation-unseen": {
            "y": None,
            "logits": {
                arm: []
                for arm in ABLATION_ARMS
            },
        },
    }

    qc_rows = []

    for seed in SEEDS:
        print(
            "\n"
            + "#" * 120
        )
        print(
            f"SEED {seed}"
        )
        print(
            "#" * 120
        )

        reference.PROTOCOL = (
            PROTOCOL
        )

        # Internal
        (
            y_internal,
            internal_arms,
            qc_internal,
        ) = internal_seed_arms(
            reference=reference,
            mod43b=mod43b,
            seed=seed,
            root=root,
            assets=assets,
            device=device,
            batch_size=args.batch_size,
            tolerance=args.reconstruction_tolerance,
        )

        # Five
        result_five = infer_frozen(
            reference,
            seed=seed,
            root=root,
            assets=assets,
            X_external=assets[
                "X_five"
            ],
            external_df=assets[
                "five_df"
            ],
            external_phys_raw=assets[
                "five_phys_raw"
            ],
            device=device,
            batch_size=args.batch_size,
            tolerance=args.reconstruction_tolerance,
        )

        (
            y_five,
            five_arms,
            qc_five,
        ) = external_seed_arms(
            result=result_five,
            y=assets[
                "y_five"
            ],
            mask=assets[
                "five_unseen"
            ],
        )

        # DRGN
        result_drgn = infer_frozen(
            reference,
            seed=seed,
            root=root,
            assets=assets,
            X_external=assets[
                "X_drgn"
            ],
            external_df=assets[
                "drgn_df"
            ],
            external_phys_raw=assets[
                "drgn_phys_raw"
            ],
            device=device,
            batch_size=args.batch_size,
            tolerance=args.reconstruction_tolerance,
        )

        (
            y_drgn,
            drgn_arms,
            qc_drgn,
        ) = external_seed_arms(
            result=result_drgn,
            y=assets[
                "y_drgn"
            ],
            mask=assets[
                "drgn_unseen"
            ],
        )

        for benchmark, y, arms in [
            (
                "Internal canonical",
                y_internal,
                internal_arms,
            ),
            (
                "Five-Gene unseen",
                y_five,
                five_arms,
            ),
            (
                "DRGN mutation-unseen",
                y_drgn,
                drgn_arms,
            ),
        ]:
            if (
                seed_store[
                    benchmark
                ][
                    "y"
                ]
                is None
            ):
                seed_store[
                    benchmark
                ][
                    "y"
                ] = y
            elif not np.array_equal(
                seed_store[
                    benchmark
                ][
                    "y"
                ],
                y,
            ):
                raise RuntimeError(
                    f"{benchmark}: label mismatch across seeds"
                )

            for arm in ABLATION_ARMS:
                seed_store[
                    benchmark
                ][
                    "logits"
                ][
                    arm
                ].append(
                    arms[
                        arm
                    ]
                )

        for benchmark, qc in [
            (
                "Internal canonical",
                qc_internal,
            ),
            (
                "Five-Gene unseen",
                qc_five,
            ),
            (
                "DRGN mutation-unseen",
                qc_drgn,
            ),
        ]:
            qc_rows.append({
                "seed":
                    seed,
                "benchmark":
                    benchmark,
                **qc,
            })

        print(
            "QC Internal:",
            qc_internal,
        )
        print(
            "QC Five:",
            qc_five,
        )
        print(
            "QC DRGN:",
            qc_drgn,
        )

    per_seed_df = (
        per_seed_metrics(
            seed_store
        )
    )

    mean_df = (
        mean_logit_metrics(
            seed_store
        )
    )

    contribution_df = (
        component_contribution(
            mean_df
        )
    )

    paired_df = (
        paired_contribution(
            per_seed_df
        )
    )

    qc_df = pd.DataFrame(
        qc_rows
    )

    per_seed_df.to_csv(
        out_dir
        / "per_seed_component_ablation.csv",
        index=False,
    )

    mean_df.to_csv(
        out_dir
        / "mean_logit_component_ablation.csv",
        index=False,
    )

    contribution_df.to_csv(
        out_dir
        / "component_contribution_vs_full.csv",
        index=False,
    )

    paired_df.to_csv(
        out_dir
        / "paired_component_contribution_summary.csv",
        index=False,
    )

    qc_df.to_csv(
        out_dir
        / "reconstruction_qc.csv",
        index=False,
    )

    md = build_markdown(
        mean_df,
        contribution_df,
        paired_df,
        qc_df,
    )

    (
        out_dir
        / "FINAL_FINE_GRAINED_ABLATION.md"
    ).write_text(
        md,
        encoding="utf-8",
    )

    summary = {
        "stage":
            "19B",
        "experiment":
            "Fine-Grained Frozen BioD2Deep Context Ablation",
        "training":
            False,
        "model_modification":
            False,
        "external_selection":
            False,
        "threshold_tuning":
            False,
        "main_formula":
            "z_current = z_d2 + 0.2*tanh(r_phys+r_evo+r_struct+delta_core+delta_semantic)",
        "component_arms":
            ABLATION_ARMS,
        "important_limitation":
            (
                "This is learned-component-output ablation, not raw-field "
                "causal ablation. Semantic and regional raw fields are fused "
                "inside delta_semantic in the current frozen artifacts."
            ),
        "output_dir":
            str(
                out_dir
            ),
    }

    (
        out_dir
        / "summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        "\n[1] MEAN-LOGIT COMPONENT ABLATION"
    )
    print(
        mean_df[
            [
                "benchmark",
                "arm",
                "auroc",
                "auprc",
                "f1",
                "mcc",
                "recall",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n[2] COMPONENT CONTRIBUTION = FULL - ABLATED"
    )
    print(
        contribution_df.to_string(
            index=False
        )
    )

    print(
        "\n[3] PAIRED FIVE-SEED COMPONENT CONTRIBUTION"
    )
    print(
        paired_df.to_string(
            index=False
        )
    )

    print(
        "\n[4] RECONSTRUCTION QC"
    )
    print(
        qc_df.to_string(
            index=False
        )
    )

    print(
        "\nOutput:",
        out_dir,
    )


if __name__ == "__main__":
    main()
