#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 43D-11F — Complementarity-Orthogonalized ProteoCast Audit

NO NEURAL TRAINING.
NO EXTERNAL SELECTION.
NO HYPERPARAMETER GRID.

Scientific motivation
---------------------
Stage43D-11E showed:

1) All four ProteoCast residual components have stable positive orientation on
   INTERNAL train.
2) r_evo / r_struct are strong on INTERNAL but collapse toward chance on DRGN.
3) Therefore the main problem is NOT component sign reversal.
4) D2Deep already captures mutation-induced evolutionary perturbation, while
   ProteoCast contains explicit evolutionary/structural/semantic context.

Hypothesis
----------
Part of the ProteoCast residual may duplicate information already present in
D2Deep and PhysChem. Direct additive fusion can double-count this shared signal.

We therefore decompose each ProteoCast component on INTERNAL TRAIN only:

    c_k = predictable_k(z_D2, r_phys) + residual_k

using ordinary least squares with:
    [1, z_D2, r_phys]

NO labels are used for this regression.

Then:
    residual_k = c_k - predicted_k
    q_k = residual_k / std_train(residual_k)

The orientation of q_k is determined only from INTERNAL TRAIN labels:
    sign_k = +1 if AUROC(q_k, y_train) >= 0.5 else -1

Finally:
    r_pc_comp =
        mean(sign_k * q_k for four ProteoCast components)

Diagnostic candidate:
    z_comp =
        z_D2
        + 0.2 * tanh(r_phys + r_pc_comp)

This tests whether ProteoCast becomes more robust when it contributes only
information complementary to D2Deep + PhysChem instead of duplicating them.

Important
---------
This is a mechanism audit, NOT the final model.

If supported, the next architecture should be a compact Complementary
ProteoCast Expert trained INTERNAL-only from these orthogonalized components,
initialized from the frozen Stage43D-9A behavior and selected with strict
Internal preservation.

Full Internal evaluation
------------------------
The internal headline uses the FULL canonical validation set (662 rows).
For the small number of rows without complete biological context, the
candidate falls back exactly to frozen Stage43D-9A. Thus the comparison against
Stage43D-9A is fair and no rows are silently dropped.

Hard frozen guardrails
----------------------
Future final candidate:

DRGN vs D2Deep:
    ΔAUROC >= 0
    ΔAUPRC >= 0
    ΔF1 > 0
    ΔMCC > 0

Internal vs Stage43D-9A:
    all four core metrics >= 0 delta

Five-Gene vs Stage43D-9A:
    all four core metrics >= 0 delta

External labels are evaluation only.

Run
---
cd D:\\1\\D2Deep-PLUS\\pythonProject
python .\\scripts\\02\\43d11f_audit_complementarity_orthogonalized_pc.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    from sklearn.metrics import roc_auc_score
except Exception:
    roc_auc_score = None


PROTOCOL = "canonical_grouped"
SPLIT_SEED = 42
SEEDS = [42, 43, 44, 45, 46]
STRENGTH = 0.2

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_VAL_ROWS = 662
EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662

PC_COMPONENTS = [
    "r_evo",
    "r_struct",
    "delta_core",
    "delta_semantic",
]

MODELS = [
    "D2Deep",
    "CurrentBio",
    "Stage43D9A",
    "ComplementaryPCBio",
]

CORE = [
    "roc_auc",
    "pr_auc",
    "f1",
    "mcc",
]


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )

    p.add_argument(
        "--model-seeds",
        nargs="+",
        type=int,
        default=SEEDS,
    )

    p.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    p.add_argument(
        "--reconstruction-tolerance",
        type=float,
        default=3e-5,
    )

    return p.parse_args()


def import_module(name, path):
    path = Path(path)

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

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    return mod


def sigmoid(z):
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


def safe_auc(y, score):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    score = np.asarray(
        score,
        dtype=np.float64,
    )

    if (
        len(
            np.unique(
                y
            )
        )
        < 2
        or np.std(
            score
        )
        < 1e-12
    ):
        return 0.5

    if roc_auc_score is not None:
        return float(
            roc_auc_score(
                y,
                score,
            )
        )

    ranks = (
        pd.Series(
            score
        )
        .rank(
            method="average"
        )
        .to_numpy(
            np.float64
        )
    )

    pos = (
        y == 1
    )

    n_pos = int(
        np.sum(
            pos
        )
    )

    n_neg = int(
        np.sum(
            ~pos
        )
    )

    return float(
        (
            np.sum(
                ranks[
                    pos
                ]
            )
            - n_pos
            * (
                n_pos
                + 1
            )
            / 2.0
        )
        / (
            n_pos
            * n_neg
        )
    )


def numcol(df, name):
    if name not in df.columns:
        raise RuntimeError(
            f"Missing component {name}. "
            f"Available columns={list(df.columns)}"
        )

    x = pd.to_numeric(
        df[
            name
        ],
        errors="raise",
    ).to_numpy(
        np.float64
    )

    if not np.all(
        np.isfinite(
            x
        )
    ):
        raise RuntimeError(
            f"Non-finite values in {name}"
        )

    return x


def fit_orthogonalizer(
    *,
    raw_internal,
    z_d2_internal,
    r_phys_internal,
    y_internal,
    train_mask,
):
    """
    Fit each PC component by OLS:
        c_k ~ 1 + z_d2 + r_phys
    on internal train only.

    Labels are used ONLY after residualization to define orientation sign.
    """
    train_mask = np.asarray(
        train_mask,
        dtype=bool,
    )

    z_d2_internal = np.asarray(
        z_d2_internal,
        dtype=np.float64,
    )

    r_phys_internal = np.asarray(
        r_phys_internal,
        dtype=np.float64,
    )

    y_internal = np.asarray(
        y_internal,
        dtype=np.int64,
    )

    X_all = np.stack(
        [
            np.ones(
                len(
                    z_d2_internal
                ),
                dtype=np.float64,
            ),
            z_d2_internal,
            r_phys_internal,
        ],
        axis=1,
    )

    X_train = X_all[
        train_mask
    ]

    prep = {}

    for component in PC_COMPONENTS:
        c_all = numcol(
            raw_internal,
            component,
        )

        c_train = c_all[
            train_mask
        ]

        beta = np.linalg.lstsq(
            X_train,
            c_train,
            rcond=None,
        )[0]

        pred_train = (
            X_train
            @ beta
        )

        residual_train = (
            c_train
            - pred_train
        )

        sd = float(
            np.std(
                residual_train,
                ddof=0,
            )
        )

        if sd < 1e-8:
            sd = 1.0

        q_train = (
            residual_train
            / sd
        )

        auc = safe_auc(
            y_internal[
                train_mask
            ],
            q_train,
        )

        sign = (
            1.0
            if auc >= 0.5
            else -1.0
        )

        total_var = float(
            np.var(
                c_train,
                ddof=0,
            )
        )

        residual_var = float(
            np.var(
                residual_train,
                ddof=0,
            )
        )

        if total_var > 1e-12:
            r2 = (
                1.0
                - residual_var
                / total_var
            )
        else:
            r2 = 0.0

        prep[
            component
        ] = {
            "beta_intercept": float(
                beta[
                    0
                ]
            ),
            "beta_z_d2": float(
                beta[
                    1
                ]
            ),
            "beta_r_phys": float(
                beta[
                    2
                ]
            ),
            "residual_std": (
                sd
            ),
            "explained_r2_train": float(
                r2
            ),
            "residual_auc_train_raw": float(
                auc
            ),
            "orientation_sign": float(
                sign
            ),
            "residual_auc_train_oriented": float(
                auc
                if sign > 0
                else 1.0 - auc
            ),
        }

    return prep


def transform_orthogonalized_components(
    *,
    raw,
    z_d2,
    r_phys,
    prep,
):
    z_d2 = np.asarray(
        z_d2,
        dtype=np.float64,
    )

    r_phys = np.asarray(
        r_phys,
        dtype=np.float64,
    )

    X_base = np.stack(
        [
            np.ones(
                len(
                    z_d2
                ),
                dtype=np.float64,
            ),
            z_d2,
            r_phys,
        ],
        axis=1,
    )

    out = []

    for component in PC_COMPONENTS:
        cfg = prep[
            component
        ]

        beta = np.asarray(
            [
                cfg[
                    "beta_intercept"
                ],
                cfg[
                    "beta_z_d2"
                ],
                cfg[
                    "beta_r_phys"
                ],
            ],
            dtype=np.float64,
        )

        c = numcol(
            raw,
            component,
        )

        residual = (
            c
            - X_base
            @ beta
        )

        q = (
            residual
            / float(
                cfg[
                    "residual_std"
                ]
            )
        )

        q = (
            float(
                cfg[
                    "orientation_sign"
                ]
            )
            * q
        )

        out.append(
            q
        )

    X = np.stack(
        out,
        axis=1,
    )

    if not np.all(
        np.isfinite(
            X
        )
    ):
        raise RuntimeError(
            "Non-finite orthogonalized component values."
        )

    return X


def build_complementary_score(X):
    X = np.asarray(
        X,
        dtype=np.float64,
    )

    return np.mean(
        X,
        axis=1,
    )


def build_arms(
    *,
    stage9a,
    audit,
    mod43b,
    parent_model,
    parent_fallback,
    pc_prep,
    orth_prep,
    seed,
    benchmark,
    df,
    result,
    device,
    tolerance,
):
    raw, _ = (
        mod43b.build_gate_raw_frame(
            df,
            result,
            plddt_mode=(
                pc_prep[
                    "plddt_mode"
                ]
            ),
        )
    )

    sources, qc = (
        audit.build_grouped_sources(
            seed=seed,
            benchmark=benchmark,
            result=result,
            raw_frame=raw,
            tolerance=tolerance,
        )
    )

    X_pc = (
        stage9a.transform_pc_features(
            stage9a.extract_pc_feature_frame(
                raw
            ),
            pc_prep,
        )
    )

    (
        _,
        _,
        z_9a,
        _,
    ) = stage9a.infer_expert(
        model=parent_model,
        identity_fallback=(
            parent_fallback
        ),
        X_pc=X_pc,
        z_d2=result[
            "z_d2"
        ],
        r_phys=sources[
            "r_phys"
        ],
        r_pc_base=sources[
            "r_proteocast"
        ],
        device=device,
    )

    z_d2 = np.asarray(
        result[
            "z_d2"
        ],
        dtype=np.float64,
    )

    r_phys = np.asarray(
        sources[
            "r_phys"
        ],
        dtype=np.float64,
    )

    X_orth = (
        transform_orthogonalized_components(
            raw=raw,
            z_d2=z_d2,
            r_phys=r_phys,
            prep=orth_prep,
        )
    )

    r_pc_comp = build_complementary_score(
        X_orth
    )

    z_comp = (
        z_d2
        + STRENGTH
        * np.tanh(
            r_phys
            + r_pc_comp
        )
    )

    return {
        "D2Deep": (
            z_d2
        ),
        "CurrentBio": np.asarray(
            result[
                "z_final"
            ],
            dtype=np.float64,
        ),
        "Stage43D9A": np.asarray(
            z_9a,
            dtype=np.float64,
        ),
        "ComplementaryPCBio": (
            z_comp
        ),
        "_raw": (
            raw
        ),
        "_sources": (
            sources
        ),
        "_X_orth": (
            X_orth
        ),
        "_r_pc_comp": (
            r_pc_comp
        ),
        "_qc": (
            qc
        ),
    }


def add_ensemble_metric(
    rows,
    *,
    audit,
    benchmark,
    scope,
    model,
    y,
    logits,
):
    stack = np.stack(
        [
            np.asarray(
                z,
                dtype=np.float64,
            )
            for z in logits
        ],
        axis=0,
    )

    z_bar = np.mean(
        stack,
        axis=0,
    )

    metrics = audit.safe_metrics(
        y,
        sigmoid(
            z_bar
        ),
    )

    rows.append({
        "benchmark": (
            benchmark
        ),
        "scope": (
            scope
        ),
        "model": (
            model
        ),
        "n": int(
            len(
                y
            )
        ),
        "seed_count": int(
            stack.shape[
                0
            ]
        ),
        "ensemble_protocol": (
            "mean_logit"
        ),
        **metrics,
    })

    return z_bar


def build_deltas(metric_df):
    comps = [
        (
            "ComplementaryPCBio_minus_D2Deep",
            "ComplementaryPCBio",
            "D2Deep",
        ),
        (
            "ComplementaryPCBio_minus_CurrentBio",
            "ComplementaryPCBio",
            "CurrentBio",
        ),
        (
            "ComplementaryPCBio_minus_Stage43D9A",
            "ComplementaryPCBio",
            "Stage43D9A",
        ),
        (
            "Stage43D9A_minus_D2Deep",
            "Stage43D9A",
            "D2Deep",
        ),
    ]

    rows = []

    for (
        benchmark,
        scope,
    ), sub in metric_df.groupby(
        [
            "benchmark",
            "scope",
        ],
        sort=False,
    ):
        lookup = {
            row[
                "model"
            ]: row
            for _, row
            in sub.iterrows()
        }

        for (
            name,
            left,
            right,
        ) in comps:
            row = {
                "benchmark": (
                    benchmark
                ),
                "scope": (
                    scope
                ),
                "comparison": (
                    name
                ),
            }

            for metric in CORE:
                row[
                    f"delta_{metric}"
                ] = float(
                    lookup[
                        left
                    ][
                        metric
                    ]
                    - lookup[
                        right
                    ][
                        metric
                    ]
                )

            rows.append(
                row
            )

    return pd.DataFrame(
        rows
    )


def residual_component_rows(
    *,
    seed,
    benchmark,
    scope,
    y,
    X_orth,
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    X_orth = np.asarray(
        X_orth,
        dtype=np.float64,
    )

    rows = []

    sign_y = (
        2.0
        * y
        - 1.0
    )

    for j, component in enumerate(
        PC_COMPONENTS
    ):
        q = X_orth[
            :,
            j
        ]

        auc = safe_auc(
            y,
            q,
        )

        utility = (
            sign_y
            * q
        )

        rows.append({
            "seed": int(
                seed
            ),
            "benchmark": (
                benchmark
            ),
            "scope": (
                scope
            ),
            "component": (
                component
            ),
            "oriented_residual_auc": float(
                auc
            ),
            "signed_utility_mean": float(
                np.mean(
                    utility
                )
            ),
            "helpful_fraction": float(
                np.mean(
                    utility > 0.0
                )
            ),
            "mean_positive": float(
                np.mean(
                    q[
                        y == 1
                    ]
                )
            ),
            "mean_negative": float(
                np.mean(
                    q[
                        y == 0
                    ]
                )
            ),
        })

    return rows


def make_full_internal_candidate(
    *,
    stage9a,
    mod43b,
    parent_model,
    parent_fallback,
    X_pc_complete,
    z_d2_complete,
    r_phys_complete,
    r_pc_complete,
    candidate_complete,
    local_val_mask,
    internal_global_indices,
    val_global_indices,
    z_current_val_all,
    device,
):
    """
    Build full 662 validation logits.

    Stage9A parent is reconstructed on all validation rows.
    Complementary candidate replaces only context-complete validation rows.
    Missing-context rows remain exactly Stage9A.
    """
    (
        _,
        z_parent_val,
        _,
    ) = stage9a.make_full_validation_logits(
        mod43b=mod43b,
        model=parent_model,
        identity_fallback=(
            parent_fallback
        ),
        X_pc=(
            X_pc_complete
        ),
        z_d2_complete=(
            z_d2_complete
        ),
        r_phys_complete=(
            r_phys_complete
        ),
        r_pc_base_complete=(
            r_pc_complete
        ),
        val_local_mask=(
            local_val_mask
        ),
        internal_global_indices=(
            internal_global_indices
        ),
        val_global_indices=(
            val_global_indices
        ),
        z_current_val_all=(
            z_current_val_all
        ),
        device=device,
    )

    z_candidate_val = np.asarray(
        z_parent_val,
        dtype=np.float64,
    ).copy()

    val_pos = {
        int(
            g
        ): i
        for i, g in enumerate(
            val_global_indices.tolist()
        )
    }

    for local_pos in np.where(
        local_val_mask
    )[0]:
        global_idx = int(
            internal_global_indices[
                local_pos
            ]
        )

        z_candidate_val[
            val_pos[
                global_idx
            ]
        ] = float(
            candidate_complete[
                local_pos
            ]
        )

    return (
        np.asarray(
            z_parent_val,
            dtype=np.float64,
        ),
        z_candidate_val,
    )


def main():
    args = parse_args()

    root = args.project_root.resolve()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 184)
    print(
        "STAGE 43D-11F — COMPLEMENTARITY-ORTHOGONALIZED PROTEOCAST AUDIT"
    )
    print("=" * 184)
    print("Neural training: NONE")
    print("External selection: NONE")
    print("Hyperparameter grid: NONE")
    print(f"Device: {device}")
    print(f"Protocol: {PROTOCOL}")
    print(f"Seeds: {args.model_seeds}")
    print(
        "Orthogonalizer: OLS(component ~ 1 + z_D2Deep + r_phys), INTERNAL TRAIN only"
    )

    stage9a = import_module(
        "stage9a",
        root
        / "scripts/02/43d9a_train_grouped_proteocast_representation_expert.py",
    )

    audit = import_module(
        "stage8a",
        root
        / "scripts/02/43d8a_audit_grouped_source_complementarity.py",
    )

    stage7c = import_module(
        "stage7c",
        root
        / "scripts/02/43d7c_train_physchem_only_signed_gate.py",
    )

    mod43b, _ = stage7c.import_stage43b(
        root
    )

    (
        reference,
        helper,
        _,
        _,
    ) = mod43b.import_references(
        root
    )

    reference.PROTOCOL = (
        PROTOCOL
    )

    training_pool = pd.read_csv(
        root
        / "data/processed/training/d2deep_training_pool_2200.csv"
    ).reset_index(
        drop=True
    )

    if len(
        training_pool
    ) != EXPECTED_TRAINING_ROWS:
        raise RuntimeError(
            "Training row mismatch."
        )

    d = np.load(
        root
        / "data/features/d2deep/d2deep_official_2200.npz",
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
        root
        / "data/processed/splits/d2deep_split_indices_seed42.npz",
        allow_pickle=False,
    )

    train_idx, val_idx = (
        mod43b.get_canonical_indices(
            splits
        )
    )

    if len(
        val_idx
    ) != EXPECTED_VAL_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_VAL_ROWS} canonical val rows, got {len(val_idx)}."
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

    local_train = np.isin(
        internal_global,
        train_idx,
    )

    local_val = np.isin(
        internal_global,
        val_idx,
    )

    y_internal_complete = (
        y_training[
            internal_global
        ]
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

    prosite = (
        reference.load_prositehunter_table(
            root
            / "data/raw/prositehunter/labeled_features_meiler2001new.csv"
        )
    )

    five_phys = (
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

    five_unseen = (
        five_df[
            "generalization_membership"
        ]
        .astype(str)
        .str.strip()
        .eq(
            "seen_protein_unseen_mutation"
        )
        .to_numpy(
            bool
        )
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

    X_drgn = (
        drgn[
            "X_external"
        ]
    )

    drgn_df = (
        drgn[
            "external_df"
        ]
    )

    drgn_phys = (
        drgn[
            "external_phys_raw"
        ]
    )

    y_drgn = pd.to_numeric(
        drgn_df[
            "binary_label"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    drgn_unseen = (
        helper.evaluation_scopes(
            drgn_df
        )[
            "mutation_unseen_1662"
        ]
    )

    if (
        len(
            drgn_df
        )
        != EXPECTED_DRGN_READY
        or int(
            drgn_unseen.sum()
        )
        != EXPECTED_DRGN_UNSEEN
    ):
        raise RuntimeError(
            "DRGN contract mismatch."
        )

    stage9a_root = (
        root
        / "outputs/final/stage43d9a_grouped_proteocast_representation_expert"
    )

    out_root = (
        root
        / "outputs/final/stage43d11f_complementarity_orthogonalized_pc"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    ensemble = {
        (
            "internal",
            "canonical_val_662",
        ): {
            "y": y_training[
                val_idx
            ].copy(),
            "logits": {
                m: []
                for m in MODELS
            },
        },
        (
            "five_gene",
            "unseen_mutation_461",
        ): {
            "y": y_five[
                five_unseen
            ].copy(),
            "logits": {
                m: []
                for m in MODELS
            },
        },
        (
            "drgn",
            "mutation_unseen_1662",
        ): {
            "y": y_drgn[
                drgn_unseen
            ].copy(),
            "logits": {
                m: []
                for m in MODELS
            },
        },
    }

    prep_rows = []
    component_rows = []

    print(
        "\n[1/5] FIVE-SEED INTERNAL ORTHOGONALIZATION + FROZEN AUDIT"
    )

    for seed in [
        int(
            x
        )
        for x in args.model_seeds
    ]:
        print(
            "\n"
            + "#" * 184
        )

        print(
            f"SEED {seed}"
        )

        print(
            "#" * 184
        )

        parent_dir = (
            stage9a_root
            / f"seed{seed}"
        )

        cfg = json.loads(
            (
                parent_dir
                / "selected_config.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        pc_prep = json.loads(
            (
                parent_dir
                / "proteocast_preprocessing.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        parent_fallback = bool(
            cfg[
                "identity_fallback"
            ]
        )

        parent_model = (
            stage9a.GroupedProteoCastResidualExpert(
                dropout=0.10
            )
            .to(
                device
            )
        )

        if not parent_fallback:
            state = torch.load(
                parent_dir
                / "selected_model.pt",
                map_location=device,
            )

            parent_model.load_state_dict(
                state
            )

            parent_model.eval()

        paths = reference.checkpoint_paths(
            root,
            seed,
        )

        internal_phys = (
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
                X_external=(
                    X_training[
                        complete_indices
                    ]
                ),
                external_df=(
                    internal_df
                ),
                external_phys_raw=(
                    internal_phys
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        raw_internal, _ = (
            mod43b.build_gate_raw_frame(
                internal_df,
                result_internal,
                plddt_mode=(
                    pc_prep[
                        "plddt_mode"
                    ]
                ),
            )
        )

        sources_internal, qc = (
            audit.build_grouped_sources(
                seed=seed,
                benchmark="internal",
                result=result_internal,
                raw_frame=(
                    raw_internal
                ),
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        orth_prep = (
            fit_orthogonalizer(
                raw_internal=(
                    raw_internal
                ),
                z_d2_internal=(
                    result_internal[
                        "z_d2"
                    ]
                ),
                r_phys_internal=(
                    sources_internal[
                        "r_phys"
                    ]
                ),
                y_internal=(
                    y_internal_complete
                ),
                train_mask=(
                    local_train
                ),
            )
        )

        for component in PC_COMPONENTS:
            prep_rows.append({
                "seed": (
                    seed
                ),
                "component": (
                    component
                ),
                **orth_prep[
                    component
                ],
            })

        arms_internal = (
            build_arms(
                stage9a=stage9a,
                audit=audit,
                mod43b=mod43b,
                parent_model=(
                    parent_model
                ),
                parent_fallback=(
                    parent_fallback
                ),
                pc_prep=(
                    pc_prep
                ),
                orth_prep=(
                    orth_prep
                ),
                seed=seed,
                benchmark="internal",
                df=internal_df,
                result=result_internal,
                device=device,
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        component_rows.extend(
            residual_component_rows(
                seed=seed,
                benchmark="internal",
                scope=(
                    "canonical_val_context_complete"
                ),
                y=(
                    y_internal_complete[
                        local_val
                    ]
                ),
                X_orth=(
                    arms_internal[
                        "_X_orth"
                    ][
                        local_val
                    ]
                ),
            )
        )

        (
            z_d2_val_all,
            z_current_val_all,
            y_val_all,
        ) = (
            mod43b.load_stored_validation(
                paths,
                val_idx,
                y_training,
            )
        )

        X_pc_internal = (
            stage9a.transform_pc_features(
                stage9a.extract_pc_feature_frame(
                    raw_internal
                ),
                pc_prep,
            )
        )

        (
            z_parent_val,
            z_candidate_val,
        ) = (
            make_full_internal_candidate(
                stage9a=stage9a,
                mod43b=mod43b,
                parent_model=(
                    parent_model
                ),
                parent_fallback=(
                    parent_fallback
                ),
                X_pc_complete=(
                    X_pc_internal
                ),
                z_d2_complete=(
                    result_internal[
                        "z_d2"
                    ]
                ),
                r_phys_complete=(
                    sources_internal[
                        "r_phys"
                    ]
                ),
                r_pc_complete=(
                    sources_internal[
                        "r_proteocast"
                    ]
                ),
                candidate_complete=(
                    arms_internal[
                        "ComplementaryPCBio"
                    ]
                ),
                local_val_mask=(
                    local_val
                ),
                internal_global_indices=(
                    internal_global
                ),
                val_global_indices=(
                    val_idx
                ),
                z_current_val_all=(
                    z_current_val_all
                ),
                device=device,
            )
        )

        key = (
            "internal",
            "canonical_val_662",
        )

        ensemble[
            key
        ][
            "logits"
        ][
            "D2Deep"
        ].append(
            np.asarray(
                z_d2_val_all,
                dtype=np.float64,
            )
        )

        ensemble[
            key
        ][
            "logits"
        ][
            "CurrentBio"
        ].append(
            np.asarray(
                z_current_val_all,
                dtype=np.float64,
            )
        )

        ensemble[
            key
        ][
            "logits"
        ][
            "Stage43D9A"
        ].append(
            np.asarray(
                z_parent_val,
                dtype=np.float64,
            )
        )

        ensemble[
            key
        ][
            "logits"
        ][
            "ComplementaryPCBio"
        ].append(
            np.asarray(
                z_candidate_val,
                dtype=np.float64,
            )
        )

        def run_external(
            *,
            benchmark,
            scope,
            X_external,
            external_df,
            external_phys_raw,
            y_external,
            mask,
        ):
            result = (
                reference.compute_frozen_pipeline(
                    seed=seed,
                    root=root,
                    training_pool=(
                        training_pool
                    ),
                    X_training=(
                        X_training
                    ),
                    y_training=(
                        y_training
                    ),
                    train_idx=(
                        train_idx
                    ),
                    val_idx=(
                        val_idx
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
                        args.batch_size
                    ),
                    tolerance=(
                        args.reconstruction_tolerance
                    ),
                )
            )

            arms = build_arms(
                stage9a=stage9a,
                audit=audit,
                mod43b=mod43b,
                parent_model=(
                    parent_model
                ),
                parent_fallback=(
                    parent_fallback
                ),
                pc_prep=(
                    pc_prep
                ),
                orth_prep=(
                    orth_prep
                ),
                seed=seed,
                benchmark=(
                    benchmark
                ),
                df=(
                    external_df
                ),
                result=(
                    result
                ),
                device=device,
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )

            key = (
                benchmark,
                scope,
            )

            for model_name in MODELS:
                ensemble[
                    key
                ][
                    "logits"
                ][
                    model_name
                ].append(
                    arms[
                        model_name
                    ][
                        mask
                    ]
                )

            component_rows.extend(
                residual_component_rows(
                    seed=seed,
                    benchmark=(
                        benchmark
                    ),
                    scope=(
                        scope
                    ),
                    y=np.asarray(
                        y_external,
                        dtype=np.int64,
                    )[
                        mask
                    ],
                    X_orth=(
                        arms[
                            "_X_orth"
                        ][
                            mask
                        ]
                    ),
                )
            )

        run_external(
            benchmark="five_gene",
            scope="unseen_mutation_461",
            X_external=(
                X_five
            ),
            external_df=(
                five_df
            ),
            external_phys_raw=(
                five_phys
            ),
            y_external=(
                y_five
            ),
            mask=(
                five_unseen
            ),
        )

        run_external(
            benchmark="drgn",
            scope="mutation_unseen_1662",
            X_external=(
                X_drgn
            ),
            external_df=(
                drgn_df
            ),
            external_phys_raw=(
                drgn_phys
            ),
            y_external=(
                y_drgn
            ),
            mask=(
                drgn_unseen
            ),
        )

        mean_r2 = np.mean(
            [
                orth_prep[
                    c
                ][
                    "explained_r2_train"
                ]
                for c in PC_COMPONENTS
            ]
        )

        signs = ", ".join(
            [
                f"{c}:{int(orth_prep[c]['orientation_sign']):+d}"
                for c in PC_COMPONENTS
            ]
        )

        print(
            "QC PASS | "
            f"source={qc['source_reconstruction_max_abs_error']:.2e} | "
            f"mean_shared_R2={mean_r2:.4f} | "
            f"residual_signs=[{signs}]"
        )

    print(
        "\n[2/5] SHARED-vs-COMPLEMENTARY COMPONENT AUDIT"
    )

    prep_df = pd.DataFrame(
        prep_rows
    )

    prep_summary = (
        prep_df
        .groupby(
            "component",
            as_index=False,
        )
        .agg(
            seed_count=(
                "seed",
                "nunique",
            ),
            explained_r2_train=(
                "explained_r2_train",
                "mean",
            ),
            beta_z_d2_mean=(
                "beta_z_d2",
                "mean",
            ),
            beta_r_phys_mean=(
                "beta_r_phys",
                "mean",
            ),
            residual_auc_train_raw=(
                "residual_auc_train_raw",
                "mean",
            ),
            positive_orientation_fraction=(
                "orientation_sign",
                lambda x: float(
                    np.mean(
                        np.asarray(
                            x,
                            dtype=np.float64,
                        )
                        > 0.0
                    )
                ),
            ),
            residual_auc_train_oriented=(
                "residual_auc_train_oriented",
                "mean",
            ),
        )
    )

    print(
        prep_summary.to_string(
            index=False
        )
    )

    print(
        "\n[3/5] COMPLEMENTARY COMPONENT TRANSFER"
    )

    component_df = pd.DataFrame(
        component_rows
    )

    component_summary = (
        component_df
        .groupby(
            [
                "benchmark",
                "scope",
                "component",
            ],
            as_index=False,
        )
        .agg(
            seed_count=(
                "seed",
                "nunique",
            ),
            oriented_residual_auc=(
                "oriented_residual_auc",
                "mean",
            ),
            signed_utility_mean=(
                "signed_utility_mean",
                "mean",
            ),
            helpful_fraction=(
                "helpful_fraction",
                "mean",
            ),
            mean_positive=(
                "mean_positive",
                "mean",
            ),
            mean_negative=(
                "mean_negative",
                "mean",
            ),
        )
    )

    print(
        "\nDRGN COMPLEMENTARY COMPONENTS"
    )

    print(
        component_summary[
            component_summary[
                "benchmark"
            ]
            == "drgn"
        ].sort_values(
            "oriented_residual_auc",
            ascending=False,
        ).to_string(
            index=False
        )
    )

    print(
        "\n[4/5] FAIR MEAN-LOGIT ENSEMBLE"
    )

    metric_rows = []

    for (
        benchmark,
        scope,
    ), payload in ensemble.items():
        for model_name in MODELS:
            add_ensemble_metric(
                metric_rows,
                audit=audit,
                benchmark=(
                    benchmark
                ),
                scope=(
                    scope
                ),
                model=(
                    model_name
                ),
                y=(
                    payload[
                        "y"
                    ]
                ),
                logits=(
                    payload[
                        "logits"
                    ][
                        model_name
                    ]
                ),
            )

    metric_df = pd.DataFrame(
        metric_rows
    )

    delta_df = build_deltas(
        metric_df
    )

    headline = delta_df[
        delta_df[
            "comparison"
        ]
        == "ComplementaryPCBio_minus_D2Deep"
    ][
        [
            "benchmark",
            "scope",
            "delta_roc_auc",
            "delta_pr_auc",
            "delta_f1",
            "delta_mcc",
        ]
    ]

    print(
        "\nCOMPLEMENTARY PC BIO vs D2Deep"
    )

    print(
        headline.to_string(
            index=False
        )
    )

    vs9a = delta_df[
        delta_df[
            "comparison"
        ]
        == "ComplementaryPCBio_minus_Stage43D9A"
    ][
        [
            "benchmark",
            "scope",
            "delta_roc_auc",
            "delta_pr_auc",
            "delta_f1",
            "delta_mcc",
        ]
    ]

    print(
        "\nCOMPLEMENTARY PC BIO vs Stage43D-9A"
    )

    print(
        vs9a.to_string(
            index=False
        )
    )

    print(
        "\n[5/5] SAVE + VERDICT"
    )

    prep_df.to_csv(
        out_root
        / "per_seed_orthogonalizer.csv",
        index=False,
    )

    prep_summary.to_csv(
        out_root
        / "shared_information_summary.csv",
        index=False,
    )

    component_summary.to_csv(
        out_root
        / "complementary_component_transfer.csv",
        index=False,
    )

    metric_df.to_csv(
        out_root
        / "ensemble_metrics.csv",
        index=False,
    )

    delta_df.to_csv(
        out_root
        / "ensemble_deltas.csv",
        index=False,
    )

    drgn_row = headline[
        headline[
            "benchmark"
        ]
        == "drgn"
    ].iloc[
        0
    ]

    internal_vs9a = vs9a[
        vs9a[
            "benchmark"
        ]
        == "internal"
    ].iloc[
        0
    ]

    five_vs9a = vs9a[
        vs9a[
            "benchmark"
        ]
        == "five_gene"
    ].iloc[
        0
    ]

    stage9a_drgn = delta_df[
        (
            delta_df[
                "benchmark"
            ]
            == "drgn"
        )
        & (
            delta_df[
                "comparison"
            ]
            == "Stage43D9A_minus_D2Deep"
        )
    ].iloc[
        0
    ]

    drgn_ranking_better_than_9a = bool(
        float(
            drgn_row[
                "delta_roc_auc"
            ]
        )
        > float(
            stage9a_drgn[
                "delta_roc_auc"
            ]
        )
        and float(
            drgn_row[
                "delta_pr_auc"
            ]
        )
        > float(
            stage9a_drgn[
                "delta_pr_auc"
            ]
        )
    )

    preserve = True

    for row in [
        internal_vs9a,
        five_vs9a,
    ]:
        for metric in CORE:
            preserve &= (
                float(
                    row[
                        f"delta_{metric}"
                    ]
                )
                >= 0.0
            )

    drgn_target = bool(
        float(
            drgn_row[
                "delta_roc_auc"
            ]
        )
        >= 0.0
        and float(
            drgn_row[
                "delta_pr_auc"
            ]
        )
        >= 0.0
        and float(
            drgn_row[
                "delta_f1"
            ]
        )
        > 0.0
        and float(
            drgn_row[
                "delta_mcc"
            ]
        )
        > 0.0
    )

    if (
        drgn_target
        and preserve
    ):
        verdict = (
            "COMPLEMENTARY_PROTEOCAST_STRONGLY_SUPPORTED"
        )

        next_stage = (
            "Stage43D-11G train a compact Complementary ProteoCast Expert "
            "on orthogonalized components with exact Stage43D-9A identity "
            "initialization and strict internal preservation."
        )

    elif drgn_ranking_better_than_9a:
        verdict = (
            "COMPLEMENTARITY_DIRECTION_SUPPORTED_BUT_NOT_FINAL"
        )

        next_stage = (
            "Use orthogonalized ProteoCast components as the representation "
            "basis for an internal-only residual expert; do not tune OLS or "
            "fusion weights on external labels."
        )

    else:
        verdict = (
            "D2_PHYS_ORTHOGONALIZATION_NOT_SUFFICIENT"
        )

        next_stage = (
            "Do not train a complementary expert yet. Audit whether each "
            "ProteoCast component's useful information is conditional on "
            "mutation class-independent structural/evolutionary regimes."
        )

    summary = {
        "stage": (
            "43D-11F"
        ),
        "experiment": (
            "Complementarity-Orthogonalized ProteoCast Audit"
        ),
        "neural_training": False,
        "external_selection": False,
        "hyperparameter_grid": False,
        "orthogonalization_fit": (
            "OLS(component ~ 1 + z_D2Deep + r_phys), internal canonical "
            "train context-complete rows only"
        ),
        "orientation_fit": (
            "internal canonical train labels only after orthogonalization"
        ),
        "full_internal_scope": (
            "canonical_val_662; missing-context rows fallback exactly to "
            "frozen Stage43D-9A"
        ),
        "verdict": (
            verdict
        ),
        "next_stage": (
            next_stage
        ),
        "hard_future_guardrail": {
            "drgn_vs_d2deep": (
                "AUROC>=0, AUPRC>=0, F1>0, MCC>0"
            ),
            "internal_vs_stage9a": (
                "all four core metrics cannot decrease"
            ),
            "five_gene_vs_stage9a": (
                "all four core metrics cannot decrease"
            ),
        },
        "external_labels_usage": (
            "evaluation only; no fitting or selection"
        ),
    }

    (
        out_root
        / "stage43d11f_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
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
