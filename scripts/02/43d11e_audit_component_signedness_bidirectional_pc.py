#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 43D-11E — Component Signedness & Internal-Oriented Bidirectional ProteoCast Audit

NO NEURAL TRAINING.
NO EXTERNAL SELECTION.
NO HYPERPARAMETER GRID.

Motivation
----------
Stage43D-11D showed:
    - ProteoCast residual has a positive train background offset.
    - simple train-mean centering reduces the offset but worsens DRGN ranking
      and hurts Five-Gene.
Therefore the main issue is not a single global mean shift.

This stage tests a more fundamental representation hypothesis:
    the four frozen ProteoCast residual components may not all have the same
    predictive direction.

Components
----------
    r_evo
    r_struct
    delta_core
    delta_semantic

Internal-only orientation
-------------------------
For each seed and component, using INTERNAL CANONICAL TRAIN context-complete
rows only:

    mu_k = mean_train(c_k)
    sd_k = std_train(c_k)

    q_k = (c_k - mu_k) / sd_k

    auc_k = AUROC(q_k, y_train)

    sign_k = +1 if auc_k >= 0.5 else -1

Then:
    q_k_signed = sign_k * q_k

No external labels are used to determine mu/sd/sign.

Bidirectional ProteoCast score
------------------------------
Equal-weight, no tuned coefficients:

    r_pc_bidir =
        mean(
            q_evo_signed,
            q_struct_signed,
            q_core_signed,
            q_semantic_signed
        )

Diagnostic Bio arm:

    z_bidir =
        z_D2Deep
        + 0.2 * tanh(
            r_phys
            + r_pc_bidir
        )

This is intentionally simple. If it helps all development settings, the next
stage should retrain the ProteoCast expert coherently using bidirectional
component representations. This audit arm itself is NOT the final model.

Outputs
-------
- per_seed_component_orientation.csv
- component_direction_consistency.csv
- component_external_signedness.csv
- ensemble_metrics.csv
- ensemble_deltas.csv
- stage43d11e_summary.json

Run
---
cd D:\\1\\D2Deep-PLUS\\pythonProject
python .\\scripts\\02\\43d11e_audit_component_signedness_bidirectional_pc.py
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
SEEDS = [42, 43, 44, 45, 46]
STRENGTH = 0.2

EXPECTED_TRAINING_ROWS = 6608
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
    "BidirectionalPCBio",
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


def safe_auc(y, score):
    y = np.asarray(
        y,
        dtype=np.int64,
    )
    score = np.asarray(
        score,
        dtype=np.float64,
    )

    if len(np.unique(y)) < 2:
        return np.nan

    if np.std(score) < 1e-12:
        return 0.5

    if roc_auc_score is not None:
        return float(
            roc_auc_score(
                y,
                score,
            )
        )

    ranks = pd.Series(
        score
    ).rank(
        method="average"
    ).to_numpy(
        np.float64
    )

    pos = (
        y == 1
    )

    n_pos = int(
        np.sum(pos)
    )

    n_neg = int(
        np.sum(~pos)
    )

    return float(
        (
            np.sum(
                ranks[pos]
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
            f"Missing column {name}. "
            f"Available columns={list(df.columns)}"
        )

    x = pd.to_numeric(
        df[name],
        errors="raise",
    ).to_numpy(
        np.float64
    )

    if not np.all(
        np.isfinite(x)
    ):
        raise RuntimeError(
            f"Non-finite values in {name}"
        )

    return x


def fit_component_orientation(
    raw_internal,
    y_internal,
    train_mask,
):
    y_internal = np.asarray(
        y_internal,
        dtype=np.int64,
    )
    train_mask = np.asarray(
        train_mask,
        dtype=bool,
    )

    prep = {}

    for component in PC_COMPONENTS:
        x = numcol(
            raw_internal,
            component,
        )

        xt = x[
            train_mask
        ]

        yt = y_internal[
            train_mask
        ]

        mu = float(
            np.mean(
                xt
            )
        )

        sd = float(
            np.std(
                xt,
                ddof=0,
            )
        )

        if sd < 1e-8:
            sd = 1.0

        q = (
            xt - mu
        ) / sd

        auc = safe_auc(
            yt,
            q,
        )

        sign = (
            1.0
            if auc >= 0.5
            else -1.0
        )

        prep[
            component
        ] = {
            "mean": mu,
            "std": sd,
            "train_auc_raw_standardized": float(
                auc
            ),
            "orientation_sign": float(
                sign
            ),
            "oriented_train_auc": float(
                auc
                if sign > 0
                else 1.0 - auc
            ),
        }

    return prep


def transform_components(
    raw,
    prep,
):
    cols = []

    for component in PC_COMPONENTS:
        x = numcol(
            raw,
            component,
        )

        mu = float(
            prep[
                component
            ][
                "mean"
            ]
        )

        sd = float(
            prep[
                component
            ][
                "std"
            ]
        )

        sign = float(
            prep[
                component
            ][
                "orientation_sign"
            ]
        )

        q = (
            x - mu
        ) / sd

        q = (
            sign
            * q
        )

        cols.append(
            q
        )

    X = np.stack(
        cols,
        axis=1,
    )

    return X


def build_bidirectional_pc(
    X_signed,
):
    X_signed = np.asarray(
        X_signed,
        dtype=np.float64,
    )

    return np.mean(
        X_signed,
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
    orientation_prep,
    seed,
    benchmark,
    df,
    result,
    device,
    tolerance,
):
    raw, _ = mod43b.build_gate_raw_frame(
        df,
        result,
        plddt_mode=(
            pc_prep[
                "plddt_mode"
            ]
        ),
    )

    sources, qc = audit.build_grouped_sources(
        seed=seed,
        benchmark=benchmark,
        result=result,
        raw_frame=raw,
        tolerance=tolerance,
    )

    X_pc = stage9a.transform_pc_features(
        stage9a.extract_pc_feature_frame(
            raw
        ),
        pc_prep,
    )

    (
        _,
        _,
        z_9a,
        _,
    ) = stage9a.infer_expert(
        model=parent_model,
        identity_fallback=parent_fallback,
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

    X_signed = transform_components(
        raw,
        orientation_prep,
    )

    r_pc_bidir = build_bidirectional_pc(
        X_signed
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

    z_bidir = (
        z_d2
        + STRENGTH
        * np.tanh(
            r_phys
            + r_pc_bidir
        )
    )

    return {
        "D2Deep": z_d2,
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
        "BidirectionalPCBio": (
            z_bidir
        ),
        "_raw": raw,
        "_signed_components": (
            X_signed
        ),
        "_r_pc_bidir": (
            r_pc_bidir
        ),
        "_qc": qc,
    }


def component_signedness_rows(
    *,
    seed,
    benchmark,
    scope,
    y,
    raw,
    orientation_prep,
    mask,
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    mask = np.asarray(
        mask,
        dtype=bool,
    )

    yy = y[
        mask
    ]

    X_signed = transform_components(
        raw,
        orientation_prep,
    )[
        mask
    ]

    rows = []

    for j, component in enumerate(
        PC_COMPONENTS
    ):
        q = X_signed[
            :,
            j
        ]

        auc = safe_auc(
            yy,
            q,
        )

        utility = (
            (
                2.0 * yy
                - 1.0
            )
            * q
        )

        rows.append({
            "seed": int(
                seed
            ),
            "benchmark": benchmark,
            "scope": scope,
            "component": component,
            "train_orientation_sign": float(
                orientation_prep[
                    component
                ][
                    "orientation_sign"
                ]
            ),
            "oriented_component_auc": float(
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
            "harmful_fraction": float(
                np.mean(
                    utility < 0.0
                )
            ),
            "mean_positive": float(
                np.mean(
                    q[
                        yy == 1
                    ]
                )
            ),
            "mean_negative": float(
                np.mean(
                    q[
                        yy == 0
                    ]
                )
            ),
        })

    return rows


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

    m = audit.safe_metrics(
        y,
        sigmoid(
            z_bar
        ),
    )

    rows.append({
        "benchmark": benchmark,
        "scope": scope,
        "model": model,
        "n": int(
            len(
                y
            )
        ),
        "seed_count": int(
            stack.shape[0]
        ),
        "ensemble_protocol": (
            "mean_logit"
        ),
        **m,
    })

    return z_bar


def build_deltas(metric_df):
    comparisons = [
        (
            "BidirectionalPCBio_minus_D2Deep",
            "BidirectionalPCBio",
            "D2Deep",
        ),
        (
            "BidirectionalPCBio_minus_CurrentBio",
            "BidirectionalPCBio",
            "CurrentBio",
        ),
        (
            "BidirectionalPCBio_minus_Stage43D9A",
            "BidirectionalPCBio",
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
            for _, row in sub.iterrows()
        }

        for (
            comparison,
            left,
            right,
        ) in comparisons:
            row = {
                "benchmark": benchmark,
                "scope": scope,
                "comparison": comparison,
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


def main():
    args = parse_args()

    root = args.project_root.resolve()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 180)
    print(
        "STAGE 43D-11E — COMPONENT SIGNEDNESS & INTERNAL-ORIENTED BIDIRECTIONAL PROTEOCAST AUDIT"
    )
    print("=" * 180)
    print("Neural training: NONE")
    print("External selection: NONE")
    print("Hyperparameter grid: NONE")
    print(f"Device: {device}")
    print(f"Protocol: {PROTOCOL}")
    print(f"Seeds: {args.model_seeds}")
    print(
        "Orientation fit: INTERNAL canonical train only"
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

    X_drgn = drgn[
        "X_external"
    ]

    drgn_df = drgn[
        "external_df"
    ]

    drgn_phys = drgn[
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
        / "outputs/final/stage43d11e_component_signedness_bidirectional_pc"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    ensemble = {
        (
            "internal",
            "canonical_val_context_complete",
        ): {
            "y": y_internal_complete[
                local_val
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

    orientation_rows = []
    component_rows = []

    print(
        "\n[1/5] FIVE-SEED INTERNAL ORIENTATION FIT + FROZEN AUDIT"
    )

    for seed in [
        int(
            x
        )
        for x in args.model_seeds
    ]:
        print(
            "\n"
            + "#" * 180
        )

        print(
            f"SEED {seed}"
        )

        print(
            "#" * 180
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

        orientation_prep = (
            fit_component_orientation(
                raw_internal,
                y_internal_complete,
                local_train,
            )
        )

        for component in PC_COMPONENTS:
            row = {
                "seed": seed,
                "component": component,
                **orientation_prep[
                    component
                ],
            }

            orientation_rows.append(
                row
            )

        arms_internal = build_arms(
            stage9a=stage9a,
            audit=audit,
            mod43b=mod43b,
            parent_model=parent_model,
            parent_fallback=parent_fallback,
            pc_prep=pc_prep,
            orientation_prep=(
                orientation_prep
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

        key = (
            "internal",
            "canonical_val_context_complete",
        )

        for model_name in MODELS:
            ensemble[
                key
            ][
                "logits"
            ][
                model_name
            ].append(
                arms_internal[
                    model_name
                ][
                    local_val
                ]
            )

        component_rows.extend(
            component_signedness_rows(
                seed=seed,
                benchmark="internal",
                scope=(
                    "canonical_val_context_complete"
                ),
                y=y_internal_complete,
                raw=(
                    arms_internal[
                        "_raw"
                    ]
                ),
                orientation_prep=(
                    orientation_prep
                ),
                mask=local_val,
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
                    training_pool=training_pool,
                    X_training=X_training,
                    y_training=y_training,
                    train_idx=train_idx,
                    val_idx=val_idx,
                    X_external=X_external,
                    external_df=external_df,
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
                parent_model=parent_model,
                parent_fallback=(
                    parent_fallback
                ),
                pc_prep=pc_prep,
                orientation_prep=(
                    orientation_prep
                ),
                seed=seed,
                benchmark=benchmark,
                df=external_df,
                result=result,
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
                component_signedness_rows(
                    seed=seed,
                    benchmark=benchmark,
                    scope=scope,
                    y=y_external,
                    raw=arms[
                        "_raw"
                    ],
                    orientation_prep=(
                        orientation_prep
                    ),
                    mask=mask,
                )
            )

        run_external(
            benchmark="five_gene",
            scope="unseen_mutation_461",
            X_external=X_five,
            external_df=five_df,
            external_phys_raw=(
                five_phys
            ),
            y_external=y_five,
            mask=five_unseen,
        )

        run_external(
            benchmark="drgn",
            scope="mutation_unseen_1662",
            X_external=X_drgn,
            external_df=drgn_df,
            external_phys_raw=(
                drgn_phys
            ),
            y_external=y_drgn,
            mask=drgn_unseen,
        )

        qc = arms_internal[
            "_qc"
        ]

        signs = ", ".join(
            [
                f"{c}:{int(orientation_prep[c]['orientation_sign']):+d}"
                for c in PC_COMPONENTS
            ]
        )

        print(
            "QC PASS | "
            f"source={qc['source_reconstruction_max_abs_error']:.2e} | "
            f"signs=[{signs}]"
        )

    print(
        "\n[2/5] COMPONENT DIRECTION CONSISTENCY"
    )

    orientation_df = pd.DataFrame(
        orientation_rows
    )

    consistency_df = (
        orientation_df
        .groupby(
            "component",
            as_index=False,
        )
        .agg(
            seed_count=(
                "seed",
                "nunique",
            ),
            positive_sign_fraction=(
                "orientation_sign",
                lambda x: float(
                    np.mean(
                        np.asarray(
                            x,
                            dtype=np.float64,
                        )
                        > 0
                    )
                ),
            ),
            mean_train_auc_raw=(
                "train_auc_raw_standardized",
                "mean",
            ),
            mean_oriented_train_auc=(
                "oriented_train_auc",
                "mean",
            ),
        )
    )

    print(
        consistency_df.to_string(
            index=False
        )
    )

    print(
        "\n[3/5] EXTERNAL COMPONENT SIGNEDNESS"
    )

    component_df = pd.DataFrame(
        component_rows
    )

    component_aggregate = (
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
            oriented_component_auc=(
                "oriented_component_auc",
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
            harmful_fraction=(
                "harmful_fraction",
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
        "\nDRGN COMPONENT SIGNEDNESS"
    )

    print(
        component_aggregate[
            component_aggregate[
                "benchmark"
            ]
            == "drgn"
        ].sort_values(
            "oriented_component_auc",
            ascending=False,
        ).to_string(
            index=False
        )
    )

    print(
        "\n[4/5] FAIR MEAN-LOGIT BIDIRECTIONAL PC"
    )

    metric_rows = []
    fair_logits = {}

    for (
        benchmark,
        scope,
    ), payload in ensemble.items():
        fair_logits[
            (
                benchmark,
                scope,
            )
        ] = {}

        for model_name in MODELS:
            fair_logits[
                (
                    benchmark,
                    scope,
                )
            ][
                model_name
            ] = (
                add_ensemble_metric(
                    metric_rows,
                    audit=audit,
                    benchmark=benchmark,
                    scope=scope,
                    model=model_name,
                    y=payload[
                        "y"
                    ],
                    logits=payload[
                        "logits"
                    ][
                        model_name
                    ],
                )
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
        == "BidirectionalPCBio_minus_D2Deep"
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
        "\nBIDIRECTIONAL PC BIO vs D2Deep"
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
        == "BidirectionalPCBio_minus_Stage43D9A"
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
        "\nBIDIRECTIONAL PC BIO vs Stage43D-9A"
    )

    print(
        vs9a.to_string(
            index=False
        )
    )

    print(
        "\n[5/5] SAVE + VERDICT"
    )

    orientation_df.to_csv(
        out_root
        / "per_seed_component_orientation.csv",
        index=False,
    )

    consistency_df.to_csv(
        out_root
        / "component_direction_consistency.csv",
        index=False,
    )

    component_aggregate.to_csv(
        out_root
        / "component_external_signedness.csv",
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

    drgn = headline[
        headline[
            "benchmark"
        ]
        == "drgn"
    ].iloc[
        0
    ]

    internal = vs9a[
        vs9a[
            "benchmark"
        ]
        == "internal"
    ].iloc[
        0
    ]

    five = vs9a[
        vs9a[
            "benchmark"
        ]
        == "five_gene"
    ].iloc[
        0
    ]

    drgn_target = bool(
        float(
            drgn[
                "delta_roc_auc"
            ]
        )
        >= 0.0
        and float(
            drgn[
                "delta_pr_auc"
            ]
        )
        >= 0.0
        and float(
            drgn[
                "delta_f1"
            ]
        )
        > 0.0
        and float(
            drgn[
                "delta_mcc"
            ]
        )
        > 0.0
    )

    preserve = True

    for row in [
        internal,
        five,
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

    stable_orientation = bool(
        np.all(
            consistency_df[
                "positive_sign_fraction"
            ].isin(
                [
                    0.0,
                    1.0,
                ]
            )
        )
    )

    if (
        drgn_target
        and preserve
        and stable_orientation
    ):
        verdict = (
            "BIDIRECTIONAL_PROTEOCAST_STRONGLY_SUPPORTED"
        )

        next_stage = (
            "Stage43D-11F retrain ProteoCast expert on internally oriented "
            "bidirectional components"
        )

    elif stable_orientation:
        verdict = (
            "COMPONENT_DIRECTION_IS_STABLE_BUT_SIMPLE_EQUAL_FUSION_NOT_FINAL"
        )

        next_stage = (
            "Use the stable internal component directions as frozen semantics; "
            "train a compact internal-only bidirectional ProteoCast expert with "
            "strict Stage43D-9A preservation."
        )

    else:
        verdict = (
            "COMPONENT_DIRECTION_NOT_STABLE"
        )

        next_stage = (
            "Do not hard-code component signs; learn a constrained "
            "bidirectional mapping using internal-only cross-validation."
        )

    summary = {
        "stage": "43D-11E",
        "experiment": (
            "Component Signedness & Internal-Oriented Bidirectional ProteoCast Audit"
        ),
        "neural_training": False,
        "external_selection": False,
        "hyperparameter_grid": False,
        "orientation_fit": (
            "internal canonical train context-complete rows only"
        ),
        "components": (
            PC_COMPONENTS
        ),
        "orientation_consistency": (
            consistency_df.to_dict(
                orient="records"
            )
        ),
        "verdict": verdict,
        "next_stage": next_stage,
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
        / "stage43d11e_summary.json"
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
