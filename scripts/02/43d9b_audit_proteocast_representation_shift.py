#!/usr/bin/env python3
# -*- coding: utf-8 -*-

r"""
Stage 43D-9B — ProteoCast Representation Shift Attribution Audit

NO TRAINING.
NO CONFIG SELECTION.
NO HYPERPARAMETER TUNING.

Purpose
-------
Stage43D-9A1 showed:

    Internal: Expert > CurrentBio
    Five-Gene: Expert > CurrentBio
    DRGN: Expert < CurrentBio on AUROC/AUPRC

The goal is to diagnose whether this comes from a specific learned ProteoCast
sub-representation.

The already-trained Stage43D-9A expert uses 8 standardized ProteoCast features:

Evolution:
    [0:4]
    r_evo
    gemme_variant_score
    gemme_segment_mean
    local_confidence

Structure:
    [4:6]
    r_struct
    plddt_01

Core/Semantic:
    [6:8]
    delta_core
    delta_semantic

No-training group occlusion
---------------------------
Each group is independently set to ZERO in standardized feature space.

Because preprocessing is fit on INTERNAL TRAIN only:

    standardized value 0 == internal-train mean

Thus this is a clean "remove learned group-specific deviation" audit without
changing the frozen base ProteoCast source itself.

Arms:
    CurrentBio
    FullExpert
    ExpertNoEvolution
    ExpertNoStructure
    ExpertNoCoreSemantic

Important:
    r_pc_base remains untouched in every expert arm.

Only the learned nonlinear residual delta_pc is deprived of one group.

Primary diagnostic comparison:
    OccludedExpert - FullExpert

If removing a group improves both DRGN AUROC and AUPRC while not helping
Internal/Five-Gene similarly, that group is implicated in cross-domain
representation shift.

Distribution shift audit
------------------------
For each standardized input feature/group:
    abs standardized mean
    standardized std
    group mean absolute standardized value

Scopes:
    Internal canonical validation context-complete
    Five-Gene mutation-unseen
    DRGN mutation-unseen

Run
---
cd D:\1\D2Deep-PLUS\pythonProject

python .\scripts\02\43d9b_audit_proteocast_representation_shift.py

Outputs
-------
outputs/final/stage43d9b_proteocast_representation_shift/
    per_seed_metrics.csv
    aggregate_deltas_vs_full_expert.csv
    feature_shift.csv
    expert_margin_effect.csv
    group_diagnosis.csv
    stage43d9b_summary.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


SEEDS = [42, 43, 44, 45, 46]
SPLIT_SEED = 42
PROTOCOL = "canonical_grouped"

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662

GROUPS = {
    "Evolution": list(range(0, 4)),
    "Structure": list(range(4, 6)),
    "CoreSemantic": list(range(6, 8)),
}

ARMS = [
    "CurrentBio",
    "FullExpert",
    "ExpertNoEvolution",
    "ExpertNoStructure",
    "ExpertNoCoreSemantic",
]

CORE_METRICS = [
    "roc_auc",
    "pr_auc",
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


def import_module_from_path(name: str, path: Path):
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


def occlude_group(
    X: np.ndarray,
    indices: list[int],
) -> np.ndarray:
    out = np.asarray(
        X,
        dtype=np.float32,
    ).copy()

    out[:, indices] = 0.0

    return out


def add_metric_row(
    rows: list,
    *,
    audit,
    seed: int,
    benchmark: str,
    scope: str,
    arm: str,
    y: np.ndarray,
    p: np.ndarray,
):
    m = audit.safe_metrics(
        y,
        p,
    )

    rows.append({
        "seed": int(seed),
        "benchmark": benchmark,
        "scope": scope,
        "arm": arm,
        "n": int(len(y)),
        **m,
    })


def add_feature_shift_rows(
    rows: list,
    *,
    seed: int,
    benchmark: str,
    scope: str,
    X: np.ndarray,
    feature_names: list[str],
):
    X = np.asarray(
        X,
        dtype=np.float64,
    )

    for j, name in enumerate(
        feature_names
    ):
        col = X[:, j]

        rows.append({
            "seed": int(seed),
            "benchmark": benchmark,
            "scope": scope,
            "level": "feature",
            "name": name,
            "standardized_mean": float(
                np.mean(col)
            ),
            "abs_standardized_mean": float(
                abs(
                    np.mean(col)
                )
            ),
            "standardized_std": float(
                np.std(
                    col,
                    ddof=1,
                )
            ),
            "mean_abs_standardized_value": float(
                np.mean(
                    np.abs(col)
                )
            ),
        })

    for group_name, indices in GROUPS.items():
        sub = X[:, indices]

        per_row_norm = np.sqrt(
            np.mean(
                sub ** 2,
                axis=1,
            )
        )

        rows.append({
            "seed": int(seed),
            "benchmark": benchmark,
            "scope": scope,
            "level": "group",
            "name": group_name,
            "standardized_mean": float(
                np.mean(sub)
            ),
            "abs_standardized_mean": float(
                abs(
                    np.mean(sub)
                )
            ),
            "standardized_std": float(
                np.std(
                    sub,
                    ddof=1,
                )
            ),
            "mean_abs_standardized_value": float(
                np.mean(
                    per_row_norm
                )
            ),
        })


def add_margin_effect_row(
    rows: list,
    *,
    seed: int,
    benchmark: str,
    scope: str,
    y: np.ndarray,
    z_current: np.ndarray,
    z_expert: np.ndarray,
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    z_current = np.asarray(
        z_current,
        dtype=np.float64,
    )

    z_expert = np.asarray(
        z_expert,
        dtype=np.float64,
    )

    effect = (
        z_expert
        - z_current
    )

    true_margin_effect = (
        (
            2.0 * y
            - 1.0
        )
        * effect
    )

    rows.append({
        "seed": int(seed),
        "benchmark": benchmark,
        "scope": scope,
        "n": int(len(y)),
        "logit_effect_mean": float(
            np.mean(effect)
        ),
        "logit_effect_abs_mean": float(
            np.mean(
                np.abs(effect)
            )
        ),
        "true_margin_effect_mean": float(
            np.mean(
                true_margin_effect
            )
        ),
        "frac_true_margin_harmful": float(
            np.mean(
                true_margin_effect
                < 0.0
            )
        ),
        "frac_true_margin_helpful": float(
            np.mean(
                true_margin_effect
                > 0.0
            )
        ),
    })


def infer_arms(
    *,
    stage9a,
    model,
    identity_fallback: bool,
    X_pc: np.ndarray,
    z_d2: np.ndarray,
    r_phys: np.ndarray,
    r_pc_base: np.ndarray,
    z_current: np.ndarray,
    device,
):
    outputs = {
        "CurrentBio": (
            np.asarray(
                z_current,
                dtype=np.float64,
            ),
            stage9a.mod_sigmoid
            if hasattr(stage9a, "mod_sigmoid")
            else None,
        )
    }

    arm_logits = {
        "CurrentBio": np.asarray(
            z_current,
            dtype=np.float64,
        ),
    }

    (
        _,
        _,
        z_full,
        _,
    ) = stage9a.infer_expert(
        model=model,
        identity_fallback=identity_fallback,
        X_pc=X_pc,
        z_d2=z_d2,
        r_phys=r_phys,
        r_pc_base=r_pc_base,
        device=device,
    )

    arm_logits[
        "FullExpert"
    ] = z_full

    for group_name, indices in GROUPS.items():
        X_occ = occlude_group(
            X_pc,
            indices,
        )

        (
            _,
            _,
            z_occ,
            _,
        ) = stage9a.infer_expert(
            model=model,
            identity_fallback=(
                identity_fallback
            ),
            X_pc=X_occ,
            z_d2=z_d2,
            r_phys=r_phys,
            r_pc_base=r_pc_base,
            device=device,
        )

        arm_logits[
            f"ExpertNo{group_name}"
        ] = z_occ

    return arm_logits


def aggregate_deltas_vs_full(
    metric_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    comparisons = [
        (
            "CurrentBio_minus_FullExpert",
            "CurrentBio",
        ),
        (
            "ExpertNoEvolution_minus_FullExpert",
            "ExpertNoEvolution",
        ),
        (
            "ExpertNoStructure_minus_FullExpert",
            "ExpertNoStructure",
        ),
        (
            "ExpertNoCoreSemantic_minus_FullExpert",
            "ExpertNoCoreSemantic",
        ),
    ]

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
            row["arm"]: row
            for _, row
            in sub.iterrows()
        }

        full = lookup[
            "FullExpert"
        ]

        for comparison, arm in comparisons:
            left = lookup[arm]

            rows.append({
                "seed": int(seed),
                "benchmark": benchmark,
                "scope": scope,
                "comparison": comparison,
                "delta_roc_auc": float(
                    left["roc_auc"]
                    - full["roc_auc"]
                ),
                "delta_pr_auc": float(
                    left["pr_auc"]
                    - full["pr_auc"]
                ),
                "delta_f1": float(
                    left["f1"]
                    - full["f1"]
                ),
                "delta_mcc": float(
                    left["mcc"]
                    - full["mcc"]
                ),
            })

    paired = pd.DataFrame(
        rows
    )

    aggregate = (
        paired
        .groupby(
            [
                "benchmark",
                "scope",
                "comparison",
            ],
            as_index=False,
        )
        .agg(
            seed_count=(
                "seed",
                "nunique",
            ),
            delta_roc_auc_mean=(
                "delta_roc_auc",
                "mean",
            ),
            delta_pr_auc_mean=(
                "delta_pr_auc",
                "mean",
            ),
            delta_f1_mean=(
                "delta_f1",
                "mean",
            ),
            delta_mcc_mean=(
                "delta_mcc",
                "mean",
            ),
        )
    )

    return (
        paired,
        aggregate,
    )


def main():
    args = parse_args()

    root = args.project_root.resolve()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 176)
    print(
        "STAGE 43D-9B — PROTEOCAST REPRESENTATION SHIFT ATTRIBUTION AUDIT"
    )
    print("=" * 176)
    print("Training: NONE")
    print("Selection: NONE")
    print(f"Device: {device}")
    print(f"Protocol: {PROTOCOL}")
    print(f"Seeds: {args.model_seeds}")

    stage9a_path = (
        root
        / "scripts"
        / "02"
        / "43d9a_train_grouped_proteocast_representation_expert.py"
    )

    stage8a_path = (
        root
        / "scripts"
        / "02"
        / "43d8a_audit_grouped_source_complementarity.py"
    )

    stage7c_path = (
        root
        / "scripts"
        / "02"
        / "43d7c_train_physchem_only_signed_gate.py"
    )

    stage9a = import_module_from_path(
        "stage9a_parent",
        stage9a_path,
    )

    audit = import_module_from_path(
        "stage8a_parent",
        stage8a_path,
    )

    stage7c = import_module_from_path(
        "stage7c_parent",
        stage7c_path,
    )

    mod43b, _ = (
        stage7c.import_stage43b(
            root
        )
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
        / "data/processed/training"
        / "d2deep_training_pool_2200.csv"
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
        / "data/features/d2deep"
        / "d2deep_official_2200.npz",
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
        / "data/processed/splits"
        / f"d2deep_split_indices_seed{SPLIT_SEED}.npz",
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

    if (
        len(five_df)
        != EXPECTED_FIVE
        or int(
            five_unseen.sum()
        )
        != EXPECTED_FIVE_UNSEEN
    ):
        raise RuntimeError(
            "Five-Gene contract mismatch."
        )

    prosite = (
        reference.load_prositehunter_table(
            root
            / "data/raw/prositehunter"
            / "labeled_features_meiler2001new.csv"
        )
    )

    five_phys_raw = (
        reference.build_physchem_raw(
            five_df,
            prosite,
        )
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

    drgn_scopes = (
        helper.evaluation_scopes(
            drgn_df
        )
    )

    drgn_unseen = (
        drgn_scopes[
            "mutation_unseen_1662"
        ]
    )

    if (
        len(drgn_df)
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
        / "outputs/final"
        / "stage43d9a_grouped_proteocast_representation_expert"
    )

    out_root = (
        root
        / "outputs/final"
        / "stage43d9b_proteocast_representation_shift"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    metric_rows = []
    shift_rows = []
    margin_rows = []

    print(
        "\n[1/4] FIVE-SEED GROUP OCCLUSION"
    )

    for seed in [
        int(x)
        for x in args.model_seeds
    ]:
        print(
            "\n"
            + "#" * 176
        )
        print(
            f"SEED {seed}"
        )
        print(
            "#" * 176
        )

        seed_dir = (
            stage9a_root
            / f"seed{seed}"
        )

        config = json.loads(
            (
                seed_dir
                / "selected_config.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        pc_prep = json.loads(
            (
                seed_dir
                / "proteocast_preprocessing.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        identity_fallback = bool(
            config[
                "identity_fallback"
            ]
        )

        model = (
            stage9a.GroupedProteoCastResidualExpert(
                dropout=0.10
            )
            .to(device)
        )

        if not identity_fallback:
            state = torch.load(
                seed_dir
                / "selected_model.pt",
                map_location=device,
            )

            model.load_state_dict(
                state
            )

            model.eval()

        reference.PROTOCOL = (
            PROTOCOL
        )

        # --------------------------------------------------------------
        # INTERNAL CONTEXT-COMPLETE VAL
        # --------------------------------------------------------------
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
                X_external=(
                    X_training[
                        complete_indices
                    ]
                ),
                external_df=internal_df,
                external_phys_raw=(
                    internal_phys_raw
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

        (
            raw_internal,
            _,
        ) = mod43b.build_gate_raw_frame(
            internal_df,
            result_internal,
            plddt_mode=(
                pc_prep[
                    "plddt_mode"
                ]
            ),
        )

        (
            sources_internal,
            qc,
        ) = audit.build_grouped_sources(
            seed=seed,
            benchmark="internal",
            result=result_internal,
            raw_frame=raw_internal,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        pc_frame_internal = (
            stage9a.extract_pc_feature_frame(
                raw_internal
            )
        )

        X_pc_internal = (
            stage9a.transform_pc_features(
                pc_frame_internal,
                pc_prep,
            )
        )

        val_local_mask = np.isin(
            internal_global,
            val_idx,
        )

        y_internal = (
            y_training[
                internal_global
            ][
                val_local_mask
            ]
        )

        z_current_internal = (
            np.asarray(
                result_internal[
                    "z_final"
                ],
                dtype=np.float64,
            )[
                val_local_mask
            ]
        )

        arms_internal = infer_arms(
            stage9a=stage9a,
            model=model,
            identity_fallback=(
                identity_fallback
            ),
            X_pc=X_pc_internal[
                val_local_mask
            ],
            z_d2=np.asarray(
                result_internal[
                    "z_d2"
                ],
                dtype=np.float64,
            )[
                val_local_mask
            ],
            r_phys=sources_internal[
                "r_phys"
            ][
                val_local_mask
            ],
            r_pc_base=sources_internal[
                "r_proteocast"
            ][
                val_local_mask
            ],
            z_current=(
                z_current_internal
            ),
            device=device,
        )

        add_feature_shift_rows(
            shift_rows,
            seed=seed,
            benchmark="internal",
            scope="canonical_val_context_complete",
            X=X_pc_internal[
                val_local_mask
            ],
            feature_names=(
                pc_prep[
                    "feature_names"
                ]
            ),
        )

        for arm, z in arms_internal.items():
            add_metric_row(
                metric_rows,
                audit=audit,
                seed=seed,
                benchmark="internal",
                scope="canonical_val_context_complete",
                arm=arm,
                y=y_internal,
                p=audit.sigmoid_np(
                    z
                ),
            )

        add_margin_effect_row(
            margin_rows,
            seed=seed,
            benchmark="internal",
            scope="canonical_val_context_complete",
            y=y_internal,
            z_current=(
                arms_internal[
                    "CurrentBio"
                ]
            ),
            z_expert=(
                arms_internal[
                    "FullExpert"
                ]
            ),
        )

        # --------------------------------------------------------------
        # FIVE-GENE UNSEEN
        # --------------------------------------------------------------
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
                external_phys_raw=(
                    five_phys_raw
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

        (
            raw_five,
            _,
        ) = mod43b.build_gate_raw_frame(
            five_df,
            result_five,
            plddt_mode=(
                pc_prep[
                    "plddt_mode"
                ]
            ),
        )

        (
            sources_five,
            _,
        ) = audit.build_grouped_sources(
            seed=seed,
            benchmark="five_gene",
            result=result_five,
            raw_frame=raw_five,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        X_pc_five = (
            stage9a.transform_pc_features(
                stage9a.extract_pc_feature_frame(
                    raw_five
                ),
                pc_prep,
            )
        )

        arms_five = infer_arms(
            stage9a=stage9a,
            model=model,
            identity_fallback=(
                identity_fallback
            ),
            X_pc=X_pc_five[
                five_unseen
            ],
            z_d2=np.asarray(
                result_five[
                    "z_d2"
                ],
                dtype=np.float64,
            )[
                five_unseen
            ],
            r_phys=sources_five[
                "r_phys"
            ][
                five_unseen
            ],
            r_pc_base=sources_five[
                "r_proteocast"
            ][
                five_unseen
            ],
            z_current=np.asarray(
                result_five[
                    "z_final"
                ],
                dtype=np.float64,
            )[
                five_unseen
            ],
            device=device,
        )

        add_feature_shift_rows(
            shift_rows,
            seed=seed,
            benchmark="five_gene",
            scope="unseen_mutation_461",
            X=X_pc_five[
                five_unseen
            ],
            feature_names=(
                pc_prep[
                    "feature_names"
                ]
            ),
        )

        for arm, z in arms_five.items():
            add_metric_row(
                metric_rows,
                audit=audit,
                seed=seed,
                benchmark="five_gene",
                scope="unseen_mutation_461",
                arm=arm,
                y=(
                    y_five[
                        five_unseen
                    ]
                ),
                p=audit.sigmoid_np(
                    z
                ),
            )

        add_margin_effect_row(
            margin_rows,
            seed=seed,
            benchmark="five_gene",
            scope="unseen_mutation_461",
            y=(
                y_five[
                    five_unseen
                ]
            ),
            z_current=(
                arms_five[
                    "CurrentBio"
                ]
            ),
            z_expert=(
                arms_five[
                    "FullExpert"
                ]
            ),
        )

        # --------------------------------------------------------------
        # DRGN UNSEEN
        # --------------------------------------------------------------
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
                external_phys_raw=(
                    drgn_phys_raw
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

        (
            raw_drgn,
            _,
        ) = mod43b.build_gate_raw_frame(
            drgn_df,
            result_drgn,
            plddt_mode=(
                pc_prep[
                    "plddt_mode"
                ]
            ),
        )

        (
            sources_drgn,
            _,
        ) = audit.build_grouped_sources(
            seed=seed,
            benchmark="drgn",
            result=result_drgn,
            raw_frame=raw_drgn,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        X_pc_drgn = (
            stage9a.transform_pc_features(
                stage9a.extract_pc_feature_frame(
                    raw_drgn
                ),
                pc_prep,
            )
        )

        arms_drgn = infer_arms(
            stage9a=stage9a,
            model=model,
            identity_fallback=(
                identity_fallback
            ),
            X_pc=X_pc_drgn[
                drgn_unseen
            ],
            z_d2=np.asarray(
                result_drgn[
                    "z_d2"
                ],
                dtype=np.float64,
            )[
                drgn_unseen
            ],
            r_phys=sources_drgn[
                "r_phys"
            ][
                drgn_unseen
            ],
            r_pc_base=sources_drgn[
                "r_proteocast"
            ][
                drgn_unseen
            ],
            z_current=np.asarray(
                result_drgn[
                    "z_final"
                ],
                dtype=np.float64,
            )[
                drgn_unseen
            ],
            device=device,
        )

        add_feature_shift_rows(
            shift_rows,
            seed=seed,
            benchmark="drgn",
            scope="mutation_unseen_1662",
            X=X_pc_drgn[
                drgn_unseen
            ],
            feature_names=(
                pc_prep[
                    "feature_names"
                ]
            ),
        )

        for arm, z in arms_drgn.items():
            add_metric_row(
                metric_rows,
                audit=audit,
                seed=seed,
                benchmark="drgn",
                scope="mutation_unseen_1662",
                arm=arm,
                y=(
                    y_drgn[
                        drgn_unseen
                    ]
                ),
                p=audit.sigmoid_np(
                    z
                ),
            )

        add_margin_effect_row(
            margin_rows,
            seed=seed,
            benchmark="drgn",
            scope="mutation_unseen_1662",
            y=(
                y_drgn[
                    drgn_unseen
                ]
            ),
            z_current=(
                arms_drgn[
                    "CurrentBio"
                ]
            ),
            z_expert=(
                arms_drgn[
                    "FullExpert"
                ]
            ),
        )

        print(
            "QC PASS | "
            f"Internal={int(val_local_mask.sum())} | "
            f"Five={int(five_unseen.sum())} | "
            f"DRGN={int(drgn_unseen.sum())}"
        )

    print(
        "\n[2/4] AGGREGATE GROUP OCCLUSION"
    )

    metric_df = pd.DataFrame(
        metric_rows
    )

    (
        paired_delta_df,
        aggregate_delta_df,
    ) = aggregate_deltas_vs_full(
        metric_df
    )

    print(
        aggregate_delta_df.to_string(
            index=False
        )
    )

    print(
        "\n[3/4] FEATURE SHIFT + MARGIN EFFECT"
    )

    shift_df = pd.DataFrame(
        shift_rows
    )

    margin_df = pd.DataFrame(
        margin_rows
    )

    shift_head = (
        shift_df[
            shift_df[
                "level"
            ]
            == "group"
        ]
        .groupby(
            [
                "benchmark",
                "scope",
                "name",
            ],
            as_index=False,
        )
        .agg(
            abs_standardized_mean=(
                "abs_standardized_mean",
                "mean",
            ),
            standardized_std=(
                "standardized_std",
                "mean",
            ),
            mean_abs_standardized_value=(
                "mean_abs_standardized_value",
                "mean",
            ),
        )
    )

    print(
        "\nGROUPED STANDARDIZED SHIFT"
    )

    print(
        shift_head.to_string(
            index=False
        )
    )

    margin_head = (
        margin_df
        .groupby(
            [
                "benchmark",
                "scope",
            ],
            as_index=False,
        )
        .agg(
            logit_effect_mean=(
                "logit_effect_mean",
                "mean",
            ),
            logit_effect_abs_mean=(
                "logit_effect_abs_mean",
                "mean",
            ),
            true_margin_effect_mean=(
                "true_margin_effect_mean",
                "mean",
            ),
            frac_true_margin_harmful=(
                "frac_true_margin_harmful",
                "mean",
            ),
        )
    )

    print(
        "\nFULL EXPERT TRUE-MARGIN EFFECT vs CurrentBio"
    )

    print(
        margin_head.to_string(
            index=False
        )
    )

    # Programmatic diagnostic:
    # a group is implicated if removing it improves both DRGN ranking metrics.
    drgn_group = aggregate_delta_df[
        (
            aggregate_delta_df[
                "benchmark"
            ]
            == "drgn"
        )
        & (
            aggregate_delta_df[
                "scope"
            ]
            == "mutation_unseen_1662"
        )
        & (
            aggregate_delta_df[
                "comparison"
            ]
            .str.startswith(
                "ExpertNo"
            )
        )
    ].copy()

    drgn_group[
        "improves_both_ranking"
    ] = (
        (
            drgn_group[
                "delta_roc_auc_mean"
            ]
            > 0.0
        )
        & (
            drgn_group[
                "delta_pr_auc_mean"
            ]
            > 0.0
        )
    )

    diagnosis_rows = []

    for _, row in drgn_group.iterrows():
        comparison = str(
            row[
                "comparison"
            ]
        )

        group = (
            comparison
            .replace(
                "ExpertNo",
                ""
            )
            .replace(
                "_minus_FullExpert",
                ""
            )
        )

        diagnosis_rows.append({
            "group": group,
            "drgn_delta_auroc_when_removed": float(
                row[
                    "delta_roc_auc_mean"
                ]
            ),
            "drgn_delta_auprc_when_removed": float(
                row[
                    "delta_pr_auc_mean"
                ]
            ),
            "drgn_delta_f1_when_removed": float(
                row[
                    "delta_f1_mean"
                ]
            ),
            "drgn_delta_mcc_when_removed": float(
                row[
                    "delta_mcc_mean"
                ]
            ),
            "improves_both_drgn_ranking": bool(
                row[
                    "improves_both_ranking"
                ]
            ),
        })

    diagnosis_df = pd.DataFrame(
        diagnosis_rows
    )

    print(
        "\nGROUP DIAGNOSIS"
    )

    print(
        diagnosis_df.to_string(
            index=False
        )
    )

    print(
        "\n[4/4] SAVE + VERDICT"
    )

    metric_df.to_csv(
        out_root
        / "per_seed_metrics.csv",
        index=False,
    )

    paired_delta_df.to_csv(
        out_root
        / "paired_deltas_vs_full_expert.csv",
        index=False,
    )

    aggregate_delta_df.to_csv(
        out_root
        / "aggregate_deltas_vs_full_expert.csv",
        index=False,
    )

    shift_df.to_csv(
        out_root
        / "feature_shift.csv",
        index=False,
    )

    margin_df.to_csv(
        out_root
        / "expert_margin_effect.csv",
        index=False,
    )

    diagnosis_df.to_csv(
        out_root
        / "group_diagnosis.csv",
        index=False,
    )

    implicated = diagnosis_df[
        diagnosis_df[
            "improves_both_drgn_ranking"
        ]
    ][
        "group"
    ].tolist()

    if implicated:
        verdict = (
            "GROUP_SPECIFIC_REPRESENTATION_SHIFT_SUPPORTED"
        )

        interpretation = (
            "At least one learned ProteoCast sub-representation is implicated: "
            "removing its learned expert input improves both DRGN AUROC and AUPRC. "
            "Use this group-level evidence for the next INTERNAL-ONLY robust expert "
            "constraint; do not tune the group based on external performance."
        )
    else:
        verdict = (
            "DISTRIBUTED_REPRESENTATION_SHIFT"
        )

        interpretation = (
            "No single learned ProteoCast group explains the DRGN ranking loss. "
            "The cross-domain failure is distributed across the nonlinear expert, "
            "so the next step should constrain overall expert residual magnitude/"
            "stability using INTERNAL-only training rather than group-specific "
            "external-guided tuning."
        )

    summary = {
        "stage": "43D-9B",
        "experiment": (
            "ProteoCast Representation Shift Attribution Audit"
        ),
        "training": False,
        "selection": False,
        "verdict": verdict,
        "implicated_groups": implicated,
        "interpretation": interpretation,
        "occlusion_rule": (
            "set one standardized expert-input group to zero = internal-train mean"
        ),
        "base_proteocast_source_changed": False,
        "external_labels_usage": (
            "post-hoc mechanism diagnosis only; no fitting or selection"
        ),
    }

    (
        out_root
        / "stage43d9b_summary.json"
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
