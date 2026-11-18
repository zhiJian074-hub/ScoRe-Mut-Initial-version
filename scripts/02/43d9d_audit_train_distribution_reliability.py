#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 43D-9D — Train-Distribution Reliability Shrinkage Audit

NO TRAINING.
NO HYPERPARAMETER GRID.
NO EXTERNAL SELECTION.

Parent:
    frozen Stage43D-9A grouped ProteoCast representation expert.

Motivation:
    Stage43D-9A learns a useful but cross-domain-sensitive nonlinear residual.
    Stage43D-9B shows external ProteoCast inputs are shifted relative to
    internal-train standardized feature space.

Reliability:
    Fit covariance on INTERNAL TRAIN standardized ProteoCast 8D only.

    d2(x) = MahalanobisSquared(x) / 8
    radius(x) = sqrt(d2(x))

    rho(x) = min(1, 1 / max(radius(x), eps))

So:
    radius <= 1  -> rho = 1
    radius >  1  -> smooth inverse-radius shrinkage

No threshold is tuned: radius=1 is the natural unit Mahalanobis radius after
normalization by feature dimension.

Robust expert:
    delta_pc_robust = rho(x) * delta_pc_9A(x)

    z_robust =
        z_d2
        + 0.2*tanh(
            r_phys
            + r_pc_base
            + delta_pc_robust
        )

Arms:
    D2Deep
    CurrentBioD2Deep
    FullExpert43D9A
    ReliabilityExpert43D9D

Primary multi-seed protocol:
    fair mean-logit ensemble.

Run:
    cd D:\\1\\D2Deep-PLUS\\pythonProject
    python .\\scripts\\02\\43d9d_audit_train_distribution_reliability.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


PROTOCOL = "canonical_grouped"
SPLIT_SEED = 42
SEEDS = [42, 43, 44, 45, 46]

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662

DIM_PC = 8
STRENGTH = 0.2

MODELS = [
    "D2Deep",
    "CurrentBioD2Deep",
    "FullExpert43D9A",
    "ReliabilityExpert43D9D",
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
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sigmoid_np(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (
        1.0 + np.exp(
            -np.clip(z, -60.0, 60.0)
        )
    )


def probability_to_logit(p):
    p = np.clip(
        np.asarray(p, dtype=np.float64),
        1e-12,
        1.0 - 1e-12,
    )
    return np.log(p / (1.0 - p))


def fit_train_mahalanobis(
    X_train: np.ndarray,
):
    X = np.asarray(X_train, dtype=np.float64)

    if X.ndim != 2 or X.shape[1] != DIM_PC:
        raise ValueError(
            f"Expected train matrix [N,{DIM_PC}], got {X.shape}"
        )

    mu = np.mean(X, axis=0)
    centered = X - mu

    cov = np.cov(
        centered,
        rowvar=False,
        ddof=1,
    )

    trace_scale = float(
        np.trace(cov) / DIM_PC
    )

    ridge = max(
        1e-8,
        1e-6 * trace_scale,
    )

    cov_reg = (
        cov
        + ridge
        * np.eye(
            DIM_PC,
            dtype=np.float64,
        )
    )

    precision = np.linalg.pinv(
        cov_reg
    )

    return {
        "mu": mu,
        "precision": precision,
        "ridge": ridge,
    }


def reliability_from_train_geometry(
    X: np.ndarray,
    geometry: dict,
):
    X = np.asarray(X, dtype=np.float64)

    mu = np.asarray(
        geometry["mu"],
        dtype=np.float64,
    )
    precision = np.asarray(
        geometry["precision"],
        dtype=np.float64,
    )

    centered = X - mu

    md2 = np.einsum(
        "ni,ij,nj->n",
        centered,
        precision,
        centered,
    )

    md2 = np.maximum(
        md2,
        0.0,
    )

    normalized_md2 = (
        md2
        / float(DIM_PC)
    )

    radius = np.sqrt(
        normalized_md2
    )

    rho = np.ones_like(
        radius,
        dtype=np.float64,
    )

    outside = radius > 1.0

    rho[outside] = (
        1.0
        / np.maximum(
            radius[outside],
            1e-12,
        )
    )

    rho = np.clip(
        rho,
        0.0,
        1.0,
    )

    return (
        rho,
        radius,
        normalized_md2,
    )


@torch.no_grad()
def infer_full_and_reliable(
    *,
    stage9a,
    model,
    identity_fallback: bool,
    X_pc: np.ndarray,
    z_d2: np.ndarray,
    r_phys: np.ndarray,
    r_pc_base: np.ndarray,
    geometry: dict,
    device,
):
    (
        delta_pc,
        _,
        z_full,
        p_full,
    ) = stage9a.infer_expert(
        model=model,
        identity_fallback=identity_fallback,
        X_pc=X_pc,
        z_d2=z_d2,
        r_phys=r_phys,
        r_pc_base=r_pc_base,
        device=device,
    )

    (
        rho,
        radius,
        normalized_md2,
    ) = reliability_from_train_geometry(
        X_pc,
        geometry,
    )

    delta_robust = (
        rho
        * np.asarray(
            delta_pc,
            dtype=np.float64,
        )
    )

    z_robust = (
        np.asarray(
            z_d2,
            dtype=np.float64,
        )
        + STRENGTH
        * np.tanh(
            np.asarray(
                r_phys,
                dtype=np.float64,
            )
            + np.asarray(
                r_pc_base,
                dtype=np.float64,
            )
            + delta_robust
        )
    )

    p_robust = sigmoid_np(
        z_robust
    )

    return {
        "delta_pc": np.asarray(
            delta_pc,
            dtype=np.float64,
        ),
        "rho": rho,
        "radius": radius,
        "normalized_md2": normalized_md2,
        "delta_robust": delta_robust,
        "z_full": np.asarray(
            z_full,
            dtype=np.float64,
        ),
        "p_full": np.asarray(
            p_full,
            dtype=np.float64,
        ),
        "z_robust": z_robust,
        "p_robust": p_robust,
    }


def append_metric(
    rows,
    *,
    audit,
    seed,
    benchmark,
    scope,
    model,
    y,
    p,
):
    m = audit.safe_metrics(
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


def append_reliability(
    rows,
    *,
    seed,
    benchmark,
    scope,
    rho,
    radius,
):
    rho = np.asarray(
        rho,
        dtype=np.float64,
    )
    radius = np.asarray(
        radius,
        dtype=np.float64,
    )

    rows.append({
        "seed": int(seed),
        "benchmark": benchmark,
        "scope": scope,
        "n": int(len(rho)),
        "rho_mean": float(
            np.mean(rho)
        ),
        "rho_std": float(
            np.std(
                rho,
                ddof=1,
            )
        ),
        "frac_rho_lt_090": float(
            np.mean(
                rho < 0.90
            )
        ),
        "frac_rho_lt_075": float(
            np.mean(
                rho < 0.75
            )
        ),
        "frac_rho_lt_050": float(
            np.mean(
                rho < 0.50
            )
        ),
        "radius_mean": float(
            np.mean(radius)
        ),
        "radius_p95": float(
            np.quantile(
                radius,
                0.95,
            )
        ),
    })


def add_ensemble_metric(
    rows,
    *,
    audit,
    benchmark,
    scope,
    model,
    y,
    logits_by_seed,
):
    stack = np.stack(
        [
            np.asarray(
                z,
                dtype=np.float64,
            )
            for z
            in logits_by_seed
        ],
        axis=0,
    )

    z_bar = np.mean(
        stack,
        axis=0,
    )

    p_bar = sigmoid_np(
        z_bar
    )

    m = audit.safe_metrics(
        y,
        p_bar,
    )

    rows.append({
        "benchmark": benchmark,
        "scope": scope,
        "model": model,
        "n": int(len(y)),
        "seed_count": int(
            stack.shape[0]
        ),
        "ensemble_protocol": "mean_logit",
        **m,
    })


def build_ensemble_deltas(
    metric_df: pd.DataFrame,
):
    comparisons = [
        (
            "ReliabilityExpert43D9D_minus_D2Deep",
            "ReliabilityExpert43D9D",
            "D2Deep",
        ),
        (
            "ReliabilityExpert43D9D_minus_CurrentBioD2Deep",
            "ReliabilityExpert43D9D",
            "CurrentBioD2Deep",
        ),
        (
            "ReliabilityExpert43D9D_minus_FullExpert43D9A",
            "ReliabilityExpert43D9D",
            "FullExpert43D9A",
        ),
        (
            "FullExpert43D9A_minus_D2Deep",
            "FullExpert43D9A",
            "D2Deep",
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
    ), sub in metric_df.groupby(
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

        for comparison, left, right in comparisons:
            out = {
                "benchmark": benchmark,
                "scope": scope,
                "comparison": comparison,
                "left_model": left,
                "right_model": right,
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

            rows.append(out)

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

    print("=" * 178)
    print(
        "STAGE 43D-9D — TRAIN-DISTRIBUTION RELIABILITY SHRINKAGE AUDIT"
    )
    print("=" * 178)
    print("Training: NONE")
    print("Hyperparameter grid: NONE")
    print(f"Device: {device}")
    print(f"Protocol: {PROTOCOL}")
    print(f"Seeds: {args.model_seeds}")
    print("Parent expert: frozen Stage43D-9A")
    print(
        "Reliability: normalized train-only Mahalanobis inverse-radius"
    )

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
        / "d2deep_split_indices_seed42.npz",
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
        / "stage43d9d_train_distribution_reliability"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    per_seed_rows = []
    reliability_rows = []

    ensemble = {
        (
            "internal",
            "canonical_val_662",
        ): {
            "y": None,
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

    print(
        "\n[1/5] FIVE-SEED RELIABILITY AUDIT"
    )

    for seed in [
        int(x)
        for x in args.model_seeds
    ]:
        print(
            "\n"
            + "#" * 178
        )
        print(
            f"SEED {seed}"
        )
        print(
            "#" * 178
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

        fallback = bool(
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

        if not fallback:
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
        # INTERNAL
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

        X_pc_internal = (
            stage9a.transform_pc_features(
                stage9a.extract_pc_feature_frame(
                    raw_internal
                ),
                pc_prep,
            )
        )

        train_local_mask = np.isin(
            internal_global,
            train_idx,
        )

        val_local_mask = np.isin(
            internal_global,
            val_idx,
        )

        geometry = fit_train_mahalanobis(
            X_pc_internal[
                train_local_mask
            ]
        )

        internal_out = infer_full_and_reliable(
            stage9a=stage9a,
            model=model,
            identity_fallback=fallback,
            X_pc=X_pc_internal,
            z_d2=(
                result_internal[
                    "z_d2"
                ]
            ),
            r_phys=(
                sources_internal[
                    "r_phys"
                ]
            ),
            r_pc_base=(
                sources_internal[
                    "r_proteocast"
                ]
            ),
            geometry=geometry,
            device=device,
        )

        paths = reference.checkpoint_paths(
            root,
            seed,
        )

        (
            z_d2_val,
            z_current_val,
            y_val,
        ) = mod43b.load_stored_validation(
            paths,
            val_idx,
            y_training,
        )

        val_pos = {
            int(g): i
            for i, g in enumerate(
                val_idx.tolist()
            )
        }

        z_full_val = np.asarray(
            z_current_val,
            dtype=np.float64,
        ).copy()

        z_rel_val = np.asarray(
            z_current_val,
            dtype=np.float64,
        ).copy()

        for local_pos in np.where(
            val_local_mask
        )[0]:
            g = int(
                internal_global[
                    local_pos
                ]
            )

            pos = val_pos[g]

            z_full_val[pos] = (
                internal_out[
                    "z_full"
                ][
                    local_pos
                ]
            )

            z_rel_val[pos] = (
                internal_out[
                    "z_robust"
                ][
                    local_pos
                ]
            )

        key = (
            "internal",
            "canonical_val_662",
        )

        if (
            ensemble[
                key
            ][
                "y"
            ]
            is None
        ):
            ensemble[
                key
            ][
                "y"
            ] = y_val.copy()

        internal_probs = {
            "D2Deep": sigmoid_np(
                z_d2_val
            ),
            "CurrentBioD2Deep": sigmoid_np(
                z_current_val
            ),
            "FullExpert43D9A": sigmoid_np(
                z_full_val
            ),
            "ReliabilityExpert43D9D": sigmoid_np(
                z_rel_val
            ),
        }

        for model_name, prob in internal_probs.items():
            append_metric(
                per_seed_rows,
                audit=audit,
                seed=seed,
                benchmark="internal",
                scope="canonical_val_662",
                model=model_name,
                y=y_val,
                p=prob,
            )

        ensemble[
            key
        ][
            "logits"
        ][
            "D2Deep"
        ].append(
            np.asarray(
                z_d2_val,
                dtype=np.float64,
            )
        )

        ensemble[
            key
        ][
            "logits"
        ][
            "CurrentBioD2Deep"
        ].append(
            np.asarray(
                z_current_val,
                dtype=np.float64,
            )
        )

        ensemble[
            key
        ][
            "logits"
        ][
            "FullExpert43D9A"
        ].append(
            z_full_val
        )

        ensemble[
            key
        ][
            "logits"
        ][
            "ReliabilityExpert43D9D"
        ].append(
            z_rel_val
        )

        append_reliability(
            reliability_rows,
            seed=seed,
            benchmark="internal",
            scope="canonical_val_context_complete",
            rho=(
                internal_out[
                    "rho"
                ][
                    val_local_mask
                ]
            ),
            radius=(
                internal_out[
                    "radius"
                ][
                    val_local_mask
                ]
            ),
        )

        # --------------------------------------------------------------
        # FIVE-GENE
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

        five_out = infer_full_and_reliable(
            stage9a=stage9a,
            model=model,
            identity_fallback=fallback,
            X_pc=X_pc_five,
            z_d2=(
                result_five[
                    "z_d2"
                ]
            ),
            r_phys=(
                sources_five[
                    "r_phys"
                ]
            ),
            r_pc_base=(
                sources_five[
                    "r_proteocast"
                ]
            ),
            geometry=geometry,
            device=device,
        )

        five_probs = {
            "D2Deep": sigmoid_np(
                result_five[
                    "z_d2"
                ]
            ),
            "CurrentBioD2Deep": sigmoid_np(
                result_five[
                    "z_final"
                ]
            ),
            "FullExpert43D9A": five_out[
                "p_full"
            ],
            "ReliabilityExpert43D9D": five_out[
                "p_robust"
            ],
        }

        key = (
            "five_gene",
            "unseen_mutation_461",
        )

        for model_name, prob in five_probs.items():
            append_metric(
                per_seed_rows,
                audit=audit,
                seed=seed,
                benchmark="five_gene",
                scope="unseen_mutation_461",
                model=model_name,
                y=(
                    y_five[
                        five_unseen
                    ]
                ),
                p=(
                    prob[
                        five_unseen
                    ]
                ),
            )

            ensemble[
                key
            ][
                "logits"
            ][
                model_name
            ].append(
                probability_to_logit(
                    prob[
                        five_unseen
                    ]
                )
            )

        append_reliability(
            reliability_rows,
            seed=seed,
            benchmark="five_gene",
            scope="unseen_mutation_461",
            rho=(
                five_out[
                    "rho"
                ][
                    five_unseen
                ]
            ),
            radius=(
                five_out[
                    "radius"
                ][
                    five_unseen
                ]
            ),
        )

        # --------------------------------------------------------------
        # DRGN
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

        drgn_out = infer_full_and_reliable(
            stage9a=stage9a,
            model=model,
            identity_fallback=fallback,
            X_pc=X_pc_drgn,
            z_d2=(
                result_drgn[
                    "z_d2"
                ]
            ),
            r_phys=(
                sources_drgn[
                    "r_phys"
                ]
            ),
            r_pc_base=(
                sources_drgn[
                    "r_proteocast"
                ]
            ),
            geometry=geometry,
            device=device,
        )

        drgn_probs = {
            "D2Deep": sigmoid_np(
                result_drgn[
                    "z_d2"
                ]
            ),
            "CurrentBioD2Deep": sigmoid_np(
                result_drgn[
                    "z_final"
                ]
            ),
            "FullExpert43D9A": drgn_out[
                "p_full"
            ],
            "ReliabilityExpert43D9D": drgn_out[
                "p_robust"
            ],
        }

        key = (
            "drgn",
            "mutation_unseen_1662",
        )

        for model_name, prob in drgn_probs.items():
            append_metric(
                per_seed_rows,
                audit=audit,
                seed=seed,
                benchmark="drgn",
                scope="mutation_unseen_1662",
                model=model_name,
                y=(
                    y_drgn[
                        drgn_unseen
                    ]
                ),
                p=(
                    prob[
                        drgn_unseen
                    ]
                ),
            )

            ensemble[
                key
            ][
                "logits"
            ][
                model_name
            ].append(
                probability_to_logit(
                    prob[
                        drgn_unseen
                    ]
                )
            )

        append_reliability(
            reliability_rows,
            seed=seed,
            benchmark="drgn",
            scope="mutation_unseen_1662",
            rho=(
                drgn_out[
                    "rho"
                ][
                    drgn_unseen
                ]
            ),
            radius=(
                drgn_out[
                    "radius"
                ][
                    drgn_unseen
                ]
            ),
        )

        print(
            "QC PASS | "
            f"source_error={qc['source_reconstruction_max_abs_error']:.2e}"
        )

    print(
        "\n[2/5] FAIR MEAN-LOGIT ENSEMBLE"
    )

    ensemble_metric_rows = []

    for (
        benchmark,
        scope,
    ), payload in ensemble.items():
        for model_name in MODELS:
            add_ensemble_metric(
                ensemble_metric_rows,
                audit=audit,
                benchmark=benchmark,
                scope=scope,
                model=model_name,
                y=payload[
                    "y"
                ],
                logits_by_seed=(
                    payload[
                        "logits"
                    ][
                        model_name
                    ]
                ),
            )

    ensemble_metric_df = pd.DataFrame(
        ensemble_metric_rows
    )

    ensemble_delta_df = build_ensemble_deltas(
        ensemble_metric_df
    )

    headline = ensemble_delta_df[
        ensemble_delta_df[
            "comparison"
        ]
        == "ReliabilityExpert43D9D_minus_D2Deep"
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
        "\nMEAN-LOGIT ENSEMBLE · Stage43D-9D vs D2Deep"
    )

    print(
        headline.to_string(
            index=False
        )
    )

    vs_9a = ensemble_delta_df[
        ensemble_delta_df[
            "comparison"
        ]
        == "ReliabilityExpert43D9D_minus_FullExpert43D9A"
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
        "\nMEAN-LOGIT ENSEMBLE · Stage43D-9D vs FullExpert43D9A"
    )

    print(
        vs_9a.to_string(
            index=False
        )
    )

    print(
        "\n[3/5] RELIABILITY BEHAVIOR"
    )

    reliability_df = pd.DataFrame(
        reliability_rows
    )

    reliability_head = (
        reliability_df
        .groupby(
            [
                "benchmark",
                "scope",
            ],
            as_index=False,
        )
        .agg(
            rho_mean=(
                "rho_mean",
                "mean",
            ),
            frac_rho_lt_090=(
                "frac_rho_lt_090",
                "mean",
            ),
            frac_rho_lt_075=(
                "frac_rho_lt_075",
                "mean",
            ),
            frac_rho_lt_050=(
                "frac_rho_lt_050",
                "mean",
            ),
            radius_mean=(
                "radius_mean",
                "mean",
            ),
            radius_p95=(
                "radius_p95",
                "mean",
            ),
        )
    )

    print(
        reliability_head.to_string(
            index=False
        )
    )

    print(
        "\n[4/5] SAVE"
    )

    pd.DataFrame(
        per_seed_rows
    ).to_csv(
        out_root
        / "per_seed_metrics.csv",
        index=False,
    )

    reliability_df.to_csv(
        out_root
        / "reliability_behavior.csv",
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

    print(
        "\n[5/5] VERDICT"
    )

    target_ok = []

    for benchmark, scope in [
        (
            "internal",
            "canonical_val_662",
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
        ].iloc[0]

        target_ok.append(
            bool(
                float(
                    row[
                        "delta_roc_auc"
                    ]
                ) >= 0.0
                and float(
                    row[
                        "delta_pr_auc"
                    ]
                ) >= 0.0
                and float(
                    row[
                        "delta_f1"
                    ]
                ) > 0.0
                and float(
                    row[
                        "delta_mcc"
                    ]
                ) > 0.0
            )
        )

    if all(
        target_ok
    ):
        verdict = (
            "FAIR_ENSEMBLE_TARGET_MET"
        )
        decision = (
            "PASS_CANDIDATE"
        )
        interpretation = (
            "Train-distribution reliability shrinkage preserves useful "
            "ProteoCast expert corrections while satisfying the frozen "
            "four-core-metric target on all three development settings."
        )
    else:
        verdict = (
            "FAIR_ENSEMBLE_TARGET_NOT_MET"
        )
        decision = (
            "REJECT_AS_FINAL"
        )
        interpretation = (
            "Unsupervised train-distribution reliability shrinkage is "
            "insufficient to satisfy all frozen development targets. "
            "Do not tune the reliability function on external labels."
        )

    summary = {
        "stage": "43D-9D",
        "experiment": (
            "Train-Distribution Reliability Shrinkage Audit"
        ),
        "training": False,
        "hyperparameter_grid": False,
        "parent": (
            "frozen Stage43D-9A expert"
        ),
        "reliability": (
            "rho=min(1,1/sqrt(normalized train-only Mahalanobis squared distance))"
        ),
        "ensemble_protocol": (
            "mean_logit"
        ),
        "verdict": verdict,
        "decision": decision,
        "interpretation": interpretation,
        "external_labels_usage": (
            "evaluation only; no fitting or selection"
        ),
    }

    (
        out_root
        / "stage43d9d_summary.json"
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
