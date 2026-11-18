#!/usr/bin/env python3
# -*- coding: utf-8 -*-

r"""
Stage 43D-9A1 — Fair Mean-Logit Ensemble Audit

NO TRAINING.
NO CONFIG SELECTION.
NO HYPERPARAMETER TUNING.

Reuses the already selected Stage43D-9A seed42–46 checkpoints and computes:

    z_bar = mean_s(z_s)
    p_bar = sigmoid(z_bar)

Primary scopes:
    internal canonical_val_662
    five_gene unseen_mutation_461
    drgn mutation_unseen_1662

Models:
    D2Deep
    CurrentBioD2Deep
    ProteoCastExpert43D9A
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt


SEEDS = [42, 43, 44, 45, 46]
SPLIT_SEED = 42
PROTOCOL = "canonical_grouped"

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662

MODELS = [
    "D2Deep",
    "CurrentBioD2Deep",
    "ProteoCastExpert43D9A",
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


def probability_to_logit(p):
    p = np.clip(
        np.asarray(
            p,
            dtype=np.float64,
        ),
        1e-12,
        1.0 - 1e-12,
    )

    return np.log(
        p / (1.0 - p)
    )


def add_ensemble_metric_row(
    rows,
    *,
    audit,
    benchmark,
    scope,
    model,
    y,
    logits_by_seed,
):
    z_stack = np.stack(
        [
            np.asarray(
                z,
                dtype=np.float64,
            )
            for z in logits_by_seed
        ],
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
        y,
        p_bar,
    )

    rows.append({
        "benchmark": benchmark,
        "scope": scope,
        "model": model,
        "n": int(len(y)),
        "seed_count": int(
            z_stack.shape[0]
        ),
        "ensemble_protocol": (
            "mean_logit"
        ),
        **m,
    })


def build_ensemble_deltas(
    metric_df: pd.DataFrame,
) -> pd.DataFrame:
    comparisons = [
        (
            "ProteoCastExpert43D9A_minus_D2Deep",
            "ProteoCastExpert43D9A",
            "D2Deep",
        ),
        (
            "ProteoCastExpert43D9A_minus_CurrentBioD2Deep",
            "ProteoCastExpert43D9A",
            "CurrentBioD2Deep",
        ),
        (
            "CurrentBioD2Deep_minus_D2Deep",
            "CurrentBioD2Deep",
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
                "seed_count": int(
                    lookup[left]["seed_count"]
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

            rows.append(out)

    return pd.DataFrame(rows)


def save_core_delta_figure(
    delta_df: pd.DataFrame,
    svg_dir: Path,
):
    target = delta_df[
        delta_df[
            "comparison"
        ]
        == "ProteoCastExpert43D9A_minus_D2Deep"
    ].copy()

    desired = [
        (
            "internal",
            "canonical_val_662",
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

    labels = {
        "roc_auc": "AUROC",
        "pr_auc": "AUPRC",
        "f1": "F1",
        "mcc": "MCC",
    }

    x = np.arange(
        len(desired)
    )

    width = 0.18

    fig, ax = plt.subplots(
        figsize=(8.8, 5.0)
    )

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
                float(
                    row.iloc[0][
                        f"delta_{metric}"
                    ]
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

    ax.set_xticks(x)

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
        "Stage43D-9A1 · Fair Mean-Logit Ensemble"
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
        / "stage43d9a1_meanlogit_core_metric_delta.svg",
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

    print("=" * 176)
    print(
        "STAGE 43D-9A1 — FAIR MEAN-LOGIT ENSEMBLE AUDIT"
    )
    print("=" * 176)
    print("Training: NONE")
    print("Selection: NONE")
    print(f"Device: {device}")
    print(f"Protocol: {PROTOCOL}")
    print(f"Seeds: {args.model_seeds}")
    print("Primary ensemble: mean(logit)")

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

    mod43b, stage43b_path = (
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

    training_pool = pd.read_csv(
        training_pool_path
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

    X_five, five_df, _, _ = (
        reference.load_external_inputs(
            root
        )
    )

    if len(
        five_df
    ) != EXPECTED_FIVE:
        raise RuntimeError(
            "Five-Gene row mismatch."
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

    drgn_df = drgn[
        "external_df"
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

    if len(
        drgn_df
    ) != EXPECTED_DRGN_READY:
        raise RuntimeError(
            "DRGN row mismatch."
        )

    if int(
        drgn_unseen.sum()
    ) != EXPECTED_DRGN_UNSEEN:
        raise RuntimeError(
            "DRGN unseen mismatch."
        )

    stage9a_root = (
        root
        / "outputs/final"
        / "stage43d9a_grouped_proteocast_representation_expert"
    )

    out_root = (
        root
        / "outputs/final"
        / "stage43d9a1_fair_meanlogit_ensemble"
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

    ensemble_store = {
        (
            "internal",
            "canonical_val_662",
        ): {
            "y": None,
            "logits": {
                model: []
                for model in MODELS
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
                model: []
                for model in MODELS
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
                model: []
                for model in MODELS
            },
        },
    }

    selected_rows = []
    five_delta_arrays = []
    drgn_delta_arrays = []

    print(
        "\n[1/5] RECONSTRUCT FROZEN SELECTED MODELS"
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

        config_path = (
            seed_dir
            / "selected_config.json"
        )

        prep_path = (
            seed_dir
            / "proteocast_preprocessing.json"
        )

        if not config_path.exists():
            raise FileNotFoundError(
                config_path
            )

        if not prep_path.exists():
            raise FileNotFoundError(
                prep_path
            )

        selected_config = json.loads(
            config_path.read_text(
                encoding="utf-8"
            )
        )

        pc_prep = json.loads(
            prep_path.read_text(
                encoding="utf-8"
            )
        )

        identity_fallback = bool(
            selected_config[
                "identity_fallback"
            ]
        )

        selected_rows.append({
            "seed": seed,
            "best_source": (
                selected_config[
                    "best_source"
                ]
            ),
            "identity_fallback": (
                identity_fallback
            ),
            "best_epoch": int(
                selected_config[
                    "best_epoch"
                ]
            ),
            "composite_gain": float(
                selected_config[
                    "composite_gain"
                ]
            ),
        })

        reference.PROTOCOL = (
            PROTOCOL
        )

        paths = reference.checkpoint_paths(
            root,
            seed,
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

        X_internal = (
            X_training[
                complete_indices
            ]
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
                training_pool=(
                    training_pool
                ),
                X_training=(
                    X_training
                ),
                y_training=(
                    y_training
                ),
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=X_internal,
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

        model = (
            stage9a.GroupedProteoCastResidualExpert(
                dropout=0.10,
            )
            .to(device)
        )

        if not identity_fallback:
            model_path = (
                seed_dir
                / "selected_model.pt"
            )

            if not model_path.exists():
                raise FileNotFoundError(
                    model_path
                )

            state = torch.load(
                model_path,
                map_location=device,
            )

            model.load_state_dict(
                state
            )

            model.eval()

        (
            z_d2_val_all,
            z_current_val_all,
            y_val_all,
        ) = mod43b.load_stored_validation(
            paths,
            val_idx,
            y_training,
        )

        local_val_mask = np.isin(
            internal_global,
            val_idx,
        )

        (
            _,
            z_selected_val,
            _,
        ) = stage9a.make_full_validation_logits(
            mod43b=mod43b,
            model=model,
            identity_fallback=(
                identity_fallback
            ),
            X_pc=X_pc_internal,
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
            r_pc_base_complete=(
                sources_internal[
                    "r_proteocast"
                ]
            ),
            val_local_mask=(
                local_val_mask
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

        key_internal = (
            "internal",
            "canonical_val_662",
        )

        if (
            ensemble_store[
                key_internal
            ][
                "y"
            ]
            is None
        ):
            ensemble_store[
                key_internal
            ][
                "y"
            ] = y_val_all.copy()

        ensemble_store[
            key_internal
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

        ensemble_store[
            key_internal
        ][
            "logits"
        ][
            "CurrentBioD2Deep"
        ].append(
            np.asarray(
                z_current_val_all,
                dtype=np.float64,
            )
        )

        ensemble_store[
            key_internal
        ][
            "logits"
        ][
            "ProteoCastExpert43D9A"
        ].append(
            np.asarray(
                z_selected_val,
                dtype=np.float64,
            )
        )

        print(
            "Internal QC PASS | "
            f"source_error={qc['source_reconstruction_max_abs_error']:.2e} | "
            f"fallback={identity_fallback}"
        )

        five_pred = pd.read_csv(
            seed_dir
            / "five_gene_predictions.csv"
        )

        drgn_pred = pd.read_csv(
            seed_dir
            / "drgn_predictions.csv"
        )

        if len(
            five_pred
        ) != EXPECTED_FIVE:
            raise RuntimeError(
                f"Five row mismatch seed={seed}"
            )

        if len(
            drgn_pred
        ) != EXPECTED_DRGN_READY:
            raise RuntimeError(
                f"DRGN row mismatch seed={seed}"
            )

        key_five = (
            "five_gene",
            "unseen_mutation_461",
        )

        key_drgn = (
            "drgn",
            "mutation_unseen_1662",
        )

        for (
            model,
            col,
        ) in [
            (
                "D2Deep",
                "d2deep_probability",
            ),
            (
                "CurrentBioD2Deep",
                "currentbio_probability",
            ),
            (
                "ProteoCastExpert43D9A",
                "proteocastexpert43d9a_probability",
            ),
        ]:
            p_five = pd.to_numeric(
                five_pred[
                    col
                ],
                errors="raise",
            ).to_numpy(
                np.float64
            )

            p_drgn = pd.to_numeric(
                drgn_pred[
                    col
                ],
                errors="raise",
            ).to_numpy(
                np.float64
            )

            ensemble_store[
                key_five
            ][
                "logits"
            ][model].append(
                probability_to_logit(
                    p_five[
                        five_unseen
                    ]
                )
            )

            ensemble_store[
                key_drgn
            ][
                "logits"
            ][model].append(
                probability_to_logit(
                    p_drgn[
                        drgn_unseen
                    ]
                )
            )

        five_delta_arrays.append(
            pd.to_numeric(
                five_pred[
                    "proteocastexpert43d9a_delta_pc"
                ],
                errors="raise",
            ).to_numpy(
                np.float64
            )[
                five_unseen
            ]
        )

        drgn_delta_arrays.append(
            pd.to_numeric(
                drgn_pred[
                    "proteocastexpert43d9a_delta_pc"
                ],
                errors="raise",
            ).to_numpy(
                np.float64
            )[
                drgn_unseen
            ]
        )

    print(
        "\n[2/5] FAIR MEAN-LOGIT ENSEMBLE"
    )

    metric_rows = []

    for (
        benchmark,
        scope,
    ), payload in ensemble_store.items():
        y = payload[
            "y"
        ]

        for model in MODELS:
            add_ensemble_metric_row(
                metric_rows,
                audit=audit,
                benchmark=benchmark,
                scope=scope,
                model=model,
                y=y,
                logits_by_seed=(
                    payload[
                        "logits"
                    ][model]
                ),
            )

    metric_df = pd.DataFrame(
        metric_rows
    )

    delta_df = build_ensemble_deltas(
        metric_df
    )

    headline = delta_df[
        delta_df[
            "comparison"
        ]
        == "ProteoCastExpert43D9A_minus_D2Deep"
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
        "\nMEAN-LOGIT ENSEMBLE · Stage43D-9A vs D2Deep"
    )

    print(
        headline.to_string(
            index=False
        )
    )

    vs_current = delta_df[
        delta_df[
            "comparison"
        ]
        == "ProteoCastExpert43D9A_minus_CurrentBioD2Deep"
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
        "\nMEAN-LOGIT ENSEMBLE · Stage43D-9A vs CurrentBio"
    )

    print(
        vs_current.to_string(
            index=False
        )
    )

    print(
        "\n[3/5] EXPERT STABILITY"
    )

    expert_rows = []

    for (
        benchmark,
        scope,
        arrays,
    ) in [
        (
            "five_gene",
            "unseen_mutation_461",
            five_delta_arrays,
        ),
        (
            "drgn",
            "mutation_unseen_1662",
            drgn_delta_arrays,
        ),
    ]:
        stack = np.stack(
            arrays,
            axis=0,
        )

        mean_per_row = np.mean(
            stack,
            axis=0,
        )

        sd_per_row = np.std(
            stack,
            axis=0,
            ddof=1,
        )

        expert_rows.append({
            "benchmark": benchmark,
            "scope": scope,
            "n": int(
                stack.shape[1]
            ),
            "seed_count": int(
                stack.shape[0]
            ),
            "delta_pc_mean": float(
                np.mean(
                    mean_per_row
                )
            ),
            "delta_pc_abs_mean": float(
                np.mean(
                    np.abs(
                        mean_per_row
                    )
                )
            ),
            "delta_pc_sd_across_seeds_mean": float(
                np.mean(
                    sd_per_row
                )
            ),
            "frac_mean_delta_negative": float(
                np.mean(
                    mean_per_row
                    < 0.0
                )
            ),
            "frac_abs_mean_delta_gt_025": float(
                np.mean(
                    np.abs(
                        mean_per_row
                    )
                    > 0.25
                )
            ),
            "frac_abs_mean_delta_gt_050": float(
                np.mean(
                    np.abs(
                        mean_per_row
                    )
                    > 0.50
                )
            ),
        })

    expert_df = pd.DataFrame(
        expert_rows
    )

    print(
        expert_df.to_string(
            index=False
        )
    )

    print(
        "\n[4/5] SAVE"
    )

    selected_df = pd.DataFrame(
        selected_rows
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

    expert_df.to_csv(
        out_root
        / "expert_stability.csv",
        index=False,
    )

    selected_df.to_csv(
        out_root
        / "selected_config_audit.csv",
        index=False,
    )

    save_core_delta_figure(
        delta_df,
        svg_dir,
    )

    print(
        "\n[5/5] VERDICT"
    )

    target_ok = []

    for (
        benchmark,
        scope,
    ) in [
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
        ]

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

        target_ok.append(
            ok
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
            "The grouped ProteoCast representation expert satisfies the frozen "
            "four-core-metric development target under fair mean-logit ensembling."
        )

    else:
        verdict = (
            "FAIR_ENSEMBLE_TARGET_NOT_MET"
        )

        decision = (
            "REJECT_AS_FINAL"
        )

        interpretation = (
            "The expert learns a real ProteoCast residual representation but still "
            "fails at least one frozen development target. Do not tune it on external "
            "labels. Preserve Stage43D-8A source-level evidence and use the ensemble "
            "plus expert stability audit to diagnose whether the failure is seed "
            "instability or systematic cross-domain representation shift."
        )

    summary = {
        "stage": "43D-9A1",
        "experiment": (
            "Fair Mean-Logit Ensemble Audit"
        ),
        "training": False,
        "selection": False,
        "seeds": [
            int(x)
            for x in args.model_seeds
        ],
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
        / "stage43d9a1_summary.json"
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
