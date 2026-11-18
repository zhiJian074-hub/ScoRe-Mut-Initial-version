#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 43D-11H — ProteoCast Component × D2Deep Interaction Audit

FINAL STRUCTURAL AUDIT BEFORE MODEL TRAINING.

NO NEURAL TRAINING.
NO EXTERNAL SELECTION.
NO HYPERPARAMETER GRID.
NO EXTERNAL THRESHOLD FITTING.

Scientific question
-------------------
Do the four ProteoCast biological components have different usefulness under
different D2Deep mutation states?

ProteoCast components:
    r_evo
    r_struct
    delta_core
    delta_semantic

D2Deep state
------------
The state is defined WITHOUT labels, using only D2Deep output:

    predicted side:
        NEG_SIDE : z_D2 < 0
        POS_SIDE : z_D2 >= 0

    confidence:
        LOW  : |z_D2| < Q33_train
        MID  : Q33_train <= |z_D2| < Q67_train
        HIGH : |z_D2| >= Q67_train

Thus six inference-available states:
    NEG_LOW / NEG_MID / NEG_HIGH
    POS_LOW / POS_MID / POS_HIGH

Q33/Q67 are fit separately for each seed on INTERNAL canonical TRAIN rows only.
No labels are used to define states.

Component utility
-----------------
For each component k, construct an isolated biological correction:

    z_k = z_D2 + 0.2 * tanh(r_k)

and define post-hoc signed utility:

    U_k = (2*y - 1) * (z_k - z_D2)

Positive U_k:
    component moves prediction toward the true class.

Negative U_k:
    component moves prediction away from the true class.

Labels are used only to MEASURE utility, never to define states or thresholds.

Additional scale-normalized diagnostic
--------------------------------------
To compare components with different numerical scales, also compute:

    q_k = (r_k - mean_train_k) / std_train_k
    z_k_norm = z_D2 + 0.2 * tanh(q_k)

This normalized view is diagnostic only. It does not replace frozen BioD2Deep.

Outputs
-------
1) per_seed_d2_state_thresholds.csv
2) per_seed_component_state_utility_raw.csv
3) per_seed_component_state_utility_normalized.csv
4) component_state_utility_raw_summary.csv
5) component_state_utility_normalized_summary.csv
6) component_interaction_transfer.csv
7) stage43d11h_summary.json

Decision
--------
11H is the FINAL structural audit.

If component × D2Deep interaction transfers:
    Stage12A = Context-Adaptive Multi-Component ProteoCast Expert

Otherwise:
    Stage12A = Regularized Multi-Component ProteoCast Expert
               with branch-specific representations and strict preservation.

Either way, after 11H we STOP adding audits and START model training.

Hard frozen guardrails for Stage12A
-----------------------------------
DRGN vs D2Deep:
    ΔAUROC >= 0
    ΔAUPRC >= 0
    ΔF1 > 0
    ΔMCC > 0

Internal vs Stage43D-9A:
    all four core metrics >= 0 delta

Five-Gene vs Stage43D-9A:
    all four core metrics >= 0 delta

External labels:
    evaluation only.

Run
---
cd D:\\1\\D2Deep-PLUS\\pythonProject
python .\\scripts\\02\\43d11h_audit_component_d2_interaction.py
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
    from scipy.stats import spearmanr
except Exception:
    spearmanr = None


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

CONF_LEVELS = [
    "LOW",
    "MID",
    "HIGH",
]

SIDES = [
    "NEG",
    "POS",
]

ALL_STATES = [
    f"{side}_{conf}"
    for side in SIDES
    for conf in CONF_LEVELS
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


def import_module(name: str, path: Path):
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


def numeric_column(
    df: pd.DataFrame,
    name: str,
):
    if name not in df.columns:
        raise RuntimeError(
            f"Required component missing: {name}. "
            f"Available columns={list(df.columns)}"
        )

    x = pd.to_numeric(
        df[name],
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


def fit_d2_state_thresholds(
    z_d2: np.ndarray,
    train_mask: np.ndarray,
):
    z_d2 = np.asarray(
        z_d2,
        dtype=np.float64,
    )

    train_mask = np.asarray(
        train_mask,
        dtype=bool,
    )

    x = np.abs(
        z_d2[
            train_mask
        ]
    )

    if len(
        x
    ) == 0:
        raise RuntimeError(
            "No INTERNAL train rows for D2 state thresholds."
        )

    return {
        "q33_abs_logit": float(
            np.quantile(
                x,
                1.0 / 3.0,
            )
        ),
        "q67_abs_logit": float(
            np.quantile(
                x,
                2.0 / 3.0,
            )
        ),
        "train_abs_logit_mean": float(
            np.mean(
                x
            )
        ),
        "train_abs_logit_std": float(
            np.std(
                x,
                ddof=0,
            )
        ),
    }


def assign_d2_state(
    z_d2: np.ndarray,
    thresholds: dict,
):
    z_d2 = np.asarray(
        z_d2,
        dtype=np.float64,
    )

    abs_z = np.abs(
        z_d2
    )

    q33 = float(
        thresholds[
            "q33_abs_logit"
        ]
    )

    q67 = float(
        thresholds[
            "q67_abs_logit"
        ]
    )

    conf = np.full(
        len(
            z_d2
        ),
        "MID",
        dtype=object,
    )

    conf[
        abs_z < q33
    ] = "LOW"

    conf[
        abs_z >= q67
    ] = "HIGH"

    side = np.where(
        z_d2 < 0.0,
        "NEG",
        "POS",
    ).astype(
        object
    )

    return np.asarray(
        [
            f"{s}_{c}"
            for s, c
            in zip(
                side,
                conf,
            )
        ],
        dtype=object,
    )


def fit_component_scalers(
    raw: pd.DataFrame,
    train_mask: np.ndarray,
):
    train_mask = np.asarray(
        train_mask,
        dtype=bool,
    )

    out = {}

    for component in PC_COMPONENTS:
        x = numeric_column(
            raw,
            component,
        )

        xt = x[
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

        out[
            component
        ] = {
            "mean": mu,
            "std": sd,
        }

    return out


def normalized_component(
    raw: pd.DataFrame,
    component: str,
    scalers: dict,
):
    x = numeric_column(
        raw,
        component,
    )

    return (
        x
        - float(
            scalers[
                component
            ][
                "mean"
            ]
        )
    ) / float(
        scalers[
            component
        ][
            "std"
        ]
    )


def component_utility_rows(
    *,
    seed: int,
    benchmark: str,
    scope: str,
    y: np.ndarray,
    states: np.ndarray,
    raw: pd.DataFrame,
    scalers: dict,
    normalized: bool,
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    states = np.asarray(
        states,
        dtype=object,
    )

    sign_y = (
        2.0
        * y
        - 1.0
    )

    rows = []

    for component in PC_COMPONENTS:
        if normalized:
            r = normalized_component(
                raw,
                component,
                scalers,
            )
        else:
            r = numeric_column(
                raw,
                component,
            )

        correction = (
            STRENGTH
            * np.tanh(
                r
            )
        )

        utility = (
            sign_y
            * correction
        )

        for state in ALL_STATES:
            mask = (
                states
                == state
            )

            n = int(
                np.sum(
                    mask
                )
            )

            if n == 0:
                continue

            yy = y[
                mask
            ]

            rr = r[
                mask
            ]

            cc = correction[
                mask
            ]

            uu = utility[
                mask
            ]

            rows.append({
                "seed": int(
                    seed
                ),
                "benchmark": benchmark,
                "scope": scope,
                "view": (
                    "normalized"
                    if normalized
                    else "raw"
                ),
                "component": component,
                "d2_state": state,
                "n": n,
                "positive_fraction": float(
                    np.mean(
                        yy == 1
                    )
                ),
                "component_mean": float(
                    np.mean(
                        rr
                    )
                ),
                "component_abs_mean": float(
                    np.mean(
                        np.abs(
                            rr
                        )
                    )
                ),
                "correction_mean": float(
                    np.mean(
                        cc
                    )
                ),
                "signed_utility_mean": float(
                    np.mean(
                        uu
                    )
                ),
                "signed_utility_abs_mean": float(
                    np.mean(
                        np.abs(
                            uu
                        )
                    )
                ),
                "helpful_fraction": float(
                    np.mean(
                        uu > 0.0
                    )
                ),
                "harmful_fraction": float(
                    np.mean(
                        uu < 0.0
                    )
                ),
            })

    return rows


def aggregate_rows(
    df: pd.DataFrame,
):
    return (
        df
        .groupby(
            [
                "benchmark",
                "scope",
                "view",
                "component",
                "d2_state",
            ],
            as_index=False,
        )
        .agg(
            seed_count=(
                "seed",
                "nunique",
            ),
            n_mean=(
                "n",
                "mean",
            ),
            positive_fraction=(
                "positive_fraction",
                "mean",
            ),
            component_mean=(
                "component_mean",
                "mean",
            ),
            correction_mean=(
                "correction_mean",
                "mean",
            ),
            signed_utility_mean=(
                "signed_utility_mean",
                "mean",
            ),
            signed_utility_sd_across_seeds=(
                "signed_utility_mean",
                "std",
            ),
            helpful_fraction=(
                "helpful_fraction",
                "mean",
            ),
            harmful_fraction=(
                "harmful_fraction",
                "mean",
            ),
        )
    )


def safe_spearman(
    x: np.ndarray,
    y: np.ndarray,
):
    x = np.asarray(
        x,
        dtype=np.float64,
    )

    y = np.asarray(
        y,
        dtype=np.float64,
    )

    valid = (
        np.isfinite(
            x
        )
        & np.isfinite(
            y
        )
    )

    x = x[
        valid
    ]

    y = y[
        valid
    ]

    if (
        len(
            x
        )
        < 3
        or np.std(
            x
        )
        < 1e-12
        or np.std(
            y
        )
        < 1e-12
    ):
        return np.nan

    if spearmanr is not None:
        return float(
            spearmanr(
                x,
                y,
            ).statistic
        )

    rx = (
        pd.Series(
            x
        )
        .rank()
        .to_numpy(
            np.float64
        )
    )

    ry = (
        pd.Series(
            y
        )
        .rank()
        .to_numpy(
            np.float64
        )
    )

    return float(
        np.corrcoef(
            rx,
            ry,
        )[
            0,
            1
        ]
    )


def build_transfer_summary(
    summary_df: pd.DataFrame,
):
    """
    For each component/view, compare the 6-state utility pattern learned from
    Internal against Five-Gene and DRGN.

    No state is selected. We only measure whether the interaction shape
    transfers.
    """
    rows = []

    for view in [
        "raw",
        "normalized",
    ]:
        for component in PC_COMPONENTS:
            sub = summary_df[
                (
                    summary_df[
                        "view"
                    ]
                    == view
                )
                & (
                    summary_df[
                        "component"
                    ]
                    == component
                )
            ]

            utility_lookup = {}

            for benchmark in [
                "internal",
                "five_gene",
                "drgn",
            ]:
                d = {
                    row[
                        "d2_state"
                    ]: float(
                        row[
                            "signed_utility_mean"
                        ]
                    )
                    for _, row
                    in sub[
                        sub[
                            "benchmark"
                        ]
                        == benchmark
                    ].iterrows()
                }

                utility_lookup[
                    benchmark
                ] = d

            common_if = [
                state
                for state in ALL_STATES
                if (
                    state
                    in utility_lookup[
                        "internal"
                    ]
                    and state
                    in utility_lookup[
                        "five_gene"
                    ]
                )
            ]

            common_id = [
                state
                for state in ALL_STATES
                if (
                    state
                    in utility_lookup[
                        "internal"
                    ]
                    and state
                    in utility_lookup[
                        "drgn"
                    ]
                )
            ]

            corr_if = (
                safe_spearman(
                    np.asarray(
                        [
                            utility_lookup[
                                "internal"
                            ][
                                s
                            ]
                            for s in common_if
                        ]
                    ),
                    np.asarray(
                        [
                            utility_lookup[
                                "five_gene"
                            ][
                                s
                            ]
                            for s in common_if
                        ]
                    ),
                )
                if len(
                    common_if
                )
                >= 3
                else np.nan
            )

            corr_id = (
                safe_spearman(
                    np.asarray(
                        [
                            utility_lookup[
                                "internal"
                            ][
                                s
                            ]
                            for s in common_id
                        ]
                    ),
                    np.asarray(
                        [
                            utility_lookup[
                                "drgn"
                            ][
                                s
                            ]
                            for s in common_id
                        ]
                    ),
                )
                if len(
                    common_id
                )
                >= 3
                else np.nan
            )

            internal_values = np.asarray(
                list(
                    utility_lookup[
                        "internal"
                    ].values()
                ),
                dtype=np.float64,
            )

            drgn_values = np.asarray(
                list(
                    utility_lookup[
                        "drgn"
                    ].values()
                ),
                dtype=np.float64,
            )

            internal_has_sign_heterogeneity = bool(
                np.any(
                    internal_values > 0.0
                )
                and np.any(
                    internal_values < 0.0
                )
            )

            drgn_has_sign_heterogeneity = bool(
                np.any(
                    drgn_values > 0.0
                )
                and np.any(
                    drgn_values < 0.0
                )
            )

            sign_agreement_count = 0
            sign_agreement_total = 0

            for state in common_id:
                u_int = utility_lookup[
                    "internal"
                ][
                    state
                ]

                u_drgn = utility_lookup[
                    "drgn"
                ][
                    state
                ]

                if (
                    u_int == 0.0
                    or u_drgn == 0.0
                ):
                    continue

                sign_agreement_total += 1

                if (
                    np.sign(
                        u_int
                    )
                    == np.sign(
                        u_drgn
                    )
                ):
                    sign_agreement_count += 1

            sign_agreement_fraction = (
                sign_agreement_count
                / sign_agreement_total
                if sign_agreement_total
                > 0
                else np.nan
            )

            rows.append({
                "view": view,
                "component": component,
                "state_count_internal_five": int(
                    len(
                        common_if
                    )
                ),
                "state_count_internal_drgn": int(
                    len(
                        common_id
                    )
                ),
                "spearman_internal_vs_five": (
                    corr_if
                ),
                "spearman_internal_vs_drgn": (
                    corr_id
                ),
                "internal_has_positive_and_negative_states": int(
                    internal_has_sign_heterogeneity
                ),
                "drgn_has_positive_and_negative_states": int(
                    drgn_has_sign_heterogeneity
                ),
                "internal_drgn_state_sign_agreement_fraction": (
                    sign_agreement_fraction
                ),
            })

    return pd.DataFrame(
        rows
    )


def build_arms(
    *,
    stage9a,
    audit,
    mod43b,
    parent_model,
    parent_fallback,
    pc_prep,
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

    return {
        "z_d2": np.asarray(
            result[
                "z_d2"
            ],
            dtype=np.float64,
        ),
        "z_current": np.asarray(
            result[
                "z_final"
            ],
            dtype=np.float64,
        ),
        "z_9a": np.asarray(
            z_9a,
            dtype=np.float64,
        ),
        "raw": raw,
        "qc": qc,
    }


def main():
    args = parse_args()

    root = args.project_root.resolve()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 188)
    print(
        "STAGE 43D-11H — PROTEOCAST COMPONENT × D2DEEP INTERACTION AUDIT"
    )
    print("=" * 188)
    print("Final structural audit before training")
    print("Neural training: NONE")
    print("External selection: NONE")
    print("Hyperparameter grid: NONE")
    print("External threshold fitting: NONE")
    print(f"Device: {device}")
    print(f"Protocol: {PROTOCOL}")
    print(f"Seeds: {args.model_seeds}")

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

    pool = pd.read_csv(
        root
        / "data/processed/training/d2deep_training_pool_2200.csv"
    ).reset_index(
        drop=True
    )

    if len(
        pool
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
            pool
        )
    )

    complete_idx = np.where(
        complete_mask
    )[0].astype(
        np.int64
    )

    internal_df = (
        pool
        .iloc[
            complete_idx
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

    y_internal = (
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
        / "outputs/final/stage43d11h_component_d2_interaction"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    threshold_rows = []
    raw_rows = []
    normalized_rows = []

    print(
        "\n[1/5] FIVE-SEED INTERNAL-TRAIN STATE DEFINITION"
    )

    for seed in [
        int(
            x
        )
        for x in args.model_seeds
    ]:
        print(
            "\n"
            + "#" * 188
        )

        print(
            f"SEED {seed}"
        )

        print(
            "#" * 188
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
            pool
            .iloc[
                complete_idx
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
                training_pool=pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=(
                    X_training[
                        complete_idx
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

        arms_internal = build_arms(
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
            seed=seed,
            benchmark="internal",
            df=internal_df,
            result=result_internal,
            device=device,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        thresholds = fit_d2_state_thresholds(
            arms_internal[
                "z_d2"
            ],
            local_train,
        )

        scalers = fit_component_scalers(
            arms_internal[
                "raw"
            ],
            local_train,
        )

        threshold_rows.append({
            "seed": (
                seed
            ),
            **thresholds,
            **{
                f"{component}_mean": (
                    scalers[
                        component
                    ][
                        "mean"
                    ]
                )
                for component in PC_COMPONENTS
            },
            **{
                f"{component}_std": (
                    scalers[
                        component
                    ][
                        "std"
                    ]
                )
                for component in PC_COMPONENTS
            },
        })

        states_internal = assign_d2_state(
            arms_internal[
                "z_d2"
            ],
            thresholds,
        )

        raw_rows.extend(
            component_utility_rows(
                seed=seed,
                benchmark="internal",
                scope=(
                    "canonical_val_context_complete"
                ),
                y=(
                    y_internal[
                        local_val
                    ]
                ),
                states=(
                    states_internal[
                        local_val
                    ]
                ),
                raw=(
                    arms_internal[
                        "raw"
                    ].iloc[
                        np.where(
                            local_val
                        )[0]
                    ].reset_index(
                        drop=True
                    )
                ),
                scalers=(
                    scalers
                ),
                normalized=False,
            )
        )

        normalized_rows.extend(
            component_utility_rows(
                seed=seed,
                benchmark="internal",
                scope=(
                    "canonical_val_context_complete"
                ),
                y=(
                    y_internal[
                        local_val
                    ]
                ),
                states=(
                    states_internal[
                        local_val
                    ]
                ),
                raw=(
                    arms_internal[
                        "raw"
                    ].iloc[
                        np.where(
                            local_val
                        )[0]
                    ].reset_index(
                        drop=True
                    )
                ),
                scalers=(
                    scalers
                ),
                normalized=True,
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
                        pool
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

            states = assign_d2_state(
                arms[
                    "z_d2"
                ],
                thresholds,
            )

            scoped_raw = (
                arms[
                    "raw"
                ].iloc[
                    np.where(
                        mask
                    )[0]
                ].reset_index(
                    drop=True
                )
            )

            raw_rows.extend(
                component_utility_rows(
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
                    states=(
                        states[
                            mask
                        ]
                    ),
                    raw=(
                        scoped_raw
                    ),
                    scalers=(
                        scalers
                    ),
                    normalized=False,
                )
            )

            normalized_rows.extend(
                component_utility_rows(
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
                    states=(
                        states[
                            mask
                        ]
                    ),
                    raw=(
                        scoped_raw
                    ),
                    scalers=(
                        scalers
                    ),
                    normalized=True,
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

        print(
            "QC PASS | "
            f"source={arms_internal['qc']['source_reconstruction_max_abs_error']:.2e} | "
            f"|z| Q33/Q67={thresholds['q33_abs_logit']:.4f}/"
            f"{thresholds['q67_abs_logit']:.4f}"
        )

    print(
        "\n[2/5] RAW COMPONENT × D2 STATE"
    )

    raw_df = pd.DataFrame(
        raw_rows
    )

    raw_summary = aggregate_rows(
        raw_df
    )

    drgn_raw = raw_summary[
        raw_summary[
            "benchmark"
        ]
        == "drgn"
    ]

    print(
        "\nDRGN RAW COMPONENT STATE UTILITY"
    )

    print(
        drgn_raw[
            [
                "component",
                "d2_state",
                "n_mean",
                "positive_fraction",
                "signed_utility_mean",
                "helpful_fraction",
                "harmful_fraction",
            ]
        ]
        .sort_values(
            [
                "component",
                "d2_state",
            ]
        )
        .to_string(
            index=False
        )
    )

    print(
        "\n[3/5] NORMALIZED COMPONENT × D2 STATE"
    )

    norm_df = pd.DataFrame(
        normalized_rows
    )

    norm_summary = aggregate_rows(
        norm_df
    )

    drgn_norm = norm_summary[
        norm_summary[
            "benchmark"
        ]
        == "drgn"
    ]

    print(
        "\nDRGN NORMALIZED COMPONENT STATE UTILITY"
    )

    print(
        drgn_norm[
            [
                "component",
                "d2_state",
                "n_mean",
                "positive_fraction",
                "signed_utility_mean",
                "helpful_fraction",
                "harmful_fraction",
            ]
        ]
        .sort_values(
            [
                "component",
                "d2_state",
            ]
        )
        .to_string(
            index=False
        )
    )

    print(
        "\n[4/5] INTERACTION TRANSFER"
    )

    combined_summary = pd.concat(
        [
            raw_summary,
            norm_summary,
        ],
        ignore_index=True,
    )

    transfer_df = build_transfer_summary(
        combined_summary
    )

    print(
        transfer_df.to_string(
            index=False
        )
    )

    print(
        "\n[5/5] SAVE + TRAINING ROUTE"
    )

    threshold_df = pd.DataFrame(
        threshold_rows
    )

    threshold_df.to_csv(
        out_root
        / "per_seed_d2_state_thresholds.csv",
        index=False,
    )

    raw_df.to_csv(
        out_root
        / "per_seed_component_state_utility_raw.csv",
        index=False,
    )

    norm_df.to_csv(
        out_root
        / "per_seed_component_state_utility_normalized.csv",
        index=False,
    )

    raw_summary.to_csv(
        out_root
        / "component_state_utility_raw_summary.csv",
        index=False,
    )

    norm_summary.to_csv(
        out_root
        / "component_state_utility_normalized_summary.csv",
        index=False,
    )

    transfer_df.to_csv(
        out_root
        / "component_interaction_transfer.csv",
        index=False,
    )

    # Pre-specified architecture routing:
    # strong interaction support requires at least two components in the
    # normalized view to:
    #   - show positive/negative state heterogeneity internally,
    #   - preserve positive/negative state heterogeneity on DRGN,
    #   - have positive Internal-vs-DRGN state-pattern correlation,
    #   - and >= 0.5 sign agreement across comparable states.
    norm_transfer = transfer_df[
        transfer_df[
            "view"
        ]
        == "normalized"
    ].copy()

    supported_components = []

    for _, row in norm_transfer.iterrows():
        corr = row[
            "spearman_internal_vs_drgn"
        ]

        sign_agree = row[
            "internal_drgn_state_sign_agreement_fraction"
        ]

        supported = bool(
            int(
                row[
                    "internal_has_positive_and_negative_states"
                ]
            )
            == 1
            and int(
                row[
                    "drgn_has_positive_and_negative_states"
                ]
            )
            == 1
            and np.isfinite(
                corr
            )
            and float(
                corr
            )
            > 0.0
            and np.isfinite(
                sign_agree
            )
            and float(
                sign_agree
            )
            >= 0.5
        )

        if supported:
            supported_components.append(
                str(
                    row[
                        "component"
                    ]
                )
            )

    interaction_supported = (
        len(
            supported_components
        )
        >= 2
    )

    if interaction_supported:
        verdict = (
            "COMPONENT_D2_INTERACTION_SUPPORTED"
        )

        next_stage = (
            "Stage12A Context-Adaptive Multi-Component ProteoCast Expert"
        )

        interpretation = (
            "At least two ProteoCast components show state-dependent utility "
            "patterns whose sign/ordering partially transfers from Internal "
            "to DRGN. Stage12A should let D2Deep mutation state condition the "
            "relative contribution of Evolution/Structure/Core/Semantic."
        )

    else:
        verdict = (
            "COMPONENT_D2_INTERACTION_WEAK_OR_NONTRANSFERABLE"
        )

        next_stage = (
            "Stage12A Regularized Multi-Component ProteoCast Expert"
        )

        interpretation = (
            "The six-state component-utility patterns are not sufficiently "
            "stable across domains to justify hard state-conditioned rules. "
            "Stage12A should still separate ProteoCast components into "
            "specialized branches, but use regularized soft fusion rather "
            "than hand-coded state-specific weights."
        )

    summary = {
        "stage": (
            "43D-11H"
        ),
        "experiment": (
            "ProteoCast Component × D2Deep Interaction Audit"
        ),
        "final_structural_audit_before_training": True,
        "neural_training": False,
        "external_selection": False,
        "hyperparameter_grid": False,
        "external_threshold_fitting": False,
        "state_definition": (
            "D2Deep predicted side × train-only |z_D2| Q33/Q67 confidence"
        ),
        "component_views": [
            "raw",
            "internal-train standardized",
        ],
        "supported_components": (
            supported_components
        ),
        "verdict": (
            verdict
        ),
        "interpretation": (
            interpretation
        ),
        "next_stage": (
            next_stage
        ),
        "audit_stop_rule": (
            "After Stage43D-11H, stop structural audits and begin Stage12A training."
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
            "post-hoc utility measurement only; no state definition, fitting, "
            "selection, threshold tuning, or hyperparameter tuning"
        ),
    }

    (
        out_root
        / "stage43d11h_summary.json"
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
