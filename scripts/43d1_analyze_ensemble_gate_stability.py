#!/usr/bin/env python3
# -*- coding: utf-8 -*-

r"""
================================================================================
Stage 43D-1 — Five-Seed Ensemble + Gate Stability Audit
================================================================================

目的
----
Stage43C 已经证明：
1) Ranking + Preserve 能在 internal canonical validation 上稳定改善 ranking；
2) 5/5 seeds 都能学习出 Gate；
3) 但 DRGN Mutation-Unseen 的 AUROC/AUPRC 平均仍略低于 D2Deep；
4) Stage43C Gate 在 external benchmark 上存在明显跨 seed 波动。

因此本阶段不训练任何模型，只回答两个问题：

    Q1. DRGN ranking gap 主要来自 seed variance，
        还是来自更稳定的 cross-domain gap？

    Q2. Gate disagreement 是否与 harmful correction / ranking instability 有关？

本脚本完全读取 Stage43C 已保存预测：
    outputs/final/stage43c_rank_preserve_safegate/seedXX/
        five_gene_predictions.csv
        drgn_predictions.csv

不训练、不调参、不调用外部标签做模型选择。

公平 Ensemble
-------------
对三个模型统一做相同 ensemble：

    D2Deep
    CurrentBioD2Deep
    SafeGate43C

Primary ensemble:
    mean probability across seeds

Sensitivity:
    mean logit across seeds -> sigmoid

因此不能只给 BioD2Deep 做 ensemble 而不给 D2Deep 做。

主要输出
--------
outputs/final/stage43d1_ensemble_stability/
    ensemble_metrics.csv
    ensemble_deltas.csv
    mean_single_seed_metrics.csv
    mean_single_seed_deltas.csv
    ensemble_gain_over_mean_seed.csv
    per_mutation_ensemble.csv
    gate_stability_transition_summary.csv
    gate_stability_quartile_metrics.csv
    seed_variance_diagnosis.json
    stage43d1_summary.json

SVG
---
svg/
    stage43d1_ensemble_delta.svg
    stage43d1_seed_variance_gain.svg
    stage43d1_drgn_gate_stability_transition.svg

运行
----
python .\scripts\43d1_analyze_ensemble_gate_stability.py
================================================================================
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


# =============================================================================
# 0. Fixed contract
# =============================================================================

SEEDS = [42, 43, 44, 45, 46]
THRESHOLD = 0.5

EXPECTED = {
    "five_gene": {
        "all": 594,
        "unseen": 461,
        "seen": 133,
    },
    "drgn": {
        "all": 2578,
        "unseen": 1662,
        "seen": 916,
    },
}

PROB_COLS = {
    "D2Deep": "d2deep_probability",
    "CurrentBioD2Deep": "current_biod2deep_probability",
    "SafeGate43C": "safegate43c_probability",
}

GATE_COL = "safegate43c_g"

METRICS = [
    "bce_loss",
    "roc_auc",
    "pr_auc",
    "f1",
    "mcc",
    "accuracy",
    "precision",
    "recall",
    "specificity",
]


# =============================================================================
# 1. CLI
# =============================================================================

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )

    ap.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=SEEDS,
    )

    return ap.parse_args()


# =============================================================================
# 2. Numeric helpers
# =============================================================================

def stable_logit(p, eps=1e-7):
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sigmoid_np(z):
    z = np.asarray(z, dtype=np.float64)

    out = np.empty_like(z)

    pos = z >= 0

    out[pos] = (
        1.0
        / (
            1.0
            + np.exp(
                -z[pos]
            )
        )
    )

    ez = np.exp(
        z[~pos]
    )

    out[~pos] = (
        ez
        / (
            1.0
            + ez
        )
    )

    return out


def bce_prob(y, p, eps=1e-7):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)

    p = np.clip(
        p,
        eps,
        1.0 - eps,
    )

    return float(
        -np.mean(
            y * np.log(p)
            + (
                1.0 - y
            )
            * np.log(
                1.0 - p
            )
        )
    )


def metrics(y, p):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)

    pred = (
        p
        >= THRESHOLD
    ).astype(
        np.int64
    )

    tn, fp, fn, tp = (
        confusion_matrix(
            y,
            pred,
            labels=[0, 1],
        ).ravel()
    )

    return {
        "n": int(
            len(y)
        ),
        "label0": int(
            (
                y == 0
            ).sum()
        ),
        "label1": int(
            (
                y == 1
            ).sum()
        ),
        "bce_loss": (
            bce_prob(
                y,
                p,
            )
        ),
        "roc_auc": (
            float(
                roc_auc_score(
                    y,
                    p,
                )
            )
            if len(
                np.unique(y)
            ) == 2
            else float("nan")
        ),
        "pr_auc": (
            float(
                average_precision_score(
                    y,
                    p,
                )
            )
            if len(
                np.unique(y)
            ) == 2
            else float("nan")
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
        "specificity": (
            float(
                tn
                / (
                    tn + fp
                )
            )
            if (
                tn + fp
            )
            else float("nan")
        ),
    }


def smd(a, b):
    """
    Standardized mean difference:
        mean(a)-mean(b) / pooled SD
    """
    a = np.asarray(
        a,
        dtype=np.float64,
    )

    b = np.asarray(
        b,
        dtype=np.float64,
    )

    a = a[
        np.isfinite(a)
    ]

    b = b[
        np.isfinite(b)
    ]

    if (
        len(a) < 2
        or len(b) < 2
    ):
        return float("nan")

    va = np.var(
        a,
        ddof=1,
    )

    vb = np.var(
        b,
        ddof=1,
    )

    pooled = math.sqrt(
        (
            (
                len(a) - 1
            ) * va
            + (
                len(b) - 1
            ) * vb
        )
        / (
            len(a)
            + len(b)
            - 2
        )
    )

    if pooled < 1e-12:
        return 0.0

    return float(
        (
            np.mean(a)
            - np.mean(b)
        )
        / pooled
    )


# =============================================================================
# 3. Load / identity contracts
# =============================================================================

def require_columns(
    df: pd.DataFrame,
    cols: List[str],
    name: str,
):
    missing = [
        c
        for c
        in cols
        if c
        not in df.columns
    ]

    if missing:
        raise KeyError(
            f"{name} missing columns: {missing}"
        )


def choose_identity_column(
    df: pd.DataFrame,
    dataset: str,
) -> str:
    """
    Stage43C predictions should preserve mutation_key.
    DRGN also usually contains feature_row.

    We prefer mutation_key because the audit is mutation-level.
    """
    candidates = [
        "mutation_key",
        "_mutation_key",
    ]

    for c in candidates:
        if (
            c in df.columns
            and not df[c].isna().any()
            and df[c].astype(str).nunique()
            == len(df)
        ):
            return c

    if (
        dataset == "drgn"
        and "feature_row"
        in df.columns
        and df["feature_row"].nunique()
        == len(df)
    ):
        return "feature_row"

    # Last safe fallback: exact row index,
    # only after seed-to-seed metadata equality is checked.
    return "__row_index__"


def load_one_seed(
    root: Path,
    dataset: str,
    seed: int,
) -> pd.DataFrame:
    base = (
        root
        / "outputs/final"
        / "stage43c_rank_preserve_safegate"
        / f"seed{seed}"
    )

    filename = (
        "five_gene_predictions.csv"
        if dataset == "five_gene"
        else "drgn_predictions.csv"
    )

    path = (
        base
        / filename
    )

    if not path.exists():
        raise FileNotFoundError(
            path
        )

    df = pd.read_csv(
        path
    ).reset_index(
        drop=True
    )

    require_columns(
        df,
        [
            "binary_label",
            "generalization_membership",
            *PROB_COLS.values(),
            GATE_COL,
        ],
        f"{dataset} seed{seed}",
    )

    expected_n = (
        EXPECTED[
            dataset
        ][
            "all"
        ]
    )

    if len(df) != expected_n:
        raise RuntimeError(
            f"{dataset} seed{seed}: "
            f"expected {expected_n}, got {len(df)}"
        )

    for col in PROB_COLS.values():
        x = pd.to_numeric(
            df[col],
            errors="raise",
        ).to_numpy(
            np.float64
        )

        if (
            not np.isfinite(x).all()
            or np.any(
                x < 0
            )
            or np.any(
                x > 1
            )
        ):
            raise ValueError(
                f"{dataset} seed{seed}: invalid probability column {col}"
            )

    g = pd.to_numeric(
        df[
            GATE_COL
        ],
        errors="raise",
    ).to_numpy(
        np.float64
    )

    if (
        not np.isfinite(g).all()
        or np.any(
            g < -1e-8
        )
        or np.any(
            g > 1.0 + 1e-8
        )
    ):
        raise ValueError(
            f"{dataset} seed{seed}: invalid gate values."
        )

    df[
        "_seed"
    ] = int(
        seed
    )

    df[
        "__row_index__"
    ] = np.arange(
        len(df),
        dtype=np.int64,
    )

    return df


def load_dataset_all_seeds(
    root: Path,
    dataset: str,
    seeds: List[int],
) -> Tuple[pd.DataFrame, str]:
    frames = [
        load_one_seed(
            root,
            dataset,
            seed,
        )
        for seed
        in seeds
    ]

    id_col = (
        choose_identity_column(
            frames[0],
            dataset,
        )
    )

    base = (
        frames[0]
        .copy()
    )

    base_ids = (
        base[
            id_col
        ]
        .astype(str)
        .to_numpy()
    )

    base_y = (
        pd.to_numeric(
            base[
                "binary_label"
            ],
            errors="raise",
        )
        .astype(int)
        .to_numpy()
    )

    base_membership = (
        base[
            "generalization_membership"
        ]
        .astype(str)
        .to_numpy()
    )

    for df in frames[1:]:
        ids = (
            df[
                id_col
            ]
            .astype(str)
            .to_numpy()
        )

        y = (
            pd.to_numeric(
                df[
                    "binary_label"
                ],
                errors="raise",
            )
            .astype(int)
            .to_numpy()
        )

        membership = (
            df[
                "generalization_membership"
            ]
            .astype(str)
            .to_numpy()
        )

        if not np.array_equal(
            ids,
            base_ids,
        ):
            raise RuntimeError(
                f"{dataset}: row identity/order differs across seeds."
            )

        if not np.array_equal(
            y,
            base_y,
        ):
            raise RuntimeError(
                f"{dataset}: labels differ across seeds."
            )

        if not np.array_equal(
            membership,
            base_membership,
        ):
            raise RuntimeError(
                f"{dataset}: membership differs across seeds."
            )

    stacked = pd.concat(
        frames,
        ignore_index=True,
    )

    return (
        stacked,
        id_col,
    )


# =============================================================================
# 4. Scope contract
# =============================================================================

def scope_masks(
    one_seed_df: pd.DataFrame,
    dataset: str,
) -> Dict[str, np.ndarray]:
    membership = (
        one_seed_df[
            "generalization_membership"
        ]
        .astype(str)
        .str.strip()
    )

    unseen = (
        membership
        == "seen_protein_unseen_mutation"
    ).to_numpy(
        bool
    )

    seen = (
        ~unseen
    )

    # Strong contract.
    if (
        int(
            unseen.sum()
        )
        != EXPECTED[
            dataset
        ][
            "unseen"
        ]
    ):
        counts = (
            membership
            .value_counts(
                dropna=False
            )
        )

        raise RuntimeError(
            f"{dataset}: unseen membership contract failed.\n"
            f"{counts.to_string()}"
        )

    if (
        int(
            seen.sum()
        )
        != EXPECTED[
            dataset
        ][
            "seen"
        ]
    ):
        raise RuntimeError(
            f"{dataset}: seen count mismatch "
            f"{int(seen.sum())}"
        )

    return {
        "all": np.ones(
            len(
                one_seed_df
            ),
            dtype=bool,
        ),
        "unseen": unseen,
        "seen": seen,
    }


# =============================================================================
# 5. Build per-mutation ensemble table
# =============================================================================

def build_ensemble_table(
    stacked: pd.DataFrame,
    dataset: str,
    id_col: str,
    seeds: List[int],
) -> pd.DataFrame:
    first = (
        stacked[
            stacked[
                "_seed"
            ]
            == seeds[0]
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    id_order = (
        first[
            id_col
        ]
        .astype(str)
        .to_numpy()
    )

    out = first.copy()

    # Keep only one metadata copy before adding ensemble fields.
    for model, pcol in PROB_COLS.items():
        matrix = []

        for seed in seeds:
            sub = (
                stacked[
                    stacked[
                        "_seed"
                    ]
                    == seed
                ]
                .copy()
                .reset_index(
                    drop=True
                )
            )

            if not np.array_equal(
                sub[
                    id_col
                ]
                .astype(str)
                .to_numpy(),
                id_order,
            ):
                raise AssertionError(
                    f"{dataset}: seed {seed} row order drift."
                )

            matrix.append(
                pd.to_numeric(
                    sub[
                        pcol
                    ],
                    errors="raise",
                ).to_numpy(
                    np.float64
                )
            )

        P = np.vstack(
            matrix
        )

        Z = stable_logit(
            P
        )

        # Primary: average probability
        out[
            f"{model}_ensemble_probability"
        ] = np.mean(
            P,
            axis=0,
        )

        # Sensitivity: average logit then sigmoid
        mean_z = np.mean(
            Z,
            axis=0,
        )

        out[
            f"{model}_ensemble_logitmean_probability"
        ] = sigmoid_np(
            mean_z
        )

        out[
            f"{model}_probability_sd"
        ] = np.std(
            P,
            axis=0,
            ddof=1,
        )

        out[
            f"{model}_logit_sd"
        ] = np.std(
            Z,
            axis=0,
            ddof=1,
        )

    # Gate matrix
    G = []

    # Stage43C correction = z_stage43c - z_d2
    corrections = []

    for seed in seeds:
        sub = (
            stacked[
                stacked[
                    "_seed"
                ]
                == seed
            ]
            .copy()
            .reset_index(
                drop=True
            )
        )

        G.append(
            pd.to_numeric(
                sub[
                    GATE_COL
                ],
                errors="raise",
            ).to_numpy(
                np.float64
            )
        )

        z_d = stable_logit(
            pd.to_numeric(
                sub[
                    PROB_COLS[
                        "D2Deep"
                    ]
                ],
                errors="raise",
            ).to_numpy(
                np.float64
            )
        )

        z_s = stable_logit(
            pd.to_numeric(
                sub[
                    PROB_COLS[
                        "SafeGate43C"
                    ]
                ],
                errors="raise",
            ).to_numpy(
                np.float64
            )
        )

        corrections.append(
            z_s
            - z_d
        )

    G = np.vstack(
        G
    )

    C = np.vstack(
        corrections
    )

    out[
        "gate_mean"
    ] = np.mean(
        G,
        axis=0,
    )

    out[
        "gate_sd"
    ] = np.std(
        G,
        axis=0,
        ddof=1,
    )

    out[
        "gate_min"
    ] = np.min(
        G,
        axis=0,
    )

    out[
        "gate_max"
    ] = np.max(
        G,
        axis=0,
    )

    out[
        "correction_logit_mean"
    ] = np.mean(
        C,
        axis=0,
    )

    out[
        "correction_logit_sd"
    ] = np.std(
        C,
        axis=0,
        ddof=1,
    )

    # Fraction of seeds whose correction direction agrees with ensemble direction.
    mean_sign = np.sign(
        np.mean(
            C,
            axis=0,
        )
    )

    sign_matrix = np.sign(
        C
    )

    agreement = np.mean(
        sign_matrix
        == mean_sign[
            None,
            :
        ],
        axis=0,
    )

    # Exact-zero mean correction gets agreement=1 only if all correction zeros;
    # otherwise use 0.5 as neutral.
    zero_mean = (
        mean_sign
        == 0
    )

    if np.any(
        zero_mean
    ):
        all_zero = (
            np.abs(
                C[
                    :,
                    zero_mean
                ]
            )
            < 1e-12
        ).all(
            axis=0
        )

        agreement[
            zero_mean
        ] = np.where(
            all_zero,
            1.0,
            0.5,
        )

    out[
        "correction_direction_agreement"
    ] = agreement

    out[
        "dataset"
    ] = dataset

    return out


# =============================================================================
# 6. Single-seed and ensemble metrics
# =============================================================================

def metric_rows_for_stacked(
    stacked: pd.DataFrame,
    dataset: str,
    seeds: List[int],
):
    rows = []

    for seed in seeds:
        sub = (
            stacked[
                stacked[
                    "_seed"
                ]
                == seed
            ]
            .copy()
            .reset_index(
                drop=True
            )
        )

        masks = scope_masks(
            sub,
            dataset,
        )

        y = pd.to_numeric(
            sub[
                "binary_label"
            ],
            errors="raise",
        ).to_numpy(
            np.int64
        )

        for scope, mask in masks.items():
            for model, pcol in PROB_COLS.items():
                m = metrics(
                    y[
                        mask
                    ],
                    pd.to_numeric(
                        sub.loc[
                            mask,
                            pcol,
                        ],
                        errors="raise",
                    ).to_numpy(
                        np.float64
                    ),
                )

                rows.append({
                    "dataset": dataset,
                    "seed": int(
                        seed
                    ),
                    "scope": scope,
                    "model": model,
                    **m,
                })

    return pd.DataFrame(
        rows
    )


def ensemble_metric_rows(
    ensemble_df: pd.DataFrame,
    dataset: str,
):
    rows = []

    masks = scope_masks(
        ensemble_df,
        dataset,
    )

    y = pd.to_numeric(
        ensemble_df[
            "binary_label"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    for method in [
        "probability_mean",
        "logit_mean",
    ]:
        for scope, mask in masks.items():
            for model in PROB_COLS:
                if (
                    method
                    == "probability_mean"
                ):
                    pcol = (
                        f"{model}_ensemble_probability"
                    )
                else:
                    pcol = (
                        f"{model}_ensemble_logitmean_probability"
                    )

                p = pd.to_numeric(
                    ensemble_df.loc[
                        mask,
                        pcol,
                    ],
                    errors="raise",
                ).to_numpy(
                    np.float64
                )

                m = metrics(
                    y[
                        mask
                    ],
                    p,
                )

                rows.append({
                    "dataset": dataset,
                    "ensemble_method": method,
                    "scope": scope,
                    "model": model,
                    **m,
                })

    return pd.DataFrame(
        rows
    )


def mean_single_seed_metrics(
    per_seed: pd.DataFrame,
):
    rows = []

    for keys, sub in per_seed.groupby(
        [
            "dataset",
            "scope",
            "model",
        ],
        sort=False,
    ):
        row = {
            "dataset": keys[0],
            "scope": keys[1],
            "model": keys[2],
            "n_seeds": int(
                sub[
                    "seed"
                ].nunique()
            ),
            "n": int(
                sub[
                    "n"
                ].iloc[
                    0
                ]
            ),
        }

        for metric in METRICS:
            row[
                f"{metric}_mean"
            ] = float(
                sub[
                    metric
                ].mean()
            )

            row[
                f"{metric}_sd"
            ] = float(
                sub[
                    metric
                ].std(
                    ddof=1
                )
            )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def pair_deltas(
    metric_df: pd.DataFrame,
    *,
    ensemble: bool,
):
    rows = []

    group_cols = (
        [
            "dataset",
            "ensemble_method",
            "scope",
        ]
        if ensemble
        else [
            "dataset",
            "scope",
        ]
    )

    for keys, sub in metric_df.groupby(
        group_cols,
        sort=False,
    ):
        sub = sub.set_index(
            "model"
        )

        if (
            "D2Deep"
            not in sub.index
        ):
            continue

        for model in [
            "CurrentBioD2Deep",
            "SafeGate43C",
        ]:
            if model not in sub.index:
                continue

            rec = {}

            if ensemble:
                rec[
                    "dataset"
                ] = keys[0]

                rec[
                    "ensemble_method"
                ] = keys[1]

                rec[
                    "scope"
                ] = keys[2]
            else:
                rec[
                    "dataset"
                ] = keys[0]

                rec[
                    "scope"
                ] = keys[1]

            rec[
                "comparison"
            ] = (
                f"{model}_minus_D2Deep"
            )

            for metric in METRICS:
                rec[
                    f"delta_{metric}"
                ] = (
                    float(
                        sub.loc[
                            model,
                            metric,
                        ]
                    )
                    - float(
                        sub.loc[
                            "D2Deep",
                            metric,
                        ]
                    )
                )

            rows.append(
                rec
            )

        # Stage43C vs CurrentBio
        if (
            "CurrentBioD2Deep"
            in sub.index
            and "SafeGate43C"
            in sub.index
        ):
            rec = {}

            if ensemble:
                rec[
                    "dataset"
                ] = keys[0]

                rec[
                    "ensemble_method"
                ] = keys[1]

                rec[
                    "scope"
                ] = keys[2]
            else:
                rec[
                    "dataset"
                ] = keys[0]

                rec[
                    "scope"
                ] = keys[1]

            rec[
                "comparison"
            ] = (
                "SafeGate43C_minus_CurrentBioD2Deep"
            )

            for metric in METRICS:
                rec[
                    f"delta_{metric}"
                ] = (
                    float(
                        sub.loc[
                            "SafeGate43C",
                            metric,
                        ]
                    )
                    - float(
                        sub.loc[
                            "CurrentBioD2Deep",
                            metric,
                        ]
                    )
                )

            rows.append(
                rec
            )

    return pd.DataFrame(
        rows
    )


def mean_single_seed_deltas(
    per_seed: pd.DataFrame,
):
    # Compute paired delta inside each seed first.
    rows = []

    for keys, sub in per_seed.groupby(
        [
            "dataset",
            "seed",
            "scope",
        ],
        sort=False,
    ):
        sub = sub.set_index(
            "model"
        )

        for model in [
            "CurrentBioD2Deep",
            "SafeGate43C",
        ]:
            rec = {
                "dataset": keys[0],
                "seed": int(
                    keys[1]
                ),
                "scope": keys[2],
                "comparison": (
                    f"{model}_minus_D2Deep"
                ),
            }

            for metric in METRICS:
                rec[
                    f"delta_{metric}"
                ] = (
                    float(
                        sub.loc[
                            model,
                            metric,
                        ]
                    )
                    - float(
                        sub.loc[
                            "D2Deep",
                            metric,
                        ]
                    )
                )

            rows.append(
                rec
            )

        rec = {
            "dataset": keys[0],
            "seed": int(
                keys[1]
            ),
            "scope": keys[2],
            "comparison": (
                "SafeGate43C_minus_CurrentBioD2Deep"
            ),
        }

        for metric in METRICS:
            rec[
                f"delta_{metric}"
            ] = (
                float(
                    sub.loc[
                        "SafeGate43C",
                        metric,
                    ]
                )
                - float(
                    sub.loc[
                        "CurrentBioD2Deep",
                        metric,
                    ]
                )
            )

        rows.append(
            rec
        )

    paired = pd.DataFrame(
        rows
    )

    agg_rows = []

    for keys, sub in paired.groupby(
        [
            "dataset",
            "scope",
            "comparison",
        ],
        sort=False,
    ):
        rec = {
            "dataset": keys[0],
            "scope": keys[1],
            "comparison": keys[2],
            "n_seeds": int(
                sub[
                    "seed"
                ].nunique()
            ),
        }

        for metric in METRICS:
            c = (
                f"delta_{metric}"
            )

            rec[
                f"{c}_mean"
            ] = float(
                sub[
                    c
                ].mean()
            )

            rec[
                f"{c}_sd"
            ] = float(
                sub[
                    c
                ].std(
                    ddof=1
                )
            )

        agg_rows.append(
            rec
        )

    return (
        paired,
        pd.DataFrame(
            agg_rows
        ),
    )


# =============================================================================
# 7. Gate stability / transition audit
# =============================================================================

def transition_labels(
    y,
    p_base,
    p_new,
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    a = (
        np.asarray(
            p_base
        )
        >= THRESHOLD
    ).astype(
        np.int64
    )

    b = (
        np.asarray(
            p_new
        )
        >= THRESHOLD
    ).astype(
        np.int64
    )

    labels = []

    for yi, ai, bi in zip(
        y,
        a,
        b,
    ):
        if (
            yi == 1
            and ai == 0
            and bi == 1
        ):
            labels.append(
                "FN_to_TP"
            )
        elif (
            yi == 0
            and ai == 1
            and bi == 0
        ):
            labels.append(
                "FP_to_TN"
            )
        elif (
            yi == 1
            and ai == 1
            and bi == 0
        ):
            labels.append(
                "TP_to_FN"
            )
        elif (
            yi == 0
            and ai == 0
            and bi == 1
        ):
            labels.append(
                "TN_to_FP"
            )
        elif (
            ai == yi
            and bi == yi
        ):
            labels.append(
                "stable_correct"
            )
        elif (
            ai != yi
            and bi != yi
        ):
            labels.append(
                "stable_wrong"
            )
        else:
            labels.append(
                "other"
            )

    return np.asarray(
        labels,
        dtype=object,
    )


def add_transition_columns(
    ensemble_df: pd.DataFrame,
):
    out = ensemble_df.copy()

    y = pd.to_numeric(
        out[
            "binary_label"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    p_d = out[
        "D2Deep_ensemble_probability"
    ].to_numpy(
        np.float64
    )

    p_c = out[
        "CurrentBioD2Deep_ensemble_probability"
    ].to_numpy(
        np.float64
    )

    p_s = out[
        "SafeGate43C_ensemble_probability"
    ].to_numpy(
        np.float64
    )

    out[
        "transition_stage_vs_d2deep"
    ] = transition_labels(
        y,
        p_d,
        p_s,
    )

    out[
        "transition_current_vs_d2deep"
    ] = transition_labels(
        y,
        p_d,
        p_c,
    )

    # Current -> Stage transition:
    out[
        "transition_stage_vs_current"
    ] = transition_labels(
        y,
        p_c,
        p_s,
    )

    return out


def gate_transition_summary(
    ensemble_df: pd.DataFrame,
    dataset: str,
):
    masks = scope_masks(
        ensemble_df,
        dataset,
    )

    unseen = (
        ensemble_df[
            masks[
                "unseen"
            ]
        ]
        .copy()
    )

    rows = []

    for transition, sub in unseen.groupby(
        "transition_stage_vs_d2deep",
        sort=False,
    ):
        rows.append({
            "dataset": dataset,
            "scope": "unseen",
            "transition": transition,
            "n": int(
                len(sub)
            ),
            "gate_mean_mean": float(
                sub[
                    "gate_mean"
                ].mean()
            ),
            "gate_sd_mean": float(
                sub[
                    "gate_sd"
                ].mean()
            ),
            "gate_sd_median": float(
                sub[
                    "gate_sd"
                ].median()
            ),
            "stage_probability_sd_mean": float(
                sub[
                    "SafeGate43C_probability_sd"
                ].mean()
            ),
            "correction_logit_sd_mean": float(
                sub[
                    "correction_logit_sd"
                ].mean()
            ),
            "correction_direction_agreement_mean": float(
                sub[
                    "correction_direction_agreement"
                ].mean()
            ),
        })

    # Explicit rescued vs harmed effect size.
    rescued = unseen[
        unseen[
            "transition_stage_vs_d2deep"
        ].isin(
            [
                "FN_to_TP",
                "FP_to_TN",
            ]
        )
    ]

    harmed = unseen[
        unseen[
            "transition_stage_vs_d2deep"
        ].isin(
            [
                "TP_to_FN",
                "TN_to_FP",
            ]
        )
    ]

    effect = {
        "dataset": dataset,
        "scope": "unseen",
        "n_rescued": int(
            len(
                rescued
            )
        ),
        "n_harmed": int(
            len(
                harmed
            )
        ),
        "gate_sd_smd_rescued_minus_harmed": smd(
            rescued[
                "gate_sd"
            ],
            harmed[
                "gate_sd"
            ],
        ),
        "prediction_sd_smd_rescued_minus_harmed": smd(
            rescued[
                "SafeGate43C_probability_sd"
            ],
            harmed[
                "SafeGate43C_probability_sd"
            ],
        ),
        "correction_sd_smd_rescued_minus_harmed": smd(
            rescued[
                "correction_logit_sd"
            ],
            harmed[
                "correction_logit_sd"
            ],
        ),
        "direction_agreement_smd_rescued_minus_harmed": smd(
            rescued[
                "correction_direction_agreement"
            ],
            harmed[
                "correction_direction_agreement"
            ],
        ),
    }

    return (
        pd.DataFrame(
            rows
        ),
        effect,
    )


def stability_quartile_metrics(
    ensemble_df: pd.DataFrame,
    dataset: str,
):
    masks = scope_masks(
        ensemble_df,
        dataset,
    )

    unseen = (
        ensemble_df[
            masks[
                "unseen"
            ]
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    q25 = float(
        unseen[
            "gate_sd"
        ].quantile(
            0.25
        )
    )

    q75 = float(
        unseen[
            "gate_sd"
        ].quantile(
            0.75
        )
    )

    groups = {
        "stable_bottom25": (
            unseen[
                "gate_sd"
            ]
            <= q25
        ).to_numpy(
            bool
        ),
        "unstable_top25": (
            unseen[
                "gate_sd"
            ]
            >= q75
        ).to_numpy(
            bool
        ),
    }

    y = pd.to_numeric(
        unseen[
            "binary_label"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    rows = []

    for group_name, mask in groups.items():
        if (
            int(
                mask.sum()
            )
            < 10
        ):
            continue

        model_metrics = {}

        for model in PROB_COLS:
            p = unseen.loc[
                mask,
                f"{model}_ensemble_probability",
            ].to_numpy(
                np.float64
            )

            model_metrics[
                model
            ] = metrics(
                y[
                    mask
                ],
                p,
            )

        for model in [
            "CurrentBioD2Deep",
            "SafeGate43C",
        ]:
            rec = {
                "dataset": dataset,
                "scope": "unseen",
                "stability_group": group_name,
                "n": int(
                    mask.sum()
                ),
                "gate_sd_q25": q25,
                "gate_sd_q75": q75,
                "comparison": (
                    f"{model}_minus_D2Deep"
                ),
            }

            for metric in METRICS:
                rec[
                    f"delta_{metric}"
                ] = (
                    model_metrics[
                        model
                    ][
                        metric
                    ]
                    - model_metrics[
                        "D2Deep"
                    ][
                        metric
                    ]
                )

            rows.append(
                rec
            )

    return pd.DataFrame(
        rows
    )


# =============================================================================
# 8. Ensemble gain over mean single-seed
# =============================================================================

def ensemble_gain_table(
    ensemble_metrics: pd.DataFrame,
    mean_seed_metrics: pd.DataFrame,
):
    primary = (
        ensemble_metrics[
            ensemble_metrics[
                "ensemble_method"
            ]
            == "probability_mean"
        ]
        .copy()
    )

    rows = []

    for _, ens in primary.iterrows():
        sub = mean_seed_metrics[
            (
                mean_seed_metrics[
                    "dataset"
                ]
                == ens[
                    "dataset"
                ]
            )
            & (
                mean_seed_metrics[
                    "scope"
                ]
                == ens[
                    "scope"
                ]
            )
            & (
                mean_seed_metrics[
                    "model"
                ]
                == ens[
                    "model"
                ]
            )
        ]

        if len(
            sub
        ) != 1:
            raise RuntimeError(
                "Mean-seed metric matching failed."
            )

        meanrow = (
            sub.iloc[
                0
            ]
        )

        rec = {
            "dataset": ens[
                "dataset"
            ],
            "scope": ens[
                "scope"
            ],
            "model": ens[
                "model"
            ],
        }

        for metric in METRICS:
            rec[
                f"ensemble_{metric}"
            ] = float(
                ens[
                    metric
                ]
            )

            rec[
                f"mean_single_seed_{metric}"
            ] = float(
                meanrow[
                    f"{metric}_mean"
                ]
            )

            rec[
                f"ensemble_gain_{metric}"
            ] = (
                float(
                    ens[
                        metric
                    ]
                )
                - float(
                    meanrow[
                        f"{metric}_mean"
                    ]
                )
            )

        rows.append(
            rec
        )

    return pd.DataFrame(
        rows
    )


# =============================================================================
# 9. Diagnosis
# =============================================================================

def diagnose_seed_variance(
    ensemble_deltas: pd.DataFrame,
    mean_seed_delta: pd.DataFrame,
):
    ens = ensemble_deltas[
        (
            ensemble_deltas[
                "dataset"
            ]
            == "drgn"
        )
        & (
            ensemble_deltas[
                "scope"
            ]
            == "unseen"
        )
        & (
            ensemble_deltas[
                "ensemble_method"
            ]
            == "probability_mean"
        )
        & (
            ensemble_deltas[
                "comparison"
            ]
            == "SafeGate43C_minus_D2Deep"
        )
    ]

    mean = mean_seed_delta[
        (
            mean_seed_delta[
                "dataset"
            ]
            == "drgn"
        )
        & (
            mean_seed_delta[
                "scope"
            ]
            == "unseen"
        )
        & (
            mean_seed_delta[
                "comparison"
            ]
            == "SafeGate43C_minus_D2Deep"
        )
    ]

    if len(
        ens
    ) != 1 or len(
        mean
    ) != 1:
        raise RuntimeError(
            "Could not locate DRGN unseen diagnosis rows."
        )

    ens = ens.iloc[
        0
    ]

    mean = mean.iloc[
        0
    ]

    ens_auc = float(
        ens[
            "delta_roc_auc"
        ]
    )

    ens_pr = float(
        ens[
            "delta_pr_auc"
        ]
    )

    mean_auc = float(
        mean[
            "delta_roc_auc_mean"
        ]
    )

    mean_pr = float(
        mean[
            "delta_pr_auc_mean"
        ]
    )

    auc_recovery = (
        ens_auc
        - mean_auc
    )

    pr_recovery = (
        ens_pr
        - mean_pr
    )

    if (
        ens_auc > 0
        and ens_pr > 0
    ):
        verdict = (
            "SEED_VARIANCE_SUPPORTED"
        )

        interpretation = (
            "Five-seed ensemble turns both DRGN unseen AUROC and AUPRC "
            "from the mean single-seed result to positive versus D2Deep; "
            "seed variance is a major contributor."
        )

    elif (
        auc_recovery > 1e-4
        and pr_recovery > 1e-4
    ):
        verdict = (
            "PARTIAL_VARIANCE_REDUCTION_WITH_REMAINING_DOMAIN_GAP"
        )

        interpretation = (
            "Ensembling recovers both AUROC and AUPRC relative to the mean "
            "single-seed result, but the ensemble still does not fully exceed "
            "D2Deep. Seed variance contributes, while a residual cross-domain "
            "gap remains."
        )

    else:
        verdict = (
            "DOMAIN_SHIFT_LIKELY_DOMINANT"
        )

        interpretation = (
            "Fair five-seed ensembling does not materially recover both DRGN "
            "unseen ranking metrics. The remaining ranking gap is unlikely to "
            "be explained mainly by seed variance; cross-domain robustness is "
            "the stronger next target."
        )

    return {
        "verdict": verdict,
        "interpretation": interpretation,
        "drgn_unseen_mean_single_seed_delta_auroc": mean_auc,
        "drgn_unseen_ensemble_delta_auroc": ens_auc,
        "drgn_unseen_ensemble_recovery_auroc": auc_recovery,
        "drgn_unseen_mean_single_seed_delta_auprc": mean_pr,
        "drgn_unseen_ensemble_delta_auprc": ens_pr,
        "drgn_unseen_ensemble_recovery_auprc": pr_recovery,
    }


# =============================================================================
# 10. Figures
# =============================================================================

def save_ensemble_delta_figure(
    ensemble_delta: pd.DataFrame,
    svg_dir: Path,
):
    """
    Dumbbell-style:
        CurrentBio and Stage43C deltas vs D2Deep
        for Five-Gene unseen and DRGN unseen.
    """
    primary = ensemble_delta[
        (
            ensemble_delta[
                "ensemble_method"
            ]
            == "probability_mean"
        )
        & (
            ensemble_delta[
                "scope"
            ]
            == "unseen"
        )
    ].copy()

    metrics_plot = [
        "roc_auc",
        "pr_auc",
        "f1",
        "mcc",
        "recall",
    ]

    labels = {
        "roc_auc": "AUROC",
        "pr_auc": "AUPRC",
        "f1": "F1",
        "mcc": "MCC",
        "recall": "Recall",
    }

    rows = []

    for dataset in [
        "five_gene",
        "drgn",
    ]:
        for metric in metrics_plot:
            current = primary[
                (
                    primary[
                        "dataset"
                    ]
                    == dataset
                )
                & (
                    primary[
                        "comparison"
                    ]
                    == "CurrentBioD2Deep_minus_D2Deep"
                )
            ]

            stage = primary[
                (
                    primary[
                        "dataset"
                    ]
                    == dataset
                )
                & (
                    primary[
                        "comparison"
                    ]
                    == "SafeGate43C_minus_D2Deep"
                )
            ]

            if (
                len(
                    current
                )
                != 1
                or len(
                    stage
                )
                != 1
            ):
                continue

            rows.append({
                "label": (
                    f"{dataset} · "
                    f"{labels[metric]}"
                ),
                "current": float(
                    current.iloc[
                        0
                    ][
                        f"delta_{metric}"
                    ]
                ),
                "stage": float(
                    stage.iloc[
                        0
                    ][
                        f"delta_{metric}"
                    ]
                ),
            })

    if not rows:
        return

    fig, ax = plt.subplots(
        figsize=(9.0, 6.0)
    )

    y = np.arange(
        len(rows)
    )

    for i, row in enumerate(
        rows
    ):
        ax.plot(
            [
                row[
                    "current"
                ],
                row[
                    "stage"
                ],
            ],
            [
                i,
                i,
            ],
            linewidth=1.0,
        )

        ax.scatter(
            row[
                "current"
            ],
            i,
            marker="o",
            facecolors="none",
            s=55,
        )

        ax.scatter(
            row[
                "stage"
            ],
            i,
            marker="o",
            s=55,
        )

    ax.axvline(
        0.0,
        linewidth=1.0,
    )

    ax.set_yticks(
        y
    )

    ax.set_yticklabels(
        [
            r[
                "label"
            ]
            for r
            in rows
        ]
    )

    ax.set_xlabel(
        "Δ metric vs D2Deep ensemble"
    )

    ax.set_title(
        "Stage43D-1 · Fair five-seed ensemble"
    )

    ax.grid(
        axis="x",
        alpha=0.20,
    )

    fig.tight_layout()

    fig.savefig(
        svg_dir
        / "stage43d1_ensemble_delta.svg",
        format="svg",
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


def save_seed_variance_gain_figure(
    ensemble_delta: pd.DataFrame,
    mean_seed_delta: pd.DataFrame,
    svg_dir: Path,
):
    """
    Compare:
        mean 5 single-seed delta
        vs fair ensemble delta
    for Stage43C-D2Deep.
    """
    primary = ensemble_delta[
        (
            ensemble_delta[
                "ensemble_method"
            ]
            == "probability_mean"
        )
        & (
            ensemble_delta[
                "scope"
            ]
            == "unseen"
        )
        & (
            ensemble_delta[
                "comparison"
            ]
            == "SafeGate43C_minus_D2Deep"
        )
    ]

    mean = mean_seed_delta[
        (
            mean_seed_delta[
                "scope"
            ]
            == "unseen"
        )
        & (
            mean_seed_delta[
                "comparison"
            ]
            == "SafeGate43C_minus_D2Deep"
        )
    ]

    metrics_plot = [
        "roc_auc",
        "pr_auc",
        "f1",
        "mcc",
    ]

    rows = []

    for dataset in [
        "five_gene",
        "drgn",
    ]:
        e = primary[
            primary[
                "dataset"
            ]
            == dataset
        ]

        m = mean[
            mean[
                "dataset"
            ]
            == dataset
        ]

        if (
            len(
                e
            )
            != 1
            or len(
                m
            )
            != 1
        ):
            continue

        for metric in metrics_plot:
            rows.append({
                "label": (
                    f"{dataset} · "
                    f"{metric.upper()}"
                ),
                "single": float(
                    m.iloc[
                        0
                    ][
                        f"delta_{metric}_mean"
                    ]
                ),
                "ensemble": float(
                    e.iloc[
                        0
                    ][
                        f"delta_{metric}"
                    ]
                ),
            })

    if not rows:
        return

    fig, ax = plt.subplots(
        figsize=(8.8, 5.3)
    )

    y = np.arange(
        len(rows)
    )

    for i, row in enumerate(
        rows
    ):
        ax.plot(
            [
                row[
                    "single"
                ],
                row[
                    "ensemble"
                ],
            ],
            [
                i,
                i,
            ],
            linewidth=1.0,
        )

        ax.scatter(
            row[
                "single"
            ],
            i,
            marker="x",
            s=48,
        )

        ax.scatter(
            row[
                "ensemble"
            ],
            i,
            marker="o",
            s=50,
        )

    ax.axvline(
        0.0,
        linewidth=1.0,
    )

    ax.set_yticks(
        y
    )

    ax.set_yticklabels(
        [
            r[
                "label"
            ]
            for r
            in rows
        ]
    )

    ax.set_xlabel(
        "Δ metric vs D2Deep"
    )

    ax.set_title(
        "Stage43D-1 · Mean single-seed vs ensemble"
    )

    ax.grid(
        axis="x",
        alpha=0.20,
    )

    fig.tight_layout()

    fig.savefig(
        svg_dir
        / "stage43d1_seed_variance_gain.svg",
        format="svg",
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


def save_drgn_transition_stability_figure(
    drgn_ensemble: pd.DataFrame,
    svg_dir: Path,
):
    masks = scope_masks(
        drgn_ensemble,
        "drgn",
    )

    unseen = drgn_ensemble[
        masks[
            "unseen"
        ]
    ].copy()

    order = [
        "FN_to_TP",
        "FP_to_TN",
        "TN_to_FP",
        "TP_to_FN",
        "stable_correct",
        "stable_wrong",
    ]

    data = []

    labels = []

    for name in order:
        x = unseen.loc[
            unseen[
                "transition_stage_vs_d2deep"
            ]
            == name,
            "gate_sd",
        ].to_numpy(
            np.float64
        )

        if len(
            x
        ) == 0:
            continue

        data.append(
            x
        )

        labels.append(
            f"{name}\nN={len(x)}"
        )

    if not data:
        return

    fig, ax = plt.subplots(
        figsize=(9.2, 5.0)
    )

    ax.boxplot(
        data,
        labels=labels,
        showfliers=False,
    )

    ax.set_ylabel(
        "Gate SD across 5 seeds"
    )

    ax.set_title(
        "Stage43D-1 · DRGN unseen gate stability by transition"
    )

    ax.grid(
        axis="y",
        alpha=0.20,
    )

    fig.tight_layout()

    fig.savefig(
        svg_dir
        / "stage43d1_drgn_gate_stability_transition.svg",
        format="svg",
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


# =============================================================================
# 11. Main
# =============================================================================

def main():
    args = parse_args()

    root = (
        args.project_root
        .resolve()
    )

    seeds = sorted(
        [
            int(
                x
            )
            for x
            in args.seeds
        ]
    )

    if seeds != SEEDS:
        print(
            "Warning: expected standard seeds "
            f"{SEEDS}, got {seeds}. "
            "Analysis will proceed with supplied seeds."
        )

    out_dir = (
        root
        / "outputs/final"
        / "stage43d1_ensemble_stability"
    )

    svg_dir = (
        root
        / "svg"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    svg_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "=" * 170
    )

    print(
        "STAGE 43D-1 — FIVE-SEED ENSEMBLE + GATE STABILITY AUDIT"
    )

    print(
        "=" * 170
    )

    print(
        f"Seeds: {seeds}"
    )

    print(
        "Training: NONE"
    )

    print(
        "Primary ensemble: mean probability"
    )

    print(
        "Sensitivity ensemble: mean logit -> sigmoid"
    )

    # =========================================================================
    # [1/8] Load all predictions
    # =========================================================================

    print(
        "\n[1/8] LOAD STAGE43C PER-SEED PREDICTIONS"
    )

    loaded = {}

    for dataset in [
        "five_gene",
        "drgn",
    ]:
        stacked, id_col = (
            load_dataset_all_seeds(
                root,
                dataset,
                seeds,
            )
        )

        loaded[
            dataset
        ] = {
            "stacked": stacked,
            "id_col": id_col,
        }

        print(
            f"{dataset}: rows/seed="
            f"{EXPECTED[dataset]['all']} | "
            f"identity={id_col}"
        )

    # =========================================================================
    # [2/8] Build fair ensembles
    # =========================================================================

    print(
        "\n[2/8] BUILD FAIR D2DEEP / CURRENTBIO / STAGE43C ENSEMBLES"
    )

    ensemble_tables = {}

    for dataset in [
        "five_gene",
        "drgn",
    ]:
        ens = build_ensemble_table(
            loaded[
                dataset
            ][
                "stacked"
            ],
            dataset,
            loaded[
                dataset
            ][
                "id_col"
            ],
            seeds,
        )

        ens = add_transition_columns(
            ens
        )

        ensemble_tables[
            dataset
        ] = ens

        masks = scope_masks(
            ens,
            dataset,
        )

        print(
            f"{dataset}: "
            f"all={int(masks['all'].sum())} | "
            f"unseen={int(masks['unseen'].sum())} | "
            f"seen={int(masks['seen'].sum())}"
        )

    # Save per mutation tables separately and combined.
    for dataset, ens in ensemble_tables.items():
        ens.to_csv(
            out_dir
            / f"{dataset}_per_mutation_ensemble.csv",
            index=False,
        )

    combined_mutation = pd.concat(
        [
            ensemble_tables[
                "five_gene"
            ],
            ensemble_tables[
                "drgn"
            ],
        ],
        ignore_index=True,
        sort=False,
    )

    combined_mutation.to_csv(
        out_dir
        / "per_mutation_ensemble.csv",
        index=False,
    )

    # =========================================================================
    # [3/8] Metrics
    # =========================================================================

    print(
        "\n[3/8] COMPUTE SINGLE-SEED + ENSEMBLE METRICS"
    )

    per_seed_metrics = pd.concat(
        [
            metric_rows_for_stacked(
                loaded[
                    dataset
                ][
                    "stacked"
                ],
                dataset,
                seeds,
            )
            for dataset
            in [
                "five_gene",
                "drgn",
            ]
        ],
        ignore_index=True,
    )

    mean_seed_metrics = (
        mean_single_seed_metrics(
            per_seed_metrics
        )
    )

    (
        paired_single_delta,
        mean_single_delta,
    ) = mean_single_seed_deltas(
        per_seed_metrics
    )

    ensemble_metrics = pd.concat(
        [
            ensemble_metric_rows(
                ensemble_tables[
                    dataset
                ],
                dataset,
            )
            for dataset
            in [
                "five_gene",
                "drgn",
            ]
        ],
        ignore_index=True,
    )

    ensemble_delta = pair_deltas(
        ensemble_metrics,
        ensemble=True,
    )

    ensemble_gain = ensemble_gain_table(
        ensemble_metrics,
        mean_seed_metrics,
    )

    # =========================================================================
    # [4/8] Gate stability audit
    # =========================================================================

    print(
        "\n[4/8] GATE STABILITY / TRANSITION AUDIT"
    )

    transition_frames = []
    effect_rows = []
    quartile_frames = []

    for dataset in [
        "five_gene",
        "drgn",
    ]:
        summary, effect = (
            gate_transition_summary(
                ensemble_tables[
                    dataset
                ],
                dataset,
            )
        )

        transition_frames.append(
            summary
        )

        effect_rows.append(
            effect
        )

        quartile_frames.append(
            stability_quartile_metrics(
                ensemble_tables[
                    dataset
                ],
                dataset,
            )
        )

    transition_summary = pd.concat(
        transition_frames,
        ignore_index=True,
    )

    transition_effects = pd.DataFrame(
        effect_rows
    )

    quartile_metrics = pd.concat(
        quartile_frames,
        ignore_index=True,
    )

    # =========================================================================
    # [5/8] Diagnosis
    # =========================================================================

    print(
        "\n[5/8] DIAGNOSE SEED VARIANCE VS DOMAIN GAP"
    )

    diagnosis = diagnose_seed_variance(
        ensemble_delta,
        mean_single_delta,
    )

    print(
        "Verdict:",
        diagnosis[
            "verdict"
        ],
    )

    print(
        diagnosis[
            "interpretation"
        ]
    )

    # =========================================================================
    # [6/8] Save tables
    # =========================================================================

    print(
        "\n[6/8] SAVE TABLES"
    )

    outputs = {
        "per_seed_metrics.csv": (
            per_seed_metrics
        ),
        "mean_single_seed_metrics.csv": (
            mean_seed_metrics
        ),
        "paired_single_seed_deltas.csv": (
            paired_single_delta
        ),
        "mean_single_seed_deltas.csv": (
            mean_single_delta
        ),
        "ensemble_metrics.csv": (
            ensemble_metrics
        ),
        "ensemble_deltas.csv": (
            ensemble_delta
        ),
        "ensemble_gain_over_mean_seed.csv": (
            ensemble_gain
        ),
        "gate_stability_transition_summary.csv": (
            transition_summary
        ),
        "gate_stability_transition_effects.csv": (
            transition_effects
        ),
        "gate_stability_quartile_metrics.csv": (
            quartile_metrics
        ),
    }

    for filename, df in outputs.items():
        df.to_csv(
            out_dir
            / filename,
            index=False,
        )

    (
        out_dir
        / "seed_variance_diagnosis.json"
    ).write_text(
        json.dumps(
            diagnosis,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # =========================================================================
    # [7/8] Figures
    # =========================================================================

    print(
        "\n[7/8] SAVE SVG FIGURES"
    )

    save_ensemble_delta_figure(
        ensemble_delta,
        svg_dir,
    )

    save_seed_variance_gain_figure(
        ensemble_delta,
        mean_single_delta,
        svg_dir,
    )

    save_drgn_transition_stability_figure(
        ensemble_tables[
            "drgn"
        ],
        svg_dir,
    )

    # =========================================================================
    # [8/8] Console headline + summary
    # =========================================================================

    print(
        "\n"
        + "=" * 170
    )

    print(
        "STAGE 43D-1 — PRIMARY ENSEMBLE MUTATION-UNSEEN HEADLINE"
    )

    print(
        "=" * 170
    )

    headline = ensemble_delta[
        (
            ensemble_delta[
                "ensemble_method"
            ]
            == "probability_mean"
        )
        & (
            ensemble_delta[
                "scope"
            ]
            == "unseen"
        )
    ].copy()

    show_cols = [
        "dataset",
        "comparison",
        "delta_bce_loss",
        "delta_roc_auc",
        "delta_pr_auc",
        "delta_f1",
        "delta_mcc",
        "delta_recall",
        "delta_specificity",
    ]

    print(
        headline[
            show_cols
        ].to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 170
    )

    print(
        "STAGE 43D-1 — MEAN SINGLE-SEED VS ENSEMBLE (STAGE43C − D2DEEP)"
    )

    print(
        "=" * 170
    )

    compare_rows = []

    for dataset in [
        "five_gene",
        "drgn",
    ]:
        single = mean_single_delta[
            (
                mean_single_delta[
                    "dataset"
                ]
                == dataset
            )
            & (
                mean_single_delta[
                    "scope"
                ]
                == "unseen"
            )
            & (
                mean_single_delta[
                    "comparison"
                ]
                == "SafeGate43C_minus_D2Deep"
            )
        ]

        ens = ensemble_delta[
            (
                ensemble_delta[
                    "dataset"
                ]
                == dataset
            )
            & (
                ensemble_delta[
                    "scope"
                ]
                == "unseen"
            )
            & (
                ensemble_delta[
                    "ensemble_method"
                ]
                == "probability_mean"
            )
            & (
                ensemble_delta[
                    "comparison"
                ]
                == "SafeGate43C_minus_D2Deep"
            )
        ]

        if (
            len(
                single
            )
            == 1
            and len(
                ens
            )
            == 1
        ):
            compare_rows.append({
                "dataset": dataset,
                "single_mean_AUROC_delta": float(
                    single.iloc[
                        0
                    ][
                        "delta_roc_auc_mean"
                    ]
                ),
                "ensemble_AUROC_delta": float(
                    ens.iloc[
                        0
                    ][
                        "delta_roc_auc"
                    ]
                ),
                "AUROC_recovery": float(
                    ens.iloc[
                        0
                    ][
                        "delta_roc_auc"
                    ]
                    - single.iloc[
                        0
                    ][
                        "delta_roc_auc_mean"
                    ]
                ),
                "single_mean_AUPRC_delta": float(
                    single.iloc[
                        0
                    ][
                        "delta_pr_auc_mean"
                    ]
                ),
                "ensemble_AUPRC_delta": float(
                    ens.iloc[
                        0
                    ][
                        "delta_pr_auc"
                    ]
                ),
                "AUPRC_recovery": float(
                    ens.iloc[
                        0
                    ][
                        "delta_pr_auc"
                    ]
                    - single.iloc[
                        0
                    ][
                        "delta_pr_auc_mean"
                    ]
                ),
                "single_mean_F1_delta": float(
                    single.iloc[
                        0
                    ][
                        "delta_f1_mean"
                    ]
                ),
                "ensemble_F1_delta": float(
                    ens.iloc[
                        0
                    ][
                        "delta_f1"
                    ]
                ),
                "single_mean_MCC_delta": float(
                    single.iloc[
                        0
                    ][
                        "delta_mcc_mean"
                    ]
                ),
                "ensemble_MCC_delta": float(
                    ens.iloc[
                        0
                    ][
                        "delta_mcc"
                    ]
                ),
            })

    compare_df = pd.DataFrame(
        compare_rows
    )

    print(
        compare_df.to_string(
            index=False
        )
    )

    compare_df.to_csv(
        out_dir
        / "single_vs_ensemble_headline.csv",
        index=False,
    )

    print(
        "\n"
        + "=" * 170
    )

    print(
        "STAGE 43D-1 — DRGN UNSEEN GATE STABILITY BY TRANSITION"
    )

    print(
        "=" * 170
    )

    drgn_transition = transition_summary[
        transition_summary[
            "dataset"
        ]
        == "drgn"
    ].copy()

    print(
        drgn_transition.to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 170
    )

    print(
        "STAGE 43D-1 — DIAGNOSIS"
    )

    print(
        "=" * 170
    )

    print(
        json.dumps(
            diagnosis,
            indent=2,
            ensure_ascii=False,
        )
    )

    summary = {
        "stage": "43D-1",
        "experiment": (
            "Five-Seed Ensemble + Gate Stability Audit"
        ),
        "training": False,
        "seeds": seeds,
        "primary_ensemble": (
            "mean probability"
        ),
        "sensitivity_ensemble": (
            "mean logit then sigmoid"
        ),
        "diagnosis": diagnosis,
        "headline_ensemble_deltas": (
            headline
            .to_dict(
                orient="records"
            )
        ),
        "transition_effects": (
            transition_effects
            .to_dict(
                orient="records"
            )
        ),
    }

    (
        out_dir
        / "stage43d1_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        "\nSaved:"
    )

    for path in [
        out_dir
        / "ensemble_metrics.csv",
        out_dir
        / "ensemble_deltas.csv",
        out_dir
        / "mean_single_seed_deltas.csv",
        out_dir
        / "single_vs_ensemble_headline.csv",
        out_dir
        / "gate_stability_transition_summary.csv",
        out_dir
        / "gate_stability_quartile_metrics.csv",
        out_dir
        / "seed_variance_diagnosis.json",
        out_dir
        / "stage43d1_summary.json",
        svg_dir
        / "stage43d1_ensemble_delta.svg",
        svg_dir
        / "stage43d1_seed_variance_gain.svg",
        svg_dir
        / "stage43d1_drgn_gate_stability_transition.svg",
    ]:
        print(
            path
        )

    print(
        "\n"
        + "=" * 170
    )

    print(
        "STAGE 43D-1: COMPLETE"
    )

    print(
        "=" * 170
    )


if __name__ == "__main__":
    main()
