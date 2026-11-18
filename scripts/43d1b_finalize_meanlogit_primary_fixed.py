#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Stage43D-1B — Finalize Frozen Mean-Logit Primary Ensemble
=========================================================

NO TRAINING.

This script reads the frozen Stage43C per-seed prediction CSVs and finalizes
Stage43D-1 under the frozen protocol:

PRIMARY:
    mean(logit(p_seed)) across 5 seeds -> sigmoid

SENSITIVITY:
    mean(p_seed) across 5 seeds

The real Stage43C CSV schema currently used by this project contains:
    mutation_key
    binary_label
    generalization_membership
    d2deep_probability
    current_biod2deep_probability
    safegate43c_probability

If explicit logits are absent, they are deterministically reconstructed from
the stored probabilities with logit(p). This is mathematically equivalent to
recovering the score on the logistic scale before mean-logit ensembling.

No Five-Gene / DRGN label is used for training, checkpoint selection, or
hyperparameter tuning.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


SEEDS = (42, 43, 44, 45, 46)

DATASETS = {
    "five_gene": {
        "file": "five_gene_predictions.csv",
        "total": 594,
        "unseen": 461,
        "seen": 133,
    },
    "drgn": {
        "file": "drgn_predictions.csv",
        "total": 2578,
        "unseen": 1662,
        "seen": 916,
    },
}

ALIASES = {
    "identity": (
        "mutation_key",
        "_mutation_key",
        "mutation_id",
        "variant_id",
        "sample_id",
        "row_id",
        "source_row_id",
    ),
    "label": (
        "binary_label",
        "label",
        "y",
        "y_true",
        "target",
        "true_label",
        "ground_truth",
    ),
    "unseen_bool": (
        "mutation_unseen",
        "is_mutation_unseen",
        "is_unseen_mutation",
    ),
    "seen_bool": (
        "mutation_seen_in_training_pool",
        "seen_mutation",
        "mutation_seen",
        "is_seen_mutation",
        "exact_mutation_seen",
        "exact_training_mutation_overlap",
    ),
    "subset_text": (
        "generalization_membership",
        "generalization",
        "generalization_type",
        "generalization_status",
        "mutation_status",
        "seen_status",
        "subset",
        "eval_subset",
        "evaluation_subset",
    ),

    "d2_logit": (
        "d2deep_logit",
        "d2_logit",
        "z_d2",
        "z_d2deep",
        "baseline_logit",
        "logit_d2deep",
        "original_d2deep_logit",
    ),
    "d2_prob": (
        "d2deep_probability",
        "d2deep_prob",
        "d2_prob",
        "p_d2",
        "p_d2deep",
        "baseline_prob",
        "prob_d2deep",
        "original_d2deep_prob",
    ),

    "current_logit": (
        "current_biod2deep_logit",
        "currentbiod2deep_logit",
        "current_bio_logit",
        "currentbio_logit",
        "biod2deep_logit",
        "bio_logit",
        "z_bio",
        "z_current",
        "current_logit",
    ),
    "current_prob": (
        "current_biod2deep_probability",
        "current_biod2deep_prob",
        "currentbiod2deep_probability",
        "currentbiod2deep_prob",
        "current_bio_probability",
        "current_bio_prob",
        "currentbio_prob",
        "biod2deep_probability",
        "biod2deep_prob",
        "bio_prob",
        "p_bio",
        "p_current",
        "current_prob",
    ),

    "stage43c_logit": (
        "safegate43c_logit",
        "safe_gate43c_logit",
        "stage43c_logit",
        "rank_preserve_logit",
        "safe_logit",
        "z_safe",
        "z_stage43c",
        "logit_stage43c",
    ),
    "stage43c_prob": (
        "safegate43c_probability",
        "safegate43c_prob",
        "safe_gate43c_probability",
        "safe_gate43c_prob",
        "stage43c_probability",
        "stage43c_prob",
        "rank_preserve_prob",
        "safe_prob",
        "p_safe",
        "p_stage43c",
        "prob_stage43c",
    ),
}

MODEL_SPECS = {
    "D2Deep": ("d2_logit", "d2_prob"),
    "CurrentBioD2Deep": ("current_logit", "current_prob"),
    "SafeGate43C": ("stage43c_logit", "stage43c_prob"),
}

METRICS = (
    "bce_loss",
    "roc_auc",
    "pr_auc",
    "f1",
    "mcc",
    "recall",
    "precision",
    "specificity",
    "accuracy",
)


def norm(s: str) -> str:
    return str(s).strip().lower().replace("-", "_").replace(" ", "_")


def find_col(
    df: pd.DataFrame,
    aliases: Sequence[str],
    required: bool = False,
    concept: str = "column",
) -> Optional[str]:
    cmap = {norm(c): c for c in df.columns}
    for alias in aliases:
        key = norm(alias)
        if key in cmap:
            return cmap[key]

    if required:
        raise KeyError(
            f"Cannot find required {concept}. "
            f"Accepted aliases={list(aliases)}\n"
            f"Available columns={list(df.columns)}"
        )
    return None


def stable_sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x, dtype=float)

    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))

    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)

    return out


def safe_logit(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def numeric(df: pd.DataFrame, col: str) -> np.ndarray:
    x = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)

    if not np.isfinite(x).all():
        bad = np.flatnonzero(~np.isfinite(x))[:10].tolist()
        raise ValueError(
            f"Column '{col}' contains non-finite values. Example row indices={bad}"
        )

    return x


def get_labels(df: pd.DataFrame) -> Tuple[np.ndarray, str]:
    col = find_col(
        df,
        ALIASES["label"],
        required=True,
        concept="binary label",
    )

    y = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)

    if not np.isfinite(y).all():
        raise ValueError(f"Label column '{col}' contains non-finite values.")

    unique = set(np.unique(y).tolist())

    if not unique.issubset({0.0, 1.0}):
        raise ValueError(
            f"Label column '{col}' is not binary 0/1. Values={sorted(unique)}"
        )

    return y.astype(int), col


def get_identity(df: pd.DataFrame) -> Tuple[np.ndarray, str]:
    col = find_col(
        df,
        ALIASES["identity"],
        required=True,
        concept="mutation identity",
    )

    ids = df[col].astype(str).str.strip()

    if ids.eq("").any():
        raise ValueError(f"Identity column '{col}' contains empty values.")

    if ids.duplicated().any():
        duplicates = ids[ids.duplicated(keep=False)].head(10).tolist()
        raise ValueError(
            f"Identity column '{col}' is not unique. Examples={duplicates}"
        )

    return ids.to_numpy(), col


def parse_bool_series(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)

    if pd.api.types.is_numeric_dtype(series):
        values = pd.to_numeric(series, errors="coerce")
        unique = set(values.dropna().unique().tolist())

        if unique.issubset({0, 1, 0.0, 1.0}):
            return values.astype(int).astype(bool).to_numpy()

    text = series.astype(str).str.strip().str.lower()

    true_set = {
        "1",
        "true",
        "t",
        "yes",
        "y",
        "unseen",
        "mutation_unseen",
        "mutation-unseen",
    }

    false_set = {
        "0",
        "false",
        "f",
        "no",
        "n",
        "seen",
        "exact_seen",
        "exact-seen",
        "exact_mutation_seen",
    }

    result = []

    for value in text:
        if value in true_set:
            result.append(True)
        elif value in false_set:
            result.append(False)
        else:
            raise ValueError(
                f"Cannot safely parse boolean value '{value}' "
                f"in column '{series.name}'."
            )

    return np.asarray(result, dtype=bool)


def get_unseen_mask(df: pd.DataFrame) -> Tuple[np.ndarray, str]:
    # Highest priority: the project's frozen textual membership field.
    text_col = find_col(df, ALIASES["subset_text"])

    if text_col is not None:
        text = df[text_col].astype(str).str.strip().str.lower()

        unseen = (
            text.str.contains("unseen", regex=False)
            | text.str.contains("novel", regex=False)
        )

        # "unseen" contains "seen", so remove unseen rows from the seen mask.
        seen = text.str.contains("seen", regex=False) & ~unseen

        if unseen.any() and (unseen | seen).all():
            return unseen.to_numpy(dtype=bool), text_col

    unseen_col = find_col(df, ALIASES["unseen_bool"])

    if unseen_col is not None:
        return parse_bool_series(df[unseen_col]), unseen_col

    seen_col = find_col(df, ALIASES["seen_bool"])

    if seen_col is not None:
        seen = parse_bool_series(df[seen_col])
        return ~seen, seen_col

    raise KeyError(
        "Cannot identify Mutation-Unseen rows. "
        "Expected generalization_membership or an explicit seen/unseen field.\n"
        f"Available columns={list(df.columns)}"
    )


def get_model_arrays(
    df: pd.DataFrame,
    model: str,
) -> Tuple[np.ndarray, np.ndarray, str, str]:

    logit_key, prob_key = MODEL_SPECS[model]

    logit_col = find_col(df, ALIASES[logit_key])
    prob_col = find_col(df, ALIASES[prob_key])

    if logit_col is None and prob_col is None:
        raise KeyError(
            f"{model}: cannot find either logit or probability.\n"
            f"Logit aliases={ALIASES[logit_key]}\n"
            f"Probability aliases={ALIASES[prob_key]}\n"
            f"Available columns={list(df.columns)}"
        )

    if prob_col is not None:
        probability = numeric(df, prob_col)

        if np.any((probability < 0.0) | (probability > 1.0)):
            raise ValueError(
                f"{model}: probability column '{prob_col}' contains values outside [0,1]."
            )
    else:
        probability = None

    if logit_col is not None:
        logit = numeric(df, logit_col)

        if probability is None:
            probability = stable_sigmoid(logit)
            prob_col_used = f"<sigmoid:{logit_col}>"
        else:
            prob_col_used = prob_col

    else:
        # This is the actual Stage43C CSV path in the current project:
        # per-seed probabilities are stored, logits are not.
        #
        # For the frozen mean-logit ensemble:
        #     z_s = logit(p_s)
        #     z_bar = mean_s(z_s)
        #     p_ensemble = sigmoid(z_bar)
        #
        # No fitting or model modification occurs.
        logit = safe_logit(probability)
        logit_col = f"<derived_logit_from:{prob_col}>"
        prob_col_used = prob_col

    return logit, probability, logit_col, prob_col_used


def compute_metrics(
    y: np.ndarray,
    probability: np.ndarray,
) -> Dict[str, float]:

    y = np.asarray(y, dtype=int)

    probability = np.clip(
        np.asarray(probability, dtype=float),
        1e-7,
        1.0 - 1e-7,
    )

    prediction = (probability >= 0.5).astype(int)

    tn = int(((prediction == 0) & (y == 0)).sum())
    fp = int(((prediction == 1) & (y == 0)).sum())

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    return {
        "bce_loss": float(
            log_loss(y, probability, labels=[0, 1])
        ),
        "roc_auc": float(
            roc_auc_score(y, probability)
        ),
        "pr_auc": float(
            average_precision_score(y, probability)
        ),
        "f1": float(
            f1_score(y, prediction, zero_division=0)
        ),
        "mcc": float(
            matthews_corrcoef(y, prediction)
        ),
        "recall": float(
            recall_score(y, prediction, zero_division=0)
        ),
        "precision": float(
            precision_score(y, prediction, zero_division=0)
        ),
        "specificity": float(specificity),
        "accuracy": float(
            accuracy_score(y, prediction)
        ),
    }


def load_aligned(
    stage43c_dir: Path,
    dataset_key: str,
) -> Tuple[List[pd.DataFrame], np.ndarray, np.ndarray]:

    cfg = DATASETS[dataset_key]

    frames: List[pd.DataFrame] = []

    reference_ids = None
    reference_y = None
    reference_unseen = None

    identity_column = None
    label_column = None
    generalization_column = None

    for seed in SEEDS:

        path = (
            stage43c_dir
            / f"seed{seed}"
            / cfg["file"]
        )

        if not path.exists():
            raise FileNotFoundError(
                f"Missing frozen Stage43C prediction file: {path}"
            )

        df = pd.read_csv(path)

        if len(df) != cfg["total"]:
            raise AssertionError(
                f"{dataset_key} seed{seed}: "
                f"expected total={cfg['total']}, got {len(df)}."
            )

        ids, identity_column = get_identity(df)
        y, label_column = get_labels(df)
        unseen, generalization_column = get_unseen_mask(df)

        unseen_n = int(unseen.sum())
        seen_n = int((~unseen).sum())

        if unseen_n != cfg["unseen"]:
            raise AssertionError(
                f"{dataset_key} seed{seed}: "
                f"expected unseen={cfg['unseen']}, got {unseen_n}; "
                f"detected from '{generalization_column}'."
            )

        if seen_n != cfg["seen"]:
            raise AssertionError(
                f"{dataset_key} seed{seed}: "
                f"expected seen={cfg['seen']}, got {seen_n}."
            )

        df = df.copy()

        df["_identity_stage43d1b"] = ids
        df["_label_stage43d1b"] = y
        df["_unseen_stage43d1b"] = unseen

        if reference_ids is None:

            reference_ids = ids.copy()
            reference_y = y.copy()
            reference_unseen = unseen.copy()

        else:

            if set(ids) != set(reference_ids):
                raise AssertionError(
                    f"{dataset_key}: mutation identity mismatch at seed{seed}."
                )

            df = (
                df
                .set_index("_identity_stage43d1b", drop=False)
                .loc[reference_ids]
                .reset_index(drop=True)
            )

            if not np.array_equal(
                df["_label_stage43d1b"].to_numpy(),
                reference_y,
            ):
                raise AssertionError(
                    f"{dataset_key}: label mismatch after alignment at seed{seed}."
                )

            if not np.array_equal(
                df["_unseen_stage43d1b"].to_numpy(),
                reference_unseen,
            ):
                raise AssertionError(
                    f"{dataset_key}: generalization membership mismatch at seed{seed}."
                )

        frames.append(df)

    # Explicitly align seed42 as well.
    frames[0] = (
        frames[0]
        .set_index("_identity_stage43d1b", drop=False)
        .loc[reference_ids]
        .reset_index(drop=True)
    )

    print(
        f"{dataset_key}: "
        f"rows/seed={cfg['total']} | "
        f"unseen={cfg['unseen']} | "
        f"seen={cfg['seen']} | "
        f"identity={identity_column} | "
        f"label={label_column} | "
        f"membership={generalization_column}"
    )

    return (
        frames,
        reference_y,
        reference_unseen,
    )


def ensemble_dataset(
    dataset_key: str,
    frames: List[pd.DataFrame],
    y_all: np.ndarray,
    unseen_all: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    metric_rows = []
    delta_rows = []
    manifest_rows = []

    model_cache = {}

    for model in MODEL_SPECS:

        logits = []
        probabilities = []

        for seed, df in zip(SEEDS, frames):

            z, p, z_source, p_source = get_model_arrays(
                df,
                model,
            )

            logits.append(z)
            probabilities.append(p)

            manifest_rows.append({
                "dataset": dataset_key,
                "seed": seed,
                "model": model,
                "logit_source": z_source,
                "probability_source": p_source,
            })

        logit_matrix = np.vstack(logits)
        probability_matrix = np.vstack(probabilities)

        model_cache[model] = {
            # Frozen PRIMARY:
            # mean on logit scale, then sigmoid.
            "PRIMARY_mean_logit": stable_sigmoid(
                logit_matrix.mean(axis=0)
            ),

            # Frozen sensitivity:
            # ordinary arithmetic mean of probabilities.
            "SENSITIVITY_mean_probability": (
                probability_matrix.mean(axis=0)
            ),
        }

    subsets = {
        "all": np.ones(
            len(y_all),
            dtype=bool,
        ),
        "unseen": unseen_all.astype(bool),
        "seen": (~unseen_all).astype(bool),
    }

    ensemble_methods = (
        "PRIMARY_mean_logit",
        "SENSITIVITY_mean_probability",
    )

    for scope, mask in subsets.items():

        y = y_all[mask]

        for ensemble_method in ensemble_methods:

            metric_by_model = {}

            for model in MODEL_SPECS:

                p = model_cache[model][ensemble_method][mask]

                result = compute_metrics(
                    y,
                    p,
                )

                metric_by_model[model] = result

                row = {
                    "dataset": dataset_key,
                    "scope": scope,
                    "n": int(mask.sum()),
                    "ensemble_method": ensemble_method,
                    "model": model,
                }

                row.update(result)

                metric_rows.append(row)

            comparisons = (
                (
                    "CurrentBioD2Deep_minus_D2Deep",
                    "CurrentBioD2Deep",
                    "D2Deep",
                ),
                (
                    "SafeGate43C_minus_D2Deep",
                    "SafeGate43C",
                    "D2Deep",
                ),
                (
                    "SafeGate43C_minus_CurrentBioD2Deep",
                    "SafeGate43C",
                    "CurrentBioD2Deep",
                ),
            )

            for comparison, left_name, right_name in comparisons:

                left = metric_by_model[left_name]
                right = metric_by_model[right_name]

                row = {
                    "dataset": dataset_key,
                    "scope": scope,
                    "n": int(mask.sum()),
                    "ensemble_method": ensemble_method,
                    "comparison": comparison,
                }

                for metric in METRICS:

                    row[f"delta_{metric}"] = float(
                        left[metric]
                        - right[metric]
                    )

                delta_rows.append(row)

    return (
        pd.DataFrame(metric_rows),
        pd.DataFrame(delta_rows),
        pd.DataFrame(manifest_rows),
    )


def diagnose(
    delta_df: pd.DataFrame,
) -> Dict[str, object]:

    primary_hit = delta_df[
        (delta_df["dataset"] == "drgn")
        & (delta_df["scope"] == "unseen")
        & (
            delta_df["ensemble_method"]
            == "PRIMARY_mean_logit"
        )
        & (
            delta_df["comparison"]
            == "SafeGate43C_minus_D2Deep"
        )
    ]

    if len(primary_hit) != 1:
        raise RuntimeError(
            "Could not locate unique DRGN Mutation-Unseen "
            "PRIMARY SafeGate43C-vs-D2Deep row."
        )

    sensitivity_hit = delta_df[
        (delta_df["dataset"] == "drgn")
        & (delta_df["scope"] == "unseen")
        & (
            delta_df["ensemble_method"]
            == "SENSITIVITY_mean_probability"
        )
        & (
            delta_df["comparison"]
            == "SafeGate43C_minus_D2Deep"
        )
    ]

    primary = primary_hit.iloc[0]

    auroc = float(
        primary["delta_roc_auc"]
    )

    auprc = float(
        primary["delta_pr_auc"]
    )

    f1 = float(
        primary["delta_f1"]
    )

    mcc = float(
        primary["delta_mcc"]
    )

    if (
        auroc >= 0.0
        and auprc >= 0.0
        and f1 > 0.0
        and mcc > 0.0
    ):

        verdict = (
            "SEED_VARIANCE_LIKELY_DOMINANT"
        )

        stage_decision = (
            "PASS / FREEZE"
        )

        next_step = (
            "Consensus Gate"
        )

        interpretation = (
            "Under the frozen PRIMARY mean-logit ensemble, "
            "DRGN Mutation-Unseen recovers both ranking metrics "
            "while retaining positive F1/MCC deltas. "
            "Seed instability is therefore the stronger "
            "remaining explanation."
        )

    elif (
        auroc < 0.0
        and auprc < 0.0
    ):

        verdict = (
            "DOMAIN_SHIFT_LIKELY_DOMINANT"
        )

        stage_decision = (
            "PASS / FREEZE"
        )

        next_step = (
            "Stage43D-2 — Domain-Robust Context Reliability"
        )

        interpretation = (
            "Under the frozen PRIMARY mean-logit ensemble, "
            "both DRGN Mutation-Unseen AUROC and AUPRC remain "
            "below the D2Deep ensemble. Fair five-seed "
            "ensembling therefore does not remove the ranking "
            "gap. Together with the frozen gate transition "
            "audit, cross-domain context reliability/selectivity "
            "is the stronger remaining bottleneck."
        )

    else:

        verdict = (
            "MIXED_INCONCLUSIVE"
        )

        stage_decision = (
            "PASS AS AUDIT / NOT FREEZE FINAL MECHANISM"
        )

        next_step = (
            "Inspect PRIMARY/SENSITIVITY discrepancy"
        )

        interpretation = (
            "The two frozen DRGN ranking criteria do not "
            "support the same binary diagnosis."
        )

    result = {
        "verdict": verdict,
        "stage_decision": stage_decision,
        "next_step": next_step,
        "interpretation": interpretation,

        "primary_ensemble": (
            "mean(logit(probability_seed)) across 5 seeds -> sigmoid"
        ),

        "sensitivity_ensemble": (
            "mean(probability_seed) across 5 seeds"
        ),

        "drgn_unseen_primary_stage43c_minus_d2deep": {
            "delta_bce_loss": float(
                primary["delta_bce_loss"]
            ),
            "delta_roc_auc": auroc,
            "delta_pr_auc": auprc,
            "delta_f1": f1,
            "delta_mcc": mcc,
            "delta_recall": float(
                primary["delta_recall"]
            ),
            "delta_specificity": float(
                primary["delta_specificity"]
            ),
        },
    }

    if len(sensitivity_hit) == 1:

        sensitivity = sensitivity_hit.iloc[0]

        result[
            "drgn_unseen_sensitivity_stage43c_minus_d2deep"
        ] = {
            "delta_bce_loss": float(
                sensitivity["delta_bce_loss"]
            ),
            "delta_roc_auc": float(
                sensitivity["delta_roc_auc"]
            ),
            "delta_pr_auc": float(
                sensitivity["delta_pr_auc"]
            ),
            "delta_f1": float(
                sensitivity["delta_f1"]
            ),
            "delta_mcc": float(
                sensitivity["delta_mcc"]
            ),
            "delta_recall": float(
                sensitivity["delta_recall"]
            ),
            "delta_specificity": float(
                sensitivity["delta_specificity"]
            ),
        }

    return result


def save_svg(
    delta_df: pd.DataFrame,
    svg_path: Path,
) -> None:

    part = delta_df[
        (delta_df["scope"] == "unseen")
        & (
            delta_df["ensemble_method"]
            == "PRIMARY_mean_logit"
        )
        & (
            delta_df["comparison"]
            == "SafeGate43C_minus_D2Deep"
        )
    ].copy()

    plot_metrics = (
        ("delta_roc_auc", "AUROC"),
        ("delta_pr_auc", "AUPRC"),
        ("delta_f1", "F1"),
        ("delta_mcc", "MCC"),
        ("delta_recall", "Recall"),
        ("delta_specificity", "Specificity"),
    )

    labels = []
    values = []
    groups = []

    for dataset in (
        "five_gene",
        "drgn",
    ):

        hit = part[
            part["dataset"] == dataset
        ]

        if len(hit) != 1:
            continue

        row = hit.iloc[0]

        for column, display_name in plot_metrics:

            labels.append(
                f"{dataset} · {display_name}"
            )

            values.append(
                float(row[column])
            )

            groups.append(dataset)

    y = np.arange(
        len(labels)
    )[::-1]

    fig, ax = plt.subplots(
        figsize=(9.5, 7.4)
    )

    ax.axvline(
        0.0,
        linewidth=1.0,
    )

    for dataset, marker in (
        ("five_gene", "o"),
        ("drgn", "s"),
    ):

        idx = [
            i
            for i, group in enumerate(groups)
            if group == dataset
        ]

        ax.scatter(
            [values[i] for i in idx],
            [y[i] for i in idx],
            marker=marker,
            s=40,
            label=dataset,
            zorder=3,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)

    ax.set_xlabel(
        "SafeGate43C − D2Deep metric delta"
    )

    ax.set_title(
        "Stage43D-1 · PRIMARY 5-seed mean-logit ensemble"
    )

    ax.grid(
        axis="x",
        alpha=0.18,
        linewidth=0.7,
    )

    ax.legend(
        frameon=False,
    )

    for spine in (
        "top",
        "right",
    ):
        ax.spines[
            spine
        ].set_visible(False)

    fig.tight_layout()

    fig.savefig(
        svg_path,
        format="svg",
        bbox_inches="tight",
    )

    plt.close(fig)


def parse_args() -> argparse.Namespace:

    script_path = Path(
        __file__
    ).resolve()

    python_project_root = (
        script_path.parent.parent
    )

    parser = argparse.ArgumentParser(
        description=(
            "Stage43D-1B: finalize the frozen "
            "mean-logit primary ensemble."
        )
    )

    parser.add_argument(
        "--stage43c-dir",
        type=Path,
        default=(
            python_project_root
            / "outputs"
            / "final"
            / "stage43c_rank_preserve_safegate"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            python_project_root
            / "outputs"
            / "final"
            / "stage43d1_ensemble_stability"
        ),
    )

    parser.add_argument(
        "--svg-dir",
        type=Path,
        default=(
            python_project_root
            / "svg"
        ),
    )

    return parser.parse_args()


def main() -> None:

    args = parse_args()

    stage43c_dir = (
        args.stage43c_dir.resolve()
    )

    output_dir = (
        args.output_dir.resolve()
    )

    svg_dir = (
        args.svg_dir.resolve()
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    svg_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "=" * 132
    )

    print(
        "STAGE 43D-1B — FINALIZE FROZEN ENSEMBLE PROTOCOL"
    )

    print(
        "=" * 132
    )

    print(
        f"Seeds: {list(SEEDS)}"
    )

    print(
        "Training: NONE"
    )

    print(
        "PRIMARY ensemble: mean logit -> sigmoid"
    )

    print(
        "SENSITIVITY ensemble: mean probability"
    )

    print(
        "Stored explicit logits required: NO"
    )

    print(
        "If absent: logit is deterministically reconstructed from each stored probability."
    )

    print()

    metric_tables = []
    delta_tables = []
    manifest_tables = []

    print(
        "[1/4] LOAD + ALIGN FROZEN STAGE43C PREDICTIONS"
    )

    for dataset_key in (
        "five_gene",
        "drgn",
    ):

        frames, y, unseen = load_aligned(
            stage43c_dir,
            dataset_key,
        )

        metrics_df, deltas_df, manifest_df = ensemble_dataset(
            dataset_key,
            frames,
            y,
            unseen,
        )

        metric_tables.append(
            metrics_df
        )

        delta_tables.append(
            deltas_df
        )

        manifest_tables.append(
            manifest_df
        )

    metrics_df = pd.concat(
        metric_tables,
        ignore_index=True,
    )

    deltas_df = pd.concat(
        delta_tables,
        ignore_index=True,
    )

    manifest_df = pd.concat(
        manifest_tables,
        ignore_index=True,
    )

    print()

    print(
        "[2/4] SAVE PROTOCOL-FINAL TABLES"
    )

    metrics_path = (
        output_dir
        / "ensemble_metrics_protocol_final.csv"
    )

    deltas_path = (
        output_dir
        / "ensemble_deltas_protocol_final.csv"
    )

    manifest_path = (
        output_dir
        / "ensemble_column_manifest_protocol_final.csv"
    )

    primary_path = (
        output_dir
        / "primary_meanlogit_unseen_headline.csv"
    )

    sensitivity_path = (
        output_dir
        / "sensitivity_meanprob_unseen_headline.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False,
    )

    deltas_df.to_csv(
        deltas_path,
        index=False,
    )

    manifest_df.to_csv(
        manifest_path,
        index=False,
    )

    primary_headline = deltas_df[
        (deltas_df["scope"] == "unseen")
        & (
            deltas_df["ensemble_method"]
            == "PRIMARY_mean_logit"
        )
    ].copy()

    sensitivity_headline = deltas_df[
        (deltas_df["scope"] == "unseen")
        & (
            deltas_df["ensemble_method"]
            == "SENSITIVITY_mean_probability"
        )
    ].copy()

    primary_headline.to_csv(
        primary_path,
        index=False,
    )

    sensitivity_headline.to_csv(
        sensitivity_path,
        index=False,
    )

    print()

    print(
        "[3/4] FINAL FROZEN DIAGNOSIS"
    )

    diagnosis = diagnose(
        deltas_df
    )

    diagnosis_path = (
        output_dir
        / "stage43d1_final_protocol_diagnosis.json"
    )

    with open(
        diagnosis_path,
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            diagnosis,
            handle,
            ensure_ascii=False,
            indent=2,
        )

    svg_path = (
        svg_dir
        / "stage43d1_primary_meanlogit_delta.svg"
    )

    save_svg(
        deltas_df,
        svg_path,
    )

    print()

    print(
        "=" * 132
    )

    print(
        "PRIMARY MEAN-LOGIT · MUTATION-UNSEEN HEADLINE"
    )

    print(
        "=" * 132
    )

    columns = [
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
        primary_headline[
            columns
        ].to_string(
            index=False
        )
    )

    print()

    print(
        "=" * 132
    )

    print(
        "SENSITIVITY MEAN-PROBABILITY · MUTATION-UNSEEN HEADLINE"
    )

    print(
        "=" * 132
    )

    print(
        sensitivity_headline[
            columns
        ].to_string(
            index=False
        )
    )

    print()

    print(
        "=" * 132
    )

    print(
        "STAGE43D-1 FINAL DIAGNOSIS"
    )

    print(
        "=" * 132
    )

    print(
        json.dumps(
            diagnosis,
            ensure_ascii=False,
            indent=2,
        )
    )

    print()

    print(
        "[4/4] SAVED"
    )

    for path in (
        metrics_path,
        deltas_path,
        manifest_path,
        primary_path,
        sensitivity_path,
        diagnosis_path,
        svg_path,
    ):

        print(path)

    print()

    print(
        "NO MODEL WAS RETRAINED."
    )


if __name__ == "__main__":
    main()
