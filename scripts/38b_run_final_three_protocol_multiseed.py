#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
38b_run_final_three_protocol_multiseed.py

Stage 38B — Frozen BioD2Deep Full Three-Protocol Multi-Seed Robustness
=====================================================================

Scientific purpose
------------------
Stage 38A evaluated the frozen Compact BioD2Deep architecture at seed45 across
three increasingly strict generalization protocols. Stage 38B now tests
whether those gains are robust to FULL PIPELINE random initialization.

Unlike earlier semantic-only multi-seed experiments, this stage varies the
same seed consistently through every trainable stage:

    D2Deep backbone
    PhysChem residual
    Local Evolution conditioner
    StructureV2 reliability-aware conditioner
    No-Pairwise core refiner
    Compact Two-Expert semantic fusion

For each seed s:
    upstream_model_seed = s
    core_refiner_seed   = s
    semantic_seed       = s

The split itself remains FIXED:
    split_seed = 42

This cleanly separates:
    data partition variability  !=  model initialization variability

Frozen final architecture
-------------------------
D2Deep global epistatic representation
+ 15D WT/MUT/DELTA PhysChem residual
+ Local Evolution
    - gemme_variant_score
    - gemme_mean
    - local_confidence as reliability/context
+ Reliability-aware Structure Core
    - burial_weight
    - pLDDT as structural reliability
+ No-Pairwise lightweight nonlinear core refiner
+ Compact Evolution-Semantics Expert
    - variant_class
    - residue_class
+ Compact Regional-Context Expert
    - gemme_segment_mean
    - gemme_segment_state
    - plddt_segment_mean
    - plddt_segment_state
+ Adaptive 2-way semantic gate

IMPORTANT: ARCHITECTURE IS FROZEN
---------------------------------
This script does NOT tune:
    strength
    threshold
    hidden dimensions
    feature groups
    fusion rules
    split seed

Frozen values:
    split_seed = 42
    strength   = 0.2
    threshold  = 0.5

Protocols
---------
1) row_stratified
2) mutation_grouped
3) canonical_grouped

Default model seeds
-------------------
42 43 44 45 46

Pipeline
--------
A. Ensure paired D2Deep + Stable PhysChem V3 for every protocol/seed
   using:
       25a_run_three_protocol_training.py

B. For each protocol/seed, ensure:
       27b_train_local_evolution_conditioner.py
       28b_train_structure_reliability_conditioner.py
       33a_compare_pairwise_fusion_multiseed.py
       37a_validate_compact_semantic_architecture.py

C. Aggregate paired:
       D2Deep(seed s) vs BioD2Deep(seed s)

Outputs
-------
outputs/final/final_compact_multiseed/
    per_seed_metrics.csv
    paired_deltas.csv
    aggregate_metrics.csv
    paired_delta_aggregate.csv
    win_counts.csv
    protocol_sign_summary.csv
    robustness_summary.json

Recommended run
---------------
python scripts/38b_run_final_three_protocol_multiseed.py

Aggregate existing outputs only
-------------------------------
python scripts/38b_run_final_three_protocol_multiseed.py --aggregate-only

Run selected protocols only
---------------------------
python scripts/38b_run_final_three_protocol_multiseed.py \
    --protocols mutation_grouped canonical_grouped

Run selected seeds only
-----------------------
python scripts/38b_run_final_three_protocol_multiseed.py \
    --model-seeds 42 43 44 45 46

Notes on runtime
----------------
The D2Deep backbone is the expensive part. Existing complete runs are skipped
by default. Use --force only if you deliberately want to overwrite/retrain
completed results.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import pandas as pd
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
# Frozen experiment configuration
# =============================================================================

ALL_PROTOCOLS = [
    "row_stratified",
    "mutation_grouped",
    "canonical_grouped",
]

DEFAULT_MODEL_SEEDS = [42, 43, 44, 45, 46]

SPLIT_SEED = 42
STRENGTH = 0.2
THRESHOLD = 0.5

METRICS = [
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
# General utilities
# =============================================================================

def run_command(cmd: Iterable[Any], cwd: Path) -> None:
    cmd = [str(x) for x in cmd]

    print()
    print("=" * 150)
    print("RUN")
    print(" ".join(cmd))
    print("=" * 150)

    subprocess.run(
        cmd,
        cwd=str(cwd),
        check=True,
    )


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def recursive_find_scalar(
    obj: Any,
    key: str,
) -> Optional[float]:
    """
    Search a nested JSON-compatible object for a numeric scalar.
    """
    if isinstance(obj, dict):
        if key in obj:
            value = obj[key]

            if isinstance(
                value,
                (
                    int,
                    float,
                    np.integer,
                    np.floating,
                ),
            ):
                return float(value)

        for value in obj.values():
            found = recursive_find_scalar(
                value,
                key,
            )

            if found is not None:
                return found

    elif isinstance(obj, list):
        for value in obj:
            found = recursive_find_scalar(
                value,
                key,
            )

            if found is not None:
                return found

    return None


def compute_metrics_from_predictions(
    path: Path,
) -> Dict[str, float]:
    """
    Recompute threshold-based and ranking metrics if a metrics.json
    is incomplete or uses an older schema.
    """
    df = pd.read_csv(
        path
    )

    if "label" not in df.columns:
        raise ValueError(
            f"'label' column missing in {path}"
        )

    prob_candidates = [
        "probability",
        "semantic_expert_probability",
        "semantic_enrichment_probability",
        "final_probability",
        "prob",
    ]

    prob_col = None

    for col in prob_candidates:
        if col in df.columns:
            prob_col = col
            break

    if prob_col is None:
        raise ValueError(
            f"No probability column found in {path}. "
            f"Columns={list(df.columns)}"
        )

    y = pd.to_numeric(
        df["label"],
        errors="raise",
    ).to_numpy(
        dtype=int
    )

    p = pd.to_numeric(
        df[prob_col],
        errors="raise",
    ).to_numpy(
        dtype=float
    )

    pred = (
        p >= THRESHOLD
    ).astype(
        int
    )

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    return {
        "roc_auc": float(
            roc_auc_score(
                y,
                p,
            )
        ),
        "pr_auc": float(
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
            tn / (tn + fp)
        ) if (tn + fp) else float("nan"),
    }


def read_metrics(
    metrics_path: Path,
    predictions_path: Path,
) -> Dict[str, Optional[float]]:
    """
    Prefer metrics.json, and back-fill from prediction CSV if necessary.
    """
    result: Dict[str, Optional[float]] = {
        metric: None
        for metric in METRICS
    }

    result["val_loss"] = None
    result["best_epoch"] = None
    result["new_trainable_parameters"] = None

    if metrics_path.exists():
        obj = load_json(
            metrics_path
        )

        aliases = {
            "roc_auc": [
                "roc_auc",
                "auc",
                "auroc",
            ],
            "pr_auc": [
                "pr_auc",
                "auprc",
                "average_precision",
            ],
            "f1": [
                "f1",
                "f1_score",
            ],
            "mcc": [
                "mcc",
            ],
            "accuracy": [
                "accuracy",
            ],
            "precision": [
                "precision",
            ],
            "recall": [
                "recall",
            ],
            "specificity": [
                "specificity",
            ],
        }

        for metric, names in aliases.items():
            for name in names:
                value = recursive_find_scalar(
                    obj,
                    name,
                )

                if value is not None:
                    result[metric] = value
                    break

        for loss_key in [
            "best_val_loss",
            "val_loss",
            "loss",
        ]:
            value = recursive_find_scalar(
                obj,
                loss_key,
            )

            if value is not None:
                result["val_loss"] = value
                break

        result["best_epoch"] = recursive_find_scalar(
            obj,
            "best_epoch",
        )

        result["new_trainable_parameters"] = recursive_find_scalar(
            obj,
            "new_trainable_parameters",
        )

        # Older D2Deep metrics contain tn/fp but not specificity.
        if result["specificity"] is None:
            tn = recursive_find_scalar(
                obj,
                "tn",
            )
            fp = recursive_find_scalar(
                obj,
                "fp",
            )

            if (
                tn is not None
                and fp is not None
                and (tn + fp) > 0
            ):
                result["specificity"] = float(
                    tn / (tn + fp)
                )

    missing = [
        m
        for m in METRICS
        if result[m] is None
    ]

    if missing:
        if not predictions_path.exists():
            raise FileNotFoundError(
                f"Missing metrics {missing}; prediction file also missing: "
                f"{predictions_path}"
            )

        fallback = compute_metrics_from_predictions(
            predictions_path
        )

        for metric in missing:
            result[metric] = fallback[
                metric
            ]

    return result


def tag(
    protocol: str,
    model_seed: int,
) -> str:
    return (
        f"{protocol}"
        f"_split{SPLIT_SEED}"
        f"_model{model_seed}"
    )


def baseline_complete(
    root: Path,
    protocol: str,
    model_seed: int,
) -> bool:
    out = (
        root
        / "outputs"
        / "training_v2"
        / "original_d2deep"
        / tag(
            protocol,
            model_seed,
        )
    )

    return (
        (out / "best_model.pt").exists()
        and (out / "validation_predictions.csv").exists()
        and (out / "metrics.json").exists()
    )


def physchem_complete(
    root: Path,
    protocol: str,
    model_seed: int,
) -> bool:
    out = (
        root
        / "outputs"
        / "training_v3"
        / "physchem_linear_residual"
        / tag(
            protocol,
            model_seed,
        )
    )

    return (
        (out / "best_model.pt").exists()
        and (out / "validation_predictions.csv").exists()
        and (out / "physicochemical_scaler.json").exists()
    )


# =============================================================================
# Pipeline orchestration
# =============================================================================

def ensure_d2deep_and_physchem(
    root: Path,
    protocols,
    model_seeds,
    force: bool,
) -> None:
    """
    Use the already validated Stage-25A orchestrator for paired D2Deep
    and Stable PhysChem V3 training.
    """
    missing = []

    for protocol in protocols:
        for seed in model_seeds:
            if (
                not baseline_complete(
                    root,
                    protocol,
                    seed,
                )
                or not physchem_complete(
                    root,
                    protocol,
                    seed,
                )
            ):
                missing.append(
                    (
                        protocol,
                        seed,
                    )
                )

    if (
        not missing
        and not force
    ):
        print()
        print(
            "[SKIP] All requested D2Deep + PhysChem paired runs already exist."
        )
        return

    script = (
        root
        / "scripts"
        / "25a_run_three_protocol_training.py"
    )

    if not script.exists():
        raise FileNotFoundError(
            script
        )

    cmd = [
        sys.executable,
        script,
        "--project-root",
        root,
        "--protocols",
        *protocols,
        "--model-seeds",
        *model_seeds,
        "--split-seed",
        SPLIT_SEED,
    ]

    if force:
        cmd.append(
            "--force"
        )

    run_command(
        cmd,
        cwd=root,
    )


def ensure_downstream_pipeline(
    root: Path,
    protocol: str,
    model_seed: int,
    force: bool,
) -> None:
    """
    Run every downstream biological-context stage with the SAME seed.

    This is the key difference from earlier semantic-only robustness tests:
    the entire learned pipeline varies with model_seed.
    """
    scripts = root / "scripts"

    script_27b = (
        scripts
        / "27b_train_local_evolution_conditioner.py"
    )

    script_28b = (
        scripts
        / "28b_train_structure_reliability_conditioner.py"
    )

    script_33a = (
        scripts
        / "33a_compare_pairwise_fusion_multiseed.py"
    )

    script_37a = (
        scripts
        / "37a_validate_compact_semantic_architecture.py"
    )

    for p in [
        script_27b,
        script_28b,
        script_33a,
        script_37a,
    ]:
        if not p.exists():
            raise FileNotFoundError(
                p
            )

    run_tag = tag(
        protocol,
        model_seed,
    )

    print()
    print("#" * 150)
    print(
        f"FULL PIPELINE | protocol={protocol} | seed={model_seed}"
    )
    print("#" * 150)

    # -------------------------------------------------------------------------
    # 27B — Local Evolution
    # -------------------------------------------------------------------------

    evo_ckpt = (
        root
        / "outputs"
        / "final"
        / f"seed{model_seed}"
        / "proteocast_local_evolution"
        / run_tag
        / "best_evolution_conditioner.pt"
    )

    if (
        force
        or not evo_ckpt.exists()
    ):
        run_command(
            [
                sys.executable,
                script_27b,
                "--project-root",
                root,
                "--protocol",
                protocol,
                "--split-seed",
                SPLIT_SEED,
                "--model-seed",
                model_seed,
                "--strength",
                STRENGTH,
            ],
            cwd=root,
        )
    else:
        print(
            f"[SKIP] Local Evolution: {evo_ckpt}"
        )

    # -------------------------------------------------------------------------
    # 28B — Reliability-aware Structure Core
    # -------------------------------------------------------------------------

    struct_ckpt = (
        root
        / "outputs"
        / "final"
        / f"seed{model_seed}"
        / "proteocast_structure_v2"
        / run_tag
        / "best_structure_reliability_conditioner.pt"
    )

    if (
        force
        or not struct_ckpt.exists()
    ):
        run_command(
            [
                sys.executable,
                script_28b,
                "--project-root",
                root,
                "--protocol",
                protocol,
                "--split-seed",
                SPLIT_SEED,
                "--model-seed",
                model_seed,
                "--strength",
                STRENGTH,
            ],
            cwd=root,
        )
    else:
        print(
            f"[SKIP] StructureV2: {struct_ckpt}"
        )

    # -------------------------------------------------------------------------
    # 33A — No-Pairwise Core Refiner
    # One matched refiner seed = model_seed
    # -------------------------------------------------------------------------

    core_ckpt = (
        root
        / "outputs"
        / "final"
        / f"seed{model_seed}"
        / "fusion_architecture_multiseed"
        / f"{protocol}_split{SPLIT_SEED}"
        / "no_pairwise"
        / f"refiner_seed{model_seed}"
        / "best_model.pt"
    )

    if (
        force
        or not core_ckpt.exists()
    ):
        run_command(
            [
                sys.executable,
                script_33a,
                "--project-root",
                root,
                "--protocol",
                protocol,
                "--split-seed",
                SPLIT_SEED,
                "--upstream-model-seed",
                model_seed,
                "--refiner-seeds",
                model_seed,
                "--strength",
                STRENGTH,
            ],
            cwd=root,
        )
    else:
        print(
            f"[SKIP] No-Pairwise Core: {core_ckpt}"
        )

    # -------------------------------------------------------------------------
    # 37A — Frozen final Compact Two-Expert Adaptive architecture
    #
    # The Stage-37A script also trains its internal controls, which is useful
    # for auditability. For final aggregation below we ONLY use:
    #     compact_two_expert_adaptive / seed{model_seed}
    # -------------------------------------------------------------------------

    compact_metrics = (
        root
        / "outputs"
        / "final"
        / f"seed{model_seed}"
        / "compact_semantic_architecture"
        / run_tag
        / "compact_two_expert_adaptive"
        / f"seed{model_seed}"
        / "metrics.json"
    )

    if (
        force
        or not compact_metrics.exists()
    ):
        run_command(
            [
                sys.executable,
                script_37a,
                "--project-root",
                root,
                "--protocol",
                protocol,
                "--split-seed",
                SPLIT_SEED,
                "--upstream-model-seed",
                model_seed,
                "--core-refiner-seed",
                model_seed,
                "--seeds",
                model_seed,
                "--strength",
                STRENGTH,
            ],
            cwd=root,
        )
    else:
        print(
            f"[SKIP] Compact BioD2Deep: {compact_metrics}"
        )


# =============================================================================
# Aggregation
# =============================================================================

def collect_per_seed(
    root: Path,
    protocols,
    model_seeds,
) -> pd.DataFrame:
    rows = []

    for protocol in protocols:
        for seed in model_seeds:
            run_tag = tag(
                protocol,
                seed,
            )

            d2_dir = (
                root
                / "outputs"
                / "training_v2"
                / "original_d2deep"
                / run_tag
            )

            final_dir = (
                root
                / "outputs"
                / "final"
                / f"seed{seed}"
                / "compact_semantic_architecture"
                / run_tag
                / "compact_two_expert_adaptive"
                / f"seed{seed}"
            )

            d2 = read_metrics(
                d2_dir
                / "metrics.json",
                d2_dir
                / "validation_predictions.csv",
            )

            final = read_metrics(
                final_dir
                / "metrics.json",
                final_dir
                / "validation_predictions.csv",
            )

            rows.append({
                "protocol": protocol,
                "seed": seed,
                "model": "D2Deep",
                "split_seed": SPLIT_SEED,
                **d2,
            })

            rows.append({
                "protocol": protocol,
                "seed": seed,
                "model": "BioD2Deep_Compact",
                "split_seed": SPLIT_SEED,
                **final,
            })

    return pd.DataFrame(
        rows
    )


def build_paired_deltas(
    per_seed: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    protocols = list(
        dict.fromkeys(
            per_seed[
                "protocol"
            ].tolist()
        )
    )

    for protocol in protocols:
        sub = per_seed[
            per_seed[
                "protocol"
            ]
            == protocol
        ]

        seeds = sorted(
            sub[
                "seed"
            ].unique()
        )

        for seed in seeds:
            pair = sub[
                sub[
                    "seed"
                ]
                == seed
            ].set_index(
                "model"
            )

            if (
                "D2Deep"
                not in pair.index
                or "BioD2Deep_Compact"
                not in pair.index
            ):
                raise RuntimeError(
                    f"Incomplete pair: protocol={protocol}, seed={seed}"
                )

            base = pair.loc[
                "D2Deep"
            ]

            final = pair.loc[
                "BioD2Deep_Compact"
            ]

            row = {
                "protocol": protocol,
                "seed": int(
                    seed
                ),
            }

            # Lower loss is better, so this delta is expected to be negative.
            if (
                pd.notna(
                    base[
                        "val_loss"
                    ]
                )
                and pd.notna(
                    final[
                        "val_loss"
                    ]
                )
            ):
                row[
                    "delta_val_loss"
                ] = (
                    final[
                        "val_loss"
                    ]
                    - base[
                        "val_loss"
                    ]
                )
            else:
                row[
                    "delta_val_loss"
                ] = np.nan

            for metric in METRICS:
                row[
                    f"delta_{metric}"
                ] = (
                    final[
                        metric
                    ]
                    - base[
                        metric
                    ]
                )

            rows.append(
                row
            )

    return pd.DataFrame(
        rows
    )


def build_aggregate_metrics(
    per_seed: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    group_cols = [
        "protocol",
        "model",
    ]

    for (
        protocol,
        model,
    ), sub in per_seed.groupby(
        group_cols,
        sort=False,
    ):
        row = {
            "protocol": protocol,
            "model": model,
            "n_seeds": int(
                len(
                    sub
                )
            ),
        }

        for metric in [
            "val_loss",
            *METRICS,
        ]:
            values = pd.to_numeric(
                sub[
                    metric
                ],
                errors="coerce",
            )

            row[
                f"{metric}_mean"
            ] = float(
                values.mean()
            )

            row[
                f"{metric}_sd"
            ] = float(
                values.std(
                    ddof=1
                )
            )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def build_delta_aggregate(
    paired: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for protocol, sub in paired.groupby(
        "protocol",
        sort=False,
    ):
        row = {
            "protocol": protocol,
            "n_seeds": int(
                len(
                    sub
                )
            ),
        }

        for col in [
            "delta_val_loss",
            *[
                f"delta_{m}"
                for m in METRICS
            ],
        ]:
            values = pd.to_numeric(
                sub[
                    col
                ],
                errors="coerce",
            )

            row[
                f"{col}_mean"
            ] = float(
                values.mean()
            )

            row[
                f"{col}_sd"
            ] = float(
                values.std(
                    ddof=1
                )
            )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def build_win_counts(
    paired: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for protocol, sub in paired.groupby(
        "protocol",
        sort=False,
    ):
        # Loss: negative delta = BioD2Deep win
        loss = pd.to_numeric(
            sub[
                "delta_val_loss"
            ],
            errors="coerce",
        ).to_numpy(
            dtype=float
        )

        rows.append({
            "protocol": protocol,
            "metric": "val_loss",
            "biod2deep_wins": int(
                np.sum(
                    loss < -1e-12
                )
            ),
            "d2deep_wins": int(
                np.sum(
                    loss > 1e-12
                )
            ),
            "ties": int(
                np.sum(
                    np.abs(
                        loss
                    )
                    <= 1e-12
                )
            ),
        })

        for metric in METRICS:
            values = pd.to_numeric(
                sub[
                    f"delta_{metric}"
                ],
                errors="coerce",
            ).to_numpy(
                dtype=float
            )

            rows.append({
                "protocol": protocol,
                "metric": metric,
                "biod2deep_wins": int(
                    np.sum(
                        values > 1e-12
                    )
                ),
                "d2deep_wins": int(
                    np.sum(
                        values < -1e-12
                    )
                ),
                "ties": int(
                    np.sum(
                        np.abs(
                            values
                        )
                        <= 1e-12
                    )
                ),
            })

    return pd.DataFrame(
        rows
    )


def build_protocol_sign_summary(
    delta_agg: pd.DataFrame,
) -> pd.DataFrame:
    """
    At the protocol level, summarize whether the MEAN paired delta points
    in the beneficial direction.

    Useful for statements like:
        mean AUROC improved in 3/3 protocols.
    """
    rows = []

    # loss: mean delta < 0 is beneficial
    values = delta_agg[
        "delta_val_loss_mean"
    ].to_numpy(
        dtype=float
    )

    rows.append({
        "metric": "val_loss",
        "protocols_better": int(
            np.sum(
                values < 0
            )
        ),
        "protocols_worse": int(
            np.sum(
                values > 0
            )
        ),
        "protocols_tied": int(
            np.sum(
                values == 0
            )
        ),
        "n_protocols": int(
            len(
                values
            )
        ),
    })

    for metric in METRICS:
        values = delta_agg[
            f"delta_{metric}_mean"
        ].to_numpy(
            dtype=float
        )

        rows.append({
            "metric": metric,
            "protocols_better": int(
                np.sum(
                    values > 0
                )
            ),
            "protocols_worse": int(
                np.sum(
                    values < 0
                )
            ),
            "protocols_tied": int(
                np.sum(
                    values == 0
                )
            ),
            "n_protocols": int(
                len(
                    values
                )
            ),
        })

    return pd.DataFrame(
        rows
    )


def aggregate_and_save(
    root: Path,
    protocols,
    model_seeds,
) -> None:
    per_seed = collect_per_seed(
        root,
        protocols,
        model_seeds,
    )

    paired = build_paired_deltas(
        per_seed
    )

    aggregate = build_aggregate_metrics(
        per_seed
    )

    delta_agg = build_delta_aggregate(
        paired
    )

    wins = build_win_counts(
        paired
    )

    protocol_sign = build_protocol_sign_summary(
        delta_agg
    )

    out_dir = (
        root
        / "outputs"
        / "final"
        / "final_compact_multiseed"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    per_seed_path = (
        out_dir
        / "per_seed_metrics.csv"
    )

    paired_path = (
        out_dir
        / "paired_deltas.csv"
    )

    aggregate_path = (
        out_dir
        / "aggregate_metrics.csv"
    )

    delta_agg_path = (
        out_dir
        / "paired_delta_aggregate.csv"
    )

    wins_path = (
        out_dir
        / "win_counts.csv"
    )

    sign_path = (
        out_dir
        / "protocol_sign_summary.csv"
    )

    per_seed.to_csv(
        per_seed_path,
        index=False,
    )

    paired.to_csv(
        paired_path,
        index=False,
    )

    aggregate.to_csv(
        aggregate_path,
        index=False,
    )

    delta_agg.to_csv(
        delta_agg_path,
        index=False,
    )

    wins.to_csv(
        wins_path,
        index=False,
    )

    protocol_sign.to_csv(
        sign_path,
        index=False,
    )

    summary = {
        "experiment": (
            "Stage 38B - Frozen BioD2Deep Full Three-Protocol Multi-Seed Robustness"
        ),
        "architecture_frozen": True,
        "split_seed": SPLIT_SEED,
        "model_seeds": [
            int(
                s
            )
            for s in model_seeds
        ],
        "strength": STRENGTH,
        "threshold": THRESHOLD,
        "protocols": list(
            protocols
        ),
        "seed_definition": (
            "For each seed s, D2Deep, PhysChem, LocalEvolution, StructureV2, "
            "NoPairwise core refiner, and compact semantic expert fusion all "
            "use the matched seed s. The data split remains fixed at seed42."
        ),
        "frozen_architecture": {
            "backbone": "D2Deep global epistatic representation",
            "physchem": "15D WT/MUT/DELTA physicochemical perturbation",
            "local_evolution": [
                "gemme_variant_score",
                "gemme_mean",
                "local_confidence",
            ],
            "structure_core": [
                "burial_weight",
                "pLDDT_as_reliability",
            ],
            "core_fusion": "No-Pairwise nonlinear refiner",
            "semantic_expert_1": [
                "variant_class",
                "residue_class",
            ],
            "semantic_expert_2": [
                "gemme_segment_mean",
                "gemme_segment_state",
                "plddt_segment_mean",
                "plddt_segment_state",
            ],
            "semantic_fusion": "adaptive 2-way gate",
            "final_form": (
                "z = z_D2Deep + 0.2*tanh(r_core + delta_semantic)"
            ),
        },
        "aggregate_metrics": aggregate.to_dict(
            orient="records"
        ),
        "paired_delta_aggregate": delta_agg.to_dict(
            orient="records"
        ),
        "win_counts": wins.to_dict(
            orient="records"
        ),
        "protocol_sign_summary": protocol_sign.to_dict(
            orient="records"
        ),
    }

    summary_path = (
        out_dir
        / "robustness_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # Console report
    # -------------------------------------------------------------------------

    print()
    print("=" * 190)
    print(
        "STAGE 38B — FINAL BIOD2DEEP THREE-PROTOCOL FULL MULTI-SEED ROBUSTNESS"
    )
    print("=" * 190)

    print()
    print(
        "AGGREGATE MEAN ± SD"
    )
    print(
        "-" * 190
    )
    print(
        aggregate.to_string(
            index=False
        )
    )

    print()
    print(
        "PAIRED DELTA AGGREGATE: BIOD2DEEP - D2DEEP"
    )
    print(
        "-" * 190
    )
    print(
        delta_agg.to_string(
            index=False
        )
    )

    print()
    print(
        "WIN COUNTS"
    )
    print(
        "-" * 190
    )
    print(
        wins.to_string(
            index=False
        )
    )

    print()
    print(
        "PROTOCOL-LEVEL MEAN SIGN SUMMARY"
    )
    print(
        "-" * 190
    )
    print(
        protocol_sign.to_string(
            index=False
        )
    )

    print()
    print(
        "SAVED FILES"
    )
    print(
        "-" * 190
    )

    for p in [
        per_seed_path,
        paired_path,
        aggregate_path,
        delta_agg_path,
        wins_path,
        sign_path,
        summary_path,
    ]:
        print(
            p
        )

    print("=" * 190)


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(
            __file__
        ).resolve().parents[1],
    )

    ap.add_argument(
        "--protocols",
        nargs="+",
        choices=ALL_PROTOCOLS,
        default=ALL_PROTOCOLS,
    )

    ap.add_argument(
        "--model-seeds",
        nargs="+",
        type=int,
        default=DEFAULT_MODEL_SEEDS,
    )

    ap.add_argument(
        "--aggregate-only",
        action="store_true",
        help=(
            "Only aggregate existing results; do not launch any training."
        ),
    )

    ap.add_argument(
        "--force",
        action="store_true",
        help=(
            "Force retraining existing outputs. Normally NOT recommended."
        ),
    )

    return ap.parse_args()


def main():
    args = parse_args()

    root = args.project_root.resolve()

    protocols = list(
        args.protocols
    )

    model_seeds = [
        int(
            x
        )
        for x in args.model_seeds
    ]

    if not args.aggregate_only:
        # ---------------------------------------------------------------------
        # A. Full paired D2Deep + Stable PhysChem runs
        # ---------------------------------------------------------------------
        ensure_d2deep_and_physchem(
            root=root,
            protocols=protocols,
            model_seeds=model_seeds,
            force=args.force,
        )

        # ---------------------------------------------------------------------
        # B. All downstream frozen BioD2Deep stages
        # ---------------------------------------------------------------------
        for protocol in protocols:
            for seed in model_seeds:
                ensure_downstream_pipeline(
                    root=root,
                    protocol=protocol,
                    model_seed=seed,
                    force=args.force,
                )

    # -------------------------------------------------------------------------
    # C. Final paired aggregation
    # -------------------------------------------------------------------------
    aggregate_and_save(
        root=root,
        protocols=protocols,
        model_seeds=model_seeds,
    )


if __name__ == "__main__":
    main()
