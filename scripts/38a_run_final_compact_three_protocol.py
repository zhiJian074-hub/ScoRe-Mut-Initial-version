#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
38a_run_final_compact_three_protocol.py

Stage 38A — Frozen Compact BioD2Deep Three-Protocol Validation

Goal
----
After architecture freeze, validate the final Compact BioD2Deep under:
1) row_stratified
2) mutation_grouped
3) canonical_grouped

Frozen architecture
-------------------
D2Deep global epistatic backbone
+ Stable PhysChem residual
+ Local Evolution conditioner
+ Reliability-aware Structure core
+ No-Pairwise nonlinear core refiner
+ Evolution-Semantics Expert
+ Regional-Context Expert
+ Adaptive 2-way semantic gate

Fixed configuration
-------------------
split_seed          = 42
upstream_model_seed = 45
core_refiner_seed   = 45
semantic_seed       = 45
strength            = 0.2
threshold           = 0.5

Principles
----------
- No architecture tuning in Stage 38A.
- No strength/threshold tuning after seeing protocol results.
- Existing outputs are skipped by default.
- Use --force only if you intentionally want to rerun an existing stage.

Run
---
python scripts/38a_run_final_compact_three_protocol.py

Aggregate existing results only:
python scripts/38a_run_final_compact_three_protocol.py --aggregate-only
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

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


ALL_PROTOCOLS = [
    "row_stratified",
    "mutation_grouped",
    "canonical_grouped",
]

SPLIT_SEED = 42
UPSTREAM_MODEL_SEED = 45
CORE_REFINER_SEED = 45
SEMANTIC_SEED = 45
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


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_command(cmd, cwd: Path) -> None:
    print()
    print("=" * 140)
    print("RUN:", " ".join(str(x) for x in cmd))
    print("=" * 140)
    subprocess.run(
        [str(x) for x in cmd],
        cwd=str(cwd),
        check=True,
    )


def recursive_find_scalar(obj: Any, key: str) -> Optional[float]:
    if isinstance(obj, dict):
        if key in obj:
            value = obj[key]
            if isinstance(value, (int, float, np.integer, np.floating)):
                return float(value)

        for value in obj.values():
            found = recursive_find_scalar(value, key)
            if found is not None:
                return found

    elif isinstance(obj, list):
        for value in obj:
            found = recursive_find_scalar(value, key)
            if found is not None:
                return found

    return None


def compute_metrics_from_predictions(path: Path) -> Dict[str, float]:
    df = pd.read_csv(path)

    if "label" not in df.columns:
        raise ValueError(f"label column not found in {path}")

    probability_candidates = [
        "probability",
        "semantic_expert_probability",
        "semantic_enrichment_probability",
        "final_probability",
        "prob",
    ]

    prob_col = None
    for c in probability_candidates:
        if c in df.columns:
            prob_col = c
            break

    if prob_col is None:
        raise ValueError(
            f"No probability column found in {path}. "
            f"Columns={list(df.columns)}"
        )

    y = pd.to_numeric(df["label"], errors="raise").to_numpy(dtype=int)
    p = pd.to_numeric(df[prob_col], errors="raise").to_numpy(dtype=float)
    pred = (p >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
    }


def read_model_metrics(
    metrics_path: Path,
    predictions_path: Optional[Path] = None,
) -> Dict[str, Optional[float]]:
    result = {m: None for m in METRICS}
    result["val_loss"] = None
    result["best_epoch"] = None
    result["new_trainable_parameters"] = None

    if metrics_path.exists():
        obj = load_json(metrics_path)

        aliases = {
            "roc_auc": ["roc_auc", "auc", "auroc"],
            "pr_auc": ["pr_auc", "auprc", "average_precision"],
            "f1": ["f1", "f1_score"],
            "mcc": ["mcc"],
            "accuracy": ["accuracy"],
            "precision": ["precision"],
            "recall": ["recall"],
            "specificity": ["specificity"],
        }

        for metric, names in aliases.items():
            for name in names:
                value = recursive_find_scalar(obj, name)
                if value is not None:
                    result[metric] = value
                    break

        for name in ["best_val_loss", "val_loss", "loss"]:
            value = recursive_find_scalar(obj, name)
            if value is not None:
                result["val_loss"] = value
                break

        result["best_epoch"] = recursive_find_scalar(obj, "best_epoch")
        result["new_trainable_parameters"] = recursive_find_scalar(
            obj,
            "new_trainable_parameters",
        )

    missing = [m for m in METRICS if result[m] is None]

    if missing:
        if predictions_path is None or not predictions_path.exists():
            raise FileNotFoundError(
                f"Cannot recover metrics {missing}. "
                f"metrics={metrics_path}, predictions={predictions_path}"
            )

        fallback = compute_metrics_from_predictions(predictions_path)
        for m in missing:
            result[m] = fallback[m]

    return result


def protocol_tag(protocol: str) -> str:
    return (
        f"{protocol}_"
        f"split{SPLIT_SEED}_"
        f"model{UPSTREAM_MODEL_SEED}"
    )


def ensure_protocol_pipeline(root: Path, protocol: str, force: bool) -> None:
    scripts_dir = root / "scripts"

    script_27b = scripts_dir / "27b_train_local_evolution_conditioner.py"
    script_28b = scripts_dir / "28b_train_structure_reliability_conditioner.py"
    script_33a = scripts_dir / "33a_compare_pairwise_fusion_multiseed.py"
    script_37a = scripts_dir / "37a_validate_compact_semantic_architecture.py"

    for p in [script_27b, script_28b, script_33a, script_37a]:
        if not p.exists():
            raise FileNotFoundError(f"Required script missing: {p}")

    tag = protocol_tag(protocol)

    print()
    print("#" * 140)
    print(f"STAGE 38A | PROTOCOL = {protocol}")
    print("#" * 140)

    # D2Deep / PhysChem are frozen upstream results and should already exist.
    d2_ckpt = (
        root
        / "outputs"
        / "training_v2"
        / "original_d2deep"
        / tag
        / "best_model.pt"
    )

    phys_ckpt = (
        root
        / "outputs"
        / "training_v3"
        / "physchem_linear_residual"
        / tag
        / "best_model.pt"
    )

    for p in [d2_ckpt, phys_ckpt]:
        if not p.exists():
            raise FileNotFoundError(
                "Frozen upstream checkpoint missing. Stage 38A does not "
                "retrain D2Deep/PhysChem automatically.\n"
                f"Missing: {p}"
            )

    # 27B Local Evolution
    evo_ckpt = (
        root
        / "outputs"
        / "final"
        / f"seed{UPSTREAM_MODEL_SEED}"
        / "proteocast_local_evolution"
        / tag
        / "best_evolution_conditioner.pt"
    )

    if force or not evo_ckpt.exists():
        run_command(
            [
                sys.executable,
                script_27b,
                "--project-root", root,
                "--protocol", protocol,
                "--split-seed", SPLIT_SEED,
                "--model-seed", UPSTREAM_MODEL_SEED,
                "--strength", STRENGTH,
            ],
            cwd=root,
        )
    else:
        print(f"[SKIP] Local Evolution exists: {evo_ckpt}")

    # 28B StructureV2
    struct_ckpt = (
        root
        / "outputs"
        / "final"
        / f"seed{UPSTREAM_MODEL_SEED}"
        / "proteocast_structure_v2"
        / tag
        / "best_structure_reliability_conditioner.pt"
    )

    if force or not struct_ckpt.exists():
        run_command(
            [
                sys.executable,
                script_28b,
                "--project-root", root,
                "--protocol", protocol,
                "--split-seed", SPLIT_SEED,
                "--model-seed", UPSTREAM_MODEL_SEED,
                "--strength", STRENGTH,
            ],
            cwd=root,
        )
    else:
        print(f"[SKIP] StructureV2 exists: {struct_ckpt}")

    # 33A No-Pairwise core, refiner seed45 only.
    core_ckpt = (
        root
        / "outputs"
        / "final"
        / f"seed{UPSTREAM_MODEL_SEED}"
        / "fusion_architecture_multiseed"
        / f"{protocol}_split{SPLIT_SEED}"
        / "no_pairwise"
        / f"refiner_seed{CORE_REFINER_SEED}"
        / "best_model.pt"
    )

    if force or not core_ckpt.exists():
        run_command(
            [
                sys.executable,
                script_33a,
                "--project-root", root,
                "--protocol", protocol,
                "--split-seed", SPLIT_SEED,
                "--upstream-model-seed", UPSTREAM_MODEL_SEED,
                "--refiner-seeds", CORE_REFINER_SEED,
                "--strength", STRENGTH,
            ],
            cwd=root,
        )
    else:
        print(f"[SKIP] No-Pairwise core exists: {core_ckpt}")

    # 37A Compact Two-Expert Adaptive, semantic seed45 only.
    # Existing mutation_grouped 5-seed output is protected because this
    # checkpoint already exists and therefore Stage37A will be skipped.
    compact_metrics = (
        root
        / "outputs"
        / "final"
        / f"seed{UPSTREAM_MODEL_SEED}"
        / "compact_semantic_architecture"
        / tag
        / "compact_two_expert_adaptive"
        / f"seed{SEMANTIC_SEED}"
        / "metrics.json"
    )

    if force or not compact_metrics.exists():
        run_command(
            [
                sys.executable,
                script_37a,
                "--project-root", root,
                "--protocol", protocol,
                "--split-seed", SPLIT_SEED,
                "--upstream-model-seed", UPSTREAM_MODEL_SEED,
                "--core-refiner-seed", CORE_REFINER_SEED,
                "--seeds", SEMANTIC_SEED,
                "--strength", STRENGTH,
            ],
            cwd=root,
        )
    else:
        print(f"[SKIP] Compact Semantic exists: {compact_metrics}")


def aggregate_results(root: Path, protocols) -> None:
    rows = []

    for protocol in protocols:
        tag = protocol_tag(protocol)

        d2_dir = (
            root
            / "outputs"
            / "training_v2"
            / "original_d2deep"
            / tag
        )

        final_dir = (
            root
            / "outputs"
            / "final"
            / f"seed{UPSTREAM_MODEL_SEED}"
            / "compact_semantic_architecture"
            / tag
            / "compact_two_expert_adaptive"
            / f"seed{SEMANTIC_SEED}"
        )

        d2_metrics = read_model_metrics(
            d2_dir / "metrics.json",
            d2_dir / "validation_predictions.csv",
        )

        final_metrics = read_model_metrics(
            final_dir / "metrics.json",
            final_dir / "validation_predictions.csv",
        )

        rows.append(
            {
                "protocol": protocol,
                "model": "D2Deep",
                "split_seed": SPLIT_SEED,
                "model_seed": UPSTREAM_MODEL_SEED,
                "semantic_seed": np.nan,
                **d2_metrics,
            }
        )

        rows.append(
            {
                "protocol": protocol,
                "model": "BioD2Deep_Compact",
                "split_seed": SPLIT_SEED,
                "model_seed": UPSTREAM_MODEL_SEED,
                "semantic_seed": SEMANTIC_SEED,
                **final_metrics,
            }
        )

    metrics_df = pd.DataFrame(rows)

    out_dir = (
        root
        / "outputs"
        / "final"
        / f"seed{UPSTREAM_MODEL_SEED}"
        / "final_compact_three_protocol"
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = out_dir / "three_protocol_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    delta_rows = []

    for protocol in protocols:
        sub = metrics_df[
            metrics_df["protocol"] == protocol
        ].set_index("model")

        base = sub.loc["D2Deep"]
        final = sub.loc["BioD2Deep_Compact"]

        row = {"protocol": protocol}

        if pd.notna(base["val_loss"]) and pd.notna(final["val_loss"]):
            row["delta_val_loss"] = (
                final["val_loss"] - base["val_loss"]
            )
        else:
            row["delta_val_loss"] = np.nan

        for metric in METRICS:
            row[f"delta_{metric}"] = final[metric] - base[metric]

        delta_rows.append(row)

    delta_df = pd.DataFrame(delta_rows)
    delta_path = out_dir / "deltas_vs_d2deep.csv"
    delta_df.to_csv(delta_path, index=False)

    summary = {
        "experiment": (
            "Stage 38A - Frozen Compact BioD2Deep Three-Protocol Validation"
        ),
        "architecture_frozen": True,
        "architecture": {
            "global_epistasis": "D2Deep official 2200D representation",
            "physchem": "15D WT/MUT/DELTA physicochemical perturbation",
            "local_evolution": [
                "gemme_variant_score",
                "gemme_mean",
                "local_confidence",
            ],
            "structure_core": [
                "burial_weight",
                "pLDDT as structural reliability",
            ],
            "core_fusion": "No-Pairwise nonlinear context refiner",
            "semantic_experts": {
                "evolution_semantics": [
                    "variant_class",
                    "residue_class",
                ],
                "regional_context": [
                    "gemme_segment_mean",
                    "gemme_segment_state",
                    "plddt_segment_mean",
                    "plddt_segment_state",
                ],
            },
            "semantic_fusion": "Adaptive 2-way gate",
            "final_equation": (
                "z_final = z_D2Deep + 0.2*tanh(r_core + delta_semantic)"
            ),
        },
        "fixed_configuration": {
            "split_seed": SPLIT_SEED,
            "upstream_model_seed": UPSTREAM_MODEL_SEED,
            "core_refiner_seed": CORE_REFINER_SEED,
            "semantic_seed": SEMANTIC_SEED,
            "strength": STRENGTH,
            "threshold": THRESHOLD,
        },
        "protocols": list(protocols),
        "absolute_metrics": metrics_df.to_dict(orient="records"),
        "deltas_vs_d2deep": delta_df.to_dict(orient="records"),
    }

    summary_path = out_dir / "three_protocol_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    display_cols = [
        "protocol",
        "model",
        "roc_auc",
        "pr_auc",
        "f1",
        "mcc",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "val_loss",
    ]

    print()
    print("=" * 170)
    print("STAGE 38A — FINAL COMPACT BIOD2DEEP THREE-PROTOCOL SUMMARY")
    print("=" * 170)

    print()
    print("ABSOLUTE METRICS")
    print("-" * 170)
    print(metrics_df[display_cols].to_string(index=False))

    print()
    print("BIOD2DEEP - D2DEEP")
    print("-" * 170)
    print(delta_df.to_string(index=False))

    print()
    print("SAVED FILES")
    print("-" * 170)
    print(metrics_path)
    print(delta_path)
    print(summary_path)

    print("=" * 170)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )

    ap.add_argument(
        "--protocols",
        nargs="+",
        choices=ALL_PROTOCOLS,
        default=ALL_PROTOCOLS,
    )

    ap.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Only aggregate existing results; do not launch training.",
    )

    ap.add_argument(
        "--force",
        action="store_true",
        help=(
            "Force rerunning existing stages. Normally not recommended."
        ),
    )

    args = ap.parse_args()
    root = args.project_root.resolve()

    if not args.aggregate_only:
        for protocol in args.protocols:
            ensure_protocol_pipeline(
                root=root,
                protocol=protocol,
                force=args.force,
            )

    aggregate_results(
        root=root,
        protocols=args.protocols,
    )


if __name__ == "__main__":
    main()
