#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage17A — BioD2Deep Development Freeze Manifest
================================================

Purpose
-------
Freeze the current best development candidate BEFORE untouched validation.

Frozen candidate:
    Stage12H — Decision-Preserving Intra-Side Rank Refiner

This stage:
    - does NOT train,
    - does NOT alter checkpoints,
    - does NOT tune thresholds,
    - does NOT select external results,
    - records SHA256 hashes of the exact development artifacts,
    - records the existing mean-logit development metrics,
    - writes an untouched-validation protocol contract.

Why this matters
----------------
After this freeze, TP53 DMS / temporal ClinVar (or another predeclared
untouched benchmark) must be evaluated with the exact frozen model and
protocol. The untouched result must not trigger architecture/loss/threshold
retuning.

Recommended run
---------------
cd D:\\1\\D2Deep-PLUS\\pythonProject

python .\\scripts\\02\\17a_freeze_biod2deep_final_development_candidate.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


EXPECTED_SEEDS = [42, 43, 44, 45, 46]


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )

    ap.add_argument(
        "--source-stage",
        type=Path,
        default=None,
        help=(
            "Frozen development candidate. Defaults to "
            "outputs/final/stage12h_decision_preserving_intraside_rank_refiner"
        ),
    )

    ap.add_argument(
        "--candidate-script",
        type=Path,
        default=None,
        help=(
            "Exact training/inference script for the frozen candidate. "
            "Defaults to scripts/02/12h_train_decision_preserving_intraside_rank_refiner.py"
        ),
    )

    return ap.parse_args()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024):
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def file_record(path: Path, root: Path):
    return {
        "path": str(
            path.relative_to(root)
            if path.is_relative_to(root)
            else path
        ),
        "size_bytes": int(
            path.stat().st_size
        ),
        "sha256": sha256_file(
            path
        ),
    }


def discover_seed_dirs(source_stage: Path):
    found = {}

    for p in source_stage.glob("seed*"):
        if not p.is_dir():
            continue

        try:
            seed = int(
                p.name.replace(
                    "seed",
                    "",
                )
            )
        except ValueError:
            continue

        found[
            seed
        ] = p

    missing = [
        s
        for s in EXPECTED_SEEDS
        if s not in found
    ]

    if missing:
        raise RuntimeError(
            f"Missing expected Stage12H seeds: {missing}"
        )

    return {
        s: found[
            s
        ]
        for s in EXPECTED_SEEDS
    }


def require_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            path
        )

    if not path.is_file():
        raise RuntimeError(
            f"Expected file: {path}"
        )

    return path


def optional_file_record(path: Path, root: Path):
    if not path.exists():
        return None

    return file_record(
        path,
        root,
    )


def read_mean_logit_summary(path: Path):
    if not path.exists():
        return None

    df = pd.read_csv(
        path
    )

    return df.to_dict(
        orient="records"
    )


def main():
    args = parse_args()

    root = (
        args.project_root
        .resolve()
    )

    if args.source_stage is None:
        source_stage = (
            root
            / "outputs/final/stage12h_decision_preserving_intraside_rank_refiner"
        )
    else:
        source_stage = (
            args.source_stage
            if args.source_stage.is_absolute()
            else root
            / args.source_stage
        ).resolve()

    if args.candidate_script is None:
        candidate_script = (
            root
            / "scripts/02/12h_train_decision_preserving_intraside_rank_refiner.py"
        )
    else:
        candidate_script = (
            args.candidate_script
            if args.candidate_script.is_absolute()
            else root
            / args.candidate_script
        ).resolve()

    require_file(
        candidate_script
    )

    if not source_stage.exists():
        raise FileNotFoundError(
            source_stage
        )

    seed_dirs = discover_seed_dirs(
        source_stage
    )

    out_dir = (
        root
        / "outputs/final/stage17a_biod2deep_development_freeze"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 132)
    print(
        "STAGE17A — BIOD2DEEP DEVELOPMENT FREEZE MANIFEST"
    )
    print("=" * 132)
    print(
        f"Project root:     {root}"
    )
    print(
        f"Frozen candidate: {source_stage}"
    )
    print(
        f"Candidate script: {candidate_script}"
    )
    print(
        f"Seeds:            {EXPECTED_SEEDS}"
    )
    print(
        "Training:         NONE"
    )
    print(
        "Model changes:    NONE"
    )
    print(
        "Purpose:          lock exact artifacts before untouched validation"
    )

    artifacts = {
        "candidate_script": file_record(
            candidate_script,
            root,
        ),
        "stage_level": {},
        "seeds": {},
    }

    stage_level_candidates = [
        "mean_logit_ensemble_summary.csv",
        "per_seed_summary.csv",
        "stage12h_summary.json",
    ]

    for name in stage_level_candidates:
        path = (
            source_stage
            / name
        )

        rec = optional_file_record(
            path,
            root,
        )

        if rec is not None:
            artifacts[
                "stage_level"
            ][
                name
            ] = rec

    required_seed_files = [
        "selected_predictions.npz",
        "selected_config.json",
        "preprocessing.json",
        "training_history.csv",
    ]

    optional_seed_files = [
        "selected_model.pt",
        "scale_summary.json",
    ]

    for seed, seed_dir in seed_dirs.items():
        seed_records = {}

        for name in required_seed_files:
            path = (
                seed_dir
                / name
            )

            require_file(
                path
            )

            seed_records[
                name
            ] = file_record(
                path,
                root,
            )

        for name in optional_seed_files:
            path = (
                seed_dir
                / name
            )

            rec = optional_file_record(
                path,
                root,
            )

            if rec is not None:
                seed_records[
                    name
                ] = rec

        artifacts[
            "seeds"
        ][
            str(
                seed
            )
        ] = seed_records

    mean_summary_path = (
        source_stage
        / "mean_logit_ensemble_summary.csv"
    )

    development_metrics = read_mean_logit_summary(
        mean_summary_path
    )

    freeze_time = datetime.now(
        timezone.utc
    ).isoformat()

    untouched_contract = {
        "candidate": (
            "Stage12H Decision-Preserving Intra-Side Rank Refiner"
        ),
        "ensemble": (
            "five-seed mean-logit; seeds 42,43,44,45,46"
        ),
        "decision_threshold": (
            "logit >= 0 / probability >= 0.5"
        ),
        "primary_metrics": [
            "AUROC",
            "AUPRC",
            "F1",
            "MCC",
        ],
        "secondary_metrics": [
            "BCE",
            "Brier",
            "ECE-10",
            "AURC",
            "Error Rescue Rate",
            "Correction Precision",
            "Net Rescue Rate",
            "FN Rescue Rate",
            "FP Rescue Rate",
            "Rank Rescue Rate",
            "Rank Harm Rate",
            "Net Pair Gain",
        ],
        "context_policy": (
            "Use the same established PhysChem and ProteoCast context "
            "construction. Report context coverage before metrics. "
            "No label-conditioned filtering."
        ),
        "preprocessing_policy": (
            "Reuse frozen preprocessing/scalers from the development model. "
            "Do not fit scalers on untouched labels."
        ),
        "model_selection_policy": (
            "No checkpoint, architecture, loss, threshold, calibration, "
            "or hyperparameter changes after seeing untouched results."
        ),
        "external_label_policy": (
            "Untouched labels are evaluation-only."
        ),
        "reporting_policy": (
            "Report all predeclared primary metrics regardless of direction. "
            "Do not replace unfavorable primary metrics with favorable "
            "secondary metrics."
        ),
        "preferred_untouched_benchmark_order": [
            (
                "Temporal ClinVar split if a date-clean, label-consistent "
                "binary set can be built without overlap with development data"
            ),
            (
                "TP53 DMS as an orthogonal functional-assay validation "
                "if the label mapping is predeclared before inference"
            ),
        ],
    }

    manifest = {
        "stage": (
            "17A"
        ),
        "status": (
            "DEVELOPMENT_FROZEN"
        ),
        "freeze_time_utc": (
            freeze_time
        ),
        "project_root": str(
            root
        ),
        "source_stage": str(
            source_stage
        ),
        "candidate_script": str(
            candidate_script
        ),
        "frozen_seeds": (
            EXPECTED_SEEDS
        ),
        "artifacts": (
            artifacts
        ),
        "development_metrics": (
            development_metrics
        ),
        "scientific_status": {
            "current_best_development_candidate": True,
            "hard_4x3_target_met": False,
            "reason_not_hard_pass": (
                "Stage12H still has a small Five-Gene AUROC deficit and "
                "a DRGN AUROC deficit versus D2Deep in the frozen "
                "development evaluation."
            ),
            "why_freeze_anyway": (
                "Stage16A did not reveal a single consistent Internal-supported "
                "context rule that justifies another structural revision. "
                "Further DRGN-guided tuning would risk benchmark overfitting."
            ),
        },
        "untouched_validation_contract": (
            untouched_contract
        ),
    }

    manifest_path = (
        out_dir
        / "biod2deep_development_freeze_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    protocol_path = (
        out_dir
        / "UNTOUCHED_VALIDATION_PROTOCOL.md"
    )

    protocol_text = f"""# BioD2Deep Untouched Validation Protocol

Freeze time (UTC): `{freeze_time}`

## Frozen development candidate

- Model: **Stage12H — Decision-Preserving Intra-Side Rank Refiner**
- Seeds: **42, 43, 44, 45, 46**
- Ensemble: **mean-logit**
- Threshold: **0.5 probability / 0 logit**
- Source stage: `{source_stage}`

## Primary metrics

1. AUROC
2. AUPRC
3. F1
4. MCC

These remain the primary metrics regardless of the direction of the result.

## Secondary / mechanism metrics

- BCE
- Brier score
- ECE-10
- AURC
- Error Rescue Rate
- Correction Precision
- Net Rescue Rate
- FN / FP Rescue Rate
- Rank Rescue Rate
- Rank Harm Rate
- Net Pair Gain

## Frozen rules

After viewing untouched benchmark labels/results:

- do **not** change architecture;
- do **not** change loss;
- do **not** change checkpoint;
- do **not** change seed set;
- do **not** change ensemble method;
- do **not** tune classification threshold;
- do **not** calibrate on untouched labels;
- do **not** filter samples using labels;
- do **not** redefine primary metrics.

## Context policy

Use the existing PhysChem and ProteoCast context construction.
Report context availability/coverage before outcome metrics.
Missing-context handling must be predeclared and label-independent.

## Preferred untouched benchmark

1. **Temporal ClinVar** if a date-clean, label-consistent binary set can be
   constructed with no development overlap.
2. **TP53 DMS** as an orthogonal assay validation if the functional-score
   mapping to the evaluation task is declared before seeing model results.

## Interpretation

This freeze does **not** claim the Stage12H development candidate has already
met the original strict 4-metric × 3-benchmark hard target.

It establishes the point at which model development stops so that the next
benchmark can serve as a genuinely untouched validation rather than another
development set.
"""

    protocol_path.write_text(
        protocol_text,
        encoding="utf-8",
    )

    print(
        "\nFreeze manifest:",
        manifest_path,
    )
    print(
        "Untouched protocol:",
        protocol_path,
    )

    print(
        "\nSTATUS: DEVELOPMENT_FROZEN"
    )
    print(
        "Next action: build/evaluate one predeclared untouched benchmark "
        "without changing the frozen candidate."
    )


if __name__ == "__main__":
    main()
