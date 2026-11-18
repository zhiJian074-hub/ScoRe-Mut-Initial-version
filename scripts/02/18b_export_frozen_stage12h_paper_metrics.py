#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage18B — Frozen Stage12H Paper Metrics Exporter
=================================================

Purpose
-------
Re-analyze the DEVELOPMENT-FROZEN Stage12H predictions for paper Sections
3.1 / 3.2 / 3.3 without retraining or modifying the model.

Reads only:
    outputs/final/stage12h_decision_preserving_intraside_rank_refiner/
        seed42/selected_predictions.npz
        ...
        seed46/selected_predictions.npz

The saved Stage12H predictions correspond to the FINAL primary scopes:
    3.1 Internal canonical validation
    3.2 Five-Gene seen-protein + unseen-mutation subset (N=461)
    3.3 DRGN mutation-unseen subset (N=1662)

Outputs
-------
outputs/final/stage18b_frozen_stage12h_paper_metrics/
    per_seed_metrics.csv
    paired_delta_mean_sd.csv
    seed_win_counts.csv
    mean_logit_metrics.csv
    mean_logit_rescue_harm.csv
    mean_logit_rank_repair.csv
    summary.json

Important scientific note
-------------------------
This script intentionally DOES NOT recreate the old Row / Mutation training
protocols, Five-Gene full-594 final predictions, or DRGN Full/Seen final
predictions, because those are not present in the frozen Stage12H
selected_predictions.npz files.

The older documents can still be reported as DEVELOPMENT-STAGE evidence, but
they must be explicitly distinguished from the final Stage12H evaluation.

No training.
No threshold tuning.
No checkpoint selection.
No external-label fitting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


SEEDS = [42, 43, 44, 45, 46]

SCOPES = {
    "internal": {
        "paper_section": "3.1",
        "scope_name": "Internal canonical",
        "expected_n": 662,
    },
    "five": {
        "paper_section": "3.2",
        "scope_name": "Five-Gene unseen mutation",
        "expected_n": 461,
    },
    "drgn": {
        "paper_section": "3.3",
        "scope_name": "DRGN mutation-unseen",
        "expected_n": 1662,
    },
}

PRIMARY = [
    "auroc",
    "auprc",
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
        "--stage12h-dir",
        type=Path,
        default=None,
    )
    return ap.parse_args()


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def bce_from_logit(z, y):
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return (
        np.maximum(z, 0.0)
        - z * y
        + np.log1p(np.exp(-np.abs(z)))
    )


def metrics(y, z):
    y = np.asarray(y, dtype=np.int64)
    z = np.asarray(z, dtype=np.float64)
    p = sigmoid(z)
    pred = (z >= 0.0).astype(np.int64)

    if len(np.unique(y)) >= 2:
        auroc = float(roc_auc_score(y, p))
        mcc = float(matthews_corrcoef(y, pred))
    else:
        auroc = float("nan")
        mcc = float("nan")

    auprc = (
        float(average_precision_score(y, p))
        if int((y == 1).sum()) > 0
        else float("nan")
    )

    return {
        "bce": float(np.mean(bce_from_logit(z, y))),
        "auroc": auroc,
        "auprc": auprc,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": mcc,
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": (
            float(((pred == 0) & (y == 0)).sum() / max(1, (y == 0).sum()))
        ),
    }


def transition_profile(y, z_d2, z_bio):
    y = np.asarray(y, dtype=np.int64)
    d2 = (np.asarray(z_d2) >= 0.0).astype(np.int64)
    bio = (np.asarray(z_bio) >= 0.0).astype(np.int64)

    fn_tp = int(((d2 == 0) & (y == 1) & (bio == 1)).sum())
    fp_tn = int(((d2 == 1) & (y == 0) & (bio == 0)).sum())
    tp_fn = int(((d2 == 1) & (y == 1) & (bio == 0)).sum())
    tn_fp = int(((d2 == 0) & (y == 0) & (bio == 1)).sum())

    rescued = fn_tp + fp_tn
    harmed = tp_fn + tn_fp
    changed = rescued + harmed

    return {
        "FN_to_TP": fn_tp,
        "FP_to_TN": fp_tn,
        "TP_to_FN": tp_fn,
        "TN_to_FP": tn_fp,
        "rescued": rescued,
        "harmed": harmed,
        "net_rescued": rescued - harmed,
        "decision_changes": changed,
        "correction_precision": (
            rescued / changed if changed > 0 else float("nan")
        ),
    }


def pair_profile(y, z_d2, z_bio):
    y = np.asarray(y, dtype=np.int64)
    z_d2 = np.asarray(z_d2, dtype=np.float64)
    z_bio = np.asarray(z_bio, dtype=np.float64)

    pos = y == 1
    neg = y == 0

    if pos.sum() == 0 or neg.sum() == 0:
        return {
            "rank_rescued_pairs": 0,
            "rank_harmed_pairs": 0,
            "net_pair_gain": 0,
        }

    g0 = z_d2[pos][:, None] - z_d2[neg][None, :]
    g1 = z_bio[pos][:, None] - z_bio[neg][None, :]

    d2_correct = g0 > 0.0
    bio_correct = g1 > 0.0

    rescued = int((~d2_correct & bio_correct).sum())
    harmed = int((d2_correct & ~bio_correct).sum())

    return {
        "rank_rescued_pairs": rescued,
        "rank_harmed_pairs": harmed,
        "net_pair_gain": rescued - harmed,
    }


def load_seed(stage_dir, seed):
    path = stage_dir / f"seed{seed}" / "selected_predictions.npz"
    if not path.exists():
        raise FileNotFoundError(path)

    d = np.load(path, allow_pickle=False)
    out = {}

    for scope in SCOPES:
        required = [
            f"{scope}_y",
            f"{scope}_z_d2",
            f"{scope}_z_stage12h",
        ]
        for k in required:
            if k not in d.files:
                raise RuntimeError(
                    f"{path}: missing {k}; available={d.files}"
                )

        out[scope] = {
            "y": d[f"{scope}_y"].astype(np.int64),
            "z_d2": d[f"{scope}_z_d2"].astype(np.float64),
            "z_stage12h": d[f"{scope}_z_stage12h"].astype(np.float64),
        }

    return out


def main():
    args = parse_args()
    root = args.project_root.resolve()

    stage_dir = (
        args.stage12h_dir.resolve()
        if args.stage12h_dir is not None
        else root
        / "outputs/final/stage12h_decision_preserving_intraside_rank_refiner"
    )

    out_dir = (
        root
        / "outputs/final/stage18b_frozen_stage12h_paper_metrics"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 136)
    print("STAGE18B — FROZEN STAGE12H PAPER METRICS EXPORTER")
    print("=" * 136)
    print(f"Source: {stage_dir}")
    print("Training: NONE")
    print("Model modification: NONE")
    print("Threshold: frozen logit 0 / probability 0.5")
    print("Ensemble: seeds 42–46, mean-logit")
    print()

    seed_data = {}
    for seed in SEEDS:
        seed_data[seed] = load_seed(stage_dir, seed)

    # Validate label/sample identity and sample sizes.
    for scope, meta in SCOPES.items():
        ref_y = seed_data[SEEDS[0]][scope]["y"]
        if len(ref_y) != meta["expected_n"]:
            raise RuntimeError(
                f"{scope}: expected {meta['expected_n']}, got {len(ref_y)}"
            )
        for seed in SEEDS[1:]:
            if not np.array_equal(
                ref_y,
                seed_data[seed][scope]["y"],
            ):
                raise RuntimeError(
                    f"{scope}: label mismatch across seeds."
                )

    # -------------------------------------------------------------
    # Per-seed absolute metrics and paired deltas
    # -------------------------------------------------------------
    per_seed_rows = []

    for scope, meta in SCOPES.items():
        for seed in SEEDS:
            y = seed_data[seed][scope]["y"]
            z0 = seed_data[seed][scope]["z_d2"]
            z1 = seed_data[seed][scope]["z_stage12h"]

            m0 = metrics(y, z0)
            m1 = metrics(y, z1)

            row = {
                "section": meta["paper_section"],
                "benchmark": meta["scope_name"],
                "seed": seed,
                "n": len(y),
            }

            for k in m0:
                row[f"d2deep_{k}"] = m0[k]
                row[f"stage12h_{k}"] = m1[k]
                row[f"delta_{k}"] = m1[k] - m0[k]

            per_seed_rows.append(row)

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(
        out_dir / "per_seed_metrics.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Paired delta mean ± SD
    # -------------------------------------------------------------
    delta_rows = []

    all_metrics = [
        "bce",
        "auroc",
        "auprc",
        "f1",
        "mcc",
        "accuracy",
        "precision",
        "recall",
        "specificity",
    ]

    for scope, meta in SCOPES.items():
        part = per_seed_df.loc[
            per_seed_df["benchmark"] == meta["scope_name"]
        ]

        row = {
            "section": meta["paper_section"],
            "benchmark": meta["scope_name"],
            "seed_count": len(part),
        }

        for metric in all_metrics:
            vals = part[f"delta_{metric}"].to_numpy(np.float64)
            row[f"delta_{metric}_mean"] = float(np.mean(vals))
            row[f"delta_{metric}_sd"] = float(np.std(vals, ddof=1))

        delta_rows.append(row)

    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(
        out_dir / "paired_delta_mean_sd.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Seed win counts
    # -------------------------------------------------------------
    win_rows = []

    for scope, meta in SCOPES.items():
        part = per_seed_df.loc[
            per_seed_df["benchmark"] == meta["scope_name"]
        ]

        row = {
            "section": meta["paper_section"],
            "benchmark": meta["scope_name"],
        }

        for metric in all_metrics:
            d = part[f"delta_{metric}"].to_numpy(np.float64)
            if metric == "bce":
                wins = int((d < 0.0).sum())
            else:
                wins = int((d > 0.0).sum())
            ties = int((np.abs(d) <= 1e-12).sum())

            row[f"{metric}_wins"] = wins
            row[f"{metric}_ties"] = ties

        win_rows.append(row)

    win_df = pd.DataFrame(win_rows)
    win_df.to_csv(
        out_dir / "seed_win_counts.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Mean-logit fair ensemble
    # -------------------------------------------------------------
    meanlogit_rows = []
    rescue_rows = []
    rank_rows = []

    for scope, meta in SCOPES.items():
        y = seed_data[SEEDS[0]][scope]["y"]

        z0 = np.mean(
            np.stack(
                [
                    seed_data[s][scope]["z_d2"]
                    for s in SEEDS
                ],
                axis=0,
            ),
            axis=0,
        )

        z1 = np.mean(
            np.stack(
                [
                    seed_data[s][scope]["z_stage12h"]
                    for s in SEEDS
                ],
                axis=0,
            ),
            axis=0,
        )

        m0 = metrics(y, z0)
        m1 = metrics(y, z1)

        row = {
            "section": meta["paper_section"],
            "benchmark": meta["scope_name"],
            "n": len(y),
            "label0": int((y == 0).sum()),
            "label1": int((y == 1).sum()),
        }

        for metric in all_metrics:
            row[f"d2deep_{metric}"] = m0[metric]
            row[f"stage12h_{metric}"] = m1[metric]
            row[f"delta_{metric}"] = (
                m1[metric] - m0[metric]
            )

        meanlogit_rows.append(row)

        rescue = transition_profile(
            y,
            z0,
            z1,
        )
        rescue_rows.append({
            "section": meta["paper_section"],
            "benchmark": meta["scope_name"],
            "n": len(y),
            **rescue,
        })

        rank = pair_profile(
            y,
            z0,
            z1,
        )
        rank_rows.append({
            "section": meta["paper_section"],
            "benchmark": meta["scope_name"],
            "n": len(y),
            **rank,
        })

    meanlogit_df = pd.DataFrame(meanlogit_rows)
    meanlogit_df.to_csv(
        out_dir / "mean_logit_metrics.csv",
        index=False,
    )

    rescue_df = pd.DataFrame(rescue_rows)
    rescue_df.to_csv(
        out_dir / "mean_logit_rescue_harm.csv",
        index=False,
    )

    rank_df = pd.DataFrame(rank_rows)
    rank_df.to_csv(
        out_dir / "mean_logit_rank_repair.csv",
        index=False,
    )

    summary = {
        "stage": "18B",
        "experiment": "Frozen Stage12H Paper Metrics Exporter",
        "source": str(stage_dir),
        "seeds": SEEDS,
        "training": False,
        "model_modification": False,
        "scope_contract": {
            k: v
            for k, v in SCOPES.items()
        },
        "important_limitation": (
            "Only scopes stored in frozen Stage12H selected_predictions.npz "
            "are recomputed here. Historical Row/Mutation protocols, "
            "Five-Gene full-594 and DRGN Full/Seen results belong to earlier "
            "development-stage experiments unless separately re-evaluated "
            "with the frozen Stage12H pipeline."
        ),
    }

    (out_dir / "summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("[1] MEAN-LOGIT FINAL METRICS")
    print(
        meanlogit_df[
            [
                "benchmark",
                "n",
                "d2deep_auroc",
                "stage12h_auroc",
                "delta_auroc",
                "d2deep_auprc",
                "stage12h_auprc",
                "delta_auprc",
                "delta_f1",
                "delta_mcc",
                "delta_recall",
            ]
        ].to_string(index=False)
    )

    print("\n[2] PAIRED FIVE-SEED DELTA (MEAN ± SD)")
    print(
        delta_df[
            [
                "benchmark",
                "delta_bce_mean",
                "delta_bce_sd",
                "delta_auroc_mean",
                "delta_auroc_sd",
                "delta_auprc_mean",
                "delta_auprc_sd",
                "delta_f1_mean",
                "delta_f1_sd",
                "delta_mcc_mean",
                "delta_mcc_sd",
                "delta_recall_mean",
                "delta_recall_sd",
            ]
        ].to_string(index=False)
    )

    print("\n[3] MEAN-LOGIT RESCUE / HARM")
    print(
        rescue_df.to_string(index=False)
    )

    print("\n[4] MEAN-LOGIT RANK REPAIR")
    print(
        rank_df.to_string(index=False)
    )

    print(
        "\nOutput:",
        out_dir,
    )


if __name__ == "__main__":
    main()
