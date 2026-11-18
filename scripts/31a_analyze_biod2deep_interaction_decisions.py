#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
31a_analyze_biod2deep_interaction_decisions.py

Experiment 2 for the current final candidate:
    BioD2Deep Interaction-Only Refiner

Purpose
-------
Analyze HOW the final interaction refiner changes mutation-level decisions
relative to:
1) Original D2Deep
2) Phase-I stable biological baseline
   (BioPhys + Local Evolution + StructureV2)

No training is performed.

Default development setting
---------------------------
protocol   = mutation_grouped
split_seed = 42
model_seed = 45
threshold  = 0.5

Expected inputs
---------------
outputs/training_v2/original_d2deep/
    mutation_grouped_split42_model45/
        validation_predictions.csv

outputs/final/seed45/hbcr_ablation_interaction_only/
    mutation_grouped_split42_model45/
        validation_predictions.csv

Outputs
-------
outputs/final/seed45/final_candidate_diagnostics/
    mutation_grouped_split42_model45/
        transition_summary.csv
        transition_rows.csv
        directional_improvement_summary.csv
        directional_improvement_rows.csv
        top_probability_changes.csv
        diagnostic_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_PROTOCOL = "mutation_grouped"
DEFAULT_SPLIT_SEED = 42
DEFAULT_MODEL_SEED = 45
DEFAULT_THRESHOLD = 0.5


def pred_from_prob(p, threshold):
    return (np.asarray(p, dtype=float) >= threshold).astype(int)


def transition_name(old_pred, new_pred, label):
    if old_pred == new_pred:
        return "unchanged"

    if old_pred == 0 and new_pred == 1:
        return "FN->TP rescue" if label == 1 else "TN->FP harmed"

    if old_pred == 1 and new_pred == 0:
        return "FP->TN rescue" if label == 0 else "TP->FN harmed"

    return "unknown"


def summarize_transitions(df, prefix):
    counts = (
        df[f"{prefix}_transition"]
        .value_counts()
        .reindex(
            [
                "unchanged",
                "FN->TP rescue",
                "FP->TN rescue",
                "TN->FP harmed",
                "TP->FN harmed",
            ],
            fill_value=0,
        )
    )

    n = len(df)
    rescued = int(
        counts["FN->TP rescue"]
        + counts["FP->TN rescue"]
    )
    harmed = int(
        counts["TN->FP harmed"]
        + counts["TP->FN harmed"]
    )
    changed = rescued + harmed

    rows = []
    for name, value in counts.items():
        rows.append({
            "comparison": prefix,
            "transition": name,
            "count": int(value),
            "fraction": float(value / n),
        })

    rows += [
        {
            "comparison": prefix,
            "transition": "changed_total",
            "count": int(changed),
            "fraction": float(changed / n),
        },
        {
            "comparison": prefix,
            "transition": "rescued_total",
            "count": int(rescued),
            "fraction": float(rescued / n),
        },
        {
            "comparison": prefix,
            "transition": "harmed_total",
            "count": int(harmed),
            "fraction": float(harmed / n),
        },
    ]

    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    ap.add_argument(
        "--protocol",
        default=DEFAULT_PROTOCOL,
        choices=["row_stratified", "mutation_grouped", "canonical_grouped"],
    )
    ap.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    ap.add_argument("--model-seed", type=int, default=DEFAULT_MODEL_SEED)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = ap.parse_args()

    root = args.project_root.resolve()
    tag = f"{args.protocol}_split{args.split_seed}_model{args.model_seed}"

    d2_path = (
        root
        / "outputs"
        / "training_v2"
        / "original_d2deep"
        / tag
        / "validation_predictions.csv"
    )

    final_path = (
        root
        / "outputs"
        / "final"
        / f"seed{args.model_seed}"
        / "hbcr_ablation_interaction_only"
        / tag
        / "validation_predictions.csv"
    )

    for p in [d2_path, final_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    out_dir = (
        root
        / "outputs"
        / "final"
        / f"seed{args.model_seed}"
        / "final_candidate_diagnostics"
        / tag
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    d2 = pd.read_csv(d2_path)
    final = pd.read_csv(final_path)

    required_d2 = {
        "training_row_index",
        "d2deep_row_id",
        "label",
        "probability",
    }
    required_final = {
        "training_row_index",
        "d2deep_row_id",
        "label",
        "PhaseI_probability",
        "InteractionOnly_probability",
        "context_delta",
    }

    if not required_d2.issubset(d2.columns):
        raise ValueError(
            f"D2Deep file missing: {sorted(required_d2 - set(d2.columns))}"
        )
    if not required_final.issubset(final.columns):
        raise ValueError(
            f"Final file missing: {sorted(required_final - set(final.columns))}"
        )

    merged = final.merge(
        d2[
            [
                "training_row_index",
                "d2deep_row_id",
                "label",
                "probability",
            ]
        ].rename(
            columns={
                "label": "d2deep_label",
                "probability": "D2Deep_probability",
            }
        ),
        on=["training_row_index", "d2deep_row_id"],
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != len(final):
        raise AssertionError(
            f"Join lost rows: final={len(final)} merged={len(merged)}"
        )

    if not np.array_equal(
        merged["label"].to_numpy(int),
        merged["d2deep_label"].to_numpy(int),
    ):
        raise AssertionError("Label mismatch between final and D2Deep files.")

    merged = merged.drop(columns=["d2deep_label"])

    y = merged["label"].to_numpy(int)
    p_d2 = merged["D2Deep_probability"].to_numpy(float)
    p_phase1 = merged["PhaseI_probability"].to_numpy(float)
    p_final = merged["InteractionOnly_probability"].to_numpy(float)

    pred_d2 = pred_from_prob(p_d2, args.threshold)
    pred_phase1 = pred_from_prob(p_phase1, args.threshold)
    pred_final = pred_from_prob(p_final, args.threshold)

    merged["D2Deep_prediction"] = pred_d2
    merged["PhaseI_prediction"] = pred_phase1
    merged["Final_prediction"] = pred_final

    merged["D2Deep_to_Final_transition"] = [
        transition_name(o, n, lab)
        for o, n, lab in zip(pred_d2, pred_final, y)
    ]
    merged["PhaseI_to_Final_transition"] = [
        transition_name(o, n, lab)
        for o, n, lab in zip(pred_phase1, pred_final, y)
    ]

    merged["delta_probability_vs_D2Deep"] = p_final - p_d2
    merged["delta_probability_vs_PhaseI"] = p_final - p_phase1

    # Directional correctness in probability space:
    # y=1 -> higher p is better
    # y=0 -> lower p is better
    merged["direction_score_vs_D2Deep"] = np.where(
        y == 1,
        p_final - p_d2,
        p_d2 - p_final,
    )
    merged["direction_score_vs_PhaseI"] = np.where(
        y == 1,
        p_final - p_phase1,
        p_phase1 - p_final,
    )

    eps = 1e-12
    merged["direction_vs_D2Deep"] = np.where(
        merged["direction_score_vs_D2Deep"] > eps,
        "improved",
        np.where(
            merged["direction_score_vs_D2Deep"] < -eps,
            "worsened",
            "unchanged",
        ),
    )
    merged["direction_vs_PhaseI"] = np.where(
        merged["direction_score_vs_PhaseI"] > eps,
        "improved",
        np.where(
            merged["direction_score_vs_PhaseI"] < -eps,
            "worsened",
            "unchanged",
        ),
    )

    # ------------------------------------------------------------------
    # Threshold transition outputs
    # ------------------------------------------------------------------
    summary_rows = []
    summary_rows.extend(
        summarize_transitions(
            merged,
            "D2Deep_to_Final",
        )
    )
    summary_rows.extend(
        summarize_transitions(
            merged,
            "PhaseI_to_Final",
        )
    )

    transition_summary = pd.DataFrame(summary_rows)
    transition_summary.to_csv(
        out_dir / "transition_summary.csv",
        index=False,
    )

    changed_mask = (
        (merged["D2Deep_prediction"] != merged["Final_prediction"])
        | (merged["PhaseI_prediction"] != merged["Final_prediction"])
    )

    transition_rows = merged.loc[changed_mask].copy()
    transition_rows.to_csv(
        out_dir / "transition_rows.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # Directional probability analysis
    # ------------------------------------------------------------------
    direction_summary_rows = []

    for comparison, col in [
        ("D2Deep_to_Final", "direction_vs_D2Deep"),
        ("PhaseI_to_Final", "direction_vs_PhaseI"),
    ]:
        counts = (
            merged[col]
            .value_counts()
            .reindex(
                ["improved", "worsened", "unchanged"],
                fill_value=0,
            )
        )

        for state, n in counts.items():
            direction_summary_rows.append({
                "comparison": comparison,
                "direction": state,
                "count": int(n),
                "fraction": float(n / len(merged)),
            })

        score_col = (
            "direction_score_vs_D2Deep"
            if comparison == "D2Deep_to_Final"
            else "direction_score_vs_PhaseI"
        )

        direction_summary_rows.append({
            "comparison": comparison,
            "direction": "mean_direction_score",
            "count": np.nan,
            "fraction": float(merged[score_col].mean()),
        })

    direction_summary = pd.DataFrame(direction_summary_rows)
    direction_summary.to_csv(
        out_dir / "directional_improvement_summary.csv",
        index=False,
    )

    merged.to_csv(
        out_dir / "directional_improvement_rows.csv",
        index=False,
    )

    # Largest probability corrections vs Phase-I.
    top = (
        merged.assign(
            abs_delta_vs_PhaseI=np.abs(
                merged["delta_probability_vs_PhaseI"]
            )
        )
        .sort_values(
            "abs_delta_vs_PhaseI",
            ascending=False,
        )
        .head(50)
    )

    top.to_csv(
        out_dir / "top_probability_changes.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # JSON summary
    # ------------------------------------------------------------------
    def count_transition(col, name):
        return int((merged[col] == name).sum())

    summary = {
        "protocol": args.protocol,
        "split_seed": int(args.split_seed),
        "model_seed": int(args.model_seed),
        "threshold": float(args.threshold),
        "validation_rows": int(len(merged)),
        "D2Deep_to_Final": {
            "unchanged": count_transition(
                "D2Deep_to_Final_transition", "unchanged"
            ),
            "fn_to_tp_rescue": count_transition(
                "D2Deep_to_Final_transition", "FN->TP rescue"
            ),
            "fp_to_tn_rescue": count_transition(
                "D2Deep_to_Final_transition", "FP->TN rescue"
            ),
            "tn_to_fp_harmed": count_transition(
                "D2Deep_to_Final_transition", "TN->FP harmed"
            ),
            "tp_to_fn_harmed": count_transition(
                "D2Deep_to_Final_transition", "TP->FN harmed"
            ),
        },
        "PhaseI_to_Final": {
            "unchanged": count_transition(
                "PhaseI_to_Final_transition", "unchanged"
            ),
            "fn_to_tp_rescue": count_transition(
                "PhaseI_to_Final_transition", "FN->TP rescue"
            ),
            "fp_to_tn_rescue": count_transition(
                "PhaseI_to_Final_transition", "FP->TN rescue"
            ),
            "tn_to_fp_harmed": count_transition(
                "PhaseI_to_Final_transition", "TN->FP harmed"
            ),
            "tp_to_fn_harmed": count_transition(
                "PhaseI_to_Final_transition", "TP->FN harmed"
            ),
        },
        "directional_vs_D2Deep": {
            "improved": int(
                (merged["direction_vs_D2Deep"] == "improved").sum()
            ),
            "worsened": int(
                (merged["direction_vs_D2Deep"] == "worsened").sum()
            ),
            "unchanged": int(
                (merged["direction_vs_D2Deep"] == "unchanged").sum()
            ),
            "mean_direction_score": float(
                merged["direction_score_vs_D2Deep"].mean()
            ),
        },
        "directional_vs_PhaseI": {
            "improved": int(
                (merged["direction_vs_PhaseI"] == "improved").sum()
            ),
            "worsened": int(
                (merged["direction_vs_PhaseI"] == "worsened").sum()
            ),
            "unchanged": int(
                (merged["direction_vs_PhaseI"] == "unchanged").sum()
            ),
            "mean_direction_score": float(
                merged["direction_score_vs_PhaseI"].mean()
            ),
        },
    }

    (out_dir / "diagnostic_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print()
    print("=" * 118)
    print("STAGE 31A — FINAL CANDIDATE MUTATION-LEVEL DECISION DIAGNOSTICS")
    print("=" * 118)
    print(f"Rows: {len(merged)}")
    print()
    print("THRESHOLD TRANSITIONS")
    print("-" * 118)
    print(transition_summary.to_string(index=False))
    print()
    print("DIRECTIONAL PROBABILITY CHANGES")
    print("-" * 118)
    print(direction_summary.to_string(index=False))
    print()
    print("Outputs:")
    for p in sorted(out_dir.iterdir()):
        print(" ", p)
    print("=" * 118)


if __name__ == "__main__":
    main()
