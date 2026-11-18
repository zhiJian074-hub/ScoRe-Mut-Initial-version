#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 24C — Stable PhysChem V3 mutation rescue / correction analysis.

Reproduces the earlier prediction-rescue experiment using the FINAL frozen
Stable PhysChem V3:

    final_logit = D2Deep_logit + 0.2 * tanh(w^T x_phys + b)

Scope: internal mutation-grouped validation.

Across model seeds 42-46, each mutation is categorized as:
- FN_to_TP_rescue
- FP_to_TN_rescue
- TP_to_FN_harmed
- TN_to_FP_harmed
- unchanged_prediction

Consensus rescue is defined by repeated corrections across seeds, avoiding
single-seed cherry-picking.

Run:
    python scripts/24c_analyze_stable_physchem_rescues.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


THRESHOLD = 0.5


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    p.add_argument(
        "--protocol",
        default="mutation_grouped",
        choices=["row_stratified", "mutation_grouped", "canonical_grouped"],
    )
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument(
        "--model-seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44, 45, 46],
    )
    p.add_argument("--strength", type=float, default=0.20)
    p.add_argument(
        "--stable-min-seeds",
        type=int,
        default=3,
    )
    return p.parse_args()


def logit_from_prob(p):
    p = np.asarray(p, dtype=float)
    eps = 1e-7
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-x))


def classify_transition(label, base_pred, phys_pred):
    if label == 1 and base_pred == 0 and phys_pred == 1:
        return "FN_to_TP_rescue"
    if label == 0 and base_pred == 1 and phys_pred == 0:
        return "FP_to_TN_rescue"
    if label == 1 and base_pred == 1 and phys_pred == 0:
        return "TP_to_FN_harmed"
    if label == 0 and base_pred == 0 and phys_pred == 1:
        return "TN_to_FP_harmed"
    return "unchanged_prediction"


def main():
    args = parse_args()
    root = args.project_root.resolve()

    strength_tag = str(args.strength).replace(".", "p")

    outdir = (
        root
        / "outputs"
        / "final"
        / "physchem_stable_v3"
        / f"split{args.split_seed}_strength{strength_tag}"
        / "rescue_analysis"
    )
    outdir.mkdir(parents=True, exist_ok=True)

    pool_path = (
        root
        / "data"
        / "processed"
        / "training"
        / "d2deep_training_pool_2200.csv"
    )
    if not pool_path.exists():
        raise FileNotFoundError(pool_path)

    pool = pd.read_csv(pool_path).reset_index(drop=True)

    meta_candidates = [
        "d2deep_row_id",
        "mutation_key",
        "uniprot",
        "uni_canonical",
        "AA_orig",
        "position",
        "AA_targ",
        "label",
    ]
    meta_cols = [c for c in meta_candidates if c in pool.columns]

    if "d2deep_row_id" not in meta_cols:
        raise ValueError("d2deep_row_id missing from training pool.")

    pool_meta = pool[meta_cols].copy()

    all_seed_rows = []
    reference_indices = None
    reference_labels = None

    for seed in args.model_seeds:
        tag = (
            f"{args.protocol}"
            f"_split{args.split_seed}"
            f"_model{seed}"
        )

        pred_path = (
            root
            / "outputs"
            / "training_v3"
            / "physchem_linear_residual"
            / tag
            / "validation_predictions.csv"
        )
        if not pred_path.exists():
            raise FileNotFoundError(pred_path)

        pred = pd.read_csv(pred_path).copy()

        required = [
            "training_row_index",
            "d2deep_row_id",
            "label",
            "base_probability",
            "raw_delta",
        ]
        missing = [c for c in required if c not in pred.columns]
        if missing:
            raise ValueError(f"{pred_path} missing columns: {missing}")

        pred = pred.sort_values(
            "training_row_index"
        ).reset_index(drop=True)

        row_idx = pd.to_numeric(
            pred["training_row_index"],
            errors="raise",
        ).to_numpy(dtype=int)

        labels = pd.to_numeric(
            pred["label"],
            errors="raise",
        ).to_numpy(dtype=int)

        if reference_indices is None:
            reference_indices = row_idx
            reference_labels = labels
        else:
            if not np.array_equal(reference_indices, row_idx):
                raise AssertionError(
                    f"Validation row order differs for seed {seed}."
                )
            if not np.array_equal(reference_labels, labels):
                raise AssertionError(
                    f"Validation labels differ for seed {seed}."
                )

        base_prob = pd.to_numeric(
            pred["base_probability"],
            errors="raise",
        ).to_numpy(float)

        raw_delta = pd.to_numeric(
            pred["raw_delta"],
            errors="raise",
        ).to_numpy(float)

        phys_delta_logit = (
            float(args.strength) * np.tanh(raw_delta)
        )

        phys_prob = sigmoid(
            logit_from_prob(base_prob) + phys_delta_logit
        )

        base_pred = (base_prob >= THRESHOLD).astype(int)
        phys_pred = (phys_prob >= THRESHOLD).astype(int)

        transitions = [
            classify_transition(int(y), int(b), int(p))
            for y, b, p in zip(labels, base_pred, phys_pred)
        ]

        seed_df = pd.DataFrame(
            {
                "training_row_index": row_idx,
                "d2deep_row_id": pd.to_numeric(
                    pred["d2deep_row_id"],
                    errors="raise",
                ).to_numpy(dtype=int),
                "model_seed": int(seed),
                "label": labels,
                "base_probability": base_prob,
                "stable_physchem_probability": phys_prob,
                "probability_delta": phys_prob - base_prob,
                "physchem_delta_logit": phys_delta_logit,
                "base_prediction": base_pred,
                "stable_physchem_prediction": phys_pred,
                "base_correct": (base_pred == labels).astype(int),
                "stable_physchem_correct": (phys_pred == labels).astype(int),
                "transition": transitions,
            }
        )

        all_seed_rows.append(seed_df)

    long_df = pd.concat(all_seed_rows, ignore_index=True)

    long_df = long_df.merge(
        pool_meta,
        on="d2deep_row_id",
        how="left",
        validate="many_to_one",
        suffixes=("", "_pool"),
    )

    long_df.to_csv(
        outdir / "transition_by_seed.csv",
        index=False,
    )

    agg_rows = []

    for row_id, g in long_df.groupby(
        "d2deep_row_id",
        sort=False,
    ):
        first = g.iloc[0]
        counts = g["transition"].value_counts().to_dict()

        fn_tp = int(counts.get("FN_to_TP_rescue", 0))
        fp_tn = int(counts.get("FP_to_TN_rescue", 0))
        tp_fn = int(counts.get("TP_to_FN_harmed", 0))
        tn_fp = int(counts.get("TN_to_FP_harmed", 0))

        rescue_count = fn_tp + fp_tn
        harm_count = tp_fn + tn_fp

        rec = {
            "d2deep_row_id": int(row_id),
            "label": int(first["label"]),
            "n_seeds": int(len(g)),
            "rescue_count": rescue_count,
            "harm_count": harm_count,
            "unchanged_count": int(
                counts.get("unchanged_prediction", 0)
            ),
            "FN_to_TP_rescue_count": fn_tp,
            "FP_to_TN_rescue_count": fp_tn,
            "TP_to_FN_harmed_count": tp_fn,
            "TN_to_FP_harmed_count": tn_fp,
            "net_correct_gain_count": rescue_count - harm_count,
            "mean_base_probability": float(
                g["base_probability"].mean()
            ),
            "mean_physchem_probability": float(
                g["stable_physchem_probability"].mean()
            ),
            "mean_probability_delta": float(
                g["probability_delta"].mean()
            ),
            "mean_abs_probability_delta": float(
                g["probability_delta"].abs().mean()
            ),
            "mean_physchem_delta_logit": float(
                g["physchem_delta_logit"].mean()
            ),
        }

        for c in [
            "mutation_key",
            "uniprot",
            "uni_canonical",
            "AA_orig",
            "position",
            "AA_targ",
        ]:
            if c in g.columns:
                rec[c] = first[c]

        agg_rows.append(rec)

    consensus = pd.DataFrame(agg_rows)

    stable_rescue = consensus[
        (consensus["rescue_count"] >= args.stable_min_seeds)
        & (consensus["harm_count"] == 0)
    ].copy()

    stable_rescue = stable_rescue.sort_values(
        [
            "rescue_count",
            "net_correct_gain_count",
            "mean_abs_probability_delta",
        ],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    strict_5of5 = consensus[
        (consensus["rescue_count"] == len(args.model_seeds))
        & (consensus["harm_count"] == 0)
    ].copy()

    strict_5of5 = strict_5of5.sort_values(
        "mean_abs_probability_delta",
        ascending=False,
    ).reset_index(drop=True)

    stable_harmed = consensus[
        (consensus["harm_count"] >= args.stable_min_seeds)
        & (consensus["rescue_count"] == 0)
    ].copy()

    stable_harmed = stable_harmed.sort_values(
        [
            "harm_count",
            "mean_abs_probability_delta",
        ],
        ascending=[False, False],
    ).reset_index(drop=True)

    consensus.to_csv(
        outdir / "mutation_consensus_summary.csv",
        index=False,
    )
    stable_rescue.to_csv(
        outdir / "stable_rescued_mutations.csv",
        index=False,
    )
    strict_5of5.to_csv(
        outdir / "strict_5of5_rescued_mutations.csv",
        index=False,
    )
    stable_harmed.to_csv(
        outdir / "stable_harmed_mutations.csv",
        index=False,
    )

    protein_col = None
    if "uni_canonical" in consensus.columns:
        protein_col = "uni_canonical"
    elif "uniprot" in consensus.columns:
        protein_col = "uniprot"

    if protein_col:
        protein_rows = []

        for protein, g in consensus.groupby(
            protein_col,
            dropna=False,
            sort=False,
        ):
            protein_rows.append(
                {
                    "protein": protein,
                    "n_validation_mutations": int(len(g)),
                    "n_stable_rescued_mutations": int(
                        (
                            (g["rescue_count"] >= args.stable_min_seeds)
                            & (g["harm_count"] == 0)
                        ).sum()
                    ),
                    "n_strict_5of5_rescued_mutations": int(
                        (
                            (g["rescue_count"] == len(args.model_seeds))
                            & (g["harm_count"] == 0)
                        ).sum()
                    ),
                    "n_stable_harmed_mutations": int(
                        (
                            (g["harm_count"] >= args.stable_min_seeds)
                            & (g["rescue_count"] == 0)
                        ).sum()
                    ),
                    "mean_probability_delta": float(
                        g["mean_probability_delta"].mean()
                    ),
                }
            )

        protein_summary = pd.DataFrame(protein_rows).sort_values(
            [
                "n_stable_rescued_mutations",
                "n_strict_5of5_rescued_mutations",
            ],
            ascending=False,
        )

        protein_summary.to_csv(
            outdir / "per_protein_rescue_summary.csv",
            index=False,
        )
    else:
        protein_summary = pd.DataFrame()

    per_seed_counts = (
        long_df.groupby(
            ["model_seed", "transition"]
        )
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    per_seed_counts.to_csv(
        outdir / "transition_counts_per_seed.csv",
        index=False,
    )

    summary = {
        "method": "Stable PhysChem V3",
        "strength": float(args.strength),
        "protocol": args.protocol,
        "split_seed": int(args.split_seed),
        "model_seeds": [int(s) for s in args.model_seeds],
        "stable_min_seeds": int(args.stable_min_seeds),
        "validation_mutations": int(len(consensus)),
        "stable_rescued_mutations": int(len(stable_rescue)),
        "strict_5of5_rescued_mutations": int(len(strict_5of5)),
        "stable_harmed_mutations": int(len(stable_harmed)),
        "transition_counts_per_seed": (
            per_seed_counts.to_dict(orient="records")
        ),
    }

    (
        outdir / "rescue_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("=" * 118)
    print("STEP 24C — STABLE PHYSCHEM V3 RESCUE / CORRECTION ANALYSIS")
    print("=" * 118)
    print(f"Protocol:                         {args.protocol}")
    print(f"Split seed:                       {args.split_seed}")
    print(f"Model seeds:                      {args.model_seeds}")
    print(f"Frozen correction strength:       {args.strength}")
    print(f"Validation mutations:             {len(consensus)}")
    print("-" * 118)

    print("TRANSITION COUNTS PER SEED")
    print(per_seed_counts.to_string(index=False))

    print("-" * 118)
    print("CONSENSUS RESCUE SUMMARY")
    print(
        f"Stable rescued (>= {args.stable_min_seeds}/"
        f"{len(args.model_seeds)} seeds, no harm): {len(stable_rescue)}"
    )
    print(
        f"Strict rescued (5/5 seeds, no harm):      {len(strict_5of5)}"
    )
    print(
        f"Stable harmed (>= {args.stable_min_seeds}/"
        f"{len(args.model_seeds)} seeds, no rescue): {len(stable_harmed)}"
    )

    if len(stable_rescue):
        print("-" * 118)
        print("TOP STABLE RESCUED MUTATIONS")

        show_cols = [
            c
            for c in [
                "mutation_key",
                "uniprot",
                "uni_canonical",
                "AA_orig",
                "position",
                "AA_targ",
                "label",
                "rescue_count",
                "harm_count",
                "mean_base_probability",
                "mean_physchem_probability",
                "mean_probability_delta",
            ]
            if c in stable_rescue.columns
        ]

        print(
            stable_rescue[
                show_cols
            ].head(20).to_string(index=False)
        )

    if len(protein_summary):
        print("-" * 118)
        print("TOP PROTEINS BY STABLE RESCUE COUNT")
        print(
            protein_summary
            .head(20)
            .to_string(index=False)
        )

    print("-" * 118)
    print(f"Outputs: {outdir}")
    print("")
    print("PLEASE SEND BACK:")
    print("  1) TRANSITION COUNTS PER SEED")
    print("  2) CONSENSUS RESCUE SUMMARY")
    print("  3) TOP STABLE RESCUED MUTATIONS")
    print("  4) TOP PROTEINS BY STABLE RESCUE COUNT")
    print("=" * 118)


if __name__ == "__main__":
    main()
