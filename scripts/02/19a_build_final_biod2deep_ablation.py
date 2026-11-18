#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage19A — Final BioD2Deep Ablation Consolidation

Correct final topology:
    D2Deep -> CurrentBio -> Stage12H

Stage12D Interaction is an alternative architecture branch from CurrentBio,
not a sequential component inside Stage12H.

This script:
1) reads frozen Stage12H predictions for seeds 42–46;
2) computes D2Deep / CurrentBio / Stage12H mean-logit ablation;
3) computes paired five-seed incremental effects;
4) records the already-frozen Stage43D-8A ProteoCast incremental evidence;
5) optionally discovers Stage12D outputs and summarizes them as an
   alternative architecture comparison.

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
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)

SEEDS = [42, 43, 44, 45, 46]

SCOPES = {
    "internal": {"name": "Internal canonical", "expected_n": 662},
    "five": {"name": "Five-Gene unseen mutation", "expected_n": 461},
    "drgn": {"name": "DRGN mutation-unseen", "expected_n": 1662},
}

STAGE8A_PC_INCREMENTAL = {
    "Five-Gene unseen mutation": {
        "auroc": +0.004729,
        "auprc": +0.000289,
        "f1": +0.005013,
        "mcc": +0.009635,
    },
    "DRGN mutation-unseen": {
        "auroc": +0.000663,
        "auprc": +0.000277,
        "f1": +0.005269,
        "mcc": +0.003091,
    },
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    ap.add_argument("--stage12h-dir", type=Path, default=None)
    ap.add_argument("--stage12d-dir", type=Path, default=None)
    return ap.parse_args()


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def metrics(y, z):
    y = np.asarray(y, dtype=np.int64)
    z = np.asarray(z, dtype=np.float64)
    p = sigmoid(z)
    pred = (z >= 0.0).astype(np.int64)

    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "recall": float(recall_score(y, pred, zero_division=0)),
    }


def load_stage12h(stage_dir):
    store = {
        scope: {
            "y": None,
            "z_d2": [],
            "z_current": [],
            "z_stage12h": [],
        }
        for scope in SCOPES
    }

    for seed in SEEDS:
        path = stage_dir / f"seed{seed}" / "selected_predictions.npz"
        if not path.exists():
            raise FileNotFoundError(path)

        d = np.load(path, allow_pickle=False)

        for scope, meta in SCOPES.items():
            keys = {
                "y": f"{scope}_y",
                "z_d2": f"{scope}_z_d2",
                "z_current": f"{scope}_z_current",
                "z_stage12h": f"{scope}_z_stage12h",
            }

            for key in keys.values():
                if key not in d.files:
                    raise RuntimeError(
                        f"{path}: missing '{key}'. Available keys={list(d.files)}"
                    )

            y = d[keys["y"]].astype(np.int64)
            if len(y) != meta["expected_n"]:
                raise RuntimeError(
                    f"{scope}: expected {meta['expected_n']} rows, found {len(y)}"
                )

            if store[scope]["y"] is None:
                store[scope]["y"] = y
            elif not np.array_equal(store[scope]["y"], y):
                raise RuntimeError(f"{scope}: label mismatch across seeds")

            for k in ["z_d2", "z_current", "z_stage12h"]:
                store[scope][k].append(
                    d[keys[k]].astype(np.float64)
                )

    for scope in SCOPES:
        for k in ["z_d2", "z_current", "z_stage12h"]:
            store[scope][k] = np.stack(store[scope][k], axis=0)

    return store


def compute_meanlogit_ablation(store):
    rows = []

    for scope, meta in SCOPES.items():
        y = store[scope]["y"]

        logits = {
            "D2Deep": np.mean(store[scope]["z_d2"], axis=0),
            "CurrentBio": np.mean(store[scope]["z_current"], axis=0),
            "Stage12H": np.mean(store[scope]["z_stage12h"], axis=0),
        }

        mm = {name: metrics(y, z) for name, z in logits.items()}
        base = mm["D2Deep"]
        current = mm["CurrentBio"]
        final = mm["Stage12H"]

        roles = {
            "D2Deep": "Frozen D2Deep baseline",
            "CurrentBio": "D2Deep + PhysChem + ProteoCast context",
            "Stage12H": "CurrentBio + decision-preserving intra-side rank refiner",
        }

        for model in ["D2Deep", "CurrentBio", "Stage12H"]:
            row = {
                "benchmark": meta["name"],
                "n": len(y),
                "model": model,
                "role": roles[model],
            }
            for metric, value in mm[model].items():
                row[metric] = value
                row[f"delta_vs_d2_{metric}"] = value - base[metric]
            rows.append(row)

        # Isolated incremental effects.
        for model, left, right, role in [
            (
                "ContextIncrement",
                current,
                base,
                "CurrentBio - D2Deep",
            ),
            (
                "Stage12HIncrement",
                final,
                current,
                "Stage12H - CurrentBio",
            ),
        ]:
            row = {
                "benchmark": meta["name"],
                "n": len(y),
                "model": model,
                "role": role,
            }
            for metric in ["auroc", "auprc", "f1", "mcc", "recall"]:
                row[metric] = left[metric] - right[metric]
                row[f"delta_vs_d2_{metric}"] = np.nan
            rows.append(row)

    return pd.DataFrame(rows)


def compute_paired_seed_ablation(store):
    rows = []

    for scope, meta in SCOPES.items():
        y = store[scope]["y"]

        for i, seed in enumerate(SEEDS):
            m_d2 = metrics(y, store[scope]["z_d2"][i])
            m_current = metrics(y, store[scope]["z_current"][i])
            m_final = metrics(y, store[scope]["z_stage12h"][i])

            row = {
                "benchmark": meta["name"],
                "seed": seed,
            }

            for metric in ["auroc", "auprc", "f1", "mcc", "recall"]:
                row[f"currentbio_minus_d2_{metric}"] = (
                    m_current[metric] - m_d2[metric]
                )
                row[f"stage12h_minus_currentbio_{metric}"] = (
                    m_final[metric] - m_current[metric]
                )
                row[f"stage12h_minus_d2_{metric}"] = (
                    m_final[metric] - m_d2[metric]
                )

            rows.append(row)

    return pd.DataFrame(rows)


def summarize_paired(paired_df):
    rows = []

    for benchmark in paired_df["benchmark"].drop_duplicates():
        part = paired_df.loc[paired_df["benchmark"] == benchmark]

        for contrast in [
            "currentbio_minus_d2",
            "stage12h_minus_currentbio",
            "stage12h_minus_d2",
        ]:
            row = {
                "benchmark": benchmark,
                "contrast": contrast,
                "seed_count": len(part),
            }

            for metric in ["auroc", "auprc", "f1", "mcc", "recall"]:
                vals = part[f"{contrast}_{metric}"].to_numpy(np.float64)
                row[f"{metric}_mean"] = float(np.mean(vals))
                row[f"{metric}_sd"] = float(np.std(vals, ddof=1))
                row[f"{metric}_wins"] = int((vals > 0.0).sum())

            rows.append(row)

    return pd.DataFrame(rows)


def build_source_ablation():
    rows = []
    for benchmark, vals in STAGE8A_PC_INCREMENTAL.items():
        rows.append(
            {
                "benchmark": benchmark,
                "contrast": "FullContext - PhysChemOnly",
                "meaning": "Incremental contribution of grouped ProteoCast context",
                "delta_auroc": vals["auroc"],
                "delta_auprc": vals["auprc"],
                "delta_f1": vals["f1"],
                "delta_mcc": vals["mcc"],
                "source": "Frozen Stage43D-8A grouped-source audit",
            }
        )
    return pd.DataFrame(rows)


def discover_stage12d(root, explicit):
    if explicit is not None:
        p = explicit if explicit.is_absolute() else root / explicit
        p = p.resolve()
        return p if p.exists() else None

    candidates = sorted(
        p
        for p in (root / "outputs/final").glob("*12d*")
        if p.is_dir()
    )
    return candidates[0] if candidates else None


def detect_interaction_key(d, scope):
    preferred = [
        f"{scope}_z_stage12d",
        f"{scope}_z_candidate",
        f"{scope}_z_interaction",
        f"{scope}_z_new",
    ]

    for key in preferred:
        if key in d.files:
            return key

    ignore = {
        f"{scope}_y",
        f"{scope}_z_d2",
        f"{scope}_z_current",
        f"{scope}_z_stage12h",
    }

    candidates = [
        k
        for k in d.files
        if k.startswith(f"{scope}_z_") and k not in ignore
    ]

    return candidates[0] if len(candidates) == 1 else None


def load_stage12d(stage12d_dir):
    if stage12d_dir is None:
        return pd.DataFrame(), {
            "available": False,
            "reason": "No Stage12D output directory discovered",
        }

    rows = []
    used_seeds = []

    for seed in SEEDS:
        path = stage12d_dir / f"seed{seed}" / "selected_predictions.npz"
        if not path.exists():
            continue

        d = np.load(path, allow_pickle=False)
        any_scope = False

        for scope, meta in SCOPES.items():
            y_key = f"{scope}_y"
            d2_key = f"{scope}_z_d2"
            interaction_key = detect_interaction_key(d, scope)

            if (
                y_key not in d.files
                or d2_key not in d.files
                or interaction_key is None
            ):
                continue

            y = d[y_key].astype(np.int64)
            m0 = metrics(y, d[d2_key].astype(np.float64))
            m1 = metrics(y, d[interaction_key].astype(np.float64))

            row = {
                "benchmark": meta["name"],
                "seed": seed,
                "interaction_key": interaction_key,
            }

            for metric in ["auroc", "auprc", "f1", "mcc", "recall"]:
                row[f"delta_{metric}"] = m1[metric] - m0[metric]

            rows.append(row)
            any_scope = True

        if any_scope:
            used_seeds.append(seed)

    df = pd.DataFrame(rows)

    return df, {
        "available": len(df) > 0,
        "stage12d_dir": str(stage12d_dir),
        "used_seeds": sorted(set(used_seeds)),
        "note": (
            "Stage12D is an alternative CurrentBio refinement branch, "
            "not a sequential component inside Stage12H."
        ),
    }


def build_markdown(
    mean_df,
    paired_summary_df,
    source_df,
    interaction_info,
):
    lines = [
        "# BioD2Deep Final Ablation Summary",
        "",
        "## Architectural correction",
        "",
        "The final frozen chain is:",
        "",
        "`D2Deep -> CurrentBio -> Stage12H`",
        "",
        "Stage12D Interaction is an alternative refinement branch from CurrentBio, "
        "not a sequential module contained inside Stage12H.",
        "",
        "## Final refinement ablation",
        "",
        "| Benchmark | Model | AUROC | AUPRC | F1 | MCC | Recall |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    main = mean_df.loc[
        mean_df["model"].isin(["D2Deep", "CurrentBio", "Stage12H"])
    ]

    for _, row in main.iterrows():
        lines.append(
            f"| {row['benchmark']} | {row['model']} | "
            f"{row['auroc']:.6f} | {row['auprc']:.6f} | "
            f"{row['f1']:.6f} | {row['mcc']:.6f} | "
            f"{row['recall']:.6f} |"
        )

    lines += [
        "",
        "## Isolated incremental effects",
        "",
        "| Benchmark | Increment | ΔAUROC | ΔAUPRC | ΔF1 | ΔMCC | ΔRecall |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    inc = mean_df.loc[
        mean_df["model"].isin(["ContextIncrement", "Stage12HIncrement"])
    ]

    for _, row in inc.iterrows():
        lines.append(
            f"| {row['benchmark']} | {row['model']} | "
            f"{row['auroc']:+.6f} | {row['auprc']:+.6f} | "
            f"{row['f1']:+.6f} | {row['mcc']:+.6f} | "
            f"{row['recall']:+.6f} |"
        )

    lines += [
        "",
        "## ProteoCast grouped-source ablation",
        "",
        "| Benchmark | ΔAUROC | ΔAUPRC | ΔF1 | ΔMCC |",
        "|---|---:|---:|---:|---:|",
    ]

    for _, row in source_df.iterrows():
        lines.append(
            f"| {row['benchmark']} | "
            f"{row['delta_auroc']:+.6f} | "
            f"{row['delta_auprc']:+.6f} | "
            f"{row['delta_f1']:+.6f} | "
            f"{row['delta_mcc']:+.6f} |"
        )

    lines += [
        "",
        "## Stage12D Interaction branch",
        "",
        json.dumps(interaction_info, ensure_ascii=False),
        "",
        "## Paper recommendation",
        "",
        "Use `D2Deep -> CurrentBio -> Stage12H` as the main final ablation. "
        "Report Stage43D-8A as the source ablation proving ProteoCast incremental "
        "value over PhysChemOnly. Report Stage12D only as an alternative "
        "architecture comparison, not as a module removed from Stage12H.",
    ]

    return "\n".join(lines)


def main():
    args = parse_args()
    root = args.project_root.resolve()

    stage12h_dir = (
        root
        / "outputs/final/stage12h_decision_preserving_intraside_rank_refiner"
        if args.stage12h_dir is None
        else (
            args.stage12h_dir
            if args.stage12h_dir.is_absolute()
            else root / args.stage12h_dir
        ).resolve()
    )

    if not stage12h_dir.exists():
        raise FileNotFoundError(stage12h_dir)

    out_dir = (
        root
        / "outputs/final/stage19a_final_biod2deep_ablation"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 144)
    print("STAGE19A — FINAL BIOD2DEEP ABLATION CONSOLIDATION")
    print("=" * 144)
    print(f"Stage12H source: {stage12h_dir}")
    print("Training: NONE")
    print("Model modification: NONE")
    print("Final chain: D2Deep -> CurrentBio -> Stage12H")
    print("Stage12D Interaction: alternative branch, NOT cumulative")
    print()

    store = load_stage12h(stage12h_dir)

    mean_df = compute_meanlogit_ablation(store)
    mean_df.to_csv(
        out_dir / "final_refinement_ablation_mean_logit.csv",
        index=False,
    )

    paired_df = compute_paired_seed_ablation(store)
    paired_df.to_csv(
        out_dir / "final_refinement_ablation_per_seed.csv",
        index=False,
    )

    paired_summary_df = summarize_paired(paired_df)
    paired_summary_df.to_csv(
        out_dir / "final_refinement_ablation_paired_seed.csv",
        index=False,
    )

    source_df = build_source_ablation()
    source_df.to_csv(
        out_dir / "source_ablation_proteocast_incremental.csv",
        index=False,
    )

    stage12d_dir = discover_stage12d(root, args.stage12d_dir)
    interaction_df, interaction_info = load_stage12d(stage12d_dir)
    interaction_df.to_csv(
        out_dir / "stage12d_architecture_comparison.csv",
        index=False,
    )

    md = build_markdown(
        mean_df,
        paired_summary_df,
        source_df,
        interaction_info,
    )
    (out_dir / "FINAL_ABLATION_SUMMARY.md").write_text(
        md,
        encoding="utf-8",
    )

    summary = {
        "stage": "19A",
        "training": False,
        "model_modification": False,
        "final_model": "Stage12H",
        "final_chain": "D2Deep -> CurrentBio -> Stage12H",
        "interaction_status": (
            "Stage12D is an alternative CurrentBio refinement branch, "
            "not a cumulative Stage12H component."
        ),
        "source_ablation": (
            "Frozen Stage43D-8A ProteoCast incremental over PhysChemOnly."
        ),
        "stage12d_info": interaction_info,
        "output_dir": str(out_dir),
    }

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("[1] FINAL REFINEMENT ABLATION — MEAN LOGIT")
    print(
        mean_df[
            [
                "benchmark",
                "model",
                "auroc",
                "auprc",
                "f1",
                "mcc",
                "recall",
            ]
        ].to_string(index=False)
    )

    print("\n[2] PAIRED FIVE-SEED ABLATION")
    print(paired_summary_df.to_string(index=False))

    print("\n[3] PROTEOCAST GROUPED-SOURCE INCREMENT")
    print(
        source_df[
            [
                "benchmark",
                "delta_auroc",
                "delta_auprc",
                "delta_f1",
                "delta_mcc",
            ]
        ].to_string(index=False)
    )

    print("\n[4] STAGE12D INTERACTION BRANCH")
    print(json.dumps(interaction_info, indent=2, ensure_ascii=False))

    if len(interaction_df) > 0:
        print(interaction_df.to_string(index=False))

    print("\nOutput:", out_dir)


if __name__ == "__main__":
    main()
