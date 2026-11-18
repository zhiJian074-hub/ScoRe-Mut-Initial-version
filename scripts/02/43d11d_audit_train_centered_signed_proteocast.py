#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 43D-11D — Train-Centered Signed ProteoCast Residual Audit

NO TRAINING / NO SELECTION / NO HYPERPARAMETER TUNING.

Hypothesis:
Stage43D-11C showed that DRGN ProteoCast correction is almost a class-insensitive
positive shift. We therefore subtract INTERNAL-TRAIN means from the four frozen
ProteoCast residual components before fusion:

    r_pc_centered =
        (r_evo - mu_evo)
      + (r_struct - mu_struct)
      + (delta_core - mu_core)
      + (delta_semantic - mu_semantic)

Labels are NOT used to fit these centers.

Arms:
    D2Deep
    CurrentBio
    PCMeanCenteredBio
    Stage43D9A
    PCMeanCentered9AHybrid

The hybrid keeps the frozen Stage43D-9A expert residual but replaces only the
base ProteoCast residual with its train-centered version. If this audit is
promising, the NEXT stage must retrain the expert coherently from the centered
base; the hybrid itself is not treated as the final model.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


PROTOCOL = "canonical_grouped"
SPLIT_SEED = 42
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

MODELS = [
    "D2Deep",
    "CurrentBio",
    "PCMeanCenteredBio",
    "Stage43D9A",
    "PCMeanCentered9AHybrid",
]

CORE = ["roc_auc", "pr_auc", "f1", "mcc"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    p.add_argument("--model-seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--reconstruction-tolerance", type=float, default=3e-5)
    return p.parse_args()


def import_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def numcol(df, name):
    if name not in df.columns:
        raise RuntimeError(f"Missing column {name}; columns={list(df.columns)}")
    x = pd.to_numeric(df[name], errors="raise").to_numpy(np.float64)
    if not np.all(np.isfinite(x)):
        raise RuntimeError(f"Non-finite values in {name}")
    return x


def fit_centers(raw_internal, train_mask):
    train_mask = np.asarray(train_mask, dtype=bool)
    return {
        c: float(np.mean(numcol(raw_internal, c)[train_mask]))
        for c in PC_COMPONENTS
    }


def pc_base(raw):
    return np.sum(
        np.stack([numcol(raw, c) for c in PC_COMPONENTS], axis=0),
        axis=0,
    )


def pc_centered(raw, centers):
    return np.sum(
        np.stack(
            [numcol(raw, c) - float(centers[c]) for c in PC_COMPONENTS],
            axis=0,
        ),
        axis=0,
    )


def polarity_row(benchmark, scope, model, y, z_model, z_d2):
    y = np.asarray(y, dtype=np.int64)
    corr = np.asarray(z_model, np.float64) - np.asarray(z_d2, np.float64)
    util = (2.0 * y - 1.0) * corr
    pos, neg = y == 1, y == 0
    return {
        "benchmark": benchmark,
        "scope": scope,
        "model": model,
        "correction_mean": float(np.mean(corr)),
        "correction_mean_positive": float(np.mean(corr[pos])),
        "correction_mean_negative": float(np.mean(corr[neg])),
        "polarity_gap_pos_minus_neg": float(
            np.mean(corr[pos]) - np.mean(corr[neg])
        ),
        "signed_utility_mean": float(np.mean(util)),
        "helpful_fraction": float(np.mean(util > 0.0)),
        "harmful_fraction": float(np.mean(util < 0.0)),
        "positive_helpful_fraction": float(np.mean(util[pos] > 0.0)),
        "negative_helpful_fraction": float(np.mean(util[neg] > 0.0)),
    }


def add_metric(rows, audit, benchmark, scope, model, y, seed_logits):
    z = np.mean(np.stack(seed_logits, axis=0), axis=0)
    m = audit.safe_metrics(y, sigmoid(z))
    rows.append(
        {
            "benchmark": benchmark,
            "scope": scope,
            "model": model,
            "n": int(len(y)),
            "seed_count": int(len(seed_logits)),
            "ensemble_protocol": "mean_logit",
            **m,
        }
    )
    return z


def build_deltas(metric_df):
    comps = [
        ("CenteredBio_minus_D2Deep", "PCMeanCenteredBio", "D2Deep"),
        ("Centered9AHybrid_minus_D2Deep", "PCMeanCentered9AHybrid", "D2Deep"),
        ("Centered9AHybrid_minus_Stage43D9A", "PCMeanCentered9AHybrid", "Stage43D9A"),
        ("CenteredBio_minus_CurrentBio", "PCMeanCenteredBio", "CurrentBio"),
        ("Stage43D9A_minus_D2Deep", "Stage43D9A", "D2Deep"),
    ]
    rows = []
    for (benchmark, scope), sub in metric_df.groupby(["benchmark", "scope"], sort=False):
        d = {r["model"]: r for _, r in sub.iterrows()}
        for name, left, right in comps:
            row = {
                "benchmark": benchmark,
                "scope": scope,
                "comparison": name,
            }
            for metric in CORE:
                row[f"delta_{metric}"] = float(d[left][metric] - d[right][metric])
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    root = args.project_root.resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 170)
    print("STAGE 43D-11D — TRAIN-CENTERED SIGNED PROTEOCAST RESIDUAL AUDIT")
    print("=" * 170)
    print("Training: NONE")
    print("Selection: NONE")
    print("Hyperparameter tuning: NONE")
    print("Protocol:", PROTOCOL)
    print("Seeds:", args.model_seeds)
    print("Centered components:", PC_COMPONENTS)

    s9a = import_module(
        "stage9a",
        root / "scripts/02/43d9a_train_grouped_proteocast_representation_expert.py",
    )
    s8a = import_module(
        "stage8a",
        root / "scripts/02/43d8a_audit_grouped_source_complementarity.py",
    )
    s7c = import_module(
        "stage7c",
        root / "scripts/02/43d7c_train_physchem_only_signed_gate.py",
    )

    mod43b, _ = s7c.import_stage43b(root)
    reference, helper, _, _ = mod43b.import_references(root)
    reference.PROTOCOL = PROTOCOL

    pool = pd.read_csv(
        root / "data/processed/training/d2deep_training_pool_2200.csv"
    ).reset_index(drop=True)
    if len(pool) != EXPECTED_TRAINING_ROWS:
        raise RuntimeError("Training row mismatch")

    d = np.load(
        root / "data/features/d2deep/d2deep_official_2200.npz",
        allow_pickle=False,
    )
    X_train = d["X"].astype(np.float32)
    y_train = d["y"].astype(np.int64)

    splits = np.load(
        root / f"data/processed/splits/d2deep_split_indices_seed{SPLIT_SEED}.npz",
        allow_pickle=False,
    )
    train_idx, val_idx = mod43b.get_canonical_indices(splits)

    complete_mask = mod43b.complete_context_mask(pool)
    complete_idx = np.where(complete_mask)[0].astype(np.int64)

    internal_df = (
        pool.iloc[complete_idx]
        .copy()
        .reset_index()
        .rename(columns={"index": "training_row_index"})
    )
    internal_global = internal_df["training_row_index"].to_numpy(np.int64)
    local_train = np.isin(internal_global, train_idx)
    local_val = np.isin(internal_global, val_idx)

    X_five, five_df, _, _ = reference.load_external_inputs(root)
    if len(five_df) != EXPECTED_FIVE:
        raise RuntimeError("Five-Gene row mismatch")

    prosite = reference.load_prositehunter_table(
        root / "data/raw/prositehunter/labeled_features_meiler2001new.csv"
    )
    five_phys = reference.build_physchem_raw(five_df, prosite)
    y_five = pd.to_numeric(
        five_df["binary_label"], errors="raise"
    ).to_numpy(np.int64)
    five_unseen = (
        five_df["generalization_membership"]
        .astype(str)
        .str.strip()
        .eq("seen_protein_unseen_mutation")
        .to_numpy(bool)
    )
    if int(five_unseen.sum()) != EXPECTED_FIVE_UNSEEN:
        raise RuntimeError("Five-Gene unseen mismatch")

    drgn = helper.load_drgn_inputs(root, reference)
    X_drgn = drgn["X_external"]
    drgn_df = drgn["external_df"]
    drgn_phys = drgn["external_phys_raw"]
    y_drgn = pd.to_numeric(
        drgn_df["binary_label"], errors="raise"
    ).to_numpy(np.int64)
    drgn_unseen = helper.evaluation_scopes(drgn_df)["mutation_unseen_1662"]
    if len(drgn_df) != EXPECTED_DRGN_READY:
        raise RuntimeError("DRGN row mismatch")
    if int(drgn_unseen.sum()) != EXPECTED_DRGN_UNSEEN:
        raise RuntimeError("DRGN unseen mismatch")

    stage9a_root = (
        root / "outputs/final/stage43d9a_grouped_proteocast_representation_expert"
    )
    out_root = (
        root / "outputs/final/stage43d11d_train_centered_signed_proteocast"
    )
    out_root.mkdir(parents=True, exist_ok=True)

    ensemble = {
        ("internal", "canonical_val_context_complete"): {
            "y": y_train[internal_global[local_val]].copy(),
            "logits": {m: [] for m in MODELS},
        },
        ("five_gene", "unseen_mutation_461"): {
            "y": y_five[five_unseen].copy(),
            "logits": {m: [] for m in MODELS},
        },
        ("drgn", "mutation_unseen_1662"): {
            "y": y_drgn[drgn_unseen].copy(),
            "logits": {m: [] for m in MODELS},
        },
    }

    center_rows = []

    def build_one(
        seed,
        benchmark,
        df,
        result,
        pc_prep,
        parent_model,
        parent_fallback,
        centers,
    ):
        raw, _ = mod43b.build_gate_raw_frame(
            df,
            result,
            plddt_mode=pc_prep["plddt_mode"],
        )
        sources, qc = s8a.build_grouped_sources(
            seed=seed,
            benchmark=benchmark,
            result=result,
            raw_frame=raw,
            tolerance=args.reconstruction_tolerance,
        )

        base = pc_base(raw)
        source_pc = np.asarray(sources["r_proteocast"], dtype=np.float64)
        err = float(np.max(np.abs(base - source_pc)))
        if err > args.reconstruction_tolerance:
            raise RuntimeError(
                f"{benchmark} PC reconstruction failed seed={seed}: {err:.3e}"
            )

        centered = pc_centered(raw, centers)
        X_pc = s9a.transform_pc_features(
            s9a.extract_pc_feature_frame(raw),
            pc_prep,
        )
        delta_pc, _, z_9a, _ = s9a.infer_expert(
            model=parent_model,
            identity_fallback=parent_fallback,
            X_pc=X_pc,
            z_d2=result["z_d2"],
            r_phys=sources["r_phys"],
            r_pc_base=source_pc,
            device=device,
        )

        z_d2 = np.asarray(result["z_d2"], np.float64)
        r_phys = np.asarray(sources["r_phys"], np.float64)
        z_centered = z_d2 + STRENGTH * np.tanh(r_phys + centered)
        z_centered9a = z_d2 + STRENGTH * np.tanh(
            r_phys + centered + np.asarray(delta_pc, np.float64)
        )

        return {
            "D2Deep": z_d2,
            "CurrentBio": np.asarray(result["z_final"], np.float64),
            "PCMeanCenteredBio": z_centered,
            "Stage43D9A": np.asarray(z_9a, np.float64),
            "PCMeanCentered9AHybrid": z_centered9a,
            "_raw": raw,
            "_qc": qc,
            "_pc_err": err,
        }

    print("\n[1/5] FIVE-SEED CENTERING AUDIT")

    for seed in [int(x) for x in args.model_seeds]:
        print("\n" + "#" * 170)
        print("SEED", seed)
        print("#" * 170)

        parent_dir = stage9a_root / f"seed{seed}"
        cfg = json.loads(
            (parent_dir / "selected_config.json").read_text(encoding="utf-8")
        )
        pc_prep = json.loads(
            (parent_dir / "proteocast_preprocessing.json").read_text(encoding="utf-8")
        )

        parent_fallback = bool(cfg["identity_fallback"])
        parent_model = s9a.GroupedProteoCastResidualExpert(dropout=0.10).to(device)

        if not parent_fallback:
            state = torch.load(
                parent_dir / "selected_model.pt",
                map_location=device,
            )
            parent_model.load_state_dict(state)
            parent_model.eval()

        internal_phys = (
            pool.iloc[complete_idx][reference.PHYS_COLS]
            .apply(pd.to_numeric, errors="raise")
            .to_numpy(np.float64)
        )
        result_internal = reference.compute_frozen_pipeline(
            seed=seed,
            root=root,
            training_pool=pool,
            X_training=X_train,
            y_training=y_train,
            train_idx=train_idx,
            val_idx=val_idx,
            X_external=X_train[complete_idx],
            external_df=internal_df,
            external_phys_raw=internal_phys,
            device=device,
            batch_size=args.batch_size,
            tolerance=args.reconstruction_tolerance,
        )

        raw_internal, _ = mod43b.build_gate_raw_frame(
            internal_df,
            result_internal,
            plddt_mode=pc_prep["plddt_mode"],
        )
        centers = fit_centers(raw_internal, local_train)

        center_rows.append(
            {
                "seed": seed,
                **{f"{k}_train_mean": v for k, v in centers.items()},
                "pc_total_train_mean": float(sum(centers.values())),
            }
        )

        arms_internal = build_one(
            seed,
            "internal",
            internal_df,
            result_internal,
            pc_prep,
            parent_model,
            parent_fallback,
            centers,
        )

        key = ("internal", "canonical_val_context_complete")
        for m in MODELS:
            ensemble[key]["logits"][m].append(
                arms_internal[m][local_val]
            )

        result_five = reference.compute_frozen_pipeline(
            seed=seed,
            root=root,
            training_pool=pool,
            X_training=X_train,
            y_training=y_train,
            train_idx=train_idx,
            val_idx=val_idx,
            X_external=X_five,
            external_df=five_df,
            external_phys_raw=five_phys,
            device=device,
            batch_size=args.batch_size,
            tolerance=args.reconstruction_tolerance,
        )
        arms_five = build_one(
            seed,
            "five_gene",
            five_df,
            result_five,
            pc_prep,
            parent_model,
            parent_fallback,
            centers,
        )
        key = ("five_gene", "unseen_mutation_461")
        for m in MODELS:
            ensemble[key]["logits"][m].append(
                arms_five[m][five_unseen]
            )

        result_drgn = reference.compute_frozen_pipeline(
            seed=seed,
            root=root,
            training_pool=pool,
            X_training=X_train,
            y_training=y_train,
            train_idx=train_idx,
            val_idx=val_idx,
            X_external=X_drgn,
            external_df=drgn_df,
            external_phys_raw=drgn_phys,
            device=device,
            batch_size=args.batch_size,
            tolerance=args.reconstruction_tolerance,
        )
        arms_drgn = build_one(
            seed,
            "drgn",
            drgn_df,
            result_drgn,
            pc_prep,
            parent_model,
            parent_fallback,
            centers,
        )
        key = ("drgn", "mutation_unseen_1662")
        for m in MODELS:
            ensemble[key]["logits"][m].append(
                arms_drgn[m][drgn_unseen]
            )

        print(
            "QC PASS | "
            f"source={arms_internal['_qc']['source_reconstruction_max_abs_error']:.2e} | "
            f"pc_components={arms_internal['_pc_err']:.2e} | "
            f"pc_train_mean={sum(centers.values()):+.6f}"
        )

    print("\n[2/5] FAIR MEAN-LOGIT ENSEMBLE")

    metric_rows = []
    fair_logits = {}

    for (benchmark, scope), payload in ensemble.items():
        fair_logits[(benchmark, scope)] = {}
        for model in MODELS:
            fair_logits[(benchmark, scope)][model] = add_metric(
                metric_rows,
                s8a,
                benchmark,
                scope,
                model,
                payload["y"],
                payload["logits"][model],
            )

    metric_df = pd.DataFrame(metric_rows)
    delta_df = build_deltas(metric_df)

    headline = delta_df[
        delta_df["comparison"] == "Centered9AHybrid_minus_D2Deep"
    ][
        [
            "benchmark",
            "scope",
            "delta_roc_auc",
            "delta_pr_auc",
            "delta_f1",
            "delta_mcc",
        ]
    ]

    print("\nCENTERED 9A HYBRID vs D2Deep")
    print(headline.to_string(index=False))

    vs9a = delta_df[
        delta_df["comparison"] == "Centered9AHybrid_minus_Stage43D9A"
    ][
        [
            "benchmark",
            "scope",
            "delta_roc_auc",
            "delta_pr_auc",
            "delta_f1",
            "delta_mcc",
        ]
    ]

    print("\nCENTERED 9A HYBRID vs Stage43D-9A")
    print(vs9a.to_string(index=False))

    print("\n[3/5] CORRECTION POLARITY")

    polarity_rows = []

    for (benchmark, scope), payload in ensemble.items():
        z = fair_logits[(benchmark, scope)]
        for model in [
            "CurrentBio",
            "PCMeanCenteredBio",
            "Stage43D9A",
            "PCMeanCentered9AHybrid",
        ]:
            polarity_rows.append(
                polarity_row(
                    benchmark,
                    scope,
                    model,
                    payload["y"],
                    z[model],
                    z["D2Deep"],
                )
            )

    polarity_df = pd.DataFrame(polarity_rows)

    print("\nDRGN POLARITY")
    print(
        polarity_df[
            polarity_df["benchmark"] == "drgn"
        ].to_string(index=False)
    )

    print("\n[4/5] SAVE")

    pd.DataFrame(center_rows).to_csv(
        out_root / "train_component_centers.csv",
        index=False,
    )
    metric_df.to_csv(
        out_root / "ensemble_metrics.csv",
        index=False,
    )
    delta_df.to_csv(
        out_root / "ensemble_deltas.csv",
        index=False,
    )
    polarity_df.to_csv(
        out_root / "fair_polarity.csv",
        index=False,
    )

    print("\n[5/5] VERDICT")

    stage9a_drgn = delta_df[
        (delta_df["benchmark"] == "drgn")
        & (delta_df["comparison"] == "Stage43D9A_minus_D2Deep")
    ].iloc[0]

    centered_drgn = headline[
        headline["benchmark"] == "drgn"
    ].iloc[0]

    ranking_improved = bool(
        float(centered_drgn["delta_roc_auc"])
        > float(stage9a_drgn["delta_roc_auc"])
        and float(centered_drgn["delta_pr_auc"])
        > float(stage9a_drgn["delta_pr_auc"])
    )

    preserve = True
    for benchmark in ["internal", "five_gene"]:
        row = vs9a[
            vs9a["benchmark"] == benchmark
        ].iloc[0]
        for metric in CORE:
            preserve &= float(row[f"delta_{metric}"]) >= 0.0

    if ranking_improved and preserve:
        verdict = "CENTERED_PROTEOCAST_STRONGLY_SUPPORTED"
        next_stage = (
            "Stage43D-11E retrain ProteoCast expert coherently from "
            "train-centered signed residual base"
        )
    elif ranking_improved:
        verdict = "CENTERING_DIRECTION_SUPPORTED_BUT_NOT_FINAL"
        next_stage = (
            "Retrain centered ProteoCast representation with strict internal "
            "preservation; do not deploy inference-time hybrid"
        )
    else:
        verdict = "MEAN_CENTERING_NOT_SUFFICIENT"
        next_stage = (
            "Do not tune centers externally; audit component signedness and "
            "learn a bidirectional ProteoCast score on INTERNAL only"
        )

    summary = {
        "stage": "43D-11D",
        "experiment": "Train-Centered Signed ProteoCast Residual Audit",
        "training": False,
        "selection": False,
        "hyperparameter_tuning": False,
        "centering_fit": (
            "internal canonical train context-complete rows only; labels unused"
        ),
        "centered_components": PC_COMPONENTS,
        "primary_protocol": "five-seed fair mean-logit",
        "verdict": verdict,
        "next_stage": next_stage,
        "hard_future_guardrail": {
            "drgn_vs_d2deep": "AUROC>=0, AUPRC>=0, F1>0, MCC>0",
            "internal_vs_stage9a": "all four core metrics cannot decrease",
            "five_gene_vs_stage9a": "all four core metrics cannot decrease",
        },
        "external_labels_usage": "evaluation only; no fitting or selection",
    }

    (out_root / "stage43d11d_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Output:", out_root)


if __name__ == "__main__":
    main()
