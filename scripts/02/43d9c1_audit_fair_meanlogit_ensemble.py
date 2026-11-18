#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 43D-9C1 — Fair Mean-Logit Ensemble Audit

NO TRAINING.
NO SELECTION.
NO HYPERPARAMETER TUNING.

Uses frozen Stage43D-9C seed42–46 checkpoints/predictions and computes:

    z_bar = mean_s(z_s)
    p_bar = sigmoid(z_bar)

Primary scopes:
    internal canonical_val_662
    five_gene unseen_mutation_461
    drgn mutation_unseen_1662
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


SEEDS = [42, 43, 44, 45, 46]
SPLIT_SEED = 42
PROTOCOL = "canonical_grouped"

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662

MODELS = [
    "D2Deep",
    "CurrentBioD2Deep",
    "RankTrustExpert43D9C",
]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    ap.add_argument(
        "--model-seeds",
        nargs="+",
        type=int,
        default=SEEDS,
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )
    ap.add_argument(
        "--reconstruction-tolerance",
        type=float,
        default=3e-5,
    )
    return ap.parse_args()


def import_module_from_path(name: str, path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def probability_to_logit(p):
    p = np.clip(
        np.asarray(p, dtype=np.float64),
        1e-12,
        1.0 - 1e-12,
    )
    return np.log(p / (1.0 - p))


def add_metric_row(
    rows,
    *,
    audit,
    benchmark,
    scope,
    model,
    y,
    logits_by_seed,
):
    z_stack = np.stack(
        [np.asarray(z, dtype=np.float64) for z in logits_by_seed],
        axis=0,
    )
    z_bar = np.mean(z_stack, axis=0)
    p_bar = audit.sigmoid_np(z_bar)
    m = audit.safe_metrics(y, p_bar)

    rows.append({
        "benchmark": benchmark,
        "scope": scope,
        "model": model,
        "n": int(len(y)),
        "seed_count": int(z_stack.shape[0]),
        "ensemble_protocol": "mean_logit",
        **m,
    })


def build_deltas(metric_df):
    comparisons = [
        (
            "RankTrustExpert43D9C_minus_D2Deep",
            "RankTrustExpert43D9C",
            "D2Deep",
        ),
        (
            "RankTrustExpert43D9C_minus_CurrentBioD2Deep",
            "RankTrustExpert43D9C",
            "CurrentBioD2Deep",
        ),
        (
            "CurrentBioD2Deep_minus_D2Deep",
            "CurrentBioD2Deep",
            "D2Deep",
        ),
    ]

    metrics = [
        "bce_loss",
        "roc_auc",
        "pr_auc",
        "f1",
        "mcc",
        "recall",
        "precision",
        "accuracy",
    ]

    rows = []

    for (benchmark, scope), sub in metric_df.groupby(
        ["benchmark", "scope"],
        sort=False,
    ):
        lookup = {row["model"]: row for _, row in sub.iterrows()}

        for comparison, left, right in comparisons:
            out = {
                "benchmark": benchmark,
                "scope": scope,
                "comparison": comparison,
                "left_model": left,
                "right_model": right,
                "n": int(lookup[left]["n"]),
                "seed_count": int(lookup[left]["seed_count"]),
                "ensemble_protocol": "mean_logit",
            }

            for metric in metrics:
                out[f"delta_{metric}"] = (
                    float(lookup[left][metric])
                    - float(lookup[right][metric])
                )

            rows.append(out)

    return pd.DataFrame(rows)


def main():
    args = parse_args()
    root = args.project_root.resolve()
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 176)
    print("STAGE 43D-9C1 — FAIR MEAN-LOGIT ENSEMBLE AUDIT")
    print("=" * 176)
    print("Training: NONE")
    print("Selection: NONE")
    print(f"Device: {device}")
    print(f"Protocol: {PROTOCOL}")
    print(f"Seeds: {args.model_seeds}")

    stage9a_path = (
        root
        / "scripts"
        / "02"
        / "43d9a_train_grouped_proteocast_representation_expert.py"
    )
    stage8a_path = (
        root
        / "scripts"
        / "02"
        / "43d8a_audit_grouped_source_complementarity.py"
    )
    stage7c_path = (
        root
        / "scripts"
        / "02"
        / "43d7c_train_physchem_only_signed_gate.py"
    )

    stage9a = import_module_from_path("stage9a_parent", stage9a_path)
    audit = import_module_from_path("stage8a_parent", stage8a_path)
    stage7c = import_module_from_path("stage7c_parent", stage7c_path)

    mod43b, _ = stage7c.import_stage43b(root)
    reference, helper, _, _ = mod43b.import_references(root)
    reference.PROTOCOL = PROTOCOL

    training_pool = pd.read_csv(
        root
        / "data/processed/training"
        / "d2deep_training_pool_2200.csv"
    ).reset_index(drop=True)

    if len(training_pool) != EXPECTED_TRAINING_ROWS:
        raise RuntimeError("Training row mismatch.")

    d = np.load(
        root
        / "data/features/d2deep"
        / "d2deep_official_2200.npz",
        allow_pickle=False,
    )
    X_training = d["X"].astype(np.float32)
    y_training = d["y"].astype(np.int64)

    splits = np.load(
        root
        / "data/processed/splits"
        / f"d2deep_split_indices_seed{SPLIT_SEED}.npz",
        allow_pickle=False,
    )
    train_idx, val_idx = mod43b.get_canonical_indices(splits)

    complete_mask = mod43b.complete_context_mask(training_pool)
    complete_indices = np.where(complete_mask)[0].astype(np.int64)

    X_five, five_df, _, _ = reference.load_external_inputs(root)
    y_five = pd.to_numeric(
        five_df["binary_label"],
        errors="raise",
    ).to_numpy(np.int64)

    five_membership = (
        five_df["generalization_membership"]
        .astype(str)
        .str.strip()
    )
    five_unseen = (
        five_membership == "seen_protein_unseen_mutation"
    ).to_numpy(bool)

    if len(five_df) != EXPECTED_FIVE:
        raise RuntimeError("Five-Gene row mismatch.")
    if int(five_unseen.sum()) != EXPECTED_FIVE_UNSEEN:
        raise RuntimeError("Five-Gene unseen mismatch.")

    drgn = helper.load_drgn_inputs(root, reference)
    drgn_df = drgn["external_df"]
    y_drgn = pd.to_numeric(
        drgn_df["binary_label"],
        errors="raise",
    ).to_numpy(np.int64)

    drgn_scopes = helper.evaluation_scopes(drgn_df)
    drgn_unseen = drgn_scopes["mutation_unseen_1662"]

    if len(drgn_df) != EXPECTED_DRGN_READY:
        raise RuntimeError("DRGN row mismatch.")
    if int(drgn_unseen.sum()) != EXPECTED_DRGN_UNSEEN:
        raise RuntimeError("DRGN unseen mismatch.")

    stage9c_root = (
        root
        / "outputs/final"
        / "stage43d9c_rank_trust_region_pc_expert"
    )
    stage9a_root = (
        root
        / "outputs/final"
        / "stage43d9a_grouped_proteocast_representation_expert"
    )
    out_root = (
        root
        / "outputs/final"
        / "stage43d9c1_fair_meanlogit_ensemble"
    )
    out_root.mkdir(parents=True, exist_ok=True)

    ensemble = {
        ("internal", "canonical_val_662"): {
            "y": None,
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

    selected_rows = []

    print("\n[1/4] RECONSTRUCT INTERNAL + LOAD EXTERNAL")

    for seed in [int(x) for x in args.model_seeds]:
        print("\n" + "#" * 176)
        print(f"SEED {seed}")
        print("#" * 176)

        seed_dir = stage9c_root / f"seed{seed}"

        config = json.loads(
            (seed_dir / "selected_config.json")
            .read_text(encoding="utf-8")
        )
        pc_prep = json.loads(
            (seed_dir / "proteocast_preprocessing.json")
            .read_text(encoding="utf-8")
        )

        fallback = bool(config["identity_fallback"])

        selected_rows.append({
            "seed": seed,
            "best_source": config["best_source"],
            "identity_fallback": fallback,
            "best_epoch": int(config["best_epoch"]),
            "composite_gain": float(config["composite_gain"]),
        })

        internal_df = (
            training_pool
            .iloc[complete_indices]
            .copy()
            .reset_index()
            .rename(columns={"index": "training_row_index"})
        )

        internal_global = (
            internal_df["training_row_index"]
            .to_numpy(np.int64)
        )

        internal_phys_raw = (
            training_pool
            .iloc[complete_indices][reference.PHYS_COLS]
            .apply(pd.to_numeric, errors="raise")
            .to_numpy(np.float64)
        )

        result_internal = reference.compute_frozen_pipeline(
            seed=seed,
            root=root,
            training_pool=training_pool,
            X_training=X_training,
            y_training=y_training,
            train_idx=train_idx,
            val_idx=val_idx,
            X_external=X_training[complete_indices],
            external_df=internal_df,
            external_phys_raw=internal_phys_raw,
            device=device,
            batch_size=args.batch_size,
            tolerance=args.reconstruction_tolerance,
        )

        raw_internal, _ = mod43b.build_gate_raw_frame(
            internal_df,
            result_internal,
            plddt_mode=pc_prep["plddt_mode"],
        )

        sources_internal, qc = audit.build_grouped_sources(
            seed=seed,
            benchmark="internal",
            result=result_internal,
            raw_frame=raw_internal,
            tolerance=args.reconstruction_tolerance,
        )

        X_pc_internal = stage9a.transform_pc_features(
            stage9a.extract_pc_feature_frame(raw_internal),
            pc_prep,
        )

        model = stage9a.GroupedProteoCastResidualExpert(
            dropout=0.10
        ).to(device)

        if not fallback:
            state = torch.load(
                seed_dir / "selected_model.pt",
                map_location=device,
            )
            model.load_state_dict(state)
            model.eval()

        paths = reference.checkpoint_paths(root, seed)

        z_d2_val, z_current_val, y_val = (
            mod43b.load_stored_validation(
                paths,
                val_idx,
                y_training,
            )
        )

        val_local_mask = np.isin(
            internal_global,
            val_idx,
        )

        _, z_new_val, _ = stage9a.make_full_validation_logits(
            mod43b=mod43b,
            model=model,
            identity_fallback=fallback,
            X_pc=X_pc_internal,
            z_d2_complete=result_internal["z_d2"],
            r_phys_complete=sources_internal["r_phys"],
            r_pc_base_complete=sources_internal["r_proteocast"],
            val_local_mask=val_local_mask,
            internal_global_indices=internal_global,
            val_global_indices=val_idx,
            z_current_val_all=z_current_val,
            device=device,
        )

        key = ("internal", "canonical_val_662")

        if ensemble[key]["y"] is None:
            ensemble[key]["y"] = y_val.copy()

        ensemble[key]["logits"]["D2Deep"].append(
            np.asarray(z_d2_val, dtype=np.float64)
        )
        ensemble[key]["logits"]["CurrentBioD2Deep"].append(
            np.asarray(z_current_val, dtype=np.float64)
        )
        ensemble[key]["logits"]["RankTrustExpert43D9C"].append(
            np.asarray(z_new_val, dtype=np.float64)
        )

        # External:
        # Stage9C files contain the new expert probability.
        # Stage9A files contain frozen D2Deep / CurrentBio probabilities.
        five9c = pd.read_csv(
            seed_dir / "five_gene_predictions.csv"
        )
        drgn9c = pd.read_csv(
            seed_dir / "drgn_predictions.csv"
        )

        five_base = pd.read_csv(
            stage9a_root
            / f"seed{seed}"
            / "five_gene_predictions.csv"
        )
        drgn_base = pd.read_csv(
            stage9a_root
            / f"seed{seed}"
            / "drgn_predictions.csv"
        )

        if (
            len(five9c) != EXPECTED_FIVE
            or len(five_base) != EXPECTED_FIVE
        ):
            raise RuntimeError(
                f"Five-Gene row mismatch seed={seed}"
            )

        if (
            len(drgn9c) != EXPECTED_DRGN_READY
            or len(drgn_base) != EXPECTED_DRGN_READY
        ):
            raise RuntimeError(
                f"DRGN row mismatch seed={seed}"
            )

        key_five = ("five_gene", "unseen_mutation_461")
        key_drgn = ("drgn", "mutation_unseen_1662")

        for model_name, p_five, p_drgn in [
            (
                "D2Deep",
                five_base["d2deep_probability"].to_numpy(np.float64),
                drgn_base["d2deep_probability"].to_numpy(np.float64),
            ),
            (
                "CurrentBioD2Deep",
                five_base["currentbio_probability"].to_numpy(np.float64),
                drgn_base["currentbio_probability"].to_numpy(np.float64),
            ),
            (
                "RankTrustExpert43D9C",
                five9c["ranktrust43d9c_probability"].to_numpy(np.float64),
                drgn9c["ranktrust43d9c_probability"].to_numpy(np.float64),
            ),
        ]:
            ensemble[key_five]["logits"][model_name].append(
                probability_to_logit(
                    p_five[five_unseen]
                )
            )
            ensemble[key_drgn]["logits"][model_name].append(
                probability_to_logit(
                    p_drgn[drgn_unseen]
                )
            )

        print(
            "QC PASS | "
            f"source_error={qc['source_reconstruction_max_abs_error']:.2e} | "
            f"fallback={fallback}"
        )

    print("\n[2/4] FAIR MEAN-LOGIT ENSEMBLE")

    metric_rows = []

    for (benchmark, scope), payload in ensemble.items():
        for model in MODELS:
            add_metric_row(
                metric_rows,
                audit=audit,
                benchmark=benchmark,
                scope=scope,
                model=model,
                y=payload["y"],
                logits_by_seed=payload["logits"][model],
            )

    metric_df = pd.DataFrame(metric_rows)
    delta_df = build_deltas(metric_df)

    headline = delta_df[
        delta_df["comparison"]
        == "RankTrustExpert43D9C_minus_D2Deep"
    ][
        [
            "benchmark",
            "scope",
            "delta_roc_auc",
            "delta_pr_auc",
            "delta_f1",
            "delta_mcc",
        ]
    ].copy()

    print(
        "\nMEAN-LOGIT ENSEMBLE · Stage43D-9C vs D2Deep"
    )
    print(headline.to_string(index=False))

    vs_current = delta_df[
        delta_df["comparison"]
        == "RankTrustExpert43D9C_minus_CurrentBioD2Deep"
    ][
        [
            "benchmark",
            "scope",
            "delta_roc_auc",
            "delta_pr_auc",
            "delta_f1",
            "delta_mcc",
        ]
    ].copy()

    print(
        "\nMEAN-LOGIT ENSEMBLE · Stage43D-9C vs CurrentBio"
    )
    print(vs_current.to_string(index=False))

    print("\n[3/4] SAVE")

    metric_df.to_csv(
        out_root / "ensemble_metrics.csv",
        index=False,
    )
    delta_df.to_csv(
        out_root / "ensemble_deltas.csv",
        index=False,
    )
    pd.DataFrame(selected_rows).to_csv(
        out_root / "selected_config_audit.csv",
        index=False,
    )

    print("\n[4/4] VERDICT")

    target_ok = []

    for benchmark, scope in [
        ("internal", "canonical_val_662"),
        ("five_gene", "unseen_mutation_461"),
        ("drgn", "mutation_unseen_1662"),
    ]:
        row = headline[
            (headline["benchmark"] == benchmark)
            & (headline["scope"] == scope)
        ].iloc[0]

        target_ok.append(
            bool(
                float(row["delta_roc_auc"]) >= 0.0
                and float(row["delta_pr_auc"]) >= 0.0
                and float(row["delta_f1"]) > 0.0
                and float(row["delta_mcc"]) > 0.0
            )
        )

    if all(target_ok):
        verdict = "FAIR_ENSEMBLE_TARGET_MET"
        decision = "PASS_CANDIDATE"
        interpretation = (
            "Stage43D-9C satisfies the frozen four-core-metric "
            "development target under fair mean-logit ensembling."
        )
    else:
        verdict = "FAIR_ENSEMBLE_TARGET_NOT_MET"
        decision = "REJECT_AS_FINAL"
        interpretation = (
            "Rank-trust does not solve the remaining development gap. "
            "Do not tune the trust term on external labels."
        )

    summary = {
        "stage": "43D-9C1",
        "experiment": "Fair Mean-Logit Ensemble Audit",
        "training": False,
        "selection": False,
        "ensemble_protocol": "mean_logit",
        "verdict": verdict,
        "decision": decision,
        "interpretation": interpretation,
        "external_labels_usage": (
            "evaluation only; no fitting or selection"
        ),
    }

    (
        out_root
        / "stage43d9c1_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )
    print("Output:", out_root)


if __name__ == "__main__":
    main()
