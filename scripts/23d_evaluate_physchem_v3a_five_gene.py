#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 23D — Evaluate PhysChem V3A on the five-gene ClinVar development benchmark.

This script performs NO training, NO threshold tuning, NO calibration,
and NO checkpoint selection.

Fair comparison:
    Frozen reproduced D2Deep
            vs
    Frozen D2Deep + PhysChem V3A

V3A:
    final_logit = frozen_d2deep_logit
                + max_delta * tanh(w^T x_phys + b)

Because the five-gene benchmark is now used to guide model development,
treat it as a downstream development benchmark rather than an untouched
final external test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

D2DEEP_DIM = 2200
H1 = 4096
H2 = 2048
DROPOUT = 0.3
THRESHOLD = 0.5

PROPERTIES = [
    "steric_parameter",
    "polarizability",
    "volume",
    "hydrophobicity",
    "isoelectric_pt",
]

PHYS_COLUMNS = []
for p in PROPERTIES:
    PHYS_COLUMNS.extend(
        [f"WT_{p}", f"MUT_{p}", f"DELTA_{p}"]
    )


class OriginalD2Deep(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(D2DEEP_DIM, H1)
        self.bn1 = nn.BatchNorm1d(H1)
        self.fc2 = nn.Linear(H1, H2)
        self.bn2 = nn.BatchNorm1d(H2)
        self.out = nn.Linear(H2, 1)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.drop(x)
        x = self.relu(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.drop(x)

        return self.out(x)


class PhysChemLinearResidual(nn.Module):
    def __init__(self, max_delta: float):
        super().__init__()
        self.linear = nn.Linear(len(PHYS_COLUMNS), 1)
        self.max_delta = float(max_delta)

    def forward(self, base_logit, x_phys, return_delta=False):
        raw_delta = self.linear(x_phys)
        delta = self.max_delta * torch.tanh(raw_delta)
        final_logit = base_logit + delta

        if return_delta:
            return final_logit, delta, raw_delta
        return final_logit


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    p.add_argument(
        "--protocol",
        choices=["row_stratified", "mutation_grouped", "canonical_grouped"],
        default="mutation_grouped",
    )
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--model-seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=256)
    return p.parse_args()


def robust_torch_load(path: Path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def compute_metrics(y_true, probs, threshold=THRESHOLD):
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    pred = (probs >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, pred, labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    roc_auc = (
        float(roc_auc_score(y_true, probs))
        if len(np.unique(y_true)) == 2
        else None
    )
    pr_auc = (
        float(average_precision_score(y_true, probs))
        if (y_true == 1).sum() > 0
        else None
    )

    metrics = {
        "n": int(len(y_true)),
        "label0": int((y_true == 0).sum()),
        "label1": int((y_true == 1).sum()),
        "positive_prevalence": float((y_true == 1).mean()),
        "threshold": float(threshold),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, pred)
        ),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(
            precision_score(y_true, pred, zero_division=0)
        ),
        "recall_sensitivity": float(
            recall_score(y_true, pred, zero_division=0)
        ),
        "specificity": (
            float(specificity)
            if np.isfinite(specificity)
            else None
        ),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    return metrics, pred


def apply_frozen_scaler(raw_phys, scaler_info):
    mean = np.asarray(scaler_info["mean"], dtype=np.float64)
    scale = np.asarray(scaler_info["scale"], dtype=np.float64)

    if mean.shape != (15,) or scale.shape != (15,):
        raise ValueError(
            f"Expected scaler shape (15,), got {mean.shape}, {scale.shape}"
        )

    safe_scale = scale.copy()
    safe_scale[np.abs(safe_scale) < 1e-12] = 1.0

    return (
        (raw_phys - mean) / safe_scale
    ).astype(np.float32)


def main():
    args = parse_args()
    root = args.project_root.resolve()

    tag = (
        f"{args.protocol}"
        f"_split{args.split_seed}"
        f"_model{args.model_seed}"
    )

    feature_npz = (
        root
        / "data"
        / "features"
        / "d2deep"
        / "external"
        / "five_gene_clinvar"
        / "five_gene_clean_2200.npz"
    )

    feature_meta = (
        root
        / "data"
        / "features"
        / "d2deep"
        / "external"
        / "five_gene_clinvar"
        / "five_gene_clean_features_with_official_outputs.csv"
    )

    # Raw 15D physicochemical descriptors are deterministic
    # and therefore shared across all model seeds.
    external_physchem = (
            root
            / "outputs"
            / "external"
            / "five_gene_clinvar"
            / "physchem_gated"
            / "mutation_grouped_split42_model42"
            / "external_physchem_15d_raw_and_z.csv"
    )

    base_checkpoint = (
        root
        / "outputs"
        / "training_v2"
        / "original_d2deep"
        / tag
        / "best_model.pt"
    )

    v3_dir = (
        root
        / "outputs"
        / "training_v3"
        / "physchem_linear_residual"
        / tag
    )

    v3_checkpoint = v3_dir / "best_model.pt"
    v3_scaler = v3_dir / "physicochemical_scaler.json"
    v3_config = v3_dir / "config.json"

    outdir = (
        root
        / "outputs"
        / "downstream"
        / "five_gene_clinvar"
        / "physchem_v3a"
        / tag
    )
    outdir.mkdir(parents=True, exist_ok=True)

    for p in [
        feature_npz,
        feature_meta,
        external_physchem,
        base_checkpoint,
        v3_checkpoint,
        v3_scaler,
        v3_config,
    ]:
        if not p.exists():
            raise FileNotFoundError(p)

    d = np.load(feature_npz)
    X_epi = d["X"].astype(np.float32)

    meta = pd.read_csv(feature_meta).reset_index(drop=True)
    phys_df = pd.read_csv(external_physchem).reset_index(drop=True)

    if X_epi.shape != (len(meta), 2200):
        raise ValueError(
            f"Feature/meta mismatch: X={X_epi.shape}, meta={len(meta)}"
        )

    if len(phys_df) != len(meta):
        raise ValueError("External PhysChem row count mismatch.")

    if (
        "mutation_key" in phys_df.columns
        and "mutation_key" in meta.columns
    ):
        if not np.array_equal(
            phys_df["mutation_key"].astype(str).to_numpy(),
            meta["mutation_key"].astype(str).to_numpy(),
        ):
            raise AssertionError(
                "PhysChem and metadata mutation_key order mismatch."
            )

    y = pd.to_numeric(
        meta["binary_label"], errors="raise"
    ).to_numpy(dtype=np.int64)

    raw_phys = (
        phys_df[PHYS_COLUMNS]
        .apply(pd.to_numeric, errors="raise")
        .to_numpy(dtype=np.float64)
    )

    scaler_info = json.loads(
        v3_scaler.read_text(encoding="utf-8")
    )

    if scaler_info.get("columns") != PHYS_COLUMNS:
        raise AssertionError(
            "V3A scaler feature order mismatch."
        )

    X_phys = apply_frozen_scaler(
        raw_phys, scaler_info
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    base_model = OriginalD2Deep().to(device)
    base_ckpt = robust_torch_load(
        base_checkpoint, device
    )
    base_model.load_state_dict(
        base_ckpt["model_state_dict"], strict=True
    )
    base_model.eval()

    for p in base_model.parameters():
        p.requires_grad = False

    cfg = json.loads(
        v3_config.read_text(encoding="utf-8")
    )
    max_delta = float(
        cfg["physchem"]["max_abs_logit_delta"]
    )

    adapter = PhysChemLinearResidual(
        max_delta=max_delta
    ).to(device)

    v3_ckpt = robust_torch_load(
        v3_checkpoint, device
    )
    adapter.load_state_dict(
        v3_ckpt["model_state_dict"], strict=True
    )
    adapter.eval()

    base_probs_parts = []
    v3_probs_parts = []
    delta_parts = []

    with torch.no_grad():
        for start in range(
            0, len(meta), args.batch_size
        ):
            xd = torch.from_numpy(
                X_epi[start:start + args.batch_size]
            ).to(device)

            xp = torch.from_numpy(
                X_phys[start:start + args.batch_size]
            ).to(device)

            base_logit = base_model(xd)

            final_logit, delta, _ = adapter(
                base_logit,
                xp,
                return_delta=True,
            )

            base_probs_parts.append(
                torch.sigmoid(base_logit)
                .squeeze(1)
                .cpu()
                .numpy()
            )

            v3_probs_parts.append(
                torch.sigmoid(final_logit)
                .squeeze(1)
                .cpu()
                .numpy()
            )

            delta_parts.append(
                delta.squeeze(1)
                .cpu()
                .numpy()
            )

    base_probs = np.concatenate(
        base_probs_parts
    ).astype(float)

    v3_probs = np.concatenate(
        v3_probs_parts
    ).astype(float)

    delta_logit = np.concatenate(
        delta_parts
    ).astype(float)

    base_metrics, base_pred = compute_metrics(
        y, base_probs
    )
    v3_metrics, v3_pred = compute_metrics(
        y, v3_probs
    )

    paired = meta.copy()
    paired["d2deep_probability"] = base_probs
    paired["d2deep_prediction"] = base_pred
    paired["v3a_probability"] = v3_probs
    paired["v3a_prediction"] = v3_pred
    paired["delta_logit_physchem"] = delta_logit
    paired["probability_delta_v3a_minus_d2deep"] = (
        v3_probs - base_probs
    )
    paired["d2deep_correct"] = (
        base_pred == y
    ).astype(int)
    paired["v3a_correct"] = (
        v3_pred == y
    ).astype(int)

    def transition(yy, bp, vp):
        if yy == 1 and bp == 0 and vp == 1:
            return "FN_to_TP_rescue"
        if yy == 1 and bp == 1 and vp == 0:
            return "TP_to_FN_harmed"
        if yy == 0 and bp == 1 and vp == 0:
            return "FP_to_TN_rescue"
        if yy == 0 and bp == 0 and vp == 1:
            return "TN_to_FP_harmed"
        return "unchanged_prediction"

    paired["prediction_transition"] = [
        transition(int(yy), int(bp), int(vp))
        for yy, bp, vp in zip(y, base_pred, v3_pred)
    ]

    paired.to_csv(
        outdir / "paired_predictions_all594.csv",
        index=False,
    )

    metric_order = [
        "roc_auc",
        "pr_auc",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "precision",
        "recall_sensitivity",
        "specificity",
        "mcc",
    ]

    pooled_rows = []
    for metric in metric_order:
        b = base_metrics[metric]
        v = v3_metrics[metric]
        pooled_rows.append(
            {
                "metric": metric,
                "D2Deep": b,
                "D2Deep_plus_PhysChem_V3A": v,
                "delta_V3A_minus_D2Deep": (
                    v - b
                    if b is not None and v is not None
                    else np.nan
                ),
            }
        )

    pooled_table = pd.DataFrame(
        pooled_rows
    )
    pooled_table.to_csv(
        outdir / "pooled_comparison_table.csv",
        index=False,
    )

    gene_metric_rows = []
    gene_summary_rows = []

    for gene, g in paired.groupby(
        "source_gene",
        sort=False,
    ):
        idx = g.index.to_numpy()

        bm, _ = compute_metrics(
            y[idx], base_probs[idx]
        )
        vm, _ = compute_metrics(
            y[idx], v3_probs[idx]
        )

        for metric in metric_order:
            b = bm[metric]
            v = vm[metric]
            gene_metric_rows.append(
                {
                    "gene": gene,
                    "n": int(len(idx)),
                    "label0": int((y[idx] == 0).sum()),
                    "label1": int((y[idx] == 1).sum()),
                    "metric": metric,
                    "D2Deep": b,
                    "D2Deep_plus_PhysChem_V3A": v,
                    "delta_V3A_minus_D2Deep": (
                        v - b
                        if b is not None and v is not None
                        else np.nan
                    ),
                }
            )

        gene_summary_rows.append(
            {
                "gene": gene,
                "n": int(len(idx)),
                "label0": int((y[idx] == 0).sum()),
                "label1": int((y[idx] == 1).sum()),
                "D2Deep_AUROC": bm["roc_auc"],
                "V3A_AUROC": vm["roc_auc"],
                "Delta_AUROC": (
                    vm["roc_auc"] - bm["roc_auc"]
                    if (
                        vm["roc_auc"] is not None
                        and bm["roc_auc"] is not None
                    )
                    else np.nan
                ),
                "D2Deep_F1": bm["f1"],
                "V3A_F1": vm["f1"],
                "Delta_F1": vm["f1"] - bm["f1"],
                "D2Deep_MCC": bm["mcc"],
                "V3A_MCC": vm["mcc"],
                "Delta_MCC": vm["mcc"] - bm["mcc"],
                "D2Deep_Recall": bm["recall_sensitivity"],
                "V3A_Recall": vm["recall_sensitivity"],
                "Delta_Recall": (
                    vm["recall_sensitivity"]
                    - bm["recall_sensitivity"]
                ),
                "D2Deep_Specificity": bm["specificity"],
                "V3A_Specificity": vm["specificity"],
                "Delta_Specificity": (
                    vm["specificity"] - bm["specificity"]
                    if (
                        vm["specificity"] is not None
                        and bm["specificity"] is not None
                    )
                    else np.nan
                ),
            }
        )

    gene_metrics_long = pd.DataFrame(
        gene_metric_rows
    )
    gene_summary = pd.DataFrame(
        gene_summary_rows
    )

    gene_metrics_long.to_csv(
        outdir / "per_gene_metrics_long.csv",
        index=False,
    )
    gene_summary.to_csv(
        outdir / "per_gene_summary_table.csv",
        index=False,
    )

    transitions = (
        paired["prediction_transition"]
        .value_counts()
        .to_dict()
    )

    transition_df = (
        paired.groupby(
            ["source_gene", "prediction_transition"]
        )
        .size()
        .reset_index(name="count")
    )
    transition_df.to_csv(
        outdir / "per_gene_prediction_transitions.csv",
        index=False,
    )

    figure_rows = []
    selected_metrics = [
        "roc_auc",
        "f1",
        "mcc",
        "recall_sensitivity",
        "specificity",
    ]

    for gene, g in paired.groupby(
        "source_gene",
        sort=False,
    ):
        idx = g.index.to_numpy()
        bm, _ = compute_metrics(
            y[idx], base_probs[idx]
        )
        vm, _ = compute_metrics(
            y[idx], v3_probs[idx]
        )

        for metric in selected_metrics:
            figure_rows.append(
                {
                    "gene": gene,
                    "metric": metric,
                    "method": "D2Deep",
                    "value": bm[metric],
                    "n": int(len(idx)),
                }
            )
            figure_rows.append(
                {
                    "gene": gene,
                    "metric": metric,
                    "method": "D2Deep+PhysChem V3A",
                    "value": vm[metric],
                    "n": int(len(idx)),
                }
            )

    pd.DataFrame(
        figure_rows
    ).to_csv(
        outdir / "figure_ready_per_gene_long.csv",
        index=False,
    )

    metric_delta = {
        metric: (
            v3_metrics[metric] - base_metrics[metric]
            if (
                v3_metrics[metric] is not None
                and base_metrics[metric] is not None
            )
            else None
        )
        for metric in metric_order
    }

    summary = {
        "benchmark_role": (
            "five-gene downstream development benchmark"
        ),
        "protocol": args.protocol,
        "split_seed": int(args.split_seed),
        "model_seed": int(args.model_seed),
        "n": int(len(meta)),
        "base_checkpoint_epoch": int(
            base_ckpt.get("epoch", -1)
        ),
        "v3a_checkpoint_epoch": int(
            v3_ckpt.get("epoch", -1)
        ),
        "v3a_max_abs_logit_delta": max_delta,
        "D2Deep": base_metrics,
        "D2Deep_plus_PhysChem_V3A": v3_metrics,
        "delta": metric_delta,
        "mean_abs_delta_logit": float(
            np.mean(np.abs(delta_logit))
        ),
        "max_abs_delta_logit": float(
            np.max(np.abs(delta_logit))
        ),
        "prediction_transitions": {
            str(k): int(v)
            for k, v in transitions.items()
        },
        "development_policy": {
            "five_gene_used_for_training": False,
            "five_gene_used_for_threshold_tuning": False,
            "five_gene_used_for_checkpoint_selection": False,
            "five_gene_used_for_model_development_decision": True,
        },
    }

    (
        outdir / "summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("=" * 122)
    print(
        "STEP 23D — FIVE-GENE DOWNSTREAM: "
        "D2DEEP vs D2DEEP + PHYSCHEM V3A"
    )
    print("=" * 122)
    print(f"Protocol/checkpoint:              {tag}")
    print(
        f"Frozen D2Deep epoch:              "
        f"{int(base_ckpt.get('epoch', -1))}"
    )
    print(
        f"PhysChem V3A epoch:               "
        f"{int(v3_ckpt.get('epoch', -1))}"
    )
    print(
        f"Max |PhysChem delta logit|:       "
        f"{max_delta}"
    )
    print(
        f"External/development rows:        "
        f"{len(meta)}"
    )
    print(f"Device:                           {device}")
    print("-" * 122)

    print(
        f"{'Metric':28s}"
        f"{'D2Deep':>18s}"
        f"{'+PhysChem V3A':>18s}"
        f"{'Delta':>18s}"
    )

    for metric in metric_order:
        b = base_metrics[metric]
        v = v3_metrics[metric]
        delta = metric_delta[metric]

        if b is None or v is None:
            print(
                f"{metric:28s}"
                f"{str(b):>18s}"
                f"{str(v):>18s}"
                f"{str(delta):>18s}"
            )
        else:
            print(
                f"{metric:28s}"
                f"{b:18.6f}"
                f"{v:18.6f}"
                f"{delta:+18.6f}"
            )

    print("-" * 122)
    print(
        "D2Deep TN/FP/FN/TP:                "
        f"{base_metrics['tn']}/"
        f"{base_metrics['fp']}/"
        f"{base_metrics['fn']}/"
        f"{base_metrics['tp']}"
    )
    print(
        "V3A TN/FP/FN/TP:                   "
        f"{v3_metrics['tn']}/"
        f"{v3_metrics['fp']}/"
        f"{v3_metrics['fn']}/"
        f"{v3_metrics['tp']}"
    )
    print(
        f"Mean |delta logit|:                "
        f"{np.mean(np.abs(delta_logit)):.6f}"
    )
    print(
        f"Max |delta logit|:                 "
        f"{np.max(np.abs(delta_logit)):.6f}"
    )

    print("-" * 122)
    print("PAIRED PREDICTION TRANSITIONS")
    for k, v in transitions.items():
        print(f"{k:34s}: {v}")

    print("-" * 122)
    print("PER-GENE SUMMARY")
    print(
        gene_summary[
            [
                "gene",
                "n",
                "label0",
                "label1",
                "D2Deep_AUROC",
                "V3A_AUROC",
                "Delta_AUROC",
                "D2Deep_F1",
                "V3A_F1",
                "Delta_F1",
                "D2Deep_MCC",
                "V3A_MCC",
                "Delta_MCC",
            ]
        ].to_string(index=False)
    )

    print("-" * 122)
    print("TABLE/FIGURE-READY OUTPUTS")
    print("  pooled_comparison_table.csv")
    print("  per_gene_summary_table.csv")
    print("  per_gene_metrics_long.csv")
    print("  per_gene_prediction_transitions.csv")
    print("  figure_ready_per_gene_long.csv")
    print("  paired_predictions_all594.csv")
    print("-" * 122)
    print(f"Outputs: {outdir}")
    print()
    print("PLEASE SEND BACK:")
    print("  1) pooled metric table")
    print("  2) prediction transitions")
    print("  3) per-gene summary")
    print("=" * 122)


if __name__ == "__main__":
    main()
