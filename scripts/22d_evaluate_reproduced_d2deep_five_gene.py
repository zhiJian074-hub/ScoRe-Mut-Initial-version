#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 22d — Run the frozen reproduced D2Deep baseline on the five-gene
mutation-clean ClinVar external benchmark and compare against the official
D2Deep predictions released with the five-gene benchmark.

Default checkpoint
------------------
Mutation-grouped V2, split seed 42, model seed 42:
    outputs/training_v2/original_d2deep/
    mutation_grouped_split42_model42/best_model.pt

Why mutation-grouped by default?
--------------------------------
It is the development checkpoint that explicitly avoids identical-mutation
leakage inside the D2Deep training pool. The five-gene external benchmark was
also cleaned for exact training-mutation overlap in Step 22a.

IMPORTANT:
This is a frozen-checkpoint external evaluation. No fitting, fine-tuning,
threshold tuning, or calibration is performed on the external data.

Outputs
-------
outputs/external/five_gene_clinvar/reproduced_d2deep/
    mutation_grouped_split42_model42/
        predictions_all594.csv
        predictions_official_matched582.csv
        metrics_local_all594.json
        metrics_local_vs_official_same582.json
        per_gene_metrics.csv
        comparison_summary.json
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
from scipy.stats import pearsonr, spearmanr


INPUT_DIM = 2200
H1 = 4096
H2 = 2048
DROPOUT = 0.3
THRESHOLD = 0.5


class OriginalD2Deep(nn.Module):
    """
    Exact Step-17A architecture.
    """
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(INPUT_DIM, H1)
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


def compute_metrics(y_true, probs, threshold=0.5):
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    pred = (probs >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, pred, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan

    out = {
        "n": int(len(y_true)),
        "positive_n": int((y_true == 1).sum()),
        "negative_n": int((y_true == 0).sum()),
        "positive_prevalence": float((y_true == 1).mean()),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "roc_auc": (
            float(roc_auc_score(y_true, probs))
            if len(np.unique(y_true)) == 2 else None
        ),
        "pr_auc": (
            float(average_precision_score(y_true, probs))
            if (y_true == 1).sum() > 0 else None
        ),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true, pred, zero_division=0)),
        "specificity": float(specificity) if np.isfinite(specificity) else None,
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return out, pred


def safe_corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]

    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return {
            "n": int(len(a)),
            "pearson_r": None,
            "pearson_p": None,
            "spearman_rho": None,
            "spearman_p": None,
        }

    pr = pearsonr(a, b)
    sr = spearmanr(a, b)

    return {
        "n": int(len(a)),
        "pearson_r": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
        "spearman_rho": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
    }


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

    checkpoint = (
        root
        / "outputs"
        / "training_v2"
        / "original_d2deep"
        / tag
        / "best_model.pt"
    )

    outdir = (
        root
        / "outputs"
        / "external"
        / "five_gene_clinvar"
        / "reproduced_d2deep"
        / tag
    )

    outdir.mkdir(parents=True, exist_ok=True)

    for p in [feature_npz, feature_meta, checkpoint]:
        if not p.exists():
            raise FileNotFoundError(p)

    # ------------------------------------------------------------------
    # Load external features / metadata
    # ------------------------------------------------------------------
    d = np.load(feature_npz)
    if "X" not in d.files:
        raise KeyError(f"{feature_npz} has no 'X' array. Keys={d.files}")
    X = d["X"].astype(np.float32)

    meta = pd.read_csv(feature_meta).reset_index(drop=True)

    if X.shape != (len(meta), INPUT_DIM):
        raise ValueError(
            f"Feature/meta mismatch: X={X.shape}, meta={len(meta)}"
        )

    y = pd.to_numeric(meta["binary_label"], errors="raise").to_numpy(np.int64)

    if not np.isfinite(X).all():
        raise ValueError("External D2Deep matrix contains NaN/Inf.")

    # ------------------------------------------------------------------
    # Frozen Step-17A checkpoint
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = OriginalD2Deep().to(device)

    ckpt = torch.load(
        checkpoint,
        map_location=device,
    )

    if "model_state_dict" not in ckpt:
        raise KeyError(
            f"Checkpoint missing model_state_dict: {checkpoint}"
        )

    model.load_state_dict(
        ckpt["model_state_dict"],
        strict=True,
    )
    model.eval()

    # Checkpoint provenance.
    ckpt_config = ckpt.get("config", {})
    ckpt_protocol = ckpt_config.get("protocol")
    ckpt_split_seed = ckpt_config.get("split_seed")
    ckpt_model_seed = ckpt_config.get("model_seed")

    if ckpt_protocol is not None and ckpt_protocol != args.protocol:
        raise AssertionError(
            f"Checkpoint protocol={ckpt_protocol}, requested={args.protocol}"
        )
    if ckpt_split_seed is not None and int(ckpt_split_seed) != args.split_seed:
        raise AssertionError("Checkpoint split seed mismatch.")
    if ckpt_model_seed is not None and int(ckpt_model_seed) != args.model_seed:
        raise AssertionError("Checkpoint model seed mismatch.")

    # ------------------------------------------------------------------
    # Inference: no fit / no tuning
    # ------------------------------------------------------------------
    probs_parts = []

    with torch.no_grad():
        for start in range(0, len(X), args.batch_size):
            xb = torch.from_numpy(
                X[start:start + args.batch_size]
            ).to(device)

            logits = model(xb)
            p = torch.sigmoid(logits).squeeze(1)
            probs_parts.append(
                p.detach().cpu().numpy()
            )

    local_probs = np.concatenate(probs_parts).astype(float)

    local_metrics_all, local_pred = compute_metrics(
        y,
        local_probs,
        THRESHOLD,
    )

    pred_all = meta.copy()
    pred_all["local_d2deep_probability"] = local_probs
    pred_all["local_d2deep_prediction"] = local_pred
    pred_all["local_d2deep_correct"] = (local_pred == y).astype(int)

    pred_all.to_csv(
        outdir / "predictions_all594.csv",
        index=False,
    )

    with open(
        outdir / "metrics_local_all594.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(local_metrics_all, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Same-row official comparison
    # ------------------------------------------------------------------
    if "official_D2D_prediction" not in pred_all.columns:
        raise ValueError(
            "Metadata does not contain official_D2D_prediction."
        )

    official_probs = pd.to_numeric(
        pred_all["official_D2D_prediction"],
        errors="coerce",
    ).to_numpy(float)

    official_label = pd.to_numeric(
        pred_all.get("official_clinvar_label", np.nan),
        errors="coerce",
    ).to_numpy(float)

    official_match = pred_all.get(
        "official_combined_match",
        pd.Series(False, index=pred_all.index),
    )

    if official_match.dtype != bool:
        official_match = (
            official_match.astype(str).str.strip().str.lower()
            .isin(["true", "1", "yes"])
        )

    matched_mask = (
        official_match.to_numpy(bool)
        & np.isfinite(official_probs)
        & np.isfinite(official_label)
    )

    matched = pred_all.loc[matched_mask].copy()
    y_m = y[matched_mask]
    local_p_m = local_probs[matched_mask]
    off_p_m = official_probs[matched_mask]

    # Strong label identity check.
    off_y_m = official_label[matched_mask].astype(int)
    if not np.array_equal(y_m, off_y_m):
        raise AssertionError(
            "Our binary labels do not match official ClinVar labels "
            "on the official matched subset."
        )

    local_metrics_582, local_pred_582 = compute_metrics(
        y_m, local_p_m, THRESHOLD
    )
    official_metrics_582, official_pred_582 = compute_metrics(
        y_m, off_p_m, THRESHOLD
    )

    correlations = safe_corr(local_p_m, off_p_m)

    prob_diff = local_p_m - off_p_m
    agreement = {
        **correlations,
        "probability_mae": float(np.mean(np.abs(prob_diff))),
        "probability_rmse": float(np.sqrt(np.mean(prob_diff ** 2))),
        "probability_mean_signed_difference_local_minus_official": float(
            np.mean(prob_diff)
        ),
        "classification_agreement_n": int(
            (local_pred_582 == official_pred_582).sum()
        ),
        "classification_agreement_fraction": float(
            (local_pred_582 == official_pred_582).mean()
        ),
        "both_correct_n": int(
            ((local_pred_582 == y_m) & (official_pred_582 == y_m)).sum()
        ),
        "local_only_correct_n": int(
            ((local_pred_582 == y_m) & (official_pred_582 != y_m)).sum()
        ),
        "official_only_correct_n": int(
            ((local_pred_582 != y_m) & (official_pred_582 == y_m)).sum()
        ),
        "both_wrong_n": int(
            ((local_pred_582 != y_m) & (official_pred_582 != y_m)).sum()
        ),
    }

    matched["local_d2deep_probability"] = local_p_m
    matched["local_d2deep_prediction"] = local_pred_582
    matched["official_d2deep_probability"] = off_p_m
    matched["official_d2deep_prediction_binary"] = official_pred_582
    matched["local_minus_official_probability"] = prob_diff
    matched["local_official_prediction_agree"] = (
        local_pred_582 == official_pred_582
    ).astype(int)

    matched.to_csv(
        outdir / "predictions_official_matched582.csv",
        index=False,
    )

    comparison = {
        "checkpoint": str(checkpoint),
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "checkpoint_protocol": args.protocol,
        "split_seed": int(args.split_seed),
        "model_seed": int(args.model_seed),
        "threshold": THRESHOLD,
        "local_all594": local_metrics_all,
        "same_official_matched_subset_n": int(matched_mask.sum()),
        "local_on_same582": local_metrics_582,
        "official_d2deep_on_same582": official_metrics_582,
        "local_vs_official": agreement,
        "external_data_policy": {
            "checkpoint_frozen": True,
            "external_finetuning": False,
            "external_threshold_tuning": False,
            "external_calibration": False,
        },
    }

    with open(
        outdir / "metrics_local_vs_official_same582.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Gene-wise descriptive metrics
    # ------------------------------------------------------------------
    gene_rows = []

    for gene, g in pred_all.groupby("source_gene", sort=False):
        idx = g.index.to_numpy()
        gm, _ = compute_metrics(
            y[idx],
            local_probs[idx],
            THRESHOLD,
        )

        row = {
            "gene": gene,
            "method": "Local reproduced D2Deep",
            **gm,
        }
        gene_rows.append(row)

        gmask = matched_mask[idx]
        if gmask.any():
            yy = y[idx][gmask]
            pp = official_probs[idx][gmask]
            om, _ = compute_metrics(yy, pp, THRESHOLD)
            gene_rows.append(
                {
                    "gene": gene,
                    "method": "Official D2Deep",
                    **om,
                }
            )

    per_gene = pd.DataFrame(gene_rows)
    per_gene.to_csv(
        outdir / "per_gene_metrics.csv",
        index=False,
    )

    with open(
        outdir / "comparison_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            {
                "tag": tag,
                "all_external_rows": int(len(pred_all)),
                "official_matched_rows": int(matched_mask.sum()),
                "checkpoint_epoch": int(ckpt.get("epoch", -1)),
                "local_all594": local_metrics_all,
                "local_same582": local_metrics_582,
                "official_same582": official_metrics_582,
                "agreement": agreement,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # ------------------------------------------------------------------
    # Console
    # ------------------------------------------------------------------
    print("=" * 116)
    print("STEP 22d — FIVE-GENE EXTERNAL: REPRODUCED D2DEEP vs OFFICIAL D2DEEP")
    print("=" * 116)
    print(f"Protocol/checkpoint:                   {tag}")
    print(f"Checkpoint best epoch:                {int(ckpt.get('epoch', -1))}")
    print(f"Device:                               {device}")
    print(f"External rows (local model):          {len(pred_all)}")
    print(f"Official matched rows:                {int(matched_mask.sum())}")
    print("-" * 116)

    print("LOCAL REPRODUCED D2DEEP — ALL 594")
    for k in [
        "roc_auc", "pr_auc", "accuracy", "balanced_accuracy",
        "f1", "precision", "recall_sensitivity",
        "specificity", "mcc",
    ]:
        print(f"{k:34s}: {local_metrics_all[k]}")
    print(
        "TN/FP/FN/TP                         : "
        f"{local_metrics_all['tn']}/"
        f"{local_metrics_all['fp']}/"
        f"{local_metrics_all['fn']}/"
        f"{local_metrics_all['tp']}"
    )

    print("-" * 116)
    print("SAME 582 OFFICIAL-MATCHED MUTATIONS")
    print(f"{'Metric':28s} {'Local reproduced':>18s} {'Official D2Deep':>18s}")
    for k in [
        "roc_auc", "pr_auc", "accuracy", "balanced_accuracy",
        "f1", "precision", "recall_sensitivity",
        "specificity", "mcc",
    ]:
        lv = local_metrics_582[k]
        ov = official_metrics_582[k]
        print(
            f"{k:28s} "
            f"{str(round(lv, 6) if lv is not None else None):>18s} "
            f"{str(round(ov, 6) if ov is not None else None):>18s}"
        )

    print("-" * 116)
    print("LOCAL vs OFFICIAL PROBABILITY / PREDICTION AGREEMENT")
    for k, v in agreement.items():
        print(f"{k:58s}: {v}")

    print("-" * 116)
    print("IMPORTANT INTERPRETATION")
    print("This is an external evaluation of a frozen development checkpoint.")
    print("Do not tune the threshold or retrain based on these five-gene results.")
    print("If local-vs-official agreement is reasonable, the next step is to")
    print("generate the same 15D PhysChem inputs and test frozen D2Deep+PhysChem.")
    print("-" * 116)
    print(f"Outputs: {outdir}")
    print("=" * 116)


if __name__ == "__main__":
    main()
