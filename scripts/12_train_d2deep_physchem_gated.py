#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 12: D2Deep + PhysChem Gated Residual Fusion

Purpose
-------
Test whether mutation-level physicochemical context can adaptively modulate
the global D2Deep epistatic representation.

Architecture
------------
D2Deep branch:
    2200 -> 4096 = h_epi

PhysChem branch:
    15 -> 128 = h_phys

Context modulation:
    gate  = sigmoid(W_g h_phys)       -> 4096
    delta = W_d h_phys                -> 4096
    h_fused = h_epi + alpha * gate * delta

Then keep the original D2Deep classifier tail:
    h_fused -> 2048 -> 1

The learnable scalar alpha is initialized to 0.1 so training begins close to
the original D2Deep pathway instead of immediately replacing it.

Controls preserved from Step 09/10/11
-------------------------------------
- Same 6608 official D2Deep rows
- Same Step 08 split indices
- Same labels, including duplicates/conflicting labels
- Same AdamW / BCEWithLogitsLoss
- lr=3e-5
- batch size=64
- max epochs=200
- warmup=1000
- best checkpoint = minimum validation loss
- D2Deep 2200D block is NOT rescaled
- PhysChem StandardScaler is fit on training rows only
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


D2DEEP_DIM = 2200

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
        [
            f"WT_{p}",
            f"MUT_{p}",
            f"DELTA_{p}",
        ]
    )

PHYS_DIM = len(PHYS_COLUMNS)  # 15

D2DEEP_HIDDEN = 4096
PHYS_HIDDEN = 128
FUSION_HIDDEN = 2048
DROPOUT = 0.3

DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS = 200
DEFAULT_LR = 3e-5
DEFAULT_WARMUP_STEPS = 1000


class GatedResidualD2DeepPhysChem(nn.Module):
    def __init__(self):
        super().__init__()

        # Original D2Deep first stage.
        self.d2deep_fc = nn.Linear(D2DEEP_DIM, D2DEEP_HIDDEN)
        self.d2deep_bn = nn.BatchNorm1d(D2DEEP_HIDDEN)

        # Physicochemical context encoder.
        self.phys_fc = nn.Linear(PHYS_DIM, PHYS_HIDDEN)
        self.phys_bn = nn.BatchNorm1d(PHYS_HIDDEN)

        # PhysChem-conditioned modulation of the global epistatic state.
        self.gate_fc = nn.Linear(PHYS_HIDDEN, D2DEEP_HIDDEN)
        self.delta_fc = nn.Linear(PHYS_HIDDEN, D2DEEP_HIDDEN)

        # Learnable global strength of the residual context correction.
        self.alpha = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

        # Original D2Deep classifier tail.
        self.fusion_fc = nn.Linear(D2DEEP_HIDDEN, FUSION_HIDDEN)
        self.fusion_bn = nn.BatchNorm1d(FUSION_HIDDEN)
        self.output_fc = nn.Linear(FUSION_HIDDEN, 1)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x_d2deep, x_phys, return_gate=False):
        # Global epistatic representation.
        h_epi = self.d2deep_fc(x_d2deep)
        h_epi = self.d2deep_bn(h_epi)
        h_epi = self.dropout(h_epi)
        h_epi = self.relu(h_epi)

        # Mutation-specific physicochemical context.
        h_phys = self.phys_fc(x_phys)
        h_phys = self.phys_bn(h_phys)
        h_phys = self.relu(h_phys)
        h_phys = self.dropout(h_phys)

        # Adaptive context gate.
        gate = torch.sigmoid(self.gate_fc(h_phys))
        delta = self.delta_fc(h_phys)

        # Residual modulation: preserve global D2Deep as the backbone.
        h_fused = h_epi + self.alpha * gate * delta

        h = self.fusion_fc(h_fused)
        h = self.fusion_bn(h)
        h = self.relu(h)
        h = self.dropout(h)

        logits = self.output_fc(h)

        if return_gate:
            return logits, gate

        return logits


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def init_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def build_optimizer(model, lr: float):
    no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
    named_params = list(model.named_parameters())

    groups = [
        {
            "params": [
                p
                for n, p in named_params
                if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.001,
        },
        {
            "params": [
                p
                for n, p in named_params
                if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.02,
        },
    ]

    return torch.optim.AdamW(groups, lr=lr)


def build_scheduler(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step: int):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))

        return max(
            0.0,
            float(total_steps - step)
            / float(max(1, total_steps - warmup_steps)),
        )

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda,
    )


def get_protocol_indices(split_npz, protocol: str):
    prefix = {
        "row_stratified": "row",
        "mutation_grouped": "mutation",
        "canonical_grouped": "canonical",
    }[protocol]

    return (
        split_npz[f"{prefix}_train_idx"].astype(np.int64),
        split_npz[f"{prefix}_val_idx"].astype(np.int64),
    )


def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_n = 0

    labels = []
    probs = []
    indices = []
    gate_means = []

    with torch.no_grad():
        for x_d2d, x_phys, y, idx in loader:
            x_d2d = x_d2d.to(device, non_blocking=True)
            x_phys = x_phys.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits, gate = model(
                x_d2d,
                x_phys,
                return_gate=True,
            )

            loss = criterion(
                logits,
                y.view(-1, 1),
            )

            n = y.size(0)
            total_loss += loss.item() * n
            total_n += n

            p = torch.sigmoid(logits).squeeze(1)

            labels.extend(y.cpu().numpy().tolist())
            probs.extend(p.cpu().numpy().tolist())
            indices.extend(idx.cpu().numpy().tolist())

            # One interpretable scalar per sample for QC/reporting.
            gate_means.extend(
                gate.mean(dim=1).cpu().numpy().tolist()
            )

    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=float)
    pred = (probs >= 0.5).astype(int)
    indices = np.asarray(indices, dtype=int)
    gate_means = np.asarray(gate_means, dtype=float)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        pred,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "loss": float(total_loss / max(1, total_n)),
        "accuracy": float(accuracy_score(labels, pred)),
        "roc_auc": float(roc_auc_score(labels, probs)),
        "pr_auc": float(average_precision_score(labels, probs)),
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "precision": float(
            precision_score(labels, pred, zero_division=0)
        ),
        "recall": float(
            recall_score(labels, pred, zero_division=0)
        ),
        "mcc": float(matthews_corrcoef(labels, pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "gate_mean": float(gate_means.mean()),
        "gate_std": float(gate_means.std()),
    }

    return metrics, labels, probs, pred, indices, gate_means


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help=(
            "Project root; default assumes "
            "scripts/12_train_d2deep_physchem_gated.py"
        ),
    )
    parser.add_argument(
        "--protocol",
        choices=[
            "row_stratified",
            "mutation_grouped",
            "canonical_grouped",
        ],
        default="row_stratified",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LR,
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=DEFAULT_WARMUP_STEPS,
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    root = args.project_root.resolve()

    feature_npz_path = (
        root / "data/features/d2deep/d2deep_official_2200.npz"
    )
    training_pool_csv = (
        root / "data/processed/training/d2deep_training_pool_2200.csv"
    )
    split_npz_path = (
        root
        / "data/processed/splits"
        / f"d2deep_split_indices_seed{args.seed}.npz"
    )

    for path in [
        feature_npz_path,
        training_pool_csv,
        split_npz_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    output_dir = (
        root
        / "outputs"
        / "d2deep_physchem_gated"
        / f"{args.protocol}_seed{args.seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # ------------------------------------------------------------
    # Load official D2Deep features
    # ------------------------------------------------------------
    d2d = np.load(feature_npz_path)

    X_d2deep = d2d["X"].astype(np.float32)
    y = d2d["y"].astype(np.int64)
    row_ids = d2d["row_ids"].astype(np.int64)

    if X_d2deep.shape != (6608, D2DEEP_DIM):
        raise ValueError(
            f"Expected D2Deep matrix (6608,{D2DEEP_DIM}), "
            f"got {X_d2deep.shape}"
        )

    # ------------------------------------------------------------
    # Load aligned PhysChem block
    # ------------------------------------------------------------
    pool = pd.read_csv(
        training_pool_csv
    ).reset_index(drop=True)

    if len(pool) != 6608:
        raise ValueError(
            f"Expected 6608 training rows, got {len(pool)}"
        )

    missing_cols = [
        c
        for c in PHYS_COLUMNS
        if c not in pool.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing physicochemical columns: {missing_cols}"
        )

    pool_ids = pd.to_numeric(
        pool["d2deep_row_id"],
        errors="raise",
    ).to_numpy(dtype=np.int64)

    pool_y = pd.to_numeric(
        pool["label"],
        errors="raise",
    ).to_numpy(dtype=np.int64)

    if not np.array_equal(pool_ids, row_ids):
        raise AssertionError(
            "d2deep_row_id alignment mismatch."
        )

    if not np.array_equal(pool_y, y):
        raise AssertionError(
            "label alignment mismatch."
        )

    X_phys_raw = (
        pool[PHYS_COLUMNS]
        .apply(pd.to_numeric, errors="raise")
        .to_numpy(dtype=np.float32)
    )

    if not np.isfinite(X_phys_raw).all():
        raise ValueError(
            "PhysChem contains NaN/Inf."
        )

    # ------------------------------------------------------------
    # Exact same Step 08 split
    # ------------------------------------------------------------
    split_npz = np.load(split_npz_path)
    train_idx, val_idx = get_protocol_indices(
        split_npz,
        args.protocol,
    )

    if len(set(train_idx) & set(val_idx)) != 0:
        raise AssertionError(
            "Train/validation overlap detected."
        )

    if len(train_idx) + len(val_idx) != 6608:
        raise AssertionError(
            "Split does not cover all 6608 rows."
        )

    # ------------------------------------------------------------
    # Train-only scaling for PhysChem
    # ------------------------------------------------------------
    scaler = StandardScaler()
    scaler.fit(X_phys_raw[train_idx])

    X_phys = scaler.transform(
        X_phys_raw
    ).astype(np.float32)

    scaler_info = {
        "protocol": args.protocol,
        "seed": args.seed,
        "fit_rows": int(len(train_idx)),
        "columns": PHYS_COLUMNS,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "var": scaler.var_.tolist(),
    }

    (output_dir / "physicochemical_scaler.json").write_text(
        json.dumps(
            scaler_info,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------
    train_dataset = TensorDataset(
        torch.from_numpy(X_d2deep[train_idx]),
        torch.from_numpy(X_phys[train_idx]),
        torch.from_numpy(y[train_idx]).float(),
        torch.from_numpy(train_idx),
    )

    val_dataset = TensorDataset(
        torch.from_numpy(X_d2deep[val_idx]),
        torch.from_numpy(X_phys[val_idx]),
        torch.from_numpy(y[val_idx]).float(),
        torch.from_numpy(val_idx),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    # ------------------------------------------------------------
    # Model
    # ------------------------------------------------------------
    model = GatedResidualD2DeepPhysChem().to(device)
    model.apply(init_weights)

    # Re-assert the intended initial residual strength after init.
    with torch.no_grad():
        model.alpha.fill_(0.1)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = build_optimizer(
        model,
        args.lr,
    )

    total_steps = len(train_loader) * args.epochs

    scheduler = build_scheduler(
        optimizer,
        args.warmup_steps,
        total_steps,
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    config = {
        "experiment": "D2Deep + PhysChem Gated Residual Fusion",
        "protocol": args.protocol,
        "seed": args.seed,
        "device": str(device),
        "architecture": {
            "d2deep_branch": "2200 -> 4096",
            "physchem_branch": "15 -> 128",
            "gate": "128 -> 4096 -> sigmoid",
            "delta": "128 -> 4096",
            "fusion": "h_epi + alpha * gate * delta",
            "classifier_tail": "4096 -> 2048 -> 1",
            "alpha_initial": 0.1,
            "dropout": DROPOUT,
            "trainable_parameters": int(trainable_params),
        },
        "physchem_columns": PHYS_COLUMNS,
        "physchem_scaling": (
            "StandardScaler fitted on training split only"
        ),
        "d2deep_scaling": "unchanged official D2Deep values",
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "warmup_steps": args.warmup_steps,
        "optimizer": "AdamW",
        "loss": "BCEWithLogitsLoss",
        "selection_rule": "minimum validation loss",
        "train_rows": int(len(train_idx)),
        "val_rows": int(len(val_idx)),
    }

    (output_dir / "config.json").write_text(
        json.dumps(
            config,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("=" * 92)
    print("STEP 12 - D2DEEP + PHYSCHEM GATED RESIDUAL FUSION")
    print("=" * 92)
    print(f"Protocol:                     {args.protocol}")
    print(f"Device:                       {device}")
    print(f"Train / Val rows:             {len(train_idx)} / {len(val_idx)}")
    print()
    print("[Architecture]")
    print("D2Deep branch:                2200 -> 4096")
    print("PhysChem branch:              15 -> 128")
    print("Gate:                         128 -> 4096 -> sigmoid")
    print("Residual modulation:          h_epi + alpha * gate * delta")
    print("Classifier tail:              4096 -> 2048 -> 1")
    print(f"Initial alpha:                {model.alpha.item():.4f}")
    print(f"Trainable parameters:         {trainable_params:,}")
    print()
    print("PhysChem normalization:       train-only StandardScaler")
    print("D2Deep normalization:         unchanged")
    print()

    # ------------------------------------------------------------
    # Training
    # ------------------------------------------------------------
    history = []
    best_val_loss = float("inf")
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        model.train()

        train_loss_sum = 0.0
        train_n = 0
        train_labels = []
        train_probs = []

        for x_d2d, x_phys, yb, _ in train_loader:
            x_d2d = x_d2d.to(device, non_blocking=True)
            x_phys = x_phys.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(
                x_d2d,
                x_phys,
            )

            loss = criterion(
                logits,
                yb.view(-1, 1),
            )

            loss.backward()
            optimizer.step()
            scheduler.step()

            n = yb.size(0)
            train_loss_sum += loss.item() * n
            train_n += n

            p = torch.sigmoid(logits).squeeze(1)

            train_labels.extend(
                yb.detach().cpu().numpy().tolist()
            )
            train_probs.extend(
                p.detach().cpu().numpy().tolist()
            )

        train_labels = np.asarray(
            train_labels,
            dtype=int,
        )
        train_probs = np.asarray(
            train_probs,
            dtype=float,
        )
        train_pred = (
            train_probs >= 0.5
        ).astype(int)

        train_loss = (
            train_loss_sum / max(1, train_n)
        )
        train_accuracy = accuracy_score(
            train_labels,
            train_pred,
        )

        val_metrics, _, _, _, _, _ = evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "train_accuracy": float(train_accuracy),
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_roc_auc": val_metrics["roc_auc"],
                "val_pr_auc": val_metrics["pr_auc"],
                "val_f1": val_metrics["f1"],
                "val_mcc": val_metrics["mcc"],
                "gate_mean": val_metrics["gate_mean"],
                "gate_std": val_metrics["gate_std"],
                "alpha": float(model.alpha.detach().cpu().item()),
                "learning_rate": float(
                    optimizer.param_groups[0]["lr"]
                ),
            }
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "config": config,
                },
                output_dir / "best_model.pt",
            )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "config": config,
            },
            output_dir / "last_model.pt",
        )

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train loss {train_loss:.5f} | "
            f"val loss {val_metrics['loss']:.5f} | "
            f"AUC {val_metrics['roc_auc']:.4f} | "
            f"PR-AUC {val_metrics['pr_auc']:.4f} | "
            f"F1 {val_metrics['f1']:.4f} | "
            f"MCC {val_metrics['mcc']:.4f} | "
            f"alpha {model.alpha.detach().cpu().item():.4f}"
        )

    pd.DataFrame(history).to_csv(
        output_dir / "history.csv",
        index=False,
    )

    # ------------------------------------------------------------
    # Best checkpoint
    # ------------------------------------------------------------
    checkpoint = torch.load(
        output_dir / "best_model.pt",
        map_location=device,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    (
        final_metrics,
        labels,
        probs,
        pred,
        indices,
        gate_means,
    ) = evaluate(
        model,
        val_loader,
        criterion,
        device,
    )

    final_metrics.update(
        {
            "best_epoch": int(best_epoch),
            "experiment": (
                "D2Deep + PhysChem Gated Residual Fusion"
            ),
            "protocol": args.protocol,
            "seed": args.seed,
            "alpha": float(
                model.alpha.detach().cpu().item()
            ),
            "trainable_parameters": int(
                trainable_params
            ),
        }
    )

    (output_dir / "metrics.json").write_text(
        json.dumps(
            final_metrics,
            indent=2,
        ),
        encoding="utf-8",
    )

    pd.DataFrame(
        {
            "training_row_index": indices,
            "d2deep_row_id": row_ids[indices],
            "label": labels,
            "probability": probs,
            "prediction": pred,
            "gate_mean": gate_means,
        }
    ).to_csv(
        output_dir / "validation_predictions.csv",
        index=False,
    )

    print()
    print("=" * 92)
    print("BEST VALIDATION RESULT")
    print("=" * 92)
    print(f"Best epoch:                    {best_epoch}")
    print(f"Validation loss:               {final_metrics['loss']:.6f}")
    print(f"Accuracy:                      {final_metrics['accuracy']:.4f}")
    print(f"ROC-AUC:                       {final_metrics['roc_auc']:.4f}")
    print(f"PR-AUC:                        {final_metrics['pr_auc']:.4f}")
    print(f"F1:                            {final_metrics['f1']:.4f}")
    print(f"Precision:                     {final_metrics['precision']:.4f}")
    print(f"Recall:                        {final_metrics['recall']:.4f}")
    print(f"MCC:                           {final_metrics['mcc']:.4f}")
    print(
        f"Confusion matrix TN/FP/FN/TP: "
        f"{final_metrics['tn']}/"
        f"{final_metrics['fp']}/"
        f"{final_metrics['fn']}/"
        f"{final_metrics['tp']}"
    )
    print(f"Gate mean ± std:               "
          f"{final_metrics['gate_mean']:.4f} ± "
          f"{final_metrics['gate_std']:.4f}")
    print(f"Learned alpha:                 {final_metrics['alpha']:.4f}")
    print()
    print("[OUTPUT]")
    print(output_dir / "best_model.pt")
    print(output_dir / "history.csv")
    print(output_dir / "validation_predictions.csv")
    print(output_dir / "metrics.json")
    print(output_dir / "physicochemical_scaler.json")


if __name__ == "__main__":
    main()
