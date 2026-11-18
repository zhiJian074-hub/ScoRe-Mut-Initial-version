#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 09: Train the Original D2Deep classifier on the official 2200-D features.

Default protocol
----------------
row_stratified (90/10), generated in Step 08.

Other available protocols
-------------------------
mutation_grouped
canonical_grouped

Inputs
------
data/features/d2deep/d2deep_official_2200.npz
data/processed/splits/d2deep_split_indices_seed42.npz

Outputs
-------
outputs/baseline_d2deep/<protocol>_seed42/
├── best_model.pt
├── last_model.pt
├── history.csv
├── validation_predictions.csv
├── metrics.json
└── config.json

Architecture follows the official D2Deep implementation:
2200 -> 4096 -> 2048 -> 1
with BatchNorm, Dropout(0.3), ReLU and BCEWithLogitsLoss.

Training defaults follow the published/official settings:
- batch size: 64
- max epochs: 200
- AdamW
- learning rate: 3e-5
- linear warmup: 1000 steps
- Xavier-normal initialization

Important:
- The official notebook trains for the full epoch budget and the paper describes
  early-stopping-based model selection. Here we run up to 200 epochs and save
  the checkpoint with the lowest validation loss as `best_model.pt`.
- No labels or duplicate rows are removed.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, Tuple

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
from torch.utils.data import DataLoader, TensorDataset


INPUT_DIM = 2200
HIDDEN1 = 4096
HIDDEN2 = 2048
DROPOUT = 0.3
BATCH_SIZE = 64
MAX_EPOCHS = 200
LEARNING_RATE = 3e-5
WARMUP_STEPS = 1000
SEED = 42


class D2DeepClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden1: int = HIDDEN1,
        hidden2: int = HIDDEN2,
        dropout: float = DROPOUT,
    ):
        super().__init__()

        self.layer_1 = nn.Linear(input_dim, hidden1)
        self.batchnorm1 = nn.BatchNorm1d(hidden1)

        self.layer_2 = nn.Linear(hidden1, hidden2)
        self.batchnorm2 = nn.BatchNorm1d(hidden2)

        self.layer_3 = nn.Linear(hidden2, 1)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.layer_1(x)
        x = self.batchnorm1(x)
        x = self.dropout(x)
        x = self.relu(x)

        x = self.layer_2(x)
        x = self.batchnorm2(x)
        x = self.relu(x)
        x = self.dropout(x)

        return self.layer_3(x)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Reproducibility first.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def init_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_normal_(module.weight)


def build_optimizer(model, lr: float):
    """
    Mirrors the parameter grouping in the official D2Deep notebook.
    """
    no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]

    named_params = list(model.named_parameters())

    optimizer_parameters = [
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

    return torch.optim.AdamW(
        optimizer_parameters,
        lr=lr,
    )


def build_linear_warmup_scheduler(
    optimizer,
    warmup_steps: int,
    total_steps: int,
):
    """
    Equivalent linear warmup + linear decay schedule.
    """

    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(
                max(1, warmup_steps)
            )

        return max(
            0.0,
            float(total_steps - current_step)
            / float(max(1, total_steps - warmup_steps)),
        )

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda,
    )


def get_protocol_indices(split_npz, protocol: str):
    prefix_map = {
        "row_stratified": "row",
        "mutation_grouped": "mutation",
        "canonical_grouped": "canonical",
    }

    prefix = prefix_map[protocol]

    return (
        split_npz[f"{prefix}_train_idx"].astype(np.int64),
        split_npz[f"{prefix}_val_idx"].astype(np.int64),
    )


def evaluate(
    model,
    loader,
    criterion,
    device,
):
    model.eval()

    total_loss = 0.0
    total_n = 0

    labels = []
    probs = []
    row_indices = []

    with torch.no_grad():
        for x, y, idx in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(x)
            loss = criterion(logits, y.view(-1, 1))

            batch_n = y.size(0)
            total_loss += loss.item() * batch_n
            total_n += batch_n

            p = torch.sigmoid(logits).squeeze(1)

            labels.extend(y.cpu().numpy().tolist())
            probs.extend(p.cpu().numpy().tolist())
            row_indices.extend(idx.cpu().numpy().tolist())

    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=float)
    pred = (probs >= 0.5).astype(int)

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
    }

    return metrics, labels, probs, pred, row_indices


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help=(
            "Project root; default assumes "
            "scripts/09_train_original_d2deep.py"
        ),
    )
    ap.add_argument(
        "--protocol",
        choices=[
            "row_stratified",
            "mutation_grouped",
            "canonical_grouped",
        ],
        default="row_stratified",
    )
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument(
        "--warmup-steps",
        type=int,
        default=WARMUP_STEPS,
    )
    ap.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    args = ap.parse_args()

    root = args.project_root.resolve()
    protocol = args.protocol
    seed = int(args.seed)

    feature_npz = (
        root / "data/features/d2deep/d2deep_official_2200.npz"
    )
    split_npz_path = (
        root
        / "data/processed/splits"
        / f"d2deep_split_indices_seed{seed}.npz"
    )

    if not feature_npz.exists():
        raise FileNotFoundError(feature_npz)

    if not split_npz_path.exists():
        raise FileNotFoundError(split_npz_path)

    output_dir = (
        root
        / "outputs"
        / "baseline_d2deep"
        / f"{protocol}_seed{seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # ------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------
    data = np.load(feature_npz)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    row_ids = data["row_ids"].astype(np.int64)

    split_npz = np.load(split_npz_path)
    train_idx, val_idx = get_protocol_indices(
        split_npz,
        protocol,
    )

    if X.shape != (6608, 2200):
        raise ValueError(
            f"Expected X=(6608,2200), got {X.shape}"
        )

    if len(train_idx) + len(val_idx) != len(X):
        raise AssertionError("Split rows do not sum to 6608.")

    if len(set(train_idx) & set(val_idx)) != 0:
        raise AssertionError("Train/validation overlap detected.")

    X_train = torch.from_numpy(X[train_idx])
    y_train = torch.from_numpy(y[train_idx]).float()

    X_val = torch.from_numpy(X[val_idx])
    y_val = torch.from_numpy(y[val_idx]).float()

    train_local_idx = torch.from_numpy(train_idx)
    val_local_idx = torch.from_numpy(val_idx)

    train_dataset = TensorDataset(
        X_train,
        y_train,
        train_local_idx,
    )
    val_dataset = TensorDataset(
        X_val,
        y_val,
        val_local_idx,
    )

    # Official notebook does not explicitly shuffle the DataLoader.
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    # For validation we keep every row.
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
    model = D2DeepClassifier().to(device)
    model.apply(init_weights)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = build_optimizer(
        model,
        lr=args.lr,
    )

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs

    scheduler = build_linear_warmup_scheduler(
        optimizer,
        warmup_steps=args.warmup_steps,
        total_steps=total_steps,
    )

    config = {
        "protocol": protocol,
        "seed": seed,
        "device": str(device),
        "input_dim": INPUT_DIM,
        "hidden1": HIDDEN1,
        "hidden2": HIDDEN2,
        "dropout": DROPOUT,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "warmup_steps": args.warmup_steps,
        "optimizer": "AdamW",
        "loss": "BCEWithLogitsLoss",
        "weight_decay_group_1": 0.001,
        "weight_decay_group_2": 0.02,
        "train_rows": int(len(train_idx)),
        "val_rows": int(len(val_idx)),
        "steps_per_epoch": int(steps_per_epoch),
        "total_training_steps": int(total_steps),
        "train_loader_shuffle": False,
        "train_loader_drop_last": True,
        "validation_drop_last": False,
        "selection_rule": "minimum validation loss",
    }

    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print("=" * 84)
    print("STEP 09 - ORIGINAL D2DEEP BASELINE TRAINING")
    print("=" * 84)
    print(f"Protocol:                     {protocol}")
    print(f"Device:                       {device}")
    print(f"Train rows:                   {len(train_idx)}")
    print(f"Validation rows:              {len(val_idx)}")
    print(f"Input shape:                  {X.shape}")
    print(f"Model:                        2200 -> 4096 -> 2048 -> 1")
    print(f"Batch size:                   {args.batch_size}")
    print(f"Max epochs:                   {args.epochs}")
    print(f"Learning rate:                {args.lr}")
    print(f"Warmup steps:                 {args.warmup_steps}")
    print()

    # ------------------------------------------------------------
    # Train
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

        for xb, yb, _ in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(xb)
            loss = criterion(
                logits,
                yb.view(-1, 1),
            )

            loss.backward()
            optimizer.step()
            scheduler.step()

            batch_n = yb.size(0)
            train_loss_sum += loss.item() * batch_n
            train_n += batch_n

            probs = torch.sigmoid(logits).squeeze(1)

            train_labels.extend(
                yb.detach().cpu().numpy().tolist()
            )
            train_probs.extend(
                probs.detach().cpu().numpy().tolist()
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

        train_loss = train_loss_sum / max(
            1,
            train_n,
        )
        train_acc = accuracy_score(
            train_labels,
            train_pred,
        )

        val_metrics, _, _, _, _ = evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        current_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_accuracy": float(train_acc),
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_f1": val_metrics["f1"],
            "val_mcc": val_metrics["mcc"],
            "learning_rate": float(current_lr),
        }

        history.append(row)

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
            f"MCC {val_metrics['mcc']:.4f}"
        )

    history_df = pd.DataFrame(history)
    history_df.to_csv(
        output_dir / "history.csv",
        index=False,
    )

    # ------------------------------------------------------------
    # Reload best validation checkpoint
    # ------------------------------------------------------------
    checkpoint = torch.load(
        output_dir / "best_model.pt",
        map_location=device,
    )
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    final_metrics, labels, probs, pred, val_global_idx = evaluate(
        model,
        val_loader,
        criterion,
        device,
    )

    final_metrics["best_epoch"] = int(best_epoch)
    final_metrics["protocol"] = protocol
    final_metrics["seed"] = seed
    final_metrics["train_rows"] = int(
        len(train_idx)
    )
    final_metrics["val_rows"] = int(
        len(val_idx)
    )

    (output_dir / "metrics.json").write_text(
        json.dumps(
            final_metrics,
            indent=2,
        ),
        encoding="utf-8",
    )

    pred_df = pd.DataFrame(
        {
            "training_row_index": val_global_idx,
            "d2deep_row_id": row_ids[
                np.asarray(val_global_idx, dtype=int)
            ],
            "label": labels,
            "probability": probs,
            "prediction": pred,
        }
    )
    pred_df.to_csv(
        output_dir / "validation_predictions.csv",
        index=False,
    )

    print()
    print("=" * 84)
    print("BEST VALIDATION RESULT")
    print("=" * 84)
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
    print()
    print("[OUTPUT]")
    print(output_dir / "best_model.pt")
    print(output_dir / "history.csv")
    print(output_dir / "validation_predictions.csv")
    print(output_dir / "metrics.json")
    print()
    print(
        "Next: verify this baseline first. "
        "Only then add physicochemical or ProteoCast features."
    )


if __name__ == "__main__":
    main()
