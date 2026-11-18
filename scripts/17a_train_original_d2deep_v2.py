#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 17A: Original D2Deep under Training Protocol V2

Changes vs Step 09:
1) split seed and model seed are separated;
2) training DataLoader uses deterministic shuffle=True controlled by model_seed;
3) warmup_steps default changes from 1000 to 100.

Everything else is intentionally kept the same.
"""

from __future__ import annotations
import argparse, json, random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    matthews_corrcoef, precision_score, recall_score, roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

INPUT_DIM = 2200
H1 = 4096
H2 = 2048
DROPOUT = 0.3

DEFAULT_SPLIT_SEED = 42
DEFAULT_MODEL_SEED = 42
DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS = 200
DEFAULT_LR = 3e-5
DEFAULT_WARMUP_STEPS = 100


class OriginalD2Deep(nn.Module):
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


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def build_optimizer(model, lr):
    no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
    named = list(model.named_parameters())
    return torch.optim.AdamW(
        [
            {
                "params": [
                    p for n, p in named
                    if not any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.001,
            },
            {
                "params": [
                    p for n, p in named
                    if any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.02,
            },
        ],
        lr=lr,
    )


def build_scheduler(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return max(
            0.0,
            float(total_steps - step)
            / float(max(1, total_steps - warmup_steps)),
        )
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def get_protocol_indices(split_npz, protocol):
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
    loss_sum, n_sum = 0.0, 0
    labels, probs, indices = [], [], []

    with torch.no_grad():
        for x, y, idx in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(x)
            loss = criterion(logits, y.view(-1, 1))

            n = y.size(0)
            loss_sum += loss.item() * n
            n_sum += n

            p = torch.sigmoid(logits).squeeze(1)
            labels.extend(y.cpu().numpy().tolist())
            probs.extend(p.cpu().numpy().tolist())
            indices.extend(idx.cpu().numpy().tolist())

    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=float)
    pred = (probs >= 0.5).astype(int)
    indices = np.asarray(indices, dtype=int)

    tn, fp, fn, tp = confusion_matrix(
        labels, pred, labels=[0, 1]
    ).ravel()

    metrics = {
        "loss": float(loss_sum / max(1, n_sum)),
        "accuracy": float(accuracy_score(labels, pred)),
        "roc_auc": float(roc_auc_score(labels, probs)),
        "pr_auc": float(average_precision_score(labels, probs)),
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return metrics, labels, probs, pred, indices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    ap.add_argument(
        "--protocol",
        choices=["row_stratified", "mutation_grouped", "canonical_grouped"],
        default="row_stratified",
    )
    ap.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    ap.add_argument("--model-seed", type=int, default=DEFAULT_MODEL_SEED)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    root = args.project_root.resolve()
    feature_path = root / "data/features/d2deep/d2deep_official_2200.npz"
    split_path = (
        root / "data/processed/splits"
        / f"d2deep_split_indices_seed{args.split_seed}.npz"
    )

    for p in [feature_path, split_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    out_dir = (
        root / "outputs/training_v2/original_d2deep"
        / f"{args.protocol}_split{args.split_seed}_model{args.model_seed}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_all(args.model_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = np.load(feature_path)
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int64)
    row_ids = d["row_ids"].astype(np.int64)

    if X.shape != (6608, INPUT_DIM):
        raise ValueError(f"Expected (6608,{INPUT_DIM}), got {X.shape}")

    split_npz = np.load(split_path)
    train_idx, val_idx = get_protocol_indices(split_npz, args.protocol)

    if len(set(train_idx) & set(val_idx)) != 0:
        raise AssertionError("Train/validation overlap detected.")
    if len(train_idx) + len(val_idx) != 6608:
        raise AssertionError("Split does not cover all 6608 rows.")

    train_ds = TensorDataset(
        torch.from_numpy(X[train_idx]),
        torch.from_numpy(y[train_idx]).float(),
        torch.from_numpy(train_idx),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X[val_idx]),
        torch.from_numpy(y[val_idx]).float(),
        torch.from_numpy(val_idx),
    )

    shuffle_generator = torch.Generator()
    shuffle_generator.manual_seed(args.model_seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        generator=shuffle_generator,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = OriginalD2Deep().to(device)
    model.apply(init_weights)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = build_optimizer(model, args.lr)

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    scheduler = build_scheduler(
        optimizer, args.warmup_steps, total_steps
    )

    warmup_epochs = args.warmup_steps / max(1, steps_per_epoch)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    config = {
        "experiment": "Original D2Deep - Training Protocol V2",
        "protocol": args.protocol,
        "split_seed": args.split_seed,
        "model_seed": args.model_seed,
        "architecture": "2200 -> 4096 -> 2048 -> 1",
        "dropout": DROPOUT,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "warmup_steps": args.warmup_steps,
        "steps_per_epoch": steps_per_epoch,
        "warmup_epochs_equivalent": warmup_epochs,
        "shuffle_train": True,
        "shuffle_seed": args.model_seed,
        "optimizer": "AdamW",
        "loss": "BCEWithLogitsLoss",
        "selection_rule": "minimum validation loss",
        "threshold": 0.5,
        "train_rows": int(len(train_idx)),
        "val_rows": int(len(val_idx)),
        "trainable_parameters": int(params),
        "v2_changes_only": [
            "split/model seed separation",
            "shuffle=True",
            "warmup_steps=100 default",
        ],
    }
    (out_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=" * 96)
    print("STEP 17A - ORIGINAL D2DEEP / TRAINING PROTOCOL V2")
    print("=" * 96)
    print(f"Protocol:                     {args.protocol}")
    print(f"Split seed:                   {args.split_seed}")
    print(f"Model seed:                   {args.model_seed}")
    print(f"Device:                       {device}")
    print(f"Train / Val rows:             {len(train_idx)} / {len(val_idx)}")
    print(f"Steps per epoch:              {steps_per_epoch}")
    print(f"Warmup steps:                 {args.warmup_steps}")
    print(f"Warmup ~= epochs:             {warmup_epochs:.2f}")
    print("Training shuffle:             True")
    print(f"Shuffle seed:                 {args.model_seed}")
    print()

    history = []
    best_val_loss = float("inf")
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum, train_n = 0.0, 0
        train_labels, train_probs = [], []

        for xb, yb, _ in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb.view(-1, 1))
            loss.backward()
            optimizer.step()
            scheduler.step()

            n = yb.size(0)
            train_loss_sum += loss.item() * n
            train_n += n

            p = torch.sigmoid(logits).squeeze(1)
            train_labels.extend(yb.detach().cpu().numpy().tolist())
            train_probs.extend(p.detach().cpu().numpy().tolist())

        train_labels = np.asarray(train_labels, dtype=int)
        train_probs = np.asarray(train_probs, dtype=float)
        train_pred = (train_probs >= 0.5).astype(int)

        train_loss = train_loss_sum / max(1, train_n)
        train_acc = accuracy_score(train_labels, train_pred)

        val_metrics, *_ = evaluate(
            model, val_loader, criterion, device
        )
        current_lr = float(optimizer.param_groups[0]["lr"])

        history.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_accuracy": float(train_acc),
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_f1": val_metrics["f1"],
            "val_mcc": val_metrics["mcc"],
            "learning_rate": current_lr,
        })

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "config": config,
            }, out_dir / "best_model.pt")

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_metrics": val_metrics,
            "config": config,
        }, out_dir / "last_model.pt")

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train loss {train_loss:.5f} | "
            f"val loss {val_metrics['loss']:.5f} | "
            f"AUC {val_metrics['roc_auc']:.4f} | "
            f"PR-AUC {val_metrics['pr_auc']:.4f} | "
            f"F1 {val_metrics['f1']:.4f} | "
            f"MCC {val_metrics['mcc']:.4f} | "
            f"lr {current_lr:.8f}"
        )

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    ckpt = torch.load(out_dir / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    fm, labels, probs, pred, indices = evaluate(
        model, val_loader, criterion, device
    )
    fm.update({
        "best_epoch": int(best_epoch),
        "experiment": "Original D2Deep - Training Protocol V2",
        "protocol": args.protocol,
        "split_seed": int(args.split_seed),
        "model_seed": int(args.model_seed),
        "warmup_steps": int(args.warmup_steps),
        "warmup_epochs_equivalent": float(warmup_epochs),
        "shuffle_train": True,
        "trainable_parameters": int(params),
    })

    (out_dir / "metrics.json").write_text(
        json.dumps(fm, indent=2), encoding="utf-8"
    )

    pd.DataFrame({
        "training_row_index": indices,
        "d2deep_row_id": row_ids[indices],
        "label": labels,
        "probability": probs,
        "prediction": pred,
    }).to_csv(
        out_dir / "validation_predictions.csv",
        index=False,
    )

    print()
    print("=" * 96)
    print("BEST VALIDATION RESULT")
    print("=" * 96)
    print(f"Best epoch:                    {best_epoch}")
    print(f"Validation loss:               {fm['loss']:.6f}")
    print(f"Accuracy:                      {fm['accuracy']:.4f}")
    print(f"ROC-AUC:                       {fm['roc_auc']:.4f}")
    print(f"PR-AUC:                        {fm['pr_auc']:.4f}")
    print(f"F1:                            {fm['f1']:.4f}")
    print(f"Precision:                     {fm['precision']:.4f}")
    print(f"Recall:                        {fm['recall']:.4f}")
    print(f"MCC:                           {fm['mcc']:.4f}")
    print(
        f"Confusion matrix TN/FP/FN/TP: "
        f"{fm['tn']}/{fm['fp']}/{fm['fn']}/{fm['tp']}"
    )
    print(f"Split seed:                    {args.split_seed}")
    print(f"Model seed:                    {args.model_seed}")
    print(f"Warmup steps:                  {args.warmup_steps}")
    print(f"Warmup ~= epochs:              {warmup_epochs:.2f}")
    print("Training shuffle:              True")
    print()
    print("[OUTPUT]")
    print(out_dir / "best_model.pt")
    print(out_dir / "history.csv")
    print(out_dir / "validation_predictions.csv")
    print(out_dir / "metrics.json")
    print(out_dir / "config.json")


if __name__ == "__main__":
    main()
