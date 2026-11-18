#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 11: D2Deep + PhysChem Two-Branch Fusion

Architecture:
    D2Deep 2200 -> 4096 ----\
                              -> concat(4224) -> 2048 -> 1
    PhysChem 15 -> 128 ------/

This isolates the effect of branch-specific encoding relative to Step 10's
simple direct concatenation. Training protocol, splits, optimizer, loss,
checkpoint rule, and train-only PhysChem normalization remain unchanged.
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
    PHYS_COLUMNS += [f"WT_{p}", f"MUT_{p}", f"DELTA_{p}"]

PHYS_DIM = 15
D2DEEP_HIDDEN = 4096
PHYS_HIDDEN = 128
FUSION_DIM = D2DEEP_HIDDEN + PHYS_HIDDEN
FUSION_HIDDEN = 2048
DROPOUT = 0.3
DEFAULT_SEED = 42


class TwoBranchModel(nn.Module):
    def __init__(self):
        super().__init__()

        # Preserve the original D2Deep first hidden stage.
        self.d2d_fc = nn.Linear(D2DEEP_DIM, D2DEEP_HIDDEN)
        self.d2d_bn = nn.BatchNorm1d(D2DEEP_HIDDEN)

        # Dedicated physicochemical encoder.
        self.phys_fc = nn.Linear(PHYS_DIM, PHYS_HIDDEN)
        self.phys_bn = nn.BatchNorm1d(PHYS_HIDDEN)

        # Intermediate fusion and prediction.
        self.fusion_fc = nn.Linear(FUSION_DIM, FUSION_HIDDEN)
        self.fusion_bn = nn.BatchNorm1d(FUSION_HIDDEN)
        self.out_fc = nn.Linear(FUSION_HIDDEN, 1)

        self.relu = nn.ReLU()
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x_d2d, x_phys):
        h_d2d = self.d2d_fc(x_d2d)
        h_d2d = self.d2d_bn(h_d2d)
        h_d2d = self.drop(h_d2d)
        h_d2d = self.relu(h_d2d)

        h_phys = self.phys_fc(x_phys)
        h_phys = self.phys_bn(h_phys)
        h_phys = self.relu(h_phys)
        h_phys = self.drop(h_phys)

        h = torch.cat([h_d2d, h_phys], dim=1)
        h = self.fusion_fc(h)
        h = self.fusion_bn(h)
        h = self.relu(h)
        h = self.drop(h)
        return self.out_fc(h)


def set_seed(seed):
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


def build_optimizer(model, lr):
    no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
    named = list(model.named_parameters())
    groups = [
        {
            "params": [p for n, p in named if not any(x in n for x in no_decay)],
            "weight_decay": 0.001,
        },
        {
            "params": [p for n, p in named if any(x in n for x in no_decay)],
            "weight_decay": 0.02,
        },
    ]
    return torch.optim.AdamW(groups, lr=lr)


def build_scheduler(optimizer, warmup_steps, total_steps):
    def fn(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def get_indices(split_npz, protocol):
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
    total_loss, total_n = 0.0, 0
    ys, ps, idxs = [], [], []

    with torch.no_grad():
        for x_d2d, x_phys, y, idx in loader:
            x_d2d = x_d2d.to(device, non_blocking=True)
            x_phys = x_phys.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(x_d2d, x_phys)
            loss = criterion(logits, y.view(-1, 1))
            total_loss += loss.item() * y.size(0)
            total_n += y.size(0)

            prob = torch.sigmoid(logits).squeeze(1)
            ys.extend(y.cpu().numpy().tolist())
            ps.extend(prob.cpu().numpy().tolist())
            idxs.extend(idx.cpu().numpy().tolist())

    ys = np.asarray(ys, dtype=int)
    ps = np.asarray(ps, dtype=float)
    pred = (ps >= 0.5).astype(int)
    idxs = np.asarray(idxs, dtype=int)
    tn, fp, fn, tp = confusion_matrix(ys, pred, labels=[0, 1]).ravel()

    metrics = {
        "loss": float(total_loss / max(1, total_n)),
        "accuracy": float(accuracy_score(ys, pred)),
        "roc_auc": float(roc_auc_score(ys, ps)),
        "pr_auc": float(average_precision_score(ys, ps)),
        "f1": float(f1_score(ys, pred, zero_division=0)),
        "precision": float(precision_score(ys, pred, zero_division=0)),
        "recall": float(recall_score(ys, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(ys, pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return metrics, ys, ps, pred, idxs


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
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    root = args.project_root.resolve()
    feature_npz = root / "data/features/d2deep/d2deep_official_2200.npz"
    pool_csv = root / "data/processed/training/d2deep_training_pool_2200.csv"
    split_npz_path = (
        root / "data/processed/splits" / f"d2deep_split_indices_seed{args.seed}.npz"
    )

    for p in [feature_npz, pool_csv, split_npz_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    out_dir = (
        root
        / "outputs/d2deep_physchem_two_branch"
        / f"{args.protocol}_seed{args.seed}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = np.load(feature_npz)
    X_d2d = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    row_ids = data["row_ids"].astype(np.int64)

    pool = pd.read_csv(pool_csv).reset_index(drop=True)
    if X_d2d.shape != (6608, 2200) or len(pool) != 6608:
        raise ValueError("Expected exact 6608 x 2200 D2Deep training data.")

    missing = [c for c in PHYS_COLUMNS if c not in pool.columns]
    if missing:
        raise ValueError(f"Missing PhysChem columns: {missing}")

    pool_ids = pd.to_numeric(pool["d2deep_row_id"], errors="raise").to_numpy(np.int64)
    pool_y = pd.to_numeric(pool["label"], errors="raise").to_numpy(np.int64)
    if not np.array_equal(pool_ids, row_ids):
        raise AssertionError("d2deep_row_id alignment mismatch.")
    if not np.array_equal(pool_y, y):
        raise AssertionError("label alignment mismatch.")

    X_phys_raw = (
        pool[PHYS_COLUMNS]
        .apply(pd.to_numeric, errors="raise")
        .to_numpy(np.float32)
    )
    if not np.isfinite(X_phys_raw).all():
        raise ValueError("PhysChem contains NaN/Inf.")

    split_npz = np.load(split_npz_path)
    train_idx, val_idx = get_indices(split_npz, args.protocol)
    if len(set(train_idx) & set(val_idx)) != 0:
        raise AssertionError("Train/validation overlap detected.")
    if len(train_idx) + len(val_idx) != 6608:
        raise AssertionError("Split does not cover all 6608 rows.")

    # Train-only normalization for the 15D PhysChem block.
    scaler = StandardScaler()
    scaler.fit(X_phys_raw[train_idx])
    X_phys = scaler.transform(X_phys_raw).astype(np.float32)

    scaler_info = {
        "columns": PHYS_COLUMNS,
        "fit_protocol": args.protocol,
        "fit_seed": args.seed,
        "fit_rows": int(len(train_idx)),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "var": scaler.var_.tolist(),
    }
    (out_dir / "physicochemical_scaler.json").write_text(
        json.dumps(scaler_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    train_ds = TensorDataset(
        torch.from_numpy(X_d2d[train_idx]),
        torch.from_numpy(X_phys[train_idx]),
        torch.from_numpy(y[train_idx]).float(),
        torch.from_numpy(train_idx),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_d2d[val_idx]),
        torch.from_numpy(X_phys[val_idx]),
        torch.from_numpy(y[val_idx]).float(),
        torch.from_numpy(val_idx),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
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

    model = TwoBranchModel().to(device)
    model.apply(init_weights)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = build_optimizer(model, args.lr)
    scheduler = build_scheduler(
        optimizer, args.warmup_steps, len(train_loader) * args.epochs
    )

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    config = {
        "experiment": "D2Deep + PhysChem Two-Branch Fusion",
        "protocol": args.protocol,
        "seed": args.seed,
        "architecture": {
            "d2deep_branch": "2200 -> 4096",
            "physchem_branch": "15 -> 128",
            "fusion": "concat(4096,128) -> 2048 -> 1",
            "dropout": DROPOUT,
            "trainable_parameters": int(trainable_params),
        },
        "physchem_columns": PHYS_COLUMNS,
        "physchem_scaling": "StandardScaler fitted on training split only",
        "d2deep_scaling": "unchanged",
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "warmup_steps": args.warmup_steps,
        "selection_rule": "minimum validation loss",
    }
    (out_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=" * 88)
    print("STEP 11 - D2DEEP + PHYSCHEM TWO-BRANCH FUSION")
    print("=" * 88)
    print(f"Protocol:                     {args.protocol}")
    print(f"Device:                       {device}")
    print(f"Train / Val rows:             {len(train_idx)} / {len(val_idx)}")
    print("D2Deep branch:                2200 -> 4096")
    print("PhysChem branch:              15 -> 128")
    print("Fusion:                       4224 -> 2048 -> 1")
    print(f"Trainable parameters:         {trainable_params:,}")
    print("PhysChem scaling:             train-only StandardScaler")
    print()

    best_loss = float("inf")
    best_epoch = -1
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, total_n = 0.0, 0
        train_y, train_p = [], []

        for x_d2d, x_phys, yb, _ in train_loader:
            x_d2d = x_d2d.to(device, non_blocking=True)
            x_phys = x_phys.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x_d2d, x_phys)
            loss = criterion(logits, yb.view(-1, 1))
            loss.backward()
            optimizer.step()
            scheduler.step()

            loss_sum += loss.item() * yb.size(0)
            total_n += yb.size(0)
            prob = torch.sigmoid(logits).squeeze(1)
            train_y.extend(yb.detach().cpu().numpy().tolist())
            train_p.extend(prob.detach().cpu().numpy().tolist())

        train_y = np.asarray(train_y, dtype=int)
        train_p = np.asarray(train_p, dtype=float)
        train_pred = (train_p >= 0.5).astype(int)
        train_loss = loss_sum / max(1, total_n)
        train_acc = accuracy_score(train_y, train_pred)

        vm, _, _, _, _ = evaluate(model, val_loader, criterion, device)
        history.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_accuracy": float(train_acc),
            "val_loss": vm["loss"],
            "val_accuracy": vm["accuracy"],
            "val_roc_auc": vm["roc_auc"],
            "val_pr_auc": vm["pr_auc"],
            "val_f1": vm["f1"],
            "val_mcc": vm["mcc"],
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        })

        if vm["loss"] < best_loss:
            best_loss = vm["loss"]
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": vm,
                "config": config,
            }, out_dir / "best_model.pt")

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_metrics": vm,
            "config": config,
        }, out_dir / "last_model.pt")

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train loss {train_loss:.5f} | val loss {vm['loss']:.5f} | "
            f"AUC {vm['roc_auc']:.4f} | PR-AUC {vm['pr_auc']:.4f} | "
            f"F1 {vm['f1']:.4f} | MCC {vm['mcc']:.4f}"
        )

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    ckpt = torch.load(out_dir / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    fm, labels, probs, pred, idxs = evaluate(model, val_loader, criterion, device)
    fm.update({
        "best_epoch": int(best_epoch),
        "experiment": "D2Deep + PhysChem Two-Branch Fusion",
        "protocol": args.protocol,
        "seed": args.seed,
        "trainable_parameters": int(trainable_params),
    })

    (out_dir / "metrics.json").write_text(
        json.dumps(fm, indent=2), encoding="utf-8"
    )

    pd.DataFrame({
        "training_row_index": idxs,
        "d2deep_row_id": row_ids[idxs],
        "label": labels,
        "probability": probs,
        "prediction": pred,
    }).to_csv(out_dir / "validation_predictions.csv", index=False)

    print()
    print("=" * 88)
    print("BEST VALIDATION RESULT")
    print("=" * 88)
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
    print()
    print("[OUTPUT]")
    print(out_dir / "best_model.pt")
    print(out_dir / "history.csv")
    print(out_dir / "validation_predictions.csv")
    print(out_dir / "metrics.json")
    print(out_dir / "physicochemical_scaler.json")


if __name__ == "__main__":
    main()
