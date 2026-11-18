#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 18 - D2Deep + PhysChem + ProteoCast Local Evolution / Training Protocol V2

Inputs
------
D2Deep: official 2200D
PhysChem: 15D, StandardScaler fit on train only
Evolution:
    gemme_variant_score
    gemme_mean
    local_confidence

Availability:
    both continuous GEMME values finite.
Missing rows are retained and the evolution residual is hard-masked to zero.

Model
-----
h_epi = D2Deep(2200 -> 4096)

PhysChem:
    15 -> 128 -> gate_phys / delta_phys

Evolution:
    [scaled variant_score, scaled gemme_mean, local_confidence(0/1)]
    -> 64 -> gate_evol / delta_evol

h = h_epi
  + alpha_phys * gate_phys * delta_phys
  + alpha_evol * availability * gate_evol * delta_evol

Classifier: 4096 -> 2048 -> 1

Training Protocol V2:
- --split-seed and --model-seed separated
- shuffle=True, seeded by model_seed
- warmup_steps=100 default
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
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

D2D_DIM, H, CLS_H = 2200, 4096, 2048
PHYS_H, EVOL_H, DROPOUT = 128, 64, 0.3

PROPS = [
    "steric_parameter", "polarizability", "volume",
    "hydrophobicity", "isoelectric_pt",
]
PHYS_COLS = []
for p in PROPS:
    PHYS_COLS += [f"WT_{p}", f"MUT_{p}", f"DELTA_{p}"]

EVOL_CONT = ["gemme_variant_score", "gemme_mean"]
LC_COL = "local_confidence"


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.d2d_fc = nn.Linear(D2D_DIM, H)
        self.d2d_bn = nn.BatchNorm1d(H)

        self.phys_fc = nn.Linear(15, PHYS_H)
        self.phys_bn = nn.BatchNorm1d(PHYS_H)
        self.phys_gate = nn.Linear(PHYS_H, H)
        self.phys_delta = nn.Linear(PHYS_H, H)

        self.evol_fc = nn.Linear(3, EVOL_H)
        self.evol_bn = nn.BatchNorm1d(EVOL_H)
        self.evol_gate = nn.Linear(EVOL_H, H)
        self.evol_delta = nn.Linear(EVOL_H, H)

        self.alpha_phys = nn.Parameter(torch.tensor(0.1))
        self.alpha_evol = nn.Parameter(torch.tensor(0.1))

        self.cls_fc = nn.Linear(H, CLS_H)
        self.cls_bn = nn.BatchNorm1d(CLS_H)
        self.out = nn.Linear(CLS_H, 1)

        self.relu = nn.ReLU()
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, xd, xp, xe, avail, return_gates=False):
        h = self.relu(self.drop(self.d2d_bn(self.d2d_fc(xd))))

        hp = self.drop(self.relu(self.phys_bn(self.phys_fc(xp))))
        gp = torch.sigmoid(self.phys_gate(hp))
        dp = self.phys_delta(hp)

        he = self.drop(self.relu(self.evol_bn(self.evol_fc(xe))))
        ge = torch.sigmoid(self.evol_gate(he))
        de = self.evol_delta(he)

        h = h + self.alpha_phys * gp * dp + self.alpha_evol * avail * ge * de
        h = self.drop(self.relu(self.cls_bn(self.cls_fc(h))))
        logits = self.out(h)

        if return_gates:
            return logits, gp, ge
        return logits


def seed_all(seed):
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


def optimizer_for(model, lr):
    no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
    named = list(model.named_parameters())
    return torch.optim.AdamW([
        {
            "params": [p for n, p in named if not any(x in n for x in no_decay)],
            "weight_decay": 0.001,
        },
        {
            "params": [p for n, p in named if any(x in n for x in no_decay)],
            "weight_decay": 0.02,
        },
    ], lr=lr)


def scheduler_for(opt, warmup, total):
    def fn(step):
        if step < warmup:
            return step / max(1, warmup)
        return max(0.0, (total - step) / max(1, total - warmup))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


def split_indices(z, protocol):
    prefix = {
        "row_stratified": "row",
        "mutation_grouped": "mutation",
        "canonical_grouped": "canonical",
    }[protocol]
    return (
        z[f"{prefix}_train_idx"].astype(np.int64),
        z[f"{prefix}_val_idx"].astype(np.int64),
    )


def local_confidence_to_float(s):
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().any():
        return (num.fillna(0).to_numpy(np.float32) > 0.5).astype(np.float32)

    txt = s.astype(str).str.strip().str.lower()
    return txt.isin({"true", "1", "yes", "y", "t"}).to_numpy(np.float32)


def preprocess_evolution(pool, train_idx):
    raw = (
        pool[EVOL_CONT]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(np.float64)
    )

    avail = np.isfinite(raw).all(axis=1).astype(np.float32)
    imp = raw.copy()
    medians = []

    for j, col in enumerate(EVOL_CONT):
        observed = imp[train_idx, j]
        observed = observed[np.isfinite(observed)]
        if len(observed) == 0:
            raise ValueError(f"No observed training values for {col}")
        med = float(np.median(observed))
        medians.append(med)
        imp[~np.isfinite(imp[:, j]), j] = med

    scaler = StandardScaler().fit(imp[train_idx])
    scaled = scaler.transform(imp).astype(np.float32)

    lc = local_confidence_to_float(pool[LC_COL]).reshape(-1, 1)
    xe = np.concatenate([scaled, lc], axis=1).astype(np.float32)

    info = {
        "continuous_columns": EVOL_CONT,
        "local_confidence_column": LC_COL,
        "availability_rule": "both gemme_variant_score and gemme_mean finite",
        "training_only_medians": dict(zip(EVOL_CONT, medians)),
        "training_only_mean": scaler.mean_.tolist(),
        "training_only_scale": scaler.scale_.tolist(),
        "local_confidence_role": "binary reliability indicator, not standardized",
        "missing_policy": "retain row; hard-mask evolution residual to zero",
    }
    return xe, avail.reshape(-1, 1), lc.reshape(-1), info


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = n_sum = 0
    ys, ps, idxs, avs, gps, ges = [], [], [], [], [], []

    with torch.no_grad():
        for xd, xp, xe, av, y, idx in loader:
            xd, xp, xe = xd.to(device), xp.to(device), xe.to(device)
            av, y = av.to(device), y.to(device)

            logits, gp, ge = model(xd, xp, xe, av, return_gates=True)
            loss = criterion(logits, y.view(-1, 1))

            n = y.size(0)
            loss_sum += loss.item() * n
            n_sum += n

            prob = torch.sigmoid(logits).squeeze(1)
            ys.extend(y.cpu().numpy().tolist())
            ps.extend(prob.cpu().numpy().tolist())
            idxs.extend(idx.cpu().numpy().tolist())
            avs.extend(av.squeeze(1).cpu().numpy().tolist())
            gps.extend(gp.mean(1).cpu().numpy().tolist())
            ges.extend(ge.mean(1).cpu().numpy().tolist())

    ys = np.asarray(ys, int)
    ps = np.asarray(ps, float)
    pred = (ps >= 0.5).astype(int)
    idxs = np.asarray(idxs, int)
    tn, fp, fn, tp = confusion_matrix(ys, pred, labels=[0, 1]).ravel()

    m = {
        "loss": float(loss_sum / max(1, n_sum)),
        "accuracy": float(accuracy_score(ys, pred)),
        "roc_auc": float(roc_auc_score(ys, ps)),
        "pr_auc": float(average_precision_score(ys, ps)),
        "f1": float(f1_score(ys, pred, zero_division=0)),
        "precision": float(precision_score(ys, pred, zero_division=0)),
        "recall": float(recall_score(ys, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(ys, pred)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "evolution_available_fraction": float(np.mean(avs)),
        "phys_gate_mean": float(np.mean(gps)),
        "evol_gate_mean": float(np.mean(ges)),
    }
    return m, ys, ps, pred, idxs, avs, gps, ges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--project-root", type=Path,
        default=Path(__file__).resolve().parents[1]
    )
    ap.add_argument(
        "--protocol",
        choices=["row_stratified", "mutation_grouped", "canonical_grouped"],
        default="row_stratified"
    )
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--model-seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    root = args.project_root.resolve()
    d2d_path = root / "data/features/d2deep/d2deep_official_2200.npz"
    pool_path = root / "data/processed/training/d2deep_training_pool_2200.csv"
    split_path = (
        root / "data/processed/splits"
        / f"d2deep_split_indices_seed{args.split_seed}.npz"
    )

    for p in [d2d_path, pool_path, split_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    out_dir = (
        root / "outputs/training_v2/physchem_local_evolution"
        / f"{args.protocol}_split{args.split_seed}_model{args.model_seed}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_all(args.model_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = np.load(d2d_path)
    xd = d["X"].astype(np.float32)
    y = d["y"].astype(np.int64)
    row_ids = d["row_ids"].astype(np.int64)

    pool = pd.read_csv(pool_path).reset_index(drop=True)
    required = ["d2deep_row_id", "label", *EVOL_CONT, LC_COL] + PHYS_COLS
    missing = [c for c in required if c not in pool.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if xd.shape != (6608, D2D_DIM) or len(pool) != 6608:
        raise ValueError("Expected exact 6608-row aligned training pool.")

    pool_ids = pd.to_numeric(pool["d2deep_row_id"], errors="raise").to_numpy(np.int64)
    pool_y = pd.to_numeric(pool["label"], errors="raise").to_numpy(np.int64)
    if not np.array_equal(pool_ids, row_ids):
        raise AssertionError("d2deep_row_id alignment mismatch.")
    if not np.array_equal(pool_y, y):
        raise AssertionError("label alignment mismatch.")

    split = np.load(split_path)
    train_idx, val_idx = split_indices(split, args.protocol)

    # PhysChem train-only scaling
    xp_raw = pool[PHYS_COLS].apply(pd.to_numeric, errors="raise").to_numpy(np.float32)
    if not np.isfinite(xp_raw).all():
        raise ValueError("PhysChem contains NaN/Inf.")
    phys_scaler = StandardScaler().fit(xp_raw[train_idx])
    xp = phys_scaler.transform(xp_raw).astype(np.float32)

    # Evolution
    xe, evol_avail, lc, evol_info = preprocess_evolution(pool, train_idx)
    evol_info.update({
        "available_total": int(evol_avail.sum()),
        "available_train": int(evol_avail[train_idx].sum()),
        "available_val": int(evol_avail[val_idx].sum()),
        "local_confidence_true_val": int(lc[val_idx].sum()),
    })
    (out_dir / "evolution_preprocessing.json").write_text(
        json.dumps(evol_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    (out_dir / "physicochemical_scaler.json").write_text(
        json.dumps({
            "columns": PHYS_COLS,
            "fit_rows": int(len(train_idx)),
            "mean": phys_scaler.mean_.tolist(),
            "scale": phys_scaler.scale_.tolist(),
        }, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    def make_ds(idx):
        return TensorDataset(
            torch.from_numpy(xd[idx]),
            torch.from_numpy(xp[idx]),
            torch.from_numpy(xe[idx]),
            torch.from_numpy(evol_avail[idx]),
            torch.from_numpy(y[idx]).float(),
            torch.from_numpy(idx),
        )

    gen = torch.Generator().manual_seed(args.model_seed)

    train_loader = DataLoader(
        make_ds(train_idx),
        batch_size=args.batch_size,
        shuffle=True,
        generator=gen,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        make_ds(val_idx),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = Model().to(device)
    model.apply(init_weights)
    with torch.no_grad():
        model.alpha_phys.fill_(0.1)
        model.alpha_evol.fill_(0.1)

    criterion = nn.BCEWithLogitsLoss()
    opt = optimizer_for(model, args.lr)
    steps_per_epoch = len(train_loader)
    sched = scheduler_for(
        opt, args.warmup_steps, steps_per_epoch * args.epochs
    )
    warmup_epochs = args.warmup_steps / max(1, steps_per_epoch)

    config = {
        "experiment": "D2Deep + PhysChem + Local Evolution / Training Protocol V2",
        "protocol": args.protocol,
        "split_seed": args.split_seed,
        "model_seed": args.model_seed,
        "warmup_steps": args.warmup_steps,
        "warmup_epochs_equivalent": warmup_epochs,
        "shuffle_train": True,
        "architecture": {
            "d2deep": "2200->4096",
            "physchem": "15->128->gate/delta4096",
            "evolution": "3->64->gate/delta4096",
            "classifier": "4096->2048->1",
        },
    }
    (out_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=" * 96)
    print("STEP 18 - D2DEEP + PHYSCHEM + LOCAL EVOLUTION / TRAINING PROTOCOL V2")
    print("=" * 96)
    print(f"Protocol:                     {args.protocol}")
    print(f"Split seed:                   {args.split_seed}")
    print(f"Model seed:                   {args.model_seed}")
    print(f"Device:                       {device}")
    print(f"Train / Val rows:             {len(train_idx)} / {len(val_idx)}")
    print(f"Evolution available total:     {evol_info['available_total']} / 6608")
    print(f"Evolution available train:     {evol_info['available_train']} / {len(train_idx)}")
    print(f"Evolution available val:       {evol_info['available_val']} / {len(val_idx)}")
    print(f"LocalConfidence True val:      {evol_info['local_confidence_true_val']} / {len(val_idx)}")
    print(f"Warmup steps:                  {args.warmup_steps}")
    print(f"Warmup ~= epochs:              {warmup_epochs:.2f}")
    print("Training shuffle:              True")
    print()

    history = []
    best_loss = float("inf")
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = train_n = 0
        train_y, train_p = [], []

        for xd_b, xp_b, xe_b, av_b, y_b, _ in train_loader:
            xd_b, xp_b, xe_b = xd_b.to(device), xp_b.to(device), xe_b.to(device)
            av_b, y_b = av_b.to(device), y_b.to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(xd_b, xp_b, xe_b, av_b)
            loss = criterion(logits, y_b.view(-1, 1))
            loss.backward()
            opt.step()
            sched.step()

            n = y_b.size(0)
            train_loss_sum += loss.item() * n
            train_n += n

            prob = torch.sigmoid(logits).squeeze(1)
            train_y.extend(y_b.detach().cpu().numpy().tolist())
            train_p.extend(prob.detach().cpu().numpy().tolist())

        train_y = np.asarray(train_y, int)
        train_p = np.asarray(train_p, float)
        train_loss = train_loss_sum / max(1, train_n)
        train_acc = accuracy_score(train_y, (train_p >= 0.5).astype(int))

        vm, *_ = evaluate(model, val_loader, criterion, device)
        lr_now = float(opt.param_groups[0]["lr"])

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
            "alpha_phys": float(model.alpha_phys.detach().cpu()),
            "alpha_evol": float(model.alpha_evol.detach().cpu()),
            "learning_rate": lr_now,
        })

        if vm["loss"] < best_loss:
            best_loss = vm["loss"]
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "val_metrics": vm,
                "config": config,
            }, out_dir / "best_model.pt")

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"val loss {vm['loss']:.5f} | "
            f"AUC {vm['roc_auc']:.4f} | PR-AUC {vm['pr_auc']:.4f} | "
            f"F1 {vm['f1']:.4f} | MCC {vm['mcc']:.4f} | "
            f"aP {model.alpha_phys.detach().cpu().item():.4f} | "
            f"aE {model.alpha_evol.detach().cpu().item():.4f} | "
            f"lr {lr_now:.8f}"
        )

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    ckpt = torch.load(out_dir / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    fm, labels, probs, pred, idxs, avs, gps, ges = evaluate(
        model, val_loader, criterion, device
    )
    fm.update({
        "best_epoch": int(best_epoch),
        "protocol": args.protocol,
        "split_seed": args.split_seed,
        "model_seed": args.model_seed,
        "alpha_phys": float(model.alpha_phys.detach().cpu()),
        "alpha_evol": float(model.alpha_evol.detach().cpu()),
        "warmup_steps": args.warmup_steps,
        "warmup_epochs_equivalent": warmup_epochs,
        "shuffle_train": True,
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
        "evolution_available": avs,
        "phys_gate_mean": gps,
        "evol_gate_mean": ges,
    }).to_csv(out_dir / "validation_predictions.csv", index=False)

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
    print(f"Confusion matrix TN/FP/FN/TP:  {fm['tn']}/{fm['fp']}/{fm['fn']}/{fm['tp']}")
    print(f"Evolution available (val):     {fm['evolution_available_fraction']:.4f}")
    print(f"Phys gate mean:                {fm['phys_gate_mean']:.4f}")
    print(f"Evolution gate mean:           {fm['evol_gate_mean']:.4f}")
    print(f"Learned alpha_phys:            {fm['alpha_phys']:.4f}")
    print(f"Learned alpha_evol:            {fm['alpha_evol']:.4f}")
    print(f"Split seed:                    {args.split_seed}")
    print(f"Model seed:                    {args.model_seed}")
    print(f"Warmup steps:                  {args.warmup_steps}")
    print(f"Warmup ~= epochs:              {warmup_epochs:.2f}")
    print("Training shuffle:              True")


if __name__ == "__main__":
    main()
