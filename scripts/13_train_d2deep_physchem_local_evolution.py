#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 13 - D2Deep + PhysChem + ProteoCast Local Evolution

Global backbone:
    D2Deep 2200 -> 4096

Context residuals:
    PhysChem 15 -> 128 -> gate/delta(4096)
    Local evolution [gemme_variant_score, gemme_mean, LocalConfidence]
        -> 64 -> gate/delta(4096)

Fusion:
    h = h_epi
        + alpha_phys * gate_phys * delta_phys
        + alpha_evol * availability * gate_evol * delta_evol

Rules:
- no row dropping for missing ProteoCast
- missing evolution rows are hard-masked to zero residual
- evolution imputation/scaling statistics are training-only
- PhysChem scaling is training-only
- D2Deep 2200D is unchanged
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

D2D_DIM = 2200
D2D_H = 4096
PHYS_H = 128
EVOL_H = 64
CLS_H = 2048
DROPOUT = 0.3

PROPS = [
    "steric_parameter", "polarizability", "volume",
    "hydrophobicity", "isoelectric_pt",
]
PHYS_COLS = []
for p in PROPS:
    PHYS_COLS += [f"WT_{p}", f"MUT_{p}", f"DELTA_{p}"]

EVOL_COLS = ["gemme_variant_score", "gemme_mean"]
CONF_CANDIDATES = [
    "local_confidence", "LocalConfidence", "localConfidence", "local_conf"
]


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.d2d_fc = nn.Linear(D2D_DIM, D2D_H)
        self.d2d_bn = nn.BatchNorm1d(D2D_H)

        self.phys_fc = nn.Linear(15, PHYS_H)
        self.phys_bn = nn.BatchNorm1d(PHYS_H)
        self.phys_gate = nn.Linear(PHYS_H, D2D_H)
        self.phys_delta = nn.Linear(PHYS_H, D2D_H)

        self.evol_fc = nn.Linear(3, EVOL_H)
        self.evol_bn = nn.BatchNorm1d(EVOL_H)
        self.evol_gate = nn.Linear(EVOL_H, D2D_H)
        self.evol_delta = nn.Linear(EVOL_H, D2D_H)

        self.alpha_phys = nn.Parameter(torch.tensor(0.1))
        self.alpha_evol = nn.Parameter(torch.tensor(0.1))

        self.cls_fc = nn.Linear(D2D_H, CLS_H)
        self.cls_bn = nn.BatchNorm1d(CLS_H)
        self.out = nn.Linear(CLS_H, 1)

        self.relu = nn.ReLU()
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, xd, xp, xe, avail, return_gates=False):
        h = self.relu(self.drop(self.d2d_bn(self.d2d_fc(xd))))

        hp = self.relu(self.phys_bn(self.phys_fc(xp)))
        hp = self.drop(hp)
        gp = torch.sigmoid(self.phys_gate(hp))
        dp = self.phys_delta(hp)

        he = self.relu(self.evol_bn(self.evol_fc(xe)))
        he = self.drop(he)
        ge = torch.sigmoid(self.evol_gate(he))
        de = self.evol_delta(he)

        h = (
            h
            + self.alpha_phys * gp * dp
            + self.alpha_evol * avail * ge * de
        )
        h = self.relu(self.cls_bn(self.cls_fc(h)))
        h = self.drop(h)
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


def split_indices(npz, protocol):
    prefix = {
        "row_stratified": "row",
        "mutation_grouped": "mutation",
        "canonical_grouped": "canonical",
    }[protocol]
    return (
        npz[f"{prefix}_train_idx"].astype(np.int64),
        npz[f"{prefix}_val_idx"].astype(np.int64),
    )


def find_conf_col(df):
    for c in CONF_CANDIDATES:
        if c in df.columns:
            return c
    related = [c for c in df.columns if "confidence" in c.lower()]
    raise ValueError(
        f"LocalConfidence column not found. Tried {CONF_CANDIDATES}. "
        f"Confidence-like columns: {related}"
    )


def bool_array(series, name):
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(np.float32).to_numpy()

    num = pd.to_numeric(series, errors="coerce")
    if series.notna().sum() == num.notna().sum():
        return (num.fillna(0).to_numpy(np.float32) > 0).astype(np.float32)

    true_set = {"true", "t", "yes", "y", "1"}
    false_set = {"false", "f", "no", "n", "0", "", "nan", "none"}
    out = []
    for v in series:
        if pd.isna(v):
            out.append(0.0)
            continue
        s = str(v).strip().lower()
        if s in true_set:
            out.append(1.0)
        elif s in false_set:
            out.append(0.0)
        else:
            raise ValueError(f"Unrecognized {name} value: {v!r}")
    return np.asarray(out, dtype=np.float32)


def preprocess_evolution(pool, train_idx):
    conf_col = find_conf_col(pool)
    raw = pool[EVOL_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    available = np.isfinite(raw).all(axis=1).astype(np.float32)
    confidence = bool_array(pool[conf_col], conf_col)

    x = raw.copy()
    medians, means, scales = [], [], []
    for j, col in enumerate(EVOL_COLS):
        observed = raw[train_idx, j]
        observed = observed[np.isfinite(observed)]
        if len(observed) == 0:
            raise ValueError(f"No observed training values for {col}")
        med = float(np.median(observed))
        mean = float(np.mean(observed))
        std = float(np.std(observed))
        if not np.isfinite(std) or std < 1e-12:
            std = 1.0

        medians.append(med)
        means.append(mean)
        scales.append(std)

        miss = ~np.isfinite(x[:, j])
        x[miss, j] = med
        x[:, j] = (x[:, j] - mean) / std

    xe = np.column_stack([x.astype(np.float32), confidence]).astype(np.float32)
    if not np.isfinite(xe).all():
        raise ValueError("Evolution preprocessing left NaN/Inf")

    info = {
        "continuous_columns": EVOL_COLS,
        "local_confidence_column": conf_col,
        "local_confidence_role": "reliability indicator",
        "availability_rule": "both gemme_variant_score and gemme_mean finite",
        "missing_policy": (
            "training-only median imputation for numerical safety; "
            "evolution residual hard-masked to zero when unavailable"
        ),
        "training_only_median": medians,
        "training_only_mean": means,
        "training_only_scale": scales,
    }
    return xe, available, confidence, info


def evaluate(model, loader, loss_fn, device):
    model.eval()
    loss_sum = 0.0
    n_sum = 0
    ys, ps, ids = [], [], []
    avs, confs, gp_means, ge_means = [], [], [], []

    with torch.no_grad():
        for xd, xp, xe, av, y, idx in loader:
            xd, xp, xe = xd.to(device), xp.to(device), xe.to(device)
            av, y = av.to(device), y.to(device)

            logits, gp, ge = model(xd, xp, xe, av, return_gates=True)
            loss = loss_fn(logits, y.view(-1, 1))
            n = y.size(0)
            loss_sum += loss.item() * n
            n_sum += n

            prob = torch.sigmoid(logits).squeeze(1)
            ys.extend(y.cpu().numpy().tolist())
            ps.extend(prob.cpu().numpy().tolist())
            ids.extend(idx.cpu().numpy().tolist())
            avs.extend(av.squeeze(1).cpu().numpy().tolist())
            confs.extend(xe[:, 2].cpu().numpy().tolist())
            gp_means.extend(gp.mean(1).cpu().numpy().tolist())
            ge_means.extend(ge.mean(1).cpu().numpy().tolist())

    ys = np.asarray(ys, int)
    ps = np.asarray(ps, float)
    pred = (ps >= 0.5).astype(int)
    ids = np.asarray(ids, int)
    avs = np.asarray(avs, float)
    confs = np.asarray(confs, float)
    gp_means = np.asarray(gp_means, float)
    ge_means = np.asarray(ge_means, float)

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
        "evolution_available_fraction": float(avs.mean()),
        "local_confidence_fraction": float(confs.mean()),
        "phys_gate_mean": float(gp_means.mean()),
        "evol_gate_mean": float(ge_means.mean()),
    }
    return m, ys, ps, pred, ids, avs, confs, gp_means, ge_means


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
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    root = args.project_root.resolve()
    d2d_path = root / "data/features/d2deep/d2deep_official_2200.npz"
    pool_path = root / "data/processed/training/d2deep_training_pool_2200.csv"
    split_path = root / "data/processed/splits" / f"d2deep_split_indices_seed{args.seed}.npz"

    for p in [d2d_path, pool_path, split_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    out = root / "outputs/d2deep_physchem_local_evolution" / f"{args.protocol}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = np.load(d2d_path)
    xd = d["X"].astype(np.float32)
    y = d["y"].astype(np.int64)
    row_ids = d["row_ids"].astype(np.int64)

    pool = pd.read_csv(pool_path).reset_index(drop=True)
    required = ["d2deep_row_id", "label"] + PHYS_COLS + EVOL_COLS
    missing = [c for c in required if c not in pool.columns]
    if missing:
        raise ValueError(f"Training pool missing required columns: {missing}")
    if xd.shape != (6608, 2200) or len(pool) != 6608:
        raise ValueError("Expected exact 6608-row official D2Deep training pool")

    pool_ids = pd.to_numeric(pool["d2deep_row_id"], errors="raise").to_numpy(np.int64)
    pool_y = pd.to_numeric(pool["label"], errors="raise").to_numpy(np.int64)
    if not np.array_equal(pool_ids, row_ids):
        raise AssertionError("d2deep_row_id alignment mismatch")
    if not np.array_equal(pool_y, y):
        raise AssertionError("label alignment mismatch")

    splits = np.load(split_path)
    train_idx, val_idx = split_indices(splits, args.protocol)

    # PhysChem: same training-only StandardScaler as Step 12.
    xp_raw = pool[PHYS_COLS].apply(pd.to_numeric, errors="raise").to_numpy(np.float32)
    if not np.isfinite(xp_raw).all():
        raise ValueError("PhysChem contains NaN/Inf")
    phys_scaler = StandardScaler().fit(xp_raw[train_idx])
    xp = phys_scaler.transform(xp_raw).astype(np.float32)
    (out / "physicochemical_scaler.json").write_text(
        json.dumps({
            "columns": PHYS_COLS,
            "fit_rows": int(len(train_idx)),
            "mean": phys_scaler.mean_.tolist(),
            "scale": phys_scaler.scale_.tolist(),
            "var": phys_scaler.var_.tolist(),
        }, indent=2),
        encoding="utf-8"
    )

    # ProteoCast Local Evolution.
    xe, available, confidence, evol_info = preprocess_evolution(pool, train_idx)
    evol_info.update({
        "rows_total": 6608,
        "available_total": int(available.sum()),
        "available_train": int(available[train_idx].sum()),
        "available_val": int(available[val_idx].sum()),
        "local_confident_total": int(confidence.sum()),
        "local_confident_train": int(confidence[train_idx].sum()),
        "local_confident_val": int(confidence[val_idx].sum()),
    })
    (out / "evolution_preprocessing.json").write_text(
        json.dumps(evol_info, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    def make_ds(idx):
        return TensorDataset(
            torch.from_numpy(xd[idx]),
            torch.from_numpy(xp[idx]),
            torch.from_numpy(xe[idx]),
            torch.from_numpy(available[idx].reshape(-1, 1)),
            torch.from_numpy(y[idx]).float(),
            torch.from_numpy(idx),
        )

    train_loader = DataLoader(
        make_ds(train_idx), batch_size=args.batch_size, shuffle=False,
        drop_last=True, num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        make_ds(val_idx), batch_size=args.batch_size, shuffle=False,
        drop_last=False, num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available()
    )

    model = Model().to(device)
    model.apply(init_weights)
    with torch.no_grad():
        model.alpha_phys.fill_(0.1)
        model.alpha_evol.fill_(0.1)

    loss_fn = nn.BCEWithLogitsLoss()
    opt = optimizer_for(model, args.lr)
    sched = scheduler_for(opt, args.warmup_steps, len(train_loader) * args.epochs)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    config = {
        "experiment": "D2Deep + PhysChem + ProteoCast Local Evolution",
        "protocol": args.protocol,
        "seed": args.seed,
        "architecture": {
            "d2deep": "2200 -> 4096",
            "physchem": "15 -> 128 -> gate/delta 4096",
            "evolution": "3 -> 64 -> gate/delta 4096",
            "fusion": (
                "h_epi + alpha_phys*gate_phys*delta_phys + "
                "alpha_evol*availability*gate_evol*delta_evol"
            ),
            "classifier": "4096 -> 2048 -> 1",
            "alpha_phys_initial": 0.1,
            "alpha_evol_initial": 0.1,
            "trainable_parameters": int(params),
        },
        "evolution_columns": EVOL_COLS,
        "local_confidence_column": evol_info["local_confidence_column"],
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "warmup_steps": args.warmup_steps,
        "selection_rule": "minimum validation loss",
    }
    (out / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=" * 96)
    print("STEP 13 - D2DEEP + PHYSCHEM + PROTEOCAST LOCAL EVOLUTION")
    print("=" * 96)
    print(f"Protocol:                     {args.protocol}")
    print(f"Device:                       {device}")
    print(f"Train / Val rows:             {len(train_idx)} / {len(val_idx)}")
    print(f"Evolution available total:    {evol_info['available_total']} / 6608")
    print(f"Evolution available train:    {evol_info['available_train']} / {len(train_idx)}")
    print(f"Evolution available val:      {evol_info['available_val']} / {len(val_idx)}")
    print(f"LocalConfidence column:       {evol_info['local_confidence_column']}")
    print("Missing evolution rows:       retained; evolution residual hard-masked to 0")
    print()

    history = []
    best_loss = float("inf")
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, n_sum = 0.0, 0
        ty, tp = [], []

        for xd_b, xp_b, xe_b, av_b, y_b, _ in train_loader:
            xd_b, xp_b, xe_b = xd_b.to(device), xp_b.to(device), xe_b.to(device)
            av_b, y_b = av_b.to(device), y_b.to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(xd_b, xp_b, xe_b, av_b)
            loss = loss_fn(logits, y_b.view(-1, 1))
            loss.backward()
            opt.step()
            sched.step()

            n = y_b.size(0)
            loss_sum += loss.item() * n
            n_sum += n
            ty.extend(y_b.detach().cpu().numpy().tolist())
            tp.extend(torch.sigmoid(logits).squeeze(1).detach().cpu().numpy().tolist())

        ty = np.asarray(ty, int)
        tp = np.asarray(tp, float)
        train_loss = loss_sum / max(1, n_sum)
        train_acc = accuracy_score(ty, (tp >= 0.5).astype(int))

        vm, *_ = evaluate(model, val_loader, loss_fn, device)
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
            "phys_gate_mean": vm["phys_gate_mean"],
            "evol_gate_mean": vm["evol_gate_mean"],
            "learning_rate": float(opt.param_groups[0]["lr"]),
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
            }, out / "best_model.pt")

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "val_metrics": vm,
            "config": config,
        }, out / "last_model.pt")

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train loss {train_loss:.5f} | val loss {vm['loss']:.5f} | "
            f"AUC {vm['roc_auc']:.4f} | PR-AUC {vm['pr_auc']:.4f} | "
            f"F1 {vm['f1']:.4f} | MCC {vm['mcc']:.4f} | "
            f"aP {model.alpha_phys.detach().cpu().item():.4f} | "
            f"aE {model.alpha_evol.detach().cpu().item():.4f}"
        )

    pd.DataFrame(history).to_csv(out / "history.csv", index=False)

    ckpt = torch.load(out / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    fm, labels, probs, pred, ids, avs, confs, gp, ge = evaluate(
        model, val_loader, loss_fn, device
    )
    fm.update({
        "best_epoch": int(best_epoch),
        "protocol": args.protocol,
        "seed": args.seed,
        "alpha_phys": float(model.alpha_phys.detach().cpu()),
        "alpha_evol": float(model.alpha_evol.detach().cpu()),
        "trainable_parameters": int(params),
    })

    (out / "metrics.json").write_text(
        json.dumps(fm, indent=2), encoding="utf-8"
    )
    pd.DataFrame({
        "training_row_index": ids,
        "d2deep_row_id": row_ids[ids],
        "label": labels,
        "probability": probs,
        "prediction": pred,
        "evolution_available": avs,
        "local_confidence": confs,
        "phys_gate_mean": gp,
        "evol_gate_mean": ge,
    }).to_csv(out / "validation_predictions.csv", index=False)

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
    print(f"Confusion matrix TN/FP/FN/TP: {fm['tn']}/{fm['fp']}/{fm['fn']}/{fm['tp']}")
    print(f"Evolution available (val):     {fm['evolution_available_fraction']:.4f}")
    print(f"LocalConfidence=True (val):    {fm['local_confidence_fraction']:.4f}")
    print(f"Phys gate mean:                {fm['phys_gate_mean']:.4f}")
    print(f"Evolution gate mean:           {fm['evol_gate_mean']:.4f}")
    print(f"Learned alpha_phys:            {fm['alpha_phys']:.4f}")
    print(f"Learned alpha_evol:            {fm['alpha_evol']:.4f}")


if __name__ == "__main__":
    main()
