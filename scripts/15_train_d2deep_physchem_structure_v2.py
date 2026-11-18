#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 15 - Structure V2

Role separation:
- burial_weight: biological structural-environment predictor
- plddt: reliability/confidence weight only

Fusion:
h = h_epi
  + alpha_phys * gate_phys * delta_phys
  + alpha_struct * availability * plddt * gate_struct * delta_struct
"""

from __future__ import annotations
import argparse, json, random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, matthews_corrcoef, precision_score, recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

D2DEEP_DIM = 2200
D2DEEP_HIDDEN = 4096
PHYS_HIDDEN = 128
STRUCT_HIDDEN = 16
CLASSIFIER_HIDDEN = 2048
DROPOUT = 0.3

PROPS = [
    "steric_parameter", "polarizability", "volume",
    "hydrophobicity", "isoelectric_pt",
]
PHYS_COLUMNS = []
for p in PROPS:
    PHYS_COLUMNS += [f"WT_{p}", f"MUT_{p}", f"DELTA_{p}"]

BURIAL_COLUMN = "burial_weight"
PLDDT_COLUMN = "plddt"


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.d2d_fc = nn.Linear(D2DEEP_DIM, D2DEEP_HIDDEN)
        self.d2d_bn = nn.BatchNorm1d(D2DEEP_HIDDEN)

        self.phys_fc = nn.Linear(15, PHYS_HIDDEN)
        self.phys_bn = nn.BatchNorm1d(PHYS_HIDDEN)
        self.phys_gate = nn.Linear(PHYS_HIDDEN, D2DEEP_HIDDEN)
        self.phys_delta = nn.Linear(PHYS_HIDDEN, D2DEEP_HIDDEN)

        self.struct_fc = nn.Linear(1, STRUCT_HIDDEN)
        self.struct_bn = nn.BatchNorm1d(STRUCT_HIDDEN)
        self.struct_gate = nn.Linear(STRUCT_HIDDEN, D2DEEP_HIDDEN)
        self.struct_delta = nn.Linear(STRUCT_HIDDEN, D2DEEP_HIDDEN)

        self.alpha_phys = nn.Parameter(torch.tensor(0.1))
        self.alpha_struct = nn.Parameter(torch.tensor(0.1))

        self.cls_fc = nn.Linear(D2DEEP_HIDDEN, CLASSIFIER_HIDDEN)
        self.cls_bn = nn.BatchNorm1d(CLASSIFIER_HIDDEN)
        self.out = nn.Linear(CLASSIFIER_HIDDEN, 1)

        self.relu = nn.ReLU()
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, xd, xp, xb, plddt, avail, return_gates=False):
        h = self.relu(self.drop(self.d2d_bn(self.d2d_fc(xd))))

        hp = self.relu(self.phys_bn(self.phys_fc(xp)))
        hp = self.drop(hp)
        gp = torch.sigmoid(self.phys_gate(hp))
        dp = self.phys_delta(hp)

        hs = self.relu(self.struct_bn(self.struct_fc(xb)))
        hs = self.drop(hs)
        gs = torch.sigmoid(self.struct_gate(hs))
        ds = self.struct_delta(hs)

        h = (
            h
            + self.alpha_phys * gp * dp
            + self.alpha_struct * avail * plddt * gs * ds
        )

        h = self.relu(self.cls_bn(self.cls_fc(h)))
        h = self.drop(h)
        logits = self.out(h)

        if return_gates:
            return logits, gp, gs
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


def build_optimizer(model, lr):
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


def build_scheduler(opt, warmup, total):
    def fn(step):
        if step < warmup:
            return step / max(1, warmup)
        return max(0.0, (total - step) / max(1, total - warmup))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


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


def preprocess_structure(pool, train_idx):
    burial_raw = pd.to_numeric(
        pool[BURIAL_COLUMN], errors="coerce"
    ).to_numpy(dtype=np.float64)
    plddt_raw = pd.to_numeric(
        pool[PLDDT_COLUMN], errors="coerce"
    ).to_numpy(dtype=np.float64)

    available = (
        np.isfinite(burial_raw) & np.isfinite(plddt_raw)
    ).astype(np.float32)

    # pLDDT is already [0,1] in the prepared dataset.
    plddt = plddt_raw.copy()
    plddt[~np.isfinite(plddt)] = 0.0
    plddt = np.clip(plddt, 0.0, 1.0).astype(np.float32)

    observed = burial_raw[train_idx]
    observed = observed[np.isfinite(observed)]
    if len(observed) == 0:
        raise ValueError("No observed training burial_weight values.")

    median = float(np.median(observed))
    mean = float(np.mean(observed))
    std = float(np.std(observed))
    if not np.isfinite(std) or std < 1e-12:
        std = 1.0

    burial = burial_raw.copy()
    burial[~np.isfinite(burial)] = median
    burial = ((burial - mean) / std).astype(np.float32).reshape(-1, 1)

    info = {
        "biological_input": BURIAL_COLUMN,
        "reliability_input": PLDDT_COLUMN,
        "burial_role": "structural environment predictor",
        "plddt_role": "multiplicative reliability weight only",
        "availability_rule": "both burial_weight and plddt finite",
        "training_only_burial_median": median,
        "training_only_burial_mean": mean,
        "training_only_burial_scale": std,
    }
    return burial, plddt.reshape(-1, 1), available.reshape(-1, 1), info


def evaluate(model, loader, loss_fn, device):
    model.eval()
    loss_sum, n_sum = 0.0, 0
    ys, ps, idxs = [], [], []
    avs, plddts, gps, gss = [], [], [], []

    with torch.no_grad():
        for xd, xp, xb, plddt, av, y, idx in loader:
            xd, xp, xb = xd.to(device), xp.to(device), xb.to(device)
            plddt, av, y = plddt.to(device), av.to(device), y.to(device)

            logits, gp, gs = model(
                xd, xp, xb, plddt, av, return_gates=True
            )
            loss = loss_fn(logits, y.view(-1, 1))
            n = y.size(0)
            loss_sum += loss.item() * n
            n_sum += n

            prob = torch.sigmoid(logits).squeeze(1)
            ys.extend(y.cpu().numpy().tolist())
            ps.extend(prob.cpu().numpy().tolist())
            idxs.extend(idx.cpu().numpy().tolist())
            avs.extend(av.squeeze(1).cpu().numpy().tolist())
            plddts.extend(plddt.squeeze(1).cpu().numpy().tolist())
            gps.extend(gp.mean(1).cpu().numpy().tolist())
            gss.extend(gs.mean(1).cpu().numpy().tolist())

    ys = np.asarray(ys, int)
    ps = np.asarray(ps, float)
    pred = (ps >= 0.5).astype(int)
    idxs = np.asarray(idxs, int)

    tn, fp, fn, tp = confusion_matrix(ys, pred, labels=[0, 1]).ravel()

    metrics = {
        "loss": float(loss_sum / max(1, n_sum)),
        "accuracy": float(accuracy_score(ys, pred)),
        "roc_auc": float(roc_auc_score(ys, ps)),
        "pr_auc": float(average_precision_score(ys, ps)),
        "f1": float(f1_score(ys, pred, zero_division=0)),
        "precision": float(precision_score(ys, pred, zero_division=0)),
        "recall": float(recall_score(ys, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(ys, pred)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "structure_available_fraction": float(np.mean(avs)),
        "plddt_mean": float(np.mean(plddts)),
        "phys_gate_mean": float(np.mean(gps)),
        "struct_gate_mean": float(np.mean(gss)),
    }
    return metrics, ys, ps, pred, idxs, avs, plddts, gps, gss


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

    out_dir = (
        root / "outputs/d2deep_physchem_structure_v2"
        / f"{args.protocol}_seed{args.seed}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = np.load(d2d_path)
    xd = d["X"].astype(np.float32)
    y = d["y"].astype(np.int64)
    row_ids = d["row_ids"].astype(np.int64)

    pool = pd.read_csv(pool_path).reset_index(drop=True)
    required = ["d2deep_row_id", "label", BURIAL_COLUMN, PLDDT_COLUMN] + PHYS_COLUMNS
    missing = [c for c in required if c not in pool.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if xd.shape != (6608, 2200) or len(pool) != 6608:
        raise ValueError("Expected exact 6608-row D2Deep training pool.")

    if not np.array_equal(
        pd.to_numeric(pool["d2deep_row_id"]).to_numpy(np.int64), row_ids
    ):
        raise AssertionError("d2deep_row_id mismatch.")
    if not np.array_equal(
        pd.to_numeric(pool["label"]).to_numpy(np.int64), y
    ):
        raise AssertionError("label mismatch.")

    split_npz = np.load(split_path)
    train_idx, val_idx = get_indices(split_npz, args.protocol)

    xp_raw = (
        pool[PHYS_COLUMNS]
        .apply(pd.to_numeric, errors="raise")
        .to_numpy(np.float32)
    )
    phys_scaler = StandardScaler().fit(xp_raw[train_idx])
    xp = phys_scaler.transform(xp_raw).astype(np.float32)

    xb, plddt, avail, struct_info = preprocess_structure(pool, train_idx)
    struct_info.update({
        "available_total": int(avail.sum()),
        "available_train": int(avail[train_idx].sum()),
        "available_val": int(avail[val_idx].sum()),
        "mean_plddt_train_available": float(
            plddt[train_idx][avail[train_idx].reshape(-1) > 0].mean()
        ),
        "mean_plddt_val_available": float(
            plddt[val_idx][avail[val_idx].reshape(-1) > 0].mean()
        ),
    })

    (out_dir / "structure_v2_preprocessing.json").write_text(
        json.dumps(struct_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    def make_ds(idx):
        return TensorDataset(
            torch.from_numpy(xd[idx]),
            torch.from_numpy(xp[idx]),
            torch.from_numpy(xb[idx]),
            torch.from_numpy(plddt[idx]),
            torch.from_numpy(avail[idx]),
            torch.from_numpy(y[idx]).float(),
            torch.from_numpy(idx),
        )

    train_loader = DataLoader(
        make_ds(train_idx), batch_size=args.batch_size,
        shuffle=False, drop_last=True, num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        make_ds(val_idx), batch_size=args.batch_size,
        shuffle=False, drop_last=False, num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available()
    )

    model = Model().to(device)
    model.apply(init_weights)
    with torch.no_grad():
        model.alpha_phys.fill_(0.1)
        model.alpha_struct.fill_(0.1)

    loss_fn = nn.BCEWithLogitsLoss()
    opt = build_optimizer(model, args.lr)
    sched = build_scheduler(
        opt, args.warmup_steps, len(train_loader) * args.epochs
    )

    print("=" * 96)
    print("STEP 15 - STRUCTURE V2: BURIAL SIGNAL + pLDDT RELIABILITY")
    print("=" * 96)
    print(f"Protocol:                     {args.protocol}")
    print(f"Device:                       {device}")
    print(f"Train / Val rows:             {len(train_idx)} / {len(val_idx)}")
    print("Biological structure signal:  burial_weight")
    print("Structure reliability:        pLDDT")
    print(f"Structure available total:     {struct_info['available_total']} / 6608")
    print(f"Structure available train:     {struct_info['available_train']} / {len(train_idx)}")
    print(f"Structure available val:       {struct_info['available_val']} / {len(val_idx)}")
    print(
        f"Mean pLDDT train/val:          "
        f"{struct_info['mean_plddt_train_available']:.4f} / "
        f"{struct_info['mean_plddt_val_available']:.4f}"
    )
    print()

    history = []
    best_loss = float("inf")
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, n_sum = 0.0, 0
        train_y, train_p = [], []

        for xd_b, xp_b, xb_b, plddt_b, av_b, y_b, _ in train_loader:
            xd_b, xp_b, xb_b = xd_b.to(device), xp_b.to(device), xb_b.to(device)
            plddt_b, av_b, y_b = plddt_b.to(device), av_b.to(device), y_b.to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(xd_b, xp_b, xb_b, plddt_b, av_b)
            loss = loss_fn(logits, y_b.view(-1, 1))
            loss.backward()
            opt.step()
            sched.step()

            n = y_b.size(0)
            loss_sum += loss.item() * n
            n_sum += n
            train_y.extend(y_b.detach().cpu().numpy().tolist())
            train_p.extend(
                torch.sigmoid(logits).squeeze(1).detach().cpu().numpy().tolist()
            )

        train_y = np.asarray(train_y, int)
        train_p = np.asarray(train_p, float)
        train_loss = loss_sum / max(1, n_sum)
        train_acc = accuracy_score(train_y, (train_p >= 0.5).astype(int))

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
            "alpha_struct": float(model.alpha_struct.detach().cpu()),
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
            }, out_dir / "best_model.pt")

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"val loss {vm['loss']:.5f} | AUC {vm['roc_auc']:.4f} | "
            f"PR-AUC {vm['pr_auc']:.4f} | F1 {vm['f1']:.4f} | "
            f"MCC {vm['mcc']:.4f} | "
            f"aP {model.alpha_phys.detach().cpu().item():.4f} | "
            f"aS {model.alpha_struct.detach().cpu().item():.4f}"
        )

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    ckpt = torch.load(out_dir / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    fm, labels, probs, pred, idxs, avs, plddts, gps, gss = evaluate(
        model, val_loader, loss_fn, device
    )
    fm.update({
        "best_epoch": int(best_epoch),
        "protocol": args.protocol,
        "seed": args.seed,
        "alpha_phys": float(model.alpha_phys.detach().cpu()),
        "alpha_struct": float(model.alpha_struct.detach().cpu()),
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
        "structure_available": avs,
        "plddt_reliability": plddts,
        "phys_gate_mean": gps,
        "struct_gate_mean": gss,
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
    print(
        f"Confusion matrix TN/FP/FN/TP: "
        f"{fm['tn']}/{fm['fp']}/{fm['fn']}/{fm['tp']}"
    )
    print(f"Structure available (val):     {fm['structure_available_fraction']:.4f}")
    print(f"Mean pLDDT reliability (val):  {fm['plddt_mean']:.4f}")
    print(f"Phys gate mean:                {fm['phys_gate_mean']:.4f}")
    print(f"Structure gate mean:           {fm['struct_gate_mean']:.4f}")
    print(f"Learned alpha_phys:            {fm['alpha_phys']:.4f}")
    print(f"Learned alpha_struct:          {fm['alpha_struct']:.4f}")


if __name__ == "__main__":
    main()
