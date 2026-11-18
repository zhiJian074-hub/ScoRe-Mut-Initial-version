#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
29a_train_region_reliability_conditioner.py

Stage 29A — Add ProteoCast regional context to the frozen
BioPhys + Local Evolution + StructureV2 model.

Fixed development setting
-------------------------
protocol       = mutation_grouped
split_seed     = 42
model_seed     = 45
strength       = 0.2

Frozen previous model
---------------------
r_prev = r_phys + r_evo + r_struct

z_prev = z_d2deep + 0.2 * tanh(r_prev)

Regional context
----------------
Biological regional signal:
    gemme_segment_mean

Regional reliability:
    plddt_segment_mean

r_region =
    availability_region
    * plddt_segment_mean
    * (w_region * gemme_segment_mean_z + b_region)

z_new =
    z_d2deep
    + 0.2 * tanh(r_phys + r_evo + r_struct + r_region)

Only TWO new trainable parameters:
    1 regional signal coefficient + 1 bias

Both are initialized to zero, so epoch 0 is EXACTLY the frozen
BioPhys + Local Evolution + StructureV2 model.

Why not use segment_state yet?
------------------------------
Stage 29A isolates the continuous regional signal first.
gemme_segment_state and plddt_segment_state are retained for later
categorical/interaction experiments if the continuous regional context
shows value.

Run
---
python scripts/29a_train_region_reliability_conditioner.py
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


D2DEEP_DIM = 2200
H1 = 4096
H2 = 2048
DROPOUT = 0.3

PROPERTIES = [
    "steric_parameter",
    "polarizability",
    "volume",
    "hydrophobicity",
    "isoelectric_pt",
]
PHYS_COLS = []
for p in PROPERTIES:
    PHYS_COLS += [f"WT_{p}", f"MUT_{p}", f"DELTA_{p}"]

EVOL_CONT_COLS = ["gemme_variant_score", "gemme_mean"]
CONF_COL = "local_confidence"

BURIAL_COL = "burial_weight"
PLDDT_COL = "plddt"

REGION_SIGNAL = "gemme_segment_mean"
REGION_RELIABILITY = "plddt_segment_mean"

DEFAULT_PROTOCOL = "mutation_grouped"
DEFAULT_SPLIT_SEED = 42
DEFAULT_MODEL_SEED = 45
DEFAULT_STRENGTH = 0.2
DEFAULT_EPOCHS = 500
DEFAULT_LR = 0.01
DEFAULT_PATIENCE = 80
THRESHOLD = 0.5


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


class EvolutionConditioner(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 1)

    def forward(self, x_evo, availability):
        return availability * self.linear(x_evo)


class StructureReliabilityConditioner(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, burial_z, plddt_reliability, availability):
        return availability * plddt_reliability * self.linear(burial_z)


class RegionReliabilityConditioner(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, region_z, region_reliability, availability):
        return availability * region_reliability * self.linear(region_z)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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


def sigmoid_np(x):
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-x))


def bool_to_float(series):
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(np.float32).to_numpy()

    num = pd.to_numeric(series, errors="coerce")
    if num.notna().sum() == series.notna().sum():
        return (num.fillna(0).to_numpy(np.float32) > 0).astype(np.float32)

    true_set = {"true", "t", "yes", "y", "1"}
    false_set = {"false", "f", "no", "n", "0", "", "nan", "none", "<na>"}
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
            raise ValueError(f"Unrecognized boolean: {v!r}")
    return np.asarray(out, dtype=np.float32)


def metrics(y, p):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    pred = (p >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "mcc": float(matthews_corrcoef(y, pred)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def bce_logits(y, z):
    y = np.asarray(y, np.float64)
    z = np.asarray(z, np.float64)
    return float(np.mean(np.maximum(z, 0) - z*y + np.log1p(np.exp(-np.abs(z)))))


def infer_logits(model, X, device, batch_size=256):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[s:s+batch_size]).to(device)
            out.append(model(xb).squeeze(1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def extract_physchem_linear_state(path):
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt)
    candidates = [
        (k, v) for k, v in state.items()
        if torch.is_tensor(v) and tuple(v.shape) == (1, 15)
    ]
    if len(candidates) != 1:
        raise RuntimeError(f"PhysChem 15->1 candidates: {[k for k,_ in candidates]}")
    wk, wt = candidates[0]
    bk = wk.rsplit(".", 1)[0] + ".bias"
    if bk not in state:
        raise RuntimeError(f"Missing PhysChem bias {bk}")
    w = wt.detach().cpu().numpy().reshape(15).astype(np.float64)
    b = float(state[bk].detach().cpu().reshape(-1)[0].item())
    return w, b


def build_evolution_features(pool, prep_path):
    prep = json.loads(prep_path.read_text(encoding="utf-8"))
    raw = pool[EVOL_CONT_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
    avail = np.isfinite(raw).all(axis=1).astype(np.float32)
    x = raw.copy()

    for j, col in enumerate(EVOL_CONT_COLS):
        info = prep["fields"][col]
        med = float(info["median_for_missing"])
        mean = float(info["mean"])
        std = float(info["std"])
        if std < 1e-12:
            std = 1.0
        miss = ~np.isfinite(x[:, j])
        x[miss, j] = med
        x[:, j] = (x[:, j] - mean) / std

    conf = bool_to_float(pool[CONF_COL])
    X = np.column_stack([x, conf]).astype(np.float32)
    return X, avail


def normalize_01(raw, name):
    x = raw.astype(np.float64).copy()
    finite = x[np.isfinite(x)]
    if len(finite) == 0:
        return x, "unknown"

    maxv = float(np.max(finite))
    if maxv <= 1.5:
        mode = "already_0_1"
    elif maxv <= 100.5:
        x = x / 100.0
        mode = "divided_by_100"
    else:
        raise ValueError(f"Unexpected {name} range; max={maxv}")
    return np.clip(x, 0.0, 1.0), mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--protocol",
                    choices=["row_stratified","mutation_grouped","canonical_grouped"],
                    default=DEFAULT_PROTOCOL)
    ap.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    ap.add_argument("--model-seed", type=int, default=DEFAULT_MODEL_SEED)
    ap.add_argument("--strength", type=float, default=DEFAULT_STRENGTH)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    args = ap.parse_args()

    root = args.project_root.resolve()
    seed_all(args.model_seed)
    tag = f"{args.protocol}_split{args.split_seed}_model{args.model_seed}"

    pool_path = root/"data/processed/training/d2deep_training_pool_2200.csv"
    feat_path = root/"data/features/d2deep/d2deep_official_2200.npz"
    split_path = root/"data/processed/splits"/f"d2deep_split_indices_seed{args.split_seed}.npz"

    d2_dir = root/"outputs/training_v2/original_d2deep"/tag
    phys_dir = root/"outputs/training_v3/physchem_linear_residual"/tag
    evo_dir = root/"outputs/final"/f"seed{args.model_seed}"/"proteocast_local_evolution"/tag
    struct_dir = root/"outputs/final"/f"seed{args.model_seed}"/"proteocast_structure_v2"/tag

    d2_ckpt = d2_dir/"best_model.pt"
    d2_val = d2_dir/"validation_predictions.csv"
    phys_ckpt = phys_dir/"best_model.pt"
    phys_val = phys_dir/"validation_predictions.csv"
    evo_ckpt = evo_dir/"best_evolution_conditioner.pt"
    evo_prep = evo_dir/"evolution_preprocessing.json"
    evo_val = evo_dir/"validation_predictions.csv"
    struct_ckpt = struct_dir/"best_structure_reliability_conditioner.pt"
    struct_prep = struct_dir/"structure_preprocessing.json"
    struct_val = struct_dir/"validation_predictions.csv"

    for p in [pool_path,feat_path,split_path,d2_ckpt,d2_val,phys_ckpt,phys_val,
              evo_ckpt,evo_prep,evo_val,struct_ckpt,struct_prep,struct_val]:
        if not p.exists():
            raise FileNotFoundError(p)

    out = root/"outputs/final"/f"seed{args.model_seed}"/"proteocast_region"/tag
    out.mkdir(parents=True, exist_ok=True)

    pool = pd.read_csv(pool_path).reset_index(drop=True)
    d = np.load(feat_path)
    Xd = d["X"].astype(np.float32)
    y = d["y"].astype(np.int64)
    row_ids = d["row_ids"].astype(np.int64)

    if Xd.shape != (6608,2200) or len(pool) != 6608:
        raise ValueError("Expected 6608 x 2200 data.")
    if not np.array_equal(pd.to_numeric(pool["d2deep_row_id"], errors="raise").to_numpy(np.int64), row_ids):
        raise AssertionError("row id mismatch")
    if not np.array_equal(pd.to_numeric(pool["label"], errors="raise").to_numpy(np.int64), y):
        raise AssertionError("label mismatch")

    for c in [REGION_SIGNAL, REGION_RELIABILITY, BURIAL_COL, PLDDT_COL] + EVOL_CONT_COLS + [CONF_COL] + PHYS_COLS:
        if c not in pool.columns:
            raise ValueError(f"Missing column {c}")

    splits = np.load(split_path)
    tr, va = get_indices(splits, args.protocol)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # D2Deep
    d2_model = OriginalD2Deep().to(device)
    d2_obj = torch.load(d2_ckpt, map_location=device)
    d2_model.load_state_dict(d2_obj["model_state_dict"])
    z_d2 = infer_logits(d2_model, Xd, device)
    p_d2 = sigmoid_np(z_d2)

    dv = pd.read_csv(d2_val)
    idx = pd.to_numeric(dv["training_row_index"], errors="raise").to_numpy(np.int64)
    stored = pd.to_numeric(dv["probability"], errors="raise").to_numpy(float)
    d2_err = float(np.max(np.abs(p_d2[idx]-stored)))
    if d2_err > 2e-5:
        raise AssertionError(f"D2Deep reconstruction error={d2_err}")

    # PhysChem
    Xp_raw = pool[PHYS_COLS].apply(pd.to_numeric, errors="raise").to_numpy(np.float64)
    scaler = StandardScaler().fit(Xp_raw[tr])
    Xp = scaler.transform(Xp_raw)
    wp, bp = extract_physchem_linear_state(phys_ckpt)
    r_phys = Xp @ wp + bp
    z_phys = z_d2 + args.strength*np.tanh(r_phys)
    p_phys = sigmoid_np(z_phys)

    pv = pd.read_csv(phys_val)
    idxp = pd.to_numeric(pv["training_row_index"], errors="raise").to_numpy(np.int64)
    raw_stored = pd.to_numeric(pv["raw_delta"], errors="raise").to_numpy(float)
    phys_err = float(np.max(np.abs(r_phys[idxp]-raw_stored)))
    if phys_err > 2e-5:
        raise AssertionError(f"PhysChem reconstruction error={phys_err}")

    # Evolution
    Xe, evo_avail = build_evolution_features(pool, evo_prep)
    evo_model = EvolutionConditioner().to(device)
    evo_obj = torch.load(evo_ckpt, map_location=device)
    evo_model.load_state_dict(evo_obj["model_state_dict"])
    evo_model.eval()
    with torch.no_grad():
        r_evo = evo_model(
            torch.from_numpy(Xe).to(device),
            torch.from_numpy(evo_avail.reshape(-1,1)).to(device)
        ).squeeze(1).cpu().numpy().astype(np.float64)

    z_evo = z_d2 + args.strength*np.tanh(r_phys+r_evo)
    p_evo = sigmoid_np(z_evo)

    ev = pd.read_csv(evo_val)
    idxe = pd.to_numeric(ev["training_row_index"], errors="raise").to_numpy(np.int64)
    stored_e = pd.to_numeric(ev["BioPhys_LocalEvolution_probability"], errors="raise").to_numpy(float)
    evo_err = float(np.max(np.abs(p_evo[idxe]-stored_e)))
    if evo_err > 2e-5:
        raise AssertionError(f"Evolution reconstruction error={evo_err}")

    # StructureV2 reconstruction
    sprep = json.loads(struct_prep.read_text(encoding="utf-8"))
    burial_raw = pd.to_numeric(pool[BURIAL_COL], errors="coerce").to_numpy(np.float64)
    plddt_raw = pd.to_numeric(pool[PLDDT_COL], errors="coerce").to_numpy(np.float64)
    plddt01, _ = normalize_01(plddt_raw, PLDDT_COL)

    struct_avail = (np.isfinite(burial_raw) & np.isfinite(plddt01)).astype(np.float32)
    med = float(sprep["burial_training_median"])
    mean = float(sprep["burial_training_mean"])
    std = float(sprep["burial_training_std"])
    if std < 1e-12:
        std = 1.0

    burial = burial_raw.copy()
    burial[~np.isfinite(burial)] = med
    burial_z = ((burial-mean)/std).astype(np.float32).reshape(-1,1)
    plddt01[~np.isfinite(plddt01)] = 0.0
    struct_rel = plddt01.astype(np.float32).reshape(-1,1)

    struct_model = StructureReliabilityConditioner().to(device)
    sobj = torch.load(struct_ckpt, map_location=device)
    struct_model.load_state_dict(sobj["model_state_dict"])
    struct_model.eval()

    with torch.no_grad():
        r_struct = struct_model(
            torch.from_numpy(burial_z).to(device),
            torch.from_numpy(struct_rel).to(device),
            torch.from_numpy(struct_avail.reshape(-1,1)).to(device)
        ).squeeze(1).cpu().numpy().astype(np.float64)

    z_prev = z_d2 + args.strength*np.tanh(r_phys+r_evo+r_struct)
    p_prev = sigmoid_np(z_prev)

    sv = pd.read_csv(struct_val)
    idxs = pd.to_numeric(sv["training_row_index"], errors="raise").to_numpy(np.int64)
    stored_s = pd.to_numeric(
        sv["BioPhys_Evolution_StructureV2_probability"], errors="raise"
    ).to_numpy(float)
    struct_err = float(np.max(np.abs(p_prev[idxs]-stored_s)))
    if struct_err > 2e-5:
        raise AssertionError(f"StructureV2 reconstruction error={struct_err}")

    # Region preprocessing
    region_raw = pd.to_numeric(pool[REGION_SIGNAL], errors="coerce").to_numpy(np.float64)
    region_rel_raw = pd.to_numeric(pool[REGION_RELIABILITY], errors="coerce").to_numpy(np.float64)
    region_rel01, rel_mode = normalize_01(region_rel_raw, REGION_RELIABILITY)

    region_avail = (np.isfinite(region_raw) & np.isfinite(region_rel01)).astype(np.float32)

    obs = region_raw[tr]
    obs = obs[np.isfinite(obs)]
    if len(obs) == 0:
        raise ValueError("No observed training regional signal.")

    rmed = float(np.median(obs))
    rmean = float(np.mean(obs))
    rstd = float(np.std(obs))
    if rstd < 1e-12:
        rstd = 1.0

    region_fill = region_raw.copy()
    region_fill[~np.isfinite(region_fill)] = rmed
    region_z = ((region_fill-rmean)/rstd).astype(np.float32).reshape(-1,1)

    region_rel01[~np.isfinite(region_rel01)] = 0.0
    region_rel = region_rel01.astype(np.float32).reshape(-1,1)

    prep = {
        "signal": REGION_SIGNAL,
        "reliability": REGION_RELIABILITY,
        "reliability_scale_mode": rel_mode,
        "signal_training_median": rmed,
        "signal_training_mean": rmean,
        "signal_training_std": rstd,
        "available_total": int(region_avail.sum()),
        "available_train": int(region_avail[tr].sum()),
        "available_val": int(region_avail[va].sum()),
        "formula": "availability * plddt_segment_mean * (w*gemme_segment_mean_z + b)",
        "segment_state_policy": "not used in Stage29A; reserved for later interaction/categorical experiment",
    }
    (out/"region_preprocessing.json").write_text(
        json.dumps(prep, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Train 2 new regional params only
    model = RegionReliabilityConditioner().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    loss_fn = nn.BCEWithLogitsLoss()

    xtr = torch.from_numpy(region_z[tr]).to(device)
    reltr = torch.from_numpy(region_rel[tr]).to(device)
    atr = torch.from_numpy(region_avail[tr].reshape(-1,1)).to(device)
    ytr = torch.from_numpy(y[tr].astype(np.float32).reshape(-1,1)).to(device)
    zdtr = torch.from_numpy(z_d2[tr].astype(np.float32).reshape(-1,1)).to(device)
    rprevtr = torch.from_numpy(
        (r_phys[tr]+r_evo[tr]+r_struct[tr]).astype(np.float32).reshape(-1,1)
    ).to(device)

    xva = torch.from_numpy(region_z[va]).to(device)
    relva = torch.from_numpy(region_rel[va]).to(device)
    ava = torch.from_numpy(region_avail[va].reshape(-1,1)).to(device)
    yva = torch.from_numpy(y[va].astype(np.float32).reshape(-1,1)).to(device)
    zdva = torch.from_numpy(z_d2[va].astype(np.float32).reshape(-1,1)).to(device)
    rprevva = torch.from_numpy(
        (r_phys[va]+r_evo[va]+r_struct[va]).astype(np.float32).reshape(-1,1)
    ).to(device)

    baseline_loss = bce_logits(y[va], z_prev[va])
    best_loss = baseline_loss
    best_epoch = 0
    best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    noimp = 0
    hist = []

    for epoch in range(1,args.epochs+1):
        model.train()
        opt.zero_grad(set_to_none=True)

        rr = model(xtr,reltr,atr)
        z = zdtr + args.strength*torch.tanh(rprevtr+rr)
        loss = loss_fn(z,ytr)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            rrv = model(xva,relva,ava)
            zv = zdva + args.strength*torch.tanh(rprevva+rrv)
            vloss = float(loss_fn(zv,yva).cpu().item())
            pvn = torch.sigmoid(zv).squeeze(1).cpu().numpy()

        vm = metrics(y[va],pvn)

        hist.append({
            "epoch":epoch,
            "train_loss":float(loss.detach().cpu().item()),
            "val_loss":vloss,
            "val_roc_auc":vm["roc_auc"],
            "val_pr_auc":vm["pr_auc"],
            "val_f1":vm["f1"],
            "val_mcc":vm["mcc"],
            "region_coefficient":float(model.linear.weight.detach().cpu().reshape(-1)[0]),
            "bias":float(model.linear.bias.detach().cpu().reshape(-1)[0]),
        })

        if vloss < best_loss - 1e-8:
            best_loss = vloss
            best_epoch = epoch
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            noimp = 0
        else:
            noimp += 1

        if epoch == 1 or epoch % 25 == 0 or noimp >= args.patience:
            print(
                f"Epoch {epoch:03d} | train loss {float(loss):.6f} | "
                f"val loss {vloss:.6f} | AUC {vm['roc_auc']:.4f} | "
                f"AUPRC {vm['pr_auc']:.4f} | F1 {vm['f1']:.4f} | MCC {vm['mcc']:.4f}"
            )

        if noimp >= args.patience:
            break

    pd.DataFrame(hist).to_csv(out/"history.csv",index=False)
    model.load_state_dict(best_state)

    torch.save({
        "epoch":best_epoch,
        "model_state_dict":best_state,
        "formula":"availability * plddt_segment_mean * (w*gemme_segment_mean_z + b)",
        "strength":args.strength,
    },out/"best_region_reliability_conditioner.pt")

    model.eval()
    with torch.no_grad():
        rrall = model(
            torch.from_numpy(region_z).to(device),
            torch.from_numpy(region_rel).to(device),
            torch.from_numpy(region_avail.reshape(-1,1)).to(device)
        ).squeeze(1).cpu().numpy().astype(np.float64)

    znew = z_d2 + args.strength*np.tanh(r_phys+r_evo+r_struct+rrall)
    pnew = sigmoid_np(znew)

    md2 = metrics(y[va],p_d2[va])
    mp = metrics(y[va],p_phys[va])
    me = metrics(y[va],p_evo[va])
    ms = metrics(y[va],p_prev[va])
    mn = metrics(y[va],pnew[va])

    order = ["roc_auc","pr_auc","f1","mcc","accuracy","precision","recall","specificity"]
    comp = pd.DataFrame([{
        "metric":m,
        "D2Deep":md2[m],
        "BioPhys-D2Deep":mp[m],
        "BioPhys+Evolution":me[m],
        "BioPhys+Evolution+StructureV2":ms[m],
        "BioPhys+Evolution+StructureV2+Region":mn[m],
        "delta_vs_StructureV2":mn[m]-ms[m],
        "delta_vs_D2Deep":mn[m]-md2[m],
    } for m in order])
    comp.to_csv(out/"comparison.csv",index=False)

    w = float(model.linear.weight.detach().cpu().reshape(-1)[0])
    b = float(model.linear.bias.detach().cpu().reshape(-1)[0])

    pd.DataFrame([
        {"parameter":"gemme_segment_mean_z","value":w},
        {"parameter":"bias","value":b},
    ]).to_csv(out/"region_coefficients.csv",index=False)

    pd.DataFrame({
        "training_row_index":va,
        "d2deep_row_id":row_ids[va],
        "label":y[va],
        "region_available":region_avail[va].astype(int),
        "gemme_segment_mean":region_raw[va],
        "plddt_segment_mean_reliability":region_rel[va].reshape(-1),
        "D2Deep_probability":p_d2[va],
        "BioPhys_probability":p_phys[va],
        "BioPhys_Evolution_probability":p_evo[va],
        "BioPhys_Evolution_StructureV2_probability":p_prev[va],
        "BioPhys_Evolution_StructureV2_Region_probability":pnew[va],
        "region_raw_direction":rrall[va],
        "delta_probability_vs_StructureV2":pnew[va]-p_prev[va],
    }).to_csv(out/"validation_predictions.csv",index=False)

    result = {
        "experiment":"Region V1: GEMME segment signal gated by segment pLDDT reliability",
        "protocol":args.protocol,
        "split_seed":args.split_seed,
        "model_seed":args.model_seed,
        "strength":args.strength,
        "new_trainable_parameters":2,
        "best_epoch":best_epoch,
        "baseline_epoch0_val_loss":baseline_loss,
        "best_val_loss":best_loss,
        "region_available_train":int(region_avail[tr].sum()),
        "region_available_val":int(region_avail[va].sum()),
        "sanity_checks":{
            "d2deep_reconstruction_max_error":d2_err,
            "physchem_reconstruction_max_error":phys_err,
            "evolution_reconstruction_max_error":evo_err,
            "structure_v2_reconstruction_max_error":struct_err,
        },
        "D2Deep":md2,
        "BioPhys-D2Deep":mp,
        "BioPhys+Evolution":me,
        "BioPhys+Evolution+StructureV2":ms,
        "BioPhys+Evolution+StructureV2+Region":mn,
        "region_coefficient":w,
        "region_bias":b,
    }

    (out/"metrics.json").write_text(
        json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    print()
    print("="*136)
    print("STAGE 29A — REGION RELIABILITY CONDITIONING RESULT")
    print("="*136)
    print(f"Protocol:                         {args.protocol}")
    print(f"Split seed / model seed:          {args.split_seed} / {args.model_seed}")
    print(f"Region available train:           {int(region_avail[tr].sum())}/{len(tr)}")
    print(f"Region available val:             {int(region_avail[va].sum())}/{len(va)}")
    print("New trainable parameters:         2")
    print(f"Best epoch:                       {best_epoch}")
    print(f"Epoch-0 previous-model val loss:  {baseline_loss:.6f}")
    print(f"Best val loss:                    {best_loss:.6f}")
    print()
    print("PERFORMANCE")
    print("-"*136)
    print(comp.to_string(index=False))
    print()
    print("LEARNED REGION PARAMETERS")
    print("-"*136)
    print(f"gemme_segment_mean_z coefficient: {w:+.6f}")
    print(f"bias:                            {b:+.6f}")
    print("pLDDT segment role:              reliability multiplier")
    print()
    print("SANITY CHECKS")
    print("-"*136)
    print(f"D2Deep reconstruction max error : {d2_err}")
    print(f"PhysChem reconstruction max error: {phys_err}")
    print(f"Evolution reconstruction max error: {evo_err}")
    print(f"StructureV2 reconstruction error : {struct_err}")
    print("="*136)


if __name__ == "__main__":
    main()
