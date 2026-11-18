#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
28b_train_structure_reliability_conditioner.py

Stage 28B — Revised ProteoCast structural context.

Why revise Stage 28A?
---------------------
Stage 28A treated both burial_weight and pLDDT as direct predictive features.
Its best checkpoint occurred at epoch 1 and produced only negligible ranking
gains with no threshold-metric change.

Biologically, pLDDT is better interpreted as STRUCTURAL RELIABILITY rather
than as a direct pathogenicity signal. Therefore Stage 28B uses:

    structural signal      = standardized burial_weight
    structural reliability = pLDDT in [0,1]

Frozen previous model
---------------------
BioPhys + Local Evolution:

    r_prev = r_phys + r_evo
    z_prev = z_d2deep + 0.2 * tanh(r_prev)

Revised structural residual
---------------------------
    r_struct =
        availability
        * plddt_reliability
        * (w_burial * burial_weight_z + b_struct)

    z_new =
        z_d2deep
        + 0.2 * tanh(r_phys + r_evo + r_struct)

Only TWO new trainable parameters:
    1 burial coefficient + 1 bias

Both start at zero, so epoch 0 is exactly the frozen
BioPhys + Local Evolution baseline.

Run
---
python scripts/28b_train_structure_reliability_conditioner.py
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
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, burial_z, plddt_reliability, availability):
        raw = self.linear(burial_z)
        return availability * plddt_reliability * raw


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
        raise RuntimeError(f"PhysChem 15->1 weight candidates: {[k for k,_ in candidates]}")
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


def normalize_plddt_to_01(raw):
    """
    Accept either already-normalized [0,1] pLDDT or conventional [0,100].
    """
    x = raw.astype(np.float64).copy()
    finite = x[np.isfinite(x)]
    if len(finite) == 0:
        return x, "unknown"

    maxv = float(np.max(finite))
    if maxv <= 1.5:
        scale_mode = "already_0_1"
    elif maxv <= 100.5:
        x = x / 100.0
        scale_mode = "divided_by_100"
    else:
        raise ValueError(f"Unexpected pLDDT range; max={maxv}")

    return np.clip(x, 0.0, 1.0), scale_mode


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

    d2_ckpt = d2_dir/"best_model.pt"
    d2_val = d2_dir/"validation_predictions.csv"
    phys_ckpt = phys_dir/"best_model.pt"
    phys_val = phys_dir/"validation_predictions.csv"
    evo_ckpt = evo_dir/"best_evolution_conditioner.pt"
    evo_prep = evo_dir/"evolution_preprocessing.json"
    evo_val = evo_dir/"validation_predictions.csv"

    for p in [pool_path,feat_path,split_path,d2_ckpt,phys_ckpt,evo_ckpt,evo_prep,evo_val]:
        if not p.exists():
            raise FileNotFoundError(p)

    out = root/"outputs/final"/f"seed{args.model_seed}"/"proteocast_structure_v2"/tag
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

    splits = np.load(split_path)
    tr, va = get_indices(splits, args.protocol)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Frozen D2Deep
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

    # Frozen PhysChem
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

    # Frozen evolution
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

    z_prev = z_d2 + args.strength*np.tanh(r_phys+r_evo)
    p_prev = sigmoid_np(z_prev)

    ev = pd.read_csv(evo_val)
    idxe = pd.to_numeric(ev["training_row_index"], errors="raise").to_numpy(np.int64)
    stored_e = pd.to_numeric(ev["BioPhys_LocalEvolution_probability"], errors="raise").to_numpy(float)
    evo_err = float(np.max(np.abs(p_prev[idxe]-stored_e)))
    if evo_err > 2e-5:
        raise AssertionError(f"Evolution reconstruction error={evo_err}")

    # Structure: burial = biological signal; pLDDT = reliability
    burial_raw = pd.to_numeric(pool[BURIAL_COL], errors="coerce").to_numpy(np.float64)
    plddt_raw = pd.to_numeric(pool[PLDDT_COL], errors="coerce").to_numpy(np.float64)
    plddt01, plddt_mode = normalize_plddt_to_01(plddt_raw)

    struct_avail = (np.isfinite(burial_raw) & np.isfinite(plddt01)).astype(np.float32)

    observed = burial_raw[tr]
    observed = observed[np.isfinite(observed)]
    med = float(np.median(observed))
    mean = float(np.mean(observed))
    std = float(np.std(observed))
    if std < 1e-12:
        std = 1.0

    burial = burial_raw.copy()
    burial[~np.isfinite(burial)] = med
    burial_z = ((burial-mean)/std).astype(np.float32).reshape(-1,1)

    reliability = plddt01.copy()
    reliability[~np.isfinite(reliability)] = 0.0
    reliability = reliability.astype(np.float32).reshape(-1,1)

    prep = {
        "signal": BURIAL_COL,
        "reliability": PLDDT_COL,
        "plddt_scale_mode": plddt_mode,
        "burial_training_median": med,
        "burial_training_mean": mean,
        "burial_training_std": std,
        "available_total": int(struct_avail.sum()),
        "available_train": int(struct_avail[tr].sum()),
        "available_val": int(struct_avail[va].sum()),
        "formula": "availability * plddt_reliability * (w*burial_z + b)"
    }
    (out/"structure_preprocessing.json").write_text(
        json.dumps(prep, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    model = StructureReliabilityConditioner().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    loss_fn = nn.BCEWithLogitsLoss()

    btr = torch.from_numpy(burial_z[tr]).to(device)
    ptr = torch.from_numpy(reliability[tr]).to(device)
    atr = torch.from_numpy(struct_avail[tr].reshape(-1,1)).to(device)
    ytr = torch.from_numpy(y[tr].astype(np.float32).reshape(-1,1)).to(device)
    zdtr = torch.from_numpy(z_d2[tr].astype(np.float32).reshape(-1,1)).to(device)
    rprevtr = torch.from_numpy((r_phys[tr]+r_evo[tr]).astype(np.float32).reshape(-1,1)).to(device)

    bva = torch.from_numpy(burial_z[va]).to(device)
    pva_rel = torch.from_numpy(reliability[va]).to(device)
    ava = torch.from_numpy(struct_avail[va].reshape(-1,1)).to(device)
    yva = torch.from_numpy(y[va].astype(np.float32).reshape(-1,1)).to(device)
    zdva = torch.from_numpy(z_d2[va].astype(np.float32).reshape(-1,1)).to(device)
    rprevva = torch.from_numpy((r_phys[va]+r_evo[va]).astype(np.float32).reshape(-1,1)).to(device)

    baseline_loss = bce_logits(y[va], z_prev[va])
    best_loss = baseline_loss
    best_epoch = 0
    best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    noimp = 0
    history = []

    for epoch in range(1,args.epochs+1):
        model.train()
        opt.zero_grad(set_to_none=True)
        rs = model(btr, ptr, atr)
        z = zdtr + args.strength*torch.tanh(rprevtr+rs)
        loss = loss_fn(z,ytr)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            rsv = model(bva,pva_rel,ava)
            zv = zdva + args.strength*torch.tanh(rprevva+rsv)
            vloss = float(loss_fn(zv,yva).cpu().item())
            pvnew = torch.sigmoid(zv).squeeze(1).cpu().numpy()

        vm = metrics(y[va],pvnew)
        history.append({
            "epoch":epoch,
            "train_loss":float(loss.detach().cpu().item()),
            "val_loss":vloss,
            "val_roc_auc":vm["roc_auc"],
            "val_pr_auc":vm["pr_auc"],
            "val_f1":vm["f1"],
            "val_mcc":vm["mcc"],
            "burial_weight_coefficient":float(model.linear.weight.detach().cpu().reshape(-1)[0]),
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

    pd.DataFrame(history).to_csv(out/"history.csv",index=False)
    model.load_state_dict(best_state)
    torch.save({
        "epoch":best_epoch,
        "model_state_dict":best_state,
        "formula":"availability * plddt * (w*burial_z + b)",
        "strength":args.strength
    },out/"best_structure_reliability_conditioner.pt")

    model.eval()
    with torch.no_grad():
        rsall = model(
            torch.from_numpy(burial_z).to(device),
            torch.from_numpy(reliability).to(device),
            torch.from_numpy(struct_avail.reshape(-1,1)).to(device)
        ).squeeze(1).cpu().numpy().astype(np.float64)

    znew = z_d2 + args.strength*np.tanh(r_phys+r_evo+rsall)
    pnew = sigmoid_np(znew)

    md2 = metrics(y[va],p_d2[va])
    mp = metrics(y[va],p_phys[va])
    me = metrics(y[va],p_prev[va])
    mn = metrics(y[va],pnew[va])

    order = ["roc_auc","pr_auc","f1","mcc","accuracy","precision","recall","specificity"]
    comp = pd.DataFrame([{
        "metric":m,
        "D2Deep":md2[m],
        "BioPhys-D2Deep":mp[m],
        "BioPhys+LocalEvolution":me[m],
        "BioPhys+Evolution+StructureV2":mn[m],
        "delta_vs_Evolution":mn[m]-me[m],
        "delta_vs_D2Deep":mn[m]-md2[m],
    } for m in order])
    comp.to_csv(out/"comparison.csv",index=False)

    w = float(model.linear.weight.detach().cpu().reshape(-1)[0])
    b = float(model.linear.bias.detach().cpu().reshape(-1)[0])
    pd.DataFrame([
        {"parameter":"burial_weight_z","value":w},
        {"parameter":"bias","value":b},
    ]).to_csv(out/"structure_coefficients.csv",index=False)

    pd.DataFrame({
        "training_row_index":va,
        "d2deep_row_id":row_ids[va],
        "label":y[va],
        "structure_available":struct_avail[va].astype(int),
        "burial_weight":burial_raw[va],
        "plddt_reliability":reliability[va].reshape(-1),
        "D2Deep_probability":p_d2[va],
        "BioPhys_probability":p_phys[va],
        "BioPhys_LocalEvolution_probability":p_prev[va],
        "BioPhys_Evolution_StructureV2_probability":pnew[va],
        "structure_raw_direction":rsall[va],
        "delta_probability_vs_Evolution":pnew[va]-p_prev[va],
    }).to_csv(out/"validation_predictions.csv",index=False)

    result = {
        "experiment":"Structure V2: burial signal gated by pLDDT reliability",
        "protocol":args.protocol,
        "split_seed":args.split_seed,
        "model_seed":args.model_seed,
        "strength":args.strength,
        "new_trainable_parameters":2,
        "best_epoch":best_epoch,
        "baseline_epoch0_val_loss":baseline_loss,
        "best_val_loss":best_loss,
        "structure_available_train":int(struct_avail[tr].sum()),
        "structure_available_val":int(struct_avail[va].sum()),
        "sanity_checks":{
            "d2deep_reconstruction_max_error":d2_err,
            "physchem_reconstruction_max_error":phys_err,
            "evolution_reconstruction_max_error":evo_err,
        },
        "D2Deep":md2,
        "BioPhys-D2Deep":mp,
        "BioPhys+LocalEvolution":me,
        "BioPhys+Evolution+StructureV2":mn,
        "burial_coefficient":w,
        "structure_bias":b,
    }
    (out/"metrics.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")

    print()
    print("="*126)
    print("STAGE 28B — STRUCTURE RELIABILITY CONDITIONING RESULT")
    print("="*126)
    print(f"Protocol:                         {args.protocol}")
    print(f"Split seed / model seed:          {args.split_seed} / {args.model_seed}")
    print(f"Structure available train:        {int(struct_avail[tr].sum())}/{len(tr)}")
    print(f"Structure available val:          {int(struct_avail[va].sum())}/{len(va)}")
    print("New trainable parameters:         2")
    print(f"Best epoch:                       {best_epoch}")
    print(f"Epoch-0 previous-model val loss:  {baseline_loss:.6f}")
    print(f"Best val loss:                    {best_loss:.6f}")
    print()
    print("PERFORMANCE")
    print("-"*126)
    print(comp.to_string(index=False))
    print()
    print("LEARNED STRUCTURE PARAMETERS")
    print("-"*126)
    print(f"burial_weight_z coefficient: {w:+.6f}")
    print(f"bias:                        {b:+.6f}")
    print("pLDDT role:                  reliability multiplier, NOT direct pathogenicity feature")
    print()
    print("SANITY CHECKS")
    print("-"*126)
    print(f"D2Deep reconstruction max error : {d2_err}")
    print(f"PhysChem reconstruction max error: {phys_err}")
    print(f"Evolution reconstruction max error: {evo_err}")
    print("="*126)


if __name__ == "__main__":
    main()
