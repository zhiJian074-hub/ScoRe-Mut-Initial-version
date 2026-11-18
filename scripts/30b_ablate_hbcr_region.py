#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
30b_ablate_hbcr_region.py

Phase II / Stage 30B
Ablation: Is the gain from HBCR caused by LOCAL INTERACTIONS alone,
or does REGIONAL MODULATION add independent value?

This script trains an Interaction-Only Refiner from the same frozen
Phase-I baseline used by Stage 30A:

    Phase-I baseline:
        BioPhys + Local Evolution + StructureV2

Local interaction vector:
    q_local = [
        r_phys,
        r_evo,
        r_struct,
        r_phys*r_evo,
        r_phys*r_struct,
        r_evo*r_struct,
    ]

Interaction-only correction:
    h_local = tanh(W_local q_local + b_local)
    delta_local = tanh(W_out h_local + b_out)

Final:
    z = z_d2deep + strength * tanh(r_base + delta_local)

NO regional input and NO regional gate are used.

Why
---
Stage 30A HBCR improved Phase-I substantially, but that gain could come from:
1) explicit local pairwise interactions, OR
2) regional modulation, OR
3) both.

This ablation isolates (1). Compare its output to Stage 30A:
- if HBCR > InteractionOnly, region adds value;
- if similar, most gain comes from local interaction;
- if InteractionOnly > HBCR, regional modulation is currently harmful.

Zero initialization of the output layer guarantees epoch 0 equals
the Phase-I StructureV2 baseline.

Default development setting:
    mutation_grouped / split42 / model45 / strength0.2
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

LOCAL_DIM = 6
LOCAL_H = 8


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
        x = self.fc1(x); x = self.bn1(x); x = self.drop(x); x = self.relu(x)
        x = self.fc2(x); x = self.bn2(x); x = self.relu(x); x = self.drop(x)
        return self.out(x)


class EvolutionConditioner(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 1)

    def forward(self, x, a):
        return a * self.linear(x)


class StructureReliabilityConditioner(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, burial_z, plddt, a):
        return a * plddt * self.linear(burial_z)


class InteractionOnlyRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.local_encoder = nn.Linear(LOCAL_DIM, LOCAL_H)
        self.output = nn.Linear(LOCAL_H, 1)

        nn.init.xavier_normal_(self.local_encoder.weight)
        nn.init.zeros_(self.local_encoder.bias)

        # exact Phase-I baseline at epoch 0
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, rp, re, rs):
        q = torch.cat([
            rp,
            re,
            rs,
            rp * re,
            rp * rs,
            re * rs,
        ], dim=1)
        h = torch.tanh(self.local_encoder(q))
        delta = torch.tanh(self.output(h))
        return delta, q


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_indices(splits, protocol):
    prefix = {
        "row_stratified": "row",
        "mutation_grouped": "mutation",
        "canonical_grouped": "canonical",
    }[protocol]
    return (
        splits[f"{prefix}_train_idx"].astype(np.int64),
        splits[f"{prefix}_val_idx"].astype(np.int64),
    )


def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


def bool_to_float(series):
    num = pd.to_numeric(series, errors="coerce")
    if num.notna().sum() == series.notna().sum():
        return (num.fillna(0).to_numpy(np.float32) > 0).astype(np.float32)

    out = []
    for v in series:
        if pd.isna(v):
            out.append(0.0)
            continue
        s = str(v).strip().lower()
        if s in {"true","t","yes","y","1"}:
            out.append(1.0)
        elif s in {"false","f","no","n","0","","nan","none","<na>"}:
            out.append(0.0)
        else:
            raise ValueError(f"Unknown boolean {v!r}")
    return np.asarray(out, np.float32)


def normalize_01(raw, name):
    x = raw.astype(np.float64).copy()
    finite = x[np.isfinite(x)]
    if len(finite) == 0:
        return x
    mx = float(finite.max())
    if mx <= 1.5:
        pass
    elif mx <= 100.5:
        x /= 100.0
    else:
        raise ValueError(f"Unexpected {name} range max={mx}")
    return np.clip(x, 0, 1)


def metrics(y, p):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    pred = (p >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y,p)),
        "pr_auc": float(average_precision_score(y,p)),
        "f1": float(f1_score(y,pred,zero_division=0)),
        "mcc": float(matthews_corrcoef(y,pred)),
        "accuracy": float(accuracy_score(y,pred)),
        "precision": float(precision_score(y,pred,zero_division=0)),
        "recall": float(recall_score(y,pred,zero_division=0)),
        "specificity": float(tn/(tn+fp)) if tn+fp else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def bce_logits(y,z):
    y = np.asarray(y,np.float64)
    z = np.asarray(z,np.float64)
    return float(np.mean(np.maximum(z,0)-z*y+np.log1p(np.exp(-np.abs(z)))))


def infer_logits(model,X,device,batch=256):
    out=[]
    model.eval()
    with torch.no_grad():
        for s in range(0,len(X),batch):
            out.append(model(torch.from_numpy(X[s:s+batch]).to(device)).squeeze(1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def extract_phys(path):
    obj=torch.load(path,map_location="cpu")
    state=obj.get("model_state_dict",obj)
    cand=[(k,v) for k,v in state.items() if torch.is_tensor(v) and tuple(v.shape)==(1,15)]
    if len(cand)!=1:
        raise RuntimeError(f"Phys 15->1 candidates={[k for k,_ in cand]}")
    wk,wt=cand[0]
    bk=wk.rsplit(".",1)[0]+".bias"
    return (
        wt.detach().cpu().numpy().reshape(15).astype(np.float64),
        float(state[bk].detach().cpu().reshape(-1)[0].item())
    )


def evo_features(pool,prep_path):
    prep=json.loads(prep_path.read_text(encoding="utf-8"))
    raw=pool[EVOL_CONT_COLS].apply(pd.to_numeric,errors="coerce").to_numpy(np.float64)
    avail=np.isfinite(raw).all(axis=1).astype(np.float32)
    x=raw.copy()
    for j,c in enumerate(EVOL_CONT_COLS):
        info=prep["fields"][c]
        med=float(info["median_for_missing"])
        mean=float(info["mean"])
        std=max(float(info["std"]),1e-12)
        x[~np.isfinite(x[:,j]),j]=med
        x[:,j]=(x[:,j]-mean)/std
    conf=bool_to_float(pool[CONF_COL])
    return np.column_stack([x,conf]).astype(np.float32), avail


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument("--protocol",choices=["row_stratified","mutation_grouped","canonical_grouped"],default=DEFAULT_PROTOCOL)
    ap.add_argument("--split-seed",type=int,default=DEFAULT_SPLIT_SEED)
    ap.add_argument("--model-seed",type=int,default=DEFAULT_MODEL_SEED)
    ap.add_argument("--strength",type=float,default=DEFAULT_STRENGTH)
    ap.add_argument("--epochs",type=int,default=DEFAULT_EPOCHS)
    ap.add_argument("--lr",type=float,default=DEFAULT_LR)
    ap.add_argument("--patience",type=int,default=DEFAULT_PATIENCE)
    args=ap.parse_args()

    root=args.project_root.resolve()
    seed_all(args.model_seed)
    tag=f"{args.protocol}_split{args.split_seed}_model{args.model_seed}"

    pool_path=root/"data/processed/training/d2deep_training_pool_2200.csv"
    feat_path=root/"data/features/d2deep/d2deep_official_2200.npz"
    split_path=root/"data/processed/splits"/f"d2deep_split_indices_seed{args.split_seed}.npz"

    d2_dir=root/"outputs/training_v2/original_d2deep"/tag
    phys_dir=root/"outputs/training_v3/physchem_linear_residual"/tag
    evo_dir=root/"outputs/final"/f"seed{args.model_seed}"/"proteocast_local_evolution"/tag
    struct_dir=root/"outputs/final"/f"seed{args.model_seed}"/"proteocast_structure_v2"/tag
    hbcr_dir=root/"outputs/final"/f"seed{args.model_seed}"/"hierarchical_context_refiner"/tag

    required=[
        pool_path,feat_path,split_path,
        d2_dir/"best_model.pt",
        phys_dir/"best_model.pt",
        evo_dir/"best_evolution_conditioner.pt",
        evo_dir/"evolution_preprocessing.json",
        struct_dir/"best_structure_reliability_conditioner.pt",
        struct_dir/"structure_preprocessing.json",
        struct_dir/"validation_predictions.csv",
        hbcr_dir/"comparison.csv",
    ]
    for p in required:
        if not p.exists():
            raise FileNotFoundError(p)

    out=root/"outputs/final"/f"seed{args.model_seed}"/"hbcr_ablation_interaction_only"/tag
    out.mkdir(parents=True,exist_ok=True)

    pool=pd.read_csv(pool_path).reset_index(drop=True)
    d=np.load(feat_path)
    Xd=d["X"].astype(np.float32)
    y=d["y"].astype(np.int64)
    row_ids=d["row_ids"].astype(np.int64)
    splits=np.load(split_path)
    tr,va=get_indices(splits,args.protocol)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # D2Deep
    d2=OriginalD2Deep().to(device)
    d2.load_state_dict(torch.load(d2_dir/"best_model.pt",map_location=device)["model_state_dict"])
    z_d2=infer_logits(d2,Xd,device)
    p_d2=sigmoid_np(z_d2)

    # Phys
    Xp_raw=pool[PHYS_COLS].apply(pd.to_numeric,errors="raise").to_numpy(np.float64)
    sc=StandardScaler().fit(Xp_raw[tr])
    Xp=sc.transform(Xp_raw)
    wp,bp=extract_phys(phys_dir/"best_model.pt")
    rp=Xp@wp+bp
    p_phys=sigmoid_np(z_d2+args.strength*np.tanh(rp))

    # Evo
    Xe,ae=evo_features(pool,evo_dir/"evolution_preprocessing.json")
    em=EvolutionConditioner().to(device)
    em.load_state_dict(torch.load(evo_dir/"best_evolution_conditioner.pt",map_location=device)["model_state_dict"])
    em.eval()
    with torch.no_grad():
        re=em(torch.from_numpy(Xe).to(device),torch.from_numpy(ae.reshape(-1,1)).to(device)).squeeze(1).cpu().numpy().astype(np.float64)
    p_evo=sigmoid_np(z_d2+args.strength*np.tanh(rp+re))

    # StructureV2
    sp=json.loads((struct_dir/"structure_preprocessing.json").read_text(encoding="utf-8"))
    burial_raw=pd.to_numeric(pool[BURIAL_COL],errors="coerce").to_numpy(np.float64)
    plddt_raw=pd.to_numeric(pool[PLDDT_COL],errors="coerce").to_numpy(np.float64)
    plddt=normalize_01(plddt_raw,PLDDT_COL)
    av=(np.isfinite(burial_raw)&np.isfinite(plddt)).astype(np.float32)

    med=float(sp["burial_training_median"])
    mean=float(sp["burial_training_mean"])
    std=max(float(sp["burial_training_std"]),1e-12)
    burial=burial_raw.copy()
    burial[~np.isfinite(burial)]=med
    burial_z=((burial-mean)/std).astype(np.float32).reshape(-1,1)
    plddt[~np.isfinite(plddt)]=0
    plddt=plddt.astype(np.float32).reshape(-1,1)

    sm=StructureReliabilityConditioner().to(device)
    sm.load_state_dict(torch.load(struct_dir/"best_structure_reliability_conditioner.pt",map_location=device)["model_state_dict"])
    sm.eval()
    with torch.no_grad():
        rs=sm(
            torch.from_numpy(burial_z).to(device),
            torch.from_numpy(plddt).to(device),
            torch.from_numpy(av.reshape(-1,1)).to(device),
        ).squeeze(1).cpu().numpy().astype(np.float64)

    rbase=rp+re+rs
    zbase=z_d2+args.strength*np.tanh(rbase)
    pbase=sigmoid_np(zbase)

    # sanity vs saved StructureV2
    sv=pd.read_csv(struct_dir/"validation_predictions.csv")
    sidx=pd.to_numeric(sv["training_row_index"],errors="raise").to_numpy(np.int64)
    sp_saved=pd.to_numeric(sv["BioPhys_Evolution_StructureV2_probability"],errors="raise").to_numpy(float)
    err=float(np.max(np.abs(pbase[sidx]-sp_saved)))
    if err>2e-5:
        raise AssertionError(f"StructureV2 reconstruction mismatch {err}")

    # Interaction only
    model=InteractionOnlyRefiner().to(device)
    nparams=sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    loss_fn=nn.BCEWithLogitsLoss()

    def col(a,idx):
        return torch.from_numpy(a[idx].astype(np.float32).reshape(-1,1)).to(device)

    rp_tr,re_tr,rs_tr=col(rp,tr),col(re,tr),col(rs,tr)
    rp_va,re_va,rs_va=col(rp,va),col(re,va),col(rs,va)
    zd_tr,zd_va=col(z_d2,tr),col(z_d2,va)
    rb_tr,rb_va=col(rbase,tr),col(rbase,va)
    ytr=torch.from_numpy(y[tr].astype(np.float32).reshape(-1,1)).to(device)
    yva=torch.from_numpy(y[va].astype(np.float32).reshape(-1,1)).to(device)

    base_loss=bce_logits(y[va],zbase[va])
    best_loss=base_loss
    best_epoch=0
    best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    noimp=0
    hist=[]

    for epoch in range(1,args.epochs+1):
        model.train()
        opt.zero_grad(set_to_none=True)
        delta,_=model(rp_tr,re_tr,rs_tr)
        z=zd_tr+args.strength*torch.tanh(rb_tr+delta)
        loss=loss_fn(z,ytr)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            dv,_=model(rp_va,re_va,rs_va)
            zv=zd_va+args.strength*torch.tanh(rb_va+dv)
            vl=float(loss_fn(zv,yva).cpu().item())
            pv=torch.sigmoid(zv).squeeze(1).cpu().numpy()
            dmean=float(dv.abs().mean().cpu().item())

        vm=metrics(y[va],pv)
        hist.append({
            "epoch":epoch,
            "train_loss":float(loss.detach().cpu().item()),
            "val_loss":vl,
            "val_roc_auc":vm["roc_auc"],
            "val_pr_auc":vm["pr_auc"],
            "val_f1":vm["f1"],
            "val_mcc":vm["mcc"],
            "mean_abs_delta_val":dmean,
        })

        if vl<best_loss-1e-8:
            best_loss=vl; best_epoch=epoch
            best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            noimp=0
        else:
            noimp+=1

        if epoch==1 or epoch%25==0 or noimp>=args.patience:
            print(
                f"Epoch {epoch:03d} | train {float(loss):.6f} | val {vl:.6f} | "
                f"AUC {vm['roc_auc']:.4f} | AUPRC {vm['pr_auc']:.4f} | "
                f"F1 {vm['f1']:.4f} | MCC {vm['mcc']:.4f} | |delta| {dmean:.4f}"
            )
        if noimp>=args.patience:
            break

    pd.DataFrame(hist).to_csv(out/"history.csv",index=False)
    model.load_state_dict(best)
    torch.save({
        "epoch":best_epoch,
        "model_state_dict":best,
        "new_trainable_parameters":nparams,
        "baseline":"PhaseI StructureV2",
        "ablation":"local interactions only; no region",
    },out/"best_interaction_only.pt")

    model.eval()
    with torch.no_grad():
        all_idx=np.arange(len(y))
        delta_all,q_all=model(col(rp,all_idx),col(re,all_idx),col(rs,all_idx))
        delta_all=delta_all.squeeze(1).cpu().numpy().astype(np.float64)
        q_all=q_all.cpu().numpy().astype(np.float64)

    pnew=sigmoid_np(z_d2+args.strength*np.tanh(rbase+delta_all))

    mbase=metrics(y[va],pbase[va])
    mint=metrics(y[va],pnew[va])

    hbcr_comp=pd.read_csv(hbcr_dir/"comparison.csv")
    hbcr_map=dict(zip(hbcr_comp["metric"],hbcr_comp["HBCR_FinalCandidate"]))

    order=["roc_auc","pr_auc","f1","mcc","accuracy","precision","recall","specificity"]
    comp=pd.DataFrame([{
        "metric":m,
        "PhaseI_StructureV2":mbase[m],
        "InteractionOnly":mint[m],
        "HBCR_Full":float(hbcr_map[m]),
        "delta_InteractionOnly_vs_PhaseI":mint[m]-mbase[m],
        "delta_HBCR_vs_InteractionOnly":float(hbcr_map[m])-mint[m],
    } for m in order])
    comp.to_csv(out/"comparison_with_hbcr.csv",index=False)

    pd.DataFrame({
        "training_row_index":va,
        "d2deep_row_id":row_ids[va],
        "label":y[va],
        "PhaseI_probability":pbase[va],
        "InteractionOnly_probability":pnew[va],
        "context_delta":delta_all[va],
    }).to_csv(out/"validation_predictions.csv",index=False)

    result={
        "experiment":"HBCR ablation - local interaction only",
        "protocol":args.protocol,
        "split_seed":args.split_seed,
        "model_seed":args.model_seed,
        "strength":args.strength,
        "new_trainable_parameters":nparams,
        "best_epoch":best_epoch,
        "epoch0_phaseI_val_loss":base_loss,
        "best_val_loss":best_loss,
        "structure_v2_reconstruction_max_error":err,
        "PhaseI":mbase,
        "InteractionOnly":mint,
        "HBCR_Full":{m:float(hbcr_map[m]) for m in order},
    }
    (out/"metrics.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")

    print()
    print("="*130)
    print("STAGE 30B — HBCR REGION ABLATION")
    print("="*130)
    print(f"New trainable parameters:     {nparams}")
    print(f"Best epoch:                   {best_epoch}")
    print(f"Epoch-0 Phase-I val loss:     {base_loss:.6f}")
    print(f"Best val loss:                {best_loss:.6f}")
    print()
    print("COMPARISON")
    print("-"*130)
    print(comp.to_string(index=False))
    print("="*130)


if __name__=="__main__":
    main()
