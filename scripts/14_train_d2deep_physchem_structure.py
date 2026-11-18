#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 14 - D2Deep + PhysChem + ProteoCast Structural Context

Adds only plddt + burial_weight to the validated Step-12 PhysChem-gated backbone.
No GEMME/evolution features are used in this step.

Fusion:
  h = h_epi
      + alpha_phys * gate_phys * delta_phys
      + alpha_struct * structure_available * gate_struct * delta_struct

Missing structural context is retained and hard-masked to zero residual.
All PhysChem/structure preprocessing statistics are fitted on training rows only.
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

D2D_DIM, D2D_H, PHYS_H, STRUCT_H, CLS_H = 2200, 4096, 128, 32, 2048
DROPOUT = 0.3
PROPS = ["steric_parameter", "polarizability", "volume", "hydrophobicity", "isoelectric_pt"]
PHYS_COLS = []
for p in PROPS:
    PHYS_COLS += [f"WT_{p}", f"MUT_{p}", f"DELTA_{p}"]
STRUCT_COLS = ["plddt", "burial_weight"]


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.d2d_fc = nn.Linear(D2D_DIM, D2D_H)
        self.d2d_bn = nn.BatchNorm1d(D2D_H)

        self.phys_fc = nn.Linear(15, PHYS_H)
        self.phys_bn = nn.BatchNorm1d(PHYS_H)
        self.phys_gate = nn.Linear(PHYS_H, D2D_H)
        self.phys_delta = nn.Linear(PHYS_H, D2D_H)

        self.struct_fc = nn.Linear(2, STRUCT_H)
        self.struct_bn = nn.BatchNorm1d(STRUCT_H)
        self.struct_gate = nn.Linear(STRUCT_H, D2D_H)
        self.struct_delta = nn.Linear(STRUCT_H, D2D_H)

        self.alpha_phys = nn.Parameter(torch.tensor(0.1))
        self.alpha_struct = nn.Parameter(torch.tensor(0.1))

        self.cls_fc = nn.Linear(D2D_H, CLS_H)
        self.cls_bn = nn.BatchNorm1d(CLS_H)
        self.out = nn.Linear(CLS_H, 1)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, xd, xp, xs, struct_avail, return_gates=False):
        h = self.relu(self.drop(self.d2d_bn(self.d2d_fc(xd))))

        hp = self.drop(self.relu(self.phys_bn(self.phys_fc(xp))))
        gp = torch.sigmoid(self.phys_gate(hp))
        dp = self.phys_delta(hp)

        hs = self.drop(self.relu(self.struct_bn(self.struct_fc(xs))))
        gs = torch.sigmoid(self.struct_gate(hs))
        ds = self.struct_delta(hs)

        h = h + self.alpha_phys * gp * dp + self.alpha_struct * struct_avail * gs * ds
        h = self.drop(self.relu(self.cls_bn(self.cls_fc(h))))
        logits = self.out(h)
        if return_gates:
            return logits, gp, gs
        return logits


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None: nn.init.zeros_(m.bias)


def build_optimizer(model, lr):
    no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
    named = list(model.named_parameters())
    return torch.optim.AdamW([
        {"params": [p for n,p in named if not any(x in n for x in no_decay)], "weight_decay": 0.001},
        {"params": [p for n,p in named if any(x in n for x in no_decay)], "weight_decay": 0.02},
    ], lr=lr)


def build_scheduler(opt, warmup, total):
    def fn(step):
        if step < warmup: return step / max(1, warmup)
        return max(0.0, (total-step) / max(1, total-warmup))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


def get_indices(npz, protocol):
    prefix = {"row_stratified":"row", "mutation_grouped":"mutation", "canonical_grouped":"canonical"}[protocol]
    return npz[f"{prefix}_train_idx"].astype(np.int64), npz[f"{prefix}_val_idx"].astype(np.int64)


def preprocess_structure(pool, train_idx):
    raw = pool[STRUCT_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    available = np.isfinite(raw).all(axis=1).astype(np.float32)
    x = raw.copy()
    medians, means, scales = [], [], []
    for j, col in enumerate(STRUCT_COLS):
        obs = raw[train_idx, j]
        obs = obs[np.isfinite(obs)]
        if len(obs) == 0: raise ValueError(f"No observed training values for {col}")
        med, mean, std = float(np.median(obs)), float(np.mean(obs)), float(np.std(obs))
        if not np.isfinite(std) or std < 1e-12: std = 1.0
        medians.append(med); means.append(mean); scales.append(std)
        x[~np.isfinite(x[:,j]), j] = med
        x[:,j] = (x[:,j] - mean) / std
    x = x.astype(np.float32)
    if not np.isfinite(x).all(): raise ValueError("Structure preprocessing left NaN/Inf")
    return x, available, {
        "columns": STRUCT_COLS,
        "availability_rule": "both plddt and burial_weight finite",
        "missing_policy": "training-only median imputation; structure residual hard-masked to zero when unavailable",
        "plddt_note": "prepared pLDDT is already on 0-1 scale; no /100 is applied",
        "training_only_median": medians,
        "training_only_mean": means,
        "training_only_scale": scales,
    }


def evaluate(model, loader, loss_fn, device):
    model.eval(); loss_sum=n_sum=0
    ys=[]; ps=[]; ids=[]; avs=[]; gp_all=[]; gs_all=[]
    with torch.no_grad():
        for xd,xp,xs,av,y,idx in loader:
            xd,xp,xs,av,y = xd.to(device),xp.to(device),xs.to(device),av.to(device),y.to(device)
            logits,gp,gs = model(xd,xp,xs,av,return_gates=True)
            loss = loss_fn(logits, y.view(-1,1)); n=y.size(0)
            loss_sum += loss.item()*n; n_sum += n
            prob = torch.sigmoid(logits).squeeze(1)
            ys += y.cpu().numpy().tolist(); ps += prob.cpu().numpy().tolist(); ids += idx.cpu().numpy().tolist()
            avs += av.squeeze(1).cpu().numpy().tolist()
            gp_all += gp.mean(1).cpu().numpy().tolist(); gs_all += gs.mean(1).cpu().numpy().tolist()
    ys=np.asarray(ys,int); ps=np.asarray(ps,float); pred=(ps>=0.5).astype(int); ids=np.asarray(ids,int)
    avs=np.asarray(avs,float); gp_all=np.asarray(gp_all,float); gs_all=np.asarray(gs_all,float)
    tn,fp,fn,tp = confusion_matrix(ys,pred,labels=[0,1]).ravel()
    m = {
        "loss": float(loss_sum/max(1,n_sum)), "accuracy": float(accuracy_score(ys,pred)),
        "roc_auc": float(roc_auc_score(ys,ps)), "pr_auc": float(average_precision_score(ys,ps)),
        "f1": float(f1_score(ys,pred,zero_division=0)), "precision": float(precision_score(ys,pred,zero_division=0)),
        "recall": float(recall_score(ys,pred,zero_division=0)), "mcc": float(matthews_corrcoef(ys,pred)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "structure_available_fraction": float(avs.mean()),
        "phys_gate_mean": float(gp_all.mean()), "struct_gate_mean": float(gs_all.mean()),
    }
    return m,ys,ps,pred,ids,avs,gp_all,gs_all


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument("--protocol",choices=["row_stratified","mutation_grouped","canonical_grouped"],default="row_stratified")
    ap.add_argument("--seed",type=int,default=42); ap.add_argument("--batch-size",type=int,default=64)
    ap.add_argument("--epochs",type=int,default=200); ap.add_argument("--lr",type=float,default=3e-5)
    ap.add_argument("--warmup-steps",type=int,default=1000); ap.add_argument("--num-workers",type=int,default=0)
    args=ap.parse_args(); root=args.project_root.resolve()

    d2d_path=root/"data/features/d2deep/d2deep_official_2200.npz"
    pool_path=root/"data/processed/training/d2deep_training_pool_2200.csv"
    split_path=root/"data/processed/splits"/f"d2deep_split_indices_seed{args.seed}.npz"
    for p in [d2d_path,pool_path,split_path]:
        if not p.exists(): raise FileNotFoundError(p)

    out=root/"outputs/d2deep_physchem_structure"/f"{args.protocol}_seed{args.seed}"
    out.mkdir(parents=True,exist_ok=True)
    seed_all(args.seed); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d=np.load(d2d_path); xd=d["X"].astype(np.float32); y=d["y"].astype(np.int64); row_ids=d["row_ids"].astype(np.int64)
    pool=pd.read_csv(pool_path).reset_index(drop=True)
    required=["d2deep_row_id","label"]+PHYS_COLS+STRUCT_COLS
    missing=[c for c in required if c not in pool.columns]
    if missing: raise ValueError(f"Training pool missing required columns: {missing}")
    if xd.shape!=(6608,2200) or len(pool)!=6608: raise ValueError("Expected exact 6608-row official D2Deep training pool")
    if not np.array_equal(pd.to_numeric(pool["d2deep_row_id"],errors="raise").to_numpy(np.int64),row_ids): raise AssertionError("row id mismatch")
    if not np.array_equal(pd.to_numeric(pool["label"],errors="raise").to_numpy(np.int64),y): raise AssertionError("label mismatch")

    splits=np.load(split_path); train_idx,val_idx=get_indices(splits,args.protocol)

    xp_raw=pool[PHYS_COLS].apply(pd.to_numeric,errors="raise").to_numpy(np.float32)
    if not np.isfinite(xp_raw).all(): raise ValueError("PhysChem contains NaN/Inf")
    phys_scaler=StandardScaler().fit(xp_raw[train_idx]); xp=phys_scaler.transform(xp_raw).astype(np.float32)
    (out/"physicochemical_scaler.json").write_text(json.dumps({
        "columns":PHYS_COLS,"fit_rows":int(len(train_idx)),"mean":phys_scaler.mean_.tolist(),
        "scale":phys_scaler.scale_.tolist(),"var":phys_scaler.var_.tolist()},indent=2),encoding="utf-8")

    xs,struct_avail,struct_info=preprocess_structure(pool,train_idx)
    struct_info.update({
        "rows_total":6608,"available_total":int(struct_avail.sum()),
        "available_train":int(struct_avail[train_idx].sum()),"available_val":int(struct_avail[val_idx].sum())})
    (out/"structure_preprocessing.json").write_text(json.dumps(struct_info,indent=2,ensure_ascii=False),encoding="utf-8")

    def dataset(idx):
        return TensorDataset(torch.from_numpy(xd[idx]),torch.from_numpy(xp[idx]),torch.from_numpy(xs[idx]),
            torch.from_numpy(struct_avail[idx].reshape(-1,1)),torch.from_numpy(y[idx]).float(),torch.from_numpy(idx))
    train_loader=DataLoader(dataset(train_idx),batch_size=args.batch_size,shuffle=False,drop_last=True,num_workers=args.num_workers,pin_memory=torch.cuda.is_available())
    val_loader=DataLoader(dataset(val_idx),batch_size=args.batch_size,shuffle=False,drop_last=False,num_workers=args.num_workers,pin_memory=torch.cuda.is_available())

    model=Model().to(device); model.apply(init_weights)
    with torch.no_grad(): model.alpha_phys.fill_(0.1); model.alpha_struct.fill_(0.1)
    loss_fn=nn.BCEWithLogitsLoss(); opt=build_optimizer(model,args.lr)
    sched=build_scheduler(opt,args.warmup_steps,len(train_loader)*args.epochs)
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)

    config={"experiment":"D2Deep + PhysChem + ProteoCast Structural Context","protocol":args.protocol,"seed":args.seed,
        "architecture":{"d2deep":"2200->4096","physchem":"15->128->gate/delta4096","structure":"2->32->gate/delta4096",
        "structure_inputs":STRUCT_COLS,"fusion":"h_epi + phys residual + structure residual","classifier":"4096->2048->1",
        "alpha_phys_initial":0.1,"alpha_struct_initial":0.1,"trainable_parameters":int(params)},
        "batch_size":args.batch_size,"epochs":args.epochs,"learning_rate":args.lr,"warmup_steps":args.warmup_steps,
        "selection_rule":"minimum validation loss"}
    (out/"config.json").write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding="utf-8")

    print("="*96); print("STEP 14 - D2DEEP + PHYSCHEM + PROTEOCAST STRUCTURAL CONTEXT"); print("="*96)
    print(f"Protocol:                     {args.protocol}"); print(f"Device:                       {device}")
    print(f"Train / Val rows:             {len(train_idx)} / {len(val_idx)}")
    print("Structure inputs:              plddt + burial_weight")
    print(f"Structure available total:     {struct_info['available_total']} / 6608")
    print(f"Structure available train:     {struct_info['available_train']} / {len(train_idx)}")
    print(f"Structure available val:       {struct_info['available_val']} / {len(val_idx)}")
    print("Missing structure rows:        retained; structure residual hard-masked to 0\n")

    history=[]; best_loss=float("inf"); best_epoch=-1
    for epoch in range(1,args.epochs+1):
        model.train(); loss_sum=n_sum=0; ty=[]; tp=[]
        for xd_b,xp_b,xs_b,av_b,y_b,_ in train_loader:
            xd_b,xp_b,xs_b,av_b,y_b=xd_b.to(device),xp_b.to(device),xs_b.to(device),av_b.to(device),y_b.to(device)
            opt.zero_grad(set_to_none=True); logits=model(xd_b,xp_b,xs_b,av_b)
            loss=loss_fn(logits,y_b.view(-1,1)); loss.backward(); opt.step(); sched.step()
            n=y_b.size(0); loss_sum+=loss.item()*n; n_sum+=n
            ty+=y_b.detach().cpu().numpy().tolist(); tp+=torch.sigmoid(logits).squeeze(1).detach().cpu().numpy().tolist()
        ty=np.asarray(ty,int); tp=np.asarray(tp,float); train_loss=loss_sum/max(1,n_sum)
        train_acc=accuracy_score(ty,(tp>=0.5).astype(int)); vm,*_=evaluate(model,val_loader,loss_fn,device)
        history.append({"epoch":epoch,"train_loss":float(train_loss),"train_accuracy":float(train_acc),"val_loss":vm["loss"],
            "val_accuracy":vm["accuracy"],"val_roc_auc":vm["roc_auc"],"val_pr_auc":vm["pr_auc"],"val_f1":vm["f1"],"val_mcc":vm["mcc"],
            "alpha_phys":float(model.alpha_phys.detach().cpu()),"alpha_struct":float(model.alpha_struct.detach().cpu()),
            "phys_gate_mean":vm["phys_gate_mean"],"struct_gate_mean":vm["struct_gate_mean"],"learning_rate":float(opt.param_groups[0]["lr"])})
        if vm["loss"]<best_loss:
            best_loss=vm["loss"]; best_epoch=epoch
            torch.save({"epoch":epoch,"model_state_dict":model.state_dict(),"optimizer_state_dict":opt.state_dict(),"val_metrics":vm,"config":config},out/"best_model.pt")
        torch.save({"epoch":epoch,"model_state_dict":model.state_dict(),"optimizer_state_dict":opt.state_dict(),"val_metrics":vm,"config":config},out/"last_model.pt")
        print(f"Epoch {epoch:03d}/{args.epochs} | train loss {train_loss:.5f} | val loss {vm['loss']:.5f} | AUC {vm['roc_auc']:.4f} | PR-AUC {vm['pr_auc']:.4f} | F1 {vm['f1']:.4f} | MCC {vm['mcc']:.4f} | aP {model.alpha_phys.detach().cpu().item():.4f} | aS {model.alpha_struct.detach().cpu().item():.4f}")

    pd.DataFrame(history).to_csv(out/"history.csv",index=False)
    ckpt=torch.load(out/"best_model.pt",map_location=device); model.load_state_dict(ckpt["model_state_dict"])
    fm,labels,probs,pred,ids,avs,gp,gs=evaluate(model,val_loader,loss_fn,device)
    fm.update({"best_epoch":int(best_epoch),"protocol":args.protocol,"seed":args.seed,
        "alpha_phys":float(model.alpha_phys.detach().cpu()),"alpha_struct":float(model.alpha_struct.detach().cpu()),"trainable_parameters":int(params)})
    (out/"metrics.json").write_text(json.dumps(fm,indent=2),encoding="utf-8")
    pd.DataFrame({"training_row_index":ids,"d2deep_row_id":row_ids[ids],"label":labels,"probability":probs,"prediction":pred,
        "structure_available":avs,"phys_gate_mean":gp,"struct_gate_mean":gs}).to_csv(out/"validation_predictions.csv",index=False)

    print(); print("="*96); print("BEST VALIDATION RESULT"); print("="*96)
    print(f"Best epoch:                    {best_epoch}"); print(f"Validation loss:               {fm['loss']:.6f}")
    print(f"Accuracy:                      {fm['accuracy']:.4f}"); print(f"ROC-AUC:                       {fm['roc_auc']:.4f}")
    print(f"PR-AUC:                        {fm['pr_auc']:.4f}"); print(f"F1:                            {fm['f1']:.4f}")
    print(f"Precision:                     {fm['precision']:.4f}"); print(f"Recall:                        {fm['recall']:.4f}")
    print(f"MCC:                           {fm['mcc']:.4f}"); print(f"Confusion matrix TN/FP/FN/TP: {fm['tn']}/{fm['fp']}/{fm['fn']}/{fm['tp']}")
    print(f"Structure available (val):     {fm['structure_available_fraction']:.4f}")
    print(f"Phys gate mean:                {fm['phys_gate_mean']:.4f}"); print(f"Structure gate mean:           {fm['struct_gate_mean']:.4f}")
    print(f"Learned alpha_phys:            {fm['alpha_phys']:.4f}"); print(f"Learned alpha_struct:          {fm['alpha_struct']:.4f}")

if __name__ == "__main__":
    main()
