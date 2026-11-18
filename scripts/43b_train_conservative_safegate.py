#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
Stage 43B — Conservative Reliability-Aware SafeGate
================================================================================

研究目标
--------
Stage43A 已经证明：
1) biological context 本身具有 correction 能力；
2) Five-Gene 中 correction 几乎只产生收益；
3) DRGN 中 FN->TP 与 TN->FP 同时出现，核心问题是 Context Selectivity。

本阶段只测试 ONE CHANGE：

    固定强度：
        z_current = z_d2 + 0.2 * tanh(r_context)

    改为保守的样本自适应强度：
        z_safe = z_d2 + 0.2 * g(x) * tanh(r_context)
        0 <= g(x) <= 1

其中：
    g(x) 只负责“保留多少现有 context correction”，
    不直接重新预测 label，也不允许把 correction 强度放大到 0.2 以上。

重要：本阶段暂时不加入 Ranking Loss / Preserve Loss，
以便干净验证“Selective Context Correction”本身是否有效。

训练政策
--------
- 主开发协议：canonical_grouped
- split seed：42
- upstream/model seeds：42,43,44,45,46
- Gate 只使用内部 6608 training pool 的 canonical train/val
- Five-Gene / DRGN 只做 frozen external evaluation，不参与梯度
- upstream D2Deep / PhysChem / Evolution / Structure / Core / Semantic 全部冻结
- Gate checkpoint 仅按内部 validation BCE 选择
- identity-safe fallback：
      若学习到的 Gate 不能优于当前 BioD2Deep validation BCE，
      则该 seed 自动退回 g(x)=1，即完全保持当前 BioD2Deep。
  这样 Stage43B 不会因为 Gate 训练失败而人为破坏已有模型。

Gate 输入（11D）
---------------
1. z_d2                  : D2Deep signed logit
2. d2deep_uncertainty    : 4*p*(1-p)
3. r_phys
4. r_evo
5. r_struct
6. delta_core
7. delta_semantic
8. gemme_variant_score
9. gemme_segment_mean
10. local_confidence
11. plddt_01

结构
----
11 -> 16 -> 8 -> 1 -> sigmoid

最后一层：
- weight 初始化为 0
- bias 默认初始化为 3.0
所以初始：
    g ~= sigmoid(3) ~= 0.953
    effective strength ~= 0.191
接近当前固定 0.2 的模型，只学习“哪些样本需要削弱 correction”。

输出
----
outputs/final/stage43b_safegate/
    seed42/
      best_safegate.pt
      gate_preprocessing.json
      training_history.csv
      internal_validation_predictions.csv
      five_gene_predictions.csv
      drgn_predictions.csv
      seed_summary.json
    ...
    per_seed_metrics.csv
    paired_deltas.csv
    aggregate_metrics.csv
    aggregate_deltas.csv
    gate_behavior.csv
    rescue_summary.csv
    stage43b_summary.json

SVG
---
svg/
    stage43b_unseen_metric_delta.svg
    stage43b_gate_behavior.svg

运行
----
python .\\scripts\\43b_train_conservative_safegate.py
================================================================================
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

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

import matplotlib.pyplot as plt


# =============================================================================
# 0. 冻结实验配置
# =============================================================================

PROTOCOL = "canonical_grouped"
SPLIT_SEED = 42
DEFAULT_SEEDS = [42, 43, 44, 45, 46]

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_CANONICAL_TRAIN = 5946
EXPECTED_CANONICAL_VAL = 662

EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662
EXPECTED_DRGN_SEEN = 916

STRENGTH = 0.2
THRESHOLD = 0.5

GATE_FEATURES = [
    "z_d2",
    "d2deep_uncertainty",
    "r_phys",
    "r_evo",
    "r_struct",
    "delta_core",
    "delta_semantic",
    "gemme_variant_score",
    "gemme_segment_mean",
    "local_confidence",
    "plddt_01",
]

CORE_METRICS = [
    "bce_loss",
    "roc_auc",
    "pr_auc",
    "f1",
    "mcc",
    "accuracy",
    "precision",
    "recall",
    "specificity",
]


# =============================================================================
# 1. CLI
# =============================================================================

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    ap.add_argument(
        "--model-seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
    )
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--min-delta", type=float, default=1e-5)
    ap.add_argument("--gate-init-bias", type=float, default=3.0)
    ap.add_argument(
        "--identity-reg",
        type=float,
        default=0.0,
        help="Optional penalty mean((1-g)^2). Stage43B 默认 0，保持 Gate-only ablation。",
    )
    ap.add_argument(
        "--reconstruction-tolerance",
        type=float,
        default=3e-5,
    )
    return ap.parse_args()


# =============================================================================
# 2. 通用工具
# =============================================================================

def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def import_module_from_path(name: str, path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module: {path}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def import_references(root: Path):
    """
    只复用已经验证过的 Stage40D / Stage41Y。
    不重新实现 upstream BioD2Deep。
    """
    stage41y_path = root / "scripts" / "41y_run_drgn_final_multiseed.py"
    helper = import_module_from_path("stage41y_helper", stage41y_path)

    if not hasattr(helper, "import_stage40d"):
        raise RuntimeError("Stage41Y missing import_stage40d()")

    reference, stage40d_path = helper.import_stage40d(root)

    required_ref = [
        "compute_frozen_pipeline",
        "checkpoint_paths",
        "load_external_inputs",
        "load_prositehunter_table",
        "build_physchem_raw",
        "compute_metrics",
        "sigmoid_np",
        "PHYS_COLS",
    ]
    missing = [x for x in required_ref if not hasattr(reference, x)]
    if missing:
        raise RuntimeError(f"Stage40D interface changed; missing: {missing}")

    if not hasattr(helper, "load_drgn_inputs"):
        raise RuntimeError("Stage41Y missing load_drgn_inputs()")

    return reference, helper, stage40d_path, stage41y_path


def stable_logit(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sigmoid_np(z):
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def bce_logits_np(y, z):
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    return float(
        np.mean(
            np.maximum(z, 0.0)
            - z * y
            + np.log1p(np.exp(-np.abs(z)))
        )
    )


def metrics(y, p, z=None) -> Dict[str, float]:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    pred = (p >= THRESHOLD).astype(np.int64)

    if z is None:
        z = stable_logit(p)
    else:
        z = np.asarray(z, dtype=np.float64)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    return {
        "n": int(len(y)),
        "label0": int((y == 0).sum()),
        "label1": int((y == 1).sum()),
        "bce_loss": bce_logits_np(y, z),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
    }


def get_canonical_indices(splits) -> Tuple[np.ndarray, np.ndarray]:
    tr = splits["canonical_train_idx"].astype(np.int64)
    va = splits["canonical_val_idx"].astype(np.int64)

    if len(tr) != EXPECTED_CANONICAL_TRAIN or len(va) != EXPECTED_CANONICAL_VAL:
        raise RuntimeError(
            f"Canonical split mismatch: train={len(tr)}, val={len(va)}"
        )

    union = set(tr.tolist()) | set(va.tolist())
    if len(union) != EXPECTED_TRAINING_ROWS:
        raise RuntimeError(
            f"Canonical split coverage mismatch: {len(union)}"
        )
    if set(tr.tolist()) & set(va.tolist()):
        raise RuntimeError("Canonical train/val overlap detected.")

    return tr, va


def complete_context_mask(df: pd.DataFrame) -> np.ndarray:
    """
    为避免 Stage40D external-complete 断言与内部缺失 context 冲突，
    SafeGate 只在 evolution + structure 均真实可用的内部行上学习。

    注意：
    - 这与我们外部 Five-Gene / DRGN strict context-ready 场景一致；
    - 对内部 val 的 context-incomplete 行，SafeGate 保持当前 BioD2Deep 不变。
    """
    required_numeric = [
        "gemme_variant_score",
        "gemme_mean",
        "burial_weight",
        "plddt",
    ]

    missing = [c for c in required_numeric if c not in df.columns]
    if missing:
        raise KeyError(f"Training pool missing context fields: {missing}")

    x = (
        df[required_numeric]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(np.float64)
    )

    return np.isfinite(x).all(axis=1)


# =============================================================================
# 3. SafeGate preprocessing
# =============================================================================

def normalize_plddt_01(series: pd.Series, mode: Optional[str] = None):
    raw = pd.to_numeric(series, errors="coerce").to_numpy(np.float64)
    finite = raw[np.isfinite(raw)]

    if mode is None:
        if len(finite) == 0:
            mode = "already_0_1"
        elif float(np.nanmax(finite)) <= 1.5:
            mode = "already_0_1"
        elif float(np.nanmax(finite)) <= 100.5:
            mode = "divided_by_100"
        else:
            raise ValueError(f"Unexpected pLDDT range max={float(np.nanmax(finite))}")

    out = raw.copy()
    if mode == "divided_by_100":
        out = out / 100.0
    elif mode != "already_0_1":
        raise ValueError(f"Unknown pLDDT mode: {mode}")

    out = np.clip(out, 0.0, 1.0)
    return out, mode


def build_gate_raw_frame(
    df: pd.DataFrame,
    result: Dict[str, np.ndarray],
    *,
    plddt_mode: Optional[str] = None,
) -> Tuple[pd.DataFrame, str]:
    """
    输入:
        df      : 与 result 完全同行对齐的表
        result  : Stage40D compute_frozen_pipeline() 输出
    输出:
        11D gate raw dataframe
    """
    n = len(df)
    for key in [
        "z_d2",
        "p_d2",
        "r_phys",
        "r_evo",
        "r_struct",
        "delta_core",
        "delta_semantic",
    ]:
        if key not in result:
            raise KeyError(f"Frozen result missing {key}")
        if len(result[key]) != n:
            raise ValueError(f"{key} length {len(result[key])} != df rows {n}")

    p_d2 = np.asarray(result["p_d2"], dtype=np.float64)
    uncertainty = 4.0 * p_d2 * (1.0 - p_d2)

    plddt_01, used_mode = normalize_plddt_01(
        df["plddt"],
        mode=plddt_mode,
    )

    local_conf = pd.to_numeric(
        df["local_confidence"],
        errors="coerce",
    ).to_numpy(np.float64)

    out = pd.DataFrame({
        "z_d2": np.asarray(result["z_d2"], dtype=np.float64),
        "d2deep_uncertainty": uncertainty,
        "r_phys": np.asarray(result["r_phys"], dtype=np.float64),
        "r_evo": np.asarray(result["r_evo"], dtype=np.float64),
        "r_struct": np.asarray(result["r_struct"], dtype=np.float64),
        "delta_core": np.asarray(result["delta_core"], dtype=np.float64),
        "delta_semantic": np.asarray(result["delta_semantic"], dtype=np.float64),
        "gemme_variant_score": pd.to_numeric(
            df["gemme_variant_score"], errors="coerce"
        ).to_numpy(np.float64),
        "gemme_segment_mean": pd.to_numeric(
            df["gemme_segment_mean"], errors="coerce"
        ).to_numpy(np.float64),
        "local_confidence": local_conf,
        "plddt_01": plddt_01,
    })

    if list(out.columns) != GATE_FEATURES:
        raise AssertionError("SafeGate feature order changed.")

    return out, used_mode


def fit_gate_preprocessor(
    raw_df: pd.DataFrame,
    fit_mask: np.ndarray,
) -> Dict:
    fit_mask = np.asarray(fit_mask, dtype=bool)
    if len(fit_mask) != len(raw_df):
        raise ValueError("Gate fit mask length mismatch.")
    if int(fit_mask.sum()) == 0:
        raise ValueError("No rows available for Gate preprocessing fit.")

    prep = {
        "feature_order": GATE_FEATURES,
        "fields": {},
    }

    for col in GATE_FEATURES:
        x = pd.to_numeric(raw_df[col], errors="coerce").to_numpy(np.float64)
        fit = x[fit_mask]
        observed = fit[np.isfinite(fit)]

        if len(observed) == 0:
            median = 0.0
            mean = 0.0
            std = 1.0
        else:
            median = float(np.median(observed))
            filled = fit.copy()
            filled[~np.isfinite(filled)] = median
            mean = float(np.mean(filled))
            std = float(np.std(filled, ddof=0))
            if not np.isfinite(std) or std < 1e-8:
                std = 1.0

        prep["fields"][col] = {
            "median_for_missing": median,
            "mean": mean,
            "std": std,
            "n_fit_observed": int(len(observed)),
        }

    return prep


def transform_gate_features(
    raw_df: pd.DataFrame,
    prep: Dict,
) -> np.ndarray:
    if prep["feature_order"] != GATE_FEATURES:
        raise ValueError("Gate preprocessing feature order mismatch.")

    cols = []
    for col in GATE_FEATURES:
        x = pd.to_numeric(raw_df[col], errors="coerce").to_numpy(np.float64)
        info = prep["fields"][col]
        x = x.copy()
        x[~np.isfinite(x)] = float(info["median_for_missing"])
        x = (x - float(info["mean"])) / max(float(info["std"]), 1e-8)
        cols.append(x)

    X = np.column_stack(cols).astype(np.float32)
    if not np.isfinite(X).all():
        raise ValueError("SafeGate transformed features contain NaN/Inf.")
    return X


# =============================================================================
# 4. SafeGate model
# =============================================================================

class ConservativeSafeGate(nn.Module):
    """
    Gate 输出 g in (0,1)。

    最终模型:
        z_safe = z_d2 + 0.2 * g * tanh(context_total)

    因为 g<=1，所以绝不会把当前 correction 放大到 >0.2。
    """
    def __init__(
        self,
        input_dim: int,
        dropout: float,
        init_bias: float,
    ):
        super().__init__()

        self.fc1 = nn.Linear(input_dim, 16)
        self.fc2 = nn.Linear(16, 8)
        self.out = nn.Linear(8, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)

        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

        # 核心：从“几乎保留当前 BioD2Deep”开始
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, init_bias)

    def forward(self, x):
        h = self.relu(self.fc1(x))
        h = self.dropout(h)
        h = self.relu(self.fc2(h))
        return torch.sigmoid(self.out(h)).squeeze(1)


# =============================================================================
# 5. Stored validation 对齐
# =============================================================================

def load_stored_validation(
    paths: Dict[str, Path],
    val_idx: np.ndarray,
    y_training: np.ndarray,
):
    """
    返回 canonical val 的：
        z_d2_current
        z_bio_current
        y_val
    严格按 val_idx 顺序对齐。
    """
    d2 = pd.read_csv(paths["d2_val"])
    bio = pd.read_csv(paths["semantic_val"])

    def align(df: pd.DataFrame, name: str):
        if "training_row_index" not in df.columns or "probability" not in df.columns:
            raise KeyError(f"{name} validation file missing required columns.")

        tmp = df[["training_row_index", "probability"]].copy()
        tmp["training_row_index"] = pd.to_numeric(
            tmp["training_row_index"], errors="raise"
        ).astype(np.int64)
        tmp["probability"] = pd.to_numeric(
            tmp["probability"], errors="raise"
        ).astype(float)

        if tmp["training_row_index"].duplicated().any():
            raise ValueError(f"{name} validation has duplicate indices.")

        s = tmp.set_index("training_row_index")["probability"]
        missing = sorted(set(val_idx.tolist()) - set(s.index.tolist()))
        extra = sorted(set(s.index.tolist()) - set(val_idx.tolist()))
        if missing or extra:
            raise ValueError(
                f"{name} validation index mismatch: missing={len(missing)}, extra={len(extra)}"
            )

        return s.reindex(val_idx).to_numpy(np.float64)

    p_d2 = align(d2, "D2Deep")
    p_bio = align(bio, "BioD2Deep")

    return (
        stable_logit(p_d2),
        stable_logit(p_bio),
        y_training[val_idx].astype(np.int64),
    )


# =============================================================================
# 6. Gate training
# =============================================================================

def train_one_gate(
    *,
    seed: int,
    X_gate: np.ndarray,
    z_d2: np.ndarray,
    context_total: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    val_global_indices: np.ndarray,
    internal_global_indices: np.ndarray,
    z_current_val_all: np.ndarray,
    y_val_all: np.ndarray,
    device,
    epochs: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    batch_size: int,
    patience: int,
    min_delta: float,
    gate_init_bias: float,
    identity_reg: float,
):
    seed_all(seed)

    X_gate = np.asarray(X_gate, dtype=np.float32)
    z_d2 = np.asarray(z_d2, dtype=np.float32)
    context_total = np.asarray(context_total, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    train_mask = np.asarray(train_mask, dtype=bool)
    val_mask = np.asarray(val_mask, dtype=bool)

    train_local = np.where(train_mask)[0]
    val_local = np.where(val_mask)[0]

    if len(train_local) < 100:
        raise RuntimeError(f"Too few complete-context Gate training rows: {len(train_local)}")
    if len(val_local) < 20:
        raise RuntimeError(f"Too few complete-context Gate validation rows: {len(val_local)}")

    model = ConservativeSafeGate(
        input_dim=X_gate.shape[1],
        dropout=dropout,
        init_bias=gate_init_bias,
    ).to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    bce = nn.BCEWithLogitsLoss()

    # -------------------------------------------------------------------------
    # identity-safe baseline:
    # 如果 learned gate 没有在内部 validation BCE 上超过当前 BioD2Deep，
    # 最终自动保持 g=1。
    # -------------------------------------------------------------------------
    current_val_loss = bce_logits_np(y_val_all, z_current_val_all)
    best_val_loss = current_val_loss
    best_state = None
    best_epoch = 0
    best_source = "identity_current_biod2deep"

    # 用于把 complete-val 的 gated logits 填回全 662 validation
    global_to_valpos = {
        int(g): i
        for i, g in enumerate(val_global_indices.tolist())
    }

    history = []
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()

        order = train_local.copy()
        rng = np.random.default_rng(seed * 100000 + epoch)
        rng.shuffle(order)

        train_losses = []
        train_gates = []

        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]

            xb = torch.from_numpy(X_gate[idx]).to(device)
            zdb = torch.from_numpy(z_d2[idx]).to(device)
            ctb = torch.from_numpy(context_total[idx]).to(device)
            yb = torch.from_numpy(y[idx]).to(device)

            g = model(xb)
            zsafe = zdb + STRENGTH * g * torch.tanh(ctb)

            loss = bce(zsafe, yb)

            if identity_reg > 0:
                loss = loss + identity_reg * torch.mean((1.0 - g) ** 2)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            train_losses.append(float(loss.detach().cpu()))
            train_gates.append(float(g.detach().mean().cpu()))

        # ---------------------------------------------------------------------
        # validation：完整 662 rows。
        # context-incomplete rows 保持当前 BioD2Deep；
        # context-complete rows 才允许 SafeGate 修改。
        # ---------------------------------------------------------------------
        model.eval()
        with torch.no_grad():
            xv = torch.from_numpy(X_gate[val_local]).to(device)
            gd = model(xv).cpu().numpy().astype(np.float64)

        zsafe_complete = (
            z_d2[val_local].astype(np.float64)
            + STRENGTH
            * gd
            * np.tanh(context_total[val_local].astype(np.float64))
        )

        zsafe_all = z_current_val_all.copy()

        for local_pos, znew in zip(val_local.tolist(), zsafe_complete.tolist()):
            global_idx = int(internal_global_indices[local_pos])
            if global_idx not in global_to_valpos:
                raise AssertionError(
                    f"Complete validation row {global_idx} missing from val_idx."
                )
            zsafe_all[global_to_valpos[global_idx]] = float(znew)

        val_loss = bce_logits_np(y_val_all, zsafe_all)

        history.append({
            "epoch": epoch,
            "train_loss_mean": float(np.mean(train_losses)),
            "train_gate_mean": float(np.mean(train_gates)),
            "val_bce_loss_all662": val_loss,
            "current_biod2deep_val_bce": current_val_loss,
            "delta_val_bce_vs_current": val_loss - current_val_loss,
        })

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            best_source = "learned_safegate"
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.eval()

    return {
        "model": model,
        "identity_fallback": best_state is None,
        "best_source": best_source,
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "current_val_loss": float(current_val_loss),
        "history": pd.DataFrame(history),
        "n_gate_train": int(train_mask.sum()),
        "n_gate_val": int(val_mask.sum()),
    }


# =============================================================================
# 7. SafeGate inference
# =============================================================================

def infer_safegate(
    *,
    model: ConservativeSafeGate,
    identity_fallback: bool,
    X_gate: np.ndarray,
    z_d2: np.ndarray,
    context_total: np.ndarray,
    device,
):
    if identity_fallback:
        g = np.ones(len(X_gate), dtype=np.float64)
    else:
        model.eval()
        with torch.no_grad():
            g = (
                model(
                    torch.from_numpy(
                        np.asarray(X_gate, dtype=np.float32)
                    ).to(device)
                )
                .cpu()
                .numpy()
                .astype(np.float64)
            )

    g = np.clip(g, 0.0, 1.0)

    zsafe = (
        np.asarray(z_d2, dtype=np.float64)
        + STRENGTH
        * g
        * np.tanh(
            np.asarray(context_total, dtype=np.float64)
        )
    )
    psafe = sigmoid_np(zsafe)

    return g, zsafe, psafe


# =============================================================================
# 8. Metrics / rescue
# =============================================================================

def append_metric_rows(
    rows: List[Dict],
    *,
    seed: int,
    benchmark: str,
    scope: str,
    y: np.ndarray,
    models: Dict[str, Tuple[np.ndarray, np.ndarray]],
):
    for model_name, (p, z) in models.items():
        m = metrics(y, p, z)
        rows.append({
            "seed": seed,
            "benchmark": benchmark,
            "scope": scope,
            "model": model_name,
            **m,
        })


def add_delta_rows(metric_df: pd.DataFrame) -> pd.DataFrame:
    out = []

    key_cols = ["seed", "benchmark", "scope"]

    for keys, sub in metric_df.groupby(key_cols, sort=False):
        sub = sub.set_index("model")

        if "SafeGate" not in sub.index:
            continue

        for baseline in ["D2Deep", "CurrentBioD2Deep"]:
            if baseline not in sub.index:
                continue

            rec = {
                "seed": int(keys[0]),
                "benchmark": keys[1],
                "scope": keys[2],
                "comparison": f"SafeGate_minus_{baseline}",
            }

            for m in CORE_METRICS:
                if m not in sub.columns:
                    continue

                safe = float(sub.loc["SafeGate", m])
                base = float(sub.loc[baseline, m])

                # 对 BCE，正 delta 仍定义为数值差；
                # 因此 delta_bce < 0 才是改善。
                rec[f"delta_{m}"] = safe - base

            out.append(rec)

    return pd.DataFrame(out)


def rescue_counts(y, p_base, p_new):
    y = np.asarray(y, dtype=np.int64)
    a = (np.asarray(p_base) >= THRESHOLD).astype(np.int64)
    b = (np.asarray(p_new) >= THRESHOLD).astype(np.int64)

    a_correct = a == y
    b_correct = b == y

    return {
        "rescued": int((~a_correct & b_correct).sum()),
        "harmed": int((a_correct & ~b_correct).sum()),
        "net_rescue": int((~a_correct & b_correct).sum() - (a_correct & ~b_correct).sum()),
        "fn_to_tp": int(((y == 1) & (a == 0) & (b == 1)).sum()),
        "fp_to_tn": int(((y == 0) & (a == 1) & (b == 0)).sum()),
        "tp_to_fn": int(((y == 1) & (a == 1) & (b == 0)).sum()),
        "tn_to_fp": int(((y == 0) & (a == 0) & (b == 1)).sum()),
    }


def aggregate_metrics(metric_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["benchmark", "scope", "model"]

    numeric_metrics = [
        c for c in CORE_METRICS
        if c in metric_df.columns
    ]

    for keys, sub in metric_df.groupby(group_cols, sort=False):
        row = {
            "benchmark": keys[0],
            "scope": keys[1],
            "model": keys[2],
            "n_seeds": int(sub["seed"].nunique()),
            "n": int(sub["n"].iloc[0]),
        }
        for m in numeric_metrics:
            row[f"{m}_mean"] = float(sub[m].mean())
            row[f"{m}_sd"] = float(sub[m].std(ddof=1))
        rows.append(row)

    return pd.DataFrame(rows)


def aggregate_deltas(delta_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    dcols = [c for c in delta_df.columns if c.startswith("delta_")]

    for keys, sub in delta_df.groupby(
        ["benchmark", "scope", "comparison"],
        sort=False,
    ):
        row = {
            "benchmark": keys[0],
            "scope": keys[1],
            "comparison": keys[2],
            "n_seeds": int(sub["seed"].nunique()),
        }
        for c in dcols:
            row[f"{c}_mean"] = float(sub[c].mean())
            row[f"{c}_sd"] = float(sub[c].std(ddof=1))
        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# 9. Figures
# =============================================================================

def save_delta_figure(agg_delta: pd.DataFrame, svg_dir: Path):
    """
    只画外部 Mutation-Unseen：
        Five-Gene 461
        DRGN 1662
    SafeGate - D2Deep 的核心指标 delta。
    """
    target = agg_delta[
        (agg_delta["comparison"] == "SafeGate_minus_D2Deep")
        & (
            (
                (agg_delta["benchmark"] == "five_gene")
                & (agg_delta["scope"] == "unseen_mutation_461")
            )
            |
            (
                (agg_delta["benchmark"] == "drgn")
                & (agg_delta["scope"] == "mutation_unseen_1662")
            )
        )
    ].copy()

    if len(target) != 2:
        return

    metrics_plot = ["roc_auc", "pr_auc", "f1", "mcc", "recall"]
    labels = ["AUROC", "AUPRC", "F1", "MCC", "Recall"]
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(8.2, 4.9))

    mapping = {
        "five_gene": "Five-Gene unseen",
        "drgn": "DRGN unseen",
    }

    offsets = [-0.10, 0.10]
    markers = ["o", "s"]

    for offset, marker, (_, row) in zip(offsets, markers, target.iterrows()):
        vals = [
            float(row[f"delta_{m}_mean"])
            for m in metrics_plot
        ]
        ax.scatter(
            vals,
            y + offset,
            marker=marker,
            s=58,
            label=mapping[row["benchmark"]],
        )

    ax.axvline(0.0, linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Δ metric (SafeGate − D2Deep)")
    ax.set_title("Stage43B · Mutation-Unseen external comparison")
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=0.22)
    fig.tight_layout()

    out = svg_dir / "stage43b_unseen_metric_delta.svg"
    fig.savefig(out, format="svg", bbox_inches="tight")
    plt.close(fig)


def save_gate_behavior_figure(gate_df: pd.DataFrame, svg_dir: Path):
    target = gate_df[
        gate_df["scope"].isin(
            ["unseen_mutation_461", "mutation_unseen_1662"]
        )
    ].copy()

    if target.empty:
        return

    fig, ax = plt.subplots(figsize=(8.0, 4.8))

    xmap = {
        "five_gene": 0,
        "drgn": 1,
    }

    for bench, x in xmap.items():
        sub = target[target["benchmark"] == bench]
        if sub.empty:
            continue

        jitter = np.linspace(-0.08, 0.08, len(sub))
        ax.scatter(
            np.full(len(sub), x) + jitter,
            sub["gate_mean"].to_numpy(),
            s=45,
            label=bench if x == 0 else None,
        )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Five-Gene unseen", "DRGN unseen"])
    ax.set_ylabel("Mean SafeGate g(x)")
    ax.set_ylim(0.0, 1.03)
    ax.set_title("Stage43B · Learned correction retention")
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()

    out = svg_dir / "stage43b_gate_behavior.svg"
    fig.savefig(out, format="svg", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 10. Main
# =============================================================================

def main():
    args = parse_args()
    root = args.project_root.resolve()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 170)
    print("STAGE 43B — CONSERVATIVE RELIABILITY-AWARE SAFEGATE")
    print("=" * 170)
    print(f"Device:             {device}")
    print(f"Protocol:           {PROTOCOL}")
    print(f"Split seed:         {SPLIT_SEED}")
    print(f"Model seeds:        {args.model_seeds}")
    print(f"Strength ceiling:   {STRENGTH}")
    print(f"Gate init bias:     {args.gate_init_bias}")
    print("Policy: internal-only Gate training; Five-Gene/DRGN frozen evaluation.")

    # -------------------------------------------------------------------------
    # [1/9] Import frozen references
    # -------------------------------------------------------------------------
    print("\n[1/9] IMPORT FROZEN STAGE40D / STAGE41Y")
    reference, helper, stage40d_path, stage41y_path = import_references(root)
    reference.PROTOCOL = PROTOCOL

    print("Stage40D:", stage40d_path)
    print("Stage41Y:", stage41y_path)

    # -------------------------------------------------------------------------
    # [2/9] Training assets
    # -------------------------------------------------------------------------
    print("\n[2/9] LOAD FROZEN 6608 TRAINING CONTRACT")

    training_pool_path = (
        root
        / "data/processed/training"
        / "d2deep_training_pool_2200.csv"
    )
    training_npz_path = (
        root
        / "data/features/d2deep"
        / "d2deep_official_2200.npz"
    )
    split_path = (
        root
        / "data/processed/splits"
        / f"d2deep_split_indices_seed{SPLIT_SEED}.npz"
    )
    prosite_path = (
        root
        / "data/raw/prositehunter"
        / "labeled_features_meiler2001new.csv"
    )

    for p in [
        training_pool_path,
        training_npz_path,
        split_path,
        prosite_path,
    ]:
        if not p.exists():
            raise FileNotFoundError(p)

    training_pool = pd.read_csv(
        training_pool_path
    ).reset_index(drop=True)

    if len(training_pool) != EXPECTED_TRAINING_ROWS:
        raise RuntimeError(
            f"Training pool expected {EXPECTED_TRAINING_ROWS}, got {len(training_pool)}"
        )

    d = np.load(training_npz_path, allow_pickle=False)
    X_training = d["X"].astype(np.float32)
    y_training = d["y"].astype(np.int64)

    if X_training.shape != (EXPECTED_TRAINING_ROWS, 2200):
        raise RuntimeError(f"Training X shape mismatch: {X_training.shape}")

    splits = np.load(split_path, allow_pickle=False)
    train_idx, val_idx = get_canonical_indices(splits)

    complete_mask = complete_context_mask(training_pool)
    complete_indices = np.where(complete_mask)[0].astype(np.int64)

    complete_train = np.intersect1d(complete_indices, train_idx)
    complete_val = np.intersect1d(complete_indices, val_idx)

    print(f"Training rows:          {len(training_pool)}")
    print(f"Canonical train / val: {len(train_idx)} / {len(val_idx)}")
    print(f"Context-complete:       {len(complete_indices)}")
    print(f"Gate train / val:       {len(complete_train)} / {len(complete_val)}")

    if len(complete_train) < 500 or len(complete_val) < 50:
        raise RuntimeError(
            "Too few context-complete internal rows for SafeGate development."
        )

    # -------------------------------------------------------------------------
    # [3/9] External benchmark assets
    # -------------------------------------------------------------------------
    print("\n[3/9] LOAD FIVE-GENE + DRGN FROZEN EXTERNAL INPUTS")

    # Five-Gene
    (
        X_five,
        five_df,
        _,
        _,
    ) = reference.load_external_inputs(root)

    if len(five_df) != EXPECTED_FIVE:
        raise RuntimeError(f"Five-Gene expected {EXPECTED_FIVE}, got {len(five_df)}")

    prosite = reference.load_prositehunter_table(prosite_path)
    five_phys_raw = reference.build_physchem_raw(
        five_df,
        prosite,
    )

    five_membership = (
        five_df["generalization_membership"]
        .astype(str)
        .str.strip()
    )
    five_scopes = {
        "all_594": np.ones(len(five_df), dtype=bool),
        "unseen_mutation_461": (
            five_membership == "seen_protein_unseen_mutation"
        ).to_numpy(bool),
        "seen_mutation_133": (
            five_membership == "seen_protein_seen_mutation"
        ).to_numpy(bool),
    }

    if int(five_scopes["unseen_mutation_461"].sum()) != EXPECTED_FIVE_UNSEEN:
        raise RuntimeError(
            "Five-Gene unseen count mismatch: "
            f"{int(five_scopes['unseen_mutation_461'].sum())}"
        )

    y_five = pd.to_numeric(
        five_df["binary_label"],
        errors="raise",
    ).to_numpy(np.int64)

    # DRGN
    drgn = helper.load_drgn_inputs(root, reference)
    X_drgn = drgn["X_external"]
    drgn_df = drgn["external_df"]
    drgn_phys_raw = drgn["external_phys_raw"]

    if len(drgn_df) != EXPECTED_DRGN_READY:
        raise RuntimeError(
            f"DRGN expected {EXPECTED_DRGN_READY}, got {len(drgn_df)}"
        )

    y_drgn = pd.to_numeric(
        drgn_df["binary_label"],
        errors="raise",
    ).to_numpy(np.int64)

    drgn_scopes = helper.evaluation_scopes(drgn_df)

    if int(drgn_scopes["mutation_unseen_1662"].sum()) != EXPECTED_DRGN_UNSEEN:
        raise RuntimeError("DRGN mutation-unseen count mismatch.")
    if int(drgn_scopes["exact_mutation_seen_916"].sum()) != EXPECTED_DRGN_SEEN:
        raise RuntimeError("DRGN exact-seen count mismatch.")

    print(f"Five-Gene: {len(five_df)} | unseen={int(five_scopes['unseen_mutation_461'].sum())}")
    print(f"DRGN:      {len(drgn_df)} | unseen={int(drgn_scopes['mutation_unseen_1662'].sum())}")

    # -------------------------------------------------------------------------
    # Output dirs
    # -------------------------------------------------------------------------
    out_root = (
        root
        / "outputs/final"
        / "stage43b_safegate"
    )
    svg_dir = root / "svg"

    out_root.mkdir(parents=True, exist_ok=True)
    svg_dir.mkdir(parents=True, exist_ok=True)

    metric_rows = []
    gate_rows = []
    rescue_rows = []
    seed_summaries = []

    # -------------------------------------------------------------------------
    # [4/9] Seed loop
    # -------------------------------------------------------------------------
    print("\n[4/9] TRAIN SAFEGATE PER SEED")

    for seed in [int(x) for x in args.model_seeds]:
        print("\n" + "#" * 170)
        print(f"SEED {seed}")
        print("#" * 170)

        seed_dir = out_root / f"seed{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        reference.PROTOCOL = PROTOCOL
        paths = reference.checkpoint_paths(root, seed)

        # ---------------------------------------------------------------------
        # 内部 context-complete 行作为 Stage40D “external” 运行，
        # 这样完全复用 frozen pipeline，又绕开内部缺失 context 的外部完整性断言。
        # ---------------------------------------------------------------------
        internal_df = (
            training_pool.iloc[complete_indices]
            .copy()
            .reset_index()
            .rename(columns={"index": "training_row_index"})
        )
        X_internal = X_training[complete_indices]
        internal_phys_raw = (
            training_pool.iloc[complete_indices][reference.PHYS_COLS]
            .apply(pd.to_numeric, errors="raise")
            .to_numpy(np.float64)
        )

        result_internal = reference.compute_frozen_pipeline(
            seed=seed,
            root=root,
            training_pool=training_pool,
            X_training=X_training,
            y_training=y_training,
            train_idx=train_idx,
            val_idx=val_idx,
            X_external=X_internal,
            external_df=internal_df,
            external_phys_raw=internal_phys_raw,
            device=device,
            batch_size=args.batch_size,
            tolerance=args.reconstruction_tolerance,
        )

        # Stage40D 强 reconstruction QC 已经在上一步内部执行。
        rec = result_internal["reconstruction"]
        print(
            "Reconstruction QC: "
            f"D2={rec['d2deep_validation_max_abs_error']:.3e} | "
            f"Bio={rec['final_validation_max_abs_error']:.3e}"
        )

        # ---------------------------------------------------------------------
        # Gate raw features：先在内部训练集确定 pLDDT 物理 scale。
        # ---------------------------------------------------------------------
        raw_internal, plddt_mode = build_gate_raw_frame(
            internal_df,
            result_internal,
            plddt_mode=None,
        )

        internal_global = internal_df["training_row_index"].to_numpy(np.int64)
        local_train_mask = np.isin(internal_global, train_idx)
        local_val_mask = np.isin(internal_global, val_idx)

        prep = fit_gate_preprocessor(
            raw_internal,
            local_train_mask,
        )
        prep["plddt_mode"] = plddt_mode
        prep["protocol"] = PROTOCOL
        prep["split_seed"] = SPLIT_SEED
        prep["seed"] = seed
        prep["n_complete_internal"] = int(len(internal_df))
        prep["n_gate_train"] = int(local_train_mask.sum())
        prep["n_gate_val"] = int(local_val_mask.sum())

        X_gate_internal = transform_gate_features(
            raw_internal,
            prep,
        )

        context_total_internal = (
            np.asarray(result_internal["r_core"], dtype=np.float64)
            + np.asarray(result_internal["delta_semantic"], dtype=np.float64)
        )

        # stored current validation:
        z_d2_val_all, z_current_val_all, y_val_all = load_stored_validation(
            paths,
            val_idx,
            y_training,
        )

        train_result = train_one_gate(
            seed=seed,
            X_gate=X_gate_internal,
            z_d2=result_internal["z_d2"],
            context_total=context_total_internal,
            y=y_training[internal_global],
            train_mask=local_train_mask,
            val_mask=local_val_mask,
            val_global_indices=val_idx,
            internal_global_indices=internal_global,
            z_current_val_all=z_current_val_all,
            y_val_all=y_val_all,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            batch_size=args.batch_size,
            patience=args.patience,
            min_delta=args.min_delta,
            gate_init_bias=args.gate_init_bias,
            identity_reg=args.identity_reg,
        )

        model = train_result["model"]
        fallback = bool(train_result["identity_fallback"])

        print(
            f"SafeGate selection: {train_result['best_source']} | "
            f"epoch={train_result['best_epoch']} | "
            f"val BCE {train_result['current_val_loss']:.6f} -> "
            f"{train_result['best_val_loss']:.6f}"
        )

        # Save training artifacts
        train_result["history"].to_csv(
            seed_dir / "training_history.csv",
            index=False,
        )

        (seed_dir / "gate_preprocessing.json").write_text(
            json.dumps(
                prep,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "identity_fallback": fallback,
                "best_source": train_result["best_source"],
                "best_epoch": train_result["best_epoch"],
                "best_val_loss": train_result["best_val_loss"],
                "current_biod2deep_val_loss": train_result["current_val_loss"],
                "gate_feature_order": GATE_FEATURES,
                "strength_ceiling": STRENGTH,
                "protocol": PROTOCOL,
                "split_seed": SPLIT_SEED,
                "model_seed": seed,
                "gate_init_bias": args.gate_init_bias,
                "architecture": "11-16-8-1 conservative sigmoid gate",
            },
            seed_dir / "best_safegate.pt",
        )

        # ---------------------------------------------------------------------
        # Internal validation evaluation
        # ---------------------------------------------------------------------
        # complete val safe predictions
        g_internal, z_safe_internal, p_safe_internal = infer_safegate(
            model=model,
            identity_fallback=fallback,
            X_gate=X_gate_internal,
            z_d2=result_internal["z_d2"],
            context_total=context_total_internal,
            device=device,
        )

        val_pos_map = {
            int(g): i
            for i, g in enumerate(val_idx.tolist())
        }

        z_safe_val_all = z_current_val_all.copy()

        for local_pos in np.where(local_val_mask)[0]:
            global_idx = int(internal_global[local_pos])
            z_safe_val_all[val_pos_map[global_idx]] = z_safe_internal[local_pos]

        p_d2_val_all = sigmoid_np(z_d2_val_all)
        p_current_val_all = sigmoid_np(z_current_val_all)
        p_safe_val_all = sigmoid_np(z_safe_val_all)

        append_metric_rows(
            metric_rows,
            seed=seed,
            benchmark="internal",
            scope="canonical_val_662",
            y=y_val_all,
            models={
                "D2Deep": (p_d2_val_all, z_d2_val_all),
                "CurrentBioD2Deep": (p_current_val_all, z_current_val_all),
                "SafeGate": (p_safe_val_all, z_safe_val_all),
            },
        )

        internal_pred = pd.DataFrame({
            "training_row_index": val_idx,
            "label": y_val_all,
            "d2deep_probability": p_d2_val_all,
            "current_biod2deep_probability": p_current_val_all,
            "safegate_probability": p_safe_val_all,
            "context_complete_for_gate": np.isin(val_idx, complete_val).astype(int),
        })
        internal_pred.to_csv(
            seed_dir / "internal_validation_predictions.csv",
            index=False,
        )

        # ---------------------------------------------------------------------
        # FIVE-GENE frozen external
        # ---------------------------------------------------------------------
        result_five = reference.compute_frozen_pipeline(
            seed=seed,
            root=root,
            training_pool=training_pool,
            X_training=X_training,
            y_training=y_training,
            train_idx=train_idx,
            val_idx=val_idx,
            X_external=X_five,
            external_df=five_df,
            external_phys_raw=five_phys_raw,
            device=device,
            batch_size=args.batch_size,
            tolerance=args.reconstruction_tolerance,
        )

        raw_five, _ = build_gate_raw_frame(
            five_df,
            result_five,
            plddt_mode=plddt_mode,
        )
        X_gate_five = transform_gate_features(raw_five, prep)
        context_total_five = (
            result_five["r_core"]
            + result_five["delta_semantic"]
        )

        g_five, z_safe_five, p_safe_five = infer_safegate(
            model=model,
            identity_fallback=fallback,
            X_gate=X_gate_five,
            z_d2=result_five["z_d2"],
            context_total=context_total_five,
            device=device,
        )

        p_d2_five = np.asarray(result_five["p_d2"], dtype=np.float64)
        z_d2_five = np.asarray(result_five["z_d2"], dtype=np.float64)
        p_bio_five = np.asarray(result_five["p_final"], dtype=np.float64)
        z_bio_five = np.asarray(result_five["z_final"], dtype=np.float64)

        for scope_name, mask in five_scopes.items():
            append_metric_rows(
                metric_rows,
                seed=seed,
                benchmark="five_gene",
                scope=scope_name,
                y=y_five[mask],
                models={
                    "D2Deep": (p_d2_five[mask], z_d2_five[mask]),
                    "CurrentBioD2Deep": (p_bio_five[mask], z_bio_five[mask]),
                    "SafeGate": (p_safe_five[mask], z_safe_five[mask]),
                },
            )

            gate_rows.append({
                "seed": seed,
                "benchmark": "five_gene",
                "scope": scope_name,
                "n": int(mask.sum()),
                "gate_mean": float(np.mean(g_five[mask])),
                "gate_sd": float(np.std(g_five[mask], ddof=1)),
                "gate_q10": float(np.quantile(g_five[mask], 0.10)),
                "gate_q50": float(np.quantile(g_five[mask], 0.50)),
                "gate_q90": float(np.quantile(g_five[mask], 0.90)),
                "frac_gate_lt_095": float(np.mean(g_five[mask] < 0.95)),
                "frac_gate_lt_080": float(np.mean(g_five[mask] < 0.80)),
            })

            rescue_rows.append({
                "seed": seed,
                "benchmark": "five_gene",
                "scope": scope_name,
                "comparison": "SafeGate_vs_D2Deep",
                **rescue_counts(
                    y_five[mask],
                    p_d2_five[mask],
                    p_safe_five[mask],
                ),
            })

        five_pred = five_df.copy()
        five_pred["seed"] = seed
        five_pred["d2deep_probability"] = p_d2_five
        five_pred["current_biod2deep_probability"] = p_bio_five
        five_pred["safegate_probability"] = p_safe_five
        five_pred["safegate_g"] = g_five
        five_pred["effective_strength"] = STRENGTH * g_five
        five_pred.to_csv(
            seed_dir / "five_gene_predictions.csv",
            index=False,
        )

        # ---------------------------------------------------------------------
        # DRGN frozen external
        # ---------------------------------------------------------------------
        result_drgn = reference.compute_frozen_pipeline(
            seed=seed,
            root=root,
            training_pool=training_pool,
            X_training=X_training,
            y_training=y_training,
            train_idx=train_idx,
            val_idx=val_idx,
            X_external=X_drgn,
            external_df=drgn_df,
            external_phys_raw=drgn_phys_raw,
            device=device,
            batch_size=args.batch_size,
            tolerance=args.reconstruction_tolerance,
        )

        raw_drgn, _ = build_gate_raw_frame(
            drgn_df,
            result_drgn,
            plddt_mode=plddt_mode,
        )
        X_gate_drgn = transform_gate_features(raw_drgn, prep)
        context_total_drgn = (
            result_drgn["r_core"]
            + result_drgn["delta_semantic"]
        )

        g_drgn, z_safe_drgn, p_safe_drgn = infer_safegate(
            model=model,
            identity_fallback=fallback,
            X_gate=X_gate_drgn,
            z_d2=result_drgn["z_d2"],
            context_total=context_total_drgn,
            device=device,
        )

        p_d2_drgn = np.asarray(result_drgn["p_d2"], dtype=np.float64)
        z_d2_drgn = np.asarray(result_drgn["z_d2"], dtype=np.float64)
        p_bio_drgn = np.asarray(result_drgn["p_final"], dtype=np.float64)
        z_bio_drgn = np.asarray(result_drgn["z_final"], dtype=np.float64)

        for scope_name in [
            "context_ready_full_2578",
            "mutation_unseen_1662",
            "exact_mutation_seen_916",
        ]:
            mask = drgn_scopes[scope_name]

            append_metric_rows(
                metric_rows,
                seed=seed,
                benchmark="drgn",
                scope=scope_name,
                y=y_drgn[mask],
                models={
                    "D2Deep": (p_d2_drgn[mask], z_d2_drgn[mask]),
                    "CurrentBioD2Deep": (p_bio_drgn[mask], z_bio_drgn[mask]),
                    "SafeGate": (p_safe_drgn[mask], z_safe_drgn[mask]),
                },
            )

            gate_rows.append({
                "seed": seed,
                "benchmark": "drgn",
                "scope": scope_name,
                "n": int(mask.sum()),
                "gate_mean": float(np.mean(g_drgn[mask])),
                "gate_sd": float(np.std(g_drgn[mask], ddof=1)),
                "gate_q10": float(np.quantile(g_drgn[mask], 0.10)),
                "gate_q50": float(np.quantile(g_drgn[mask], 0.50)),
                "gate_q90": float(np.quantile(g_drgn[mask], 0.90)),
                "frac_gate_lt_095": float(np.mean(g_drgn[mask] < 0.95)),
                "frac_gate_lt_080": float(np.mean(g_drgn[mask] < 0.80)),
            })

            rescue_rows.append({
                "seed": seed,
                "benchmark": "drgn",
                "scope": scope_name,
                "comparison": "SafeGate_vs_D2Deep",
                **rescue_counts(
                    y_drgn[mask],
                    p_d2_drgn[mask],
                    p_safe_drgn[mask],
                ),
            })

        drgn_pred = drgn_df.copy()
        drgn_pred["seed"] = seed
        drgn_pred["d2deep_probability"] = p_d2_drgn
        drgn_pred["current_biod2deep_probability"] = p_bio_drgn
        drgn_pred["safegate_probability"] = p_safe_drgn
        drgn_pred["safegate_g"] = g_drgn
        drgn_pred["effective_strength"] = STRENGTH * g_drgn
        drgn_pred.to_csv(
            seed_dir / "drgn_predictions.csv",
            index=False,
        )

        seed_summary = {
            "seed": seed,
            "protocol": PROTOCOL,
            "best_source": train_result["best_source"],
            "identity_fallback": fallback,
            "best_epoch": train_result["best_epoch"],
            "current_biod2deep_val_bce": train_result["current_val_loss"],
            "best_safegate_val_bce": train_result["best_val_loss"],
            "delta_val_bce": (
                train_result["best_val_loss"]
                - train_result["current_val_loss"]
            ),
            "n_gate_train": train_result["n_gate_train"],
            "n_gate_val": train_result["n_gate_val"],
            "plddt_mode": plddt_mode,
        }

        (seed_dir / "seed_summary.json").write_text(
            json.dumps(
                seed_summary,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        seed_summaries.append(seed_summary)

        # Console headline per seed
        mu = drgn_scopes["mutation_unseen_1662"]
        mf = five_scopes["unseen_mutation_461"]

        md2 = metrics(y_drgn[mu], p_d2_drgn[mu], z_d2_drgn[mu])
        msafe = metrics(y_drgn[mu], p_safe_drgn[mu], z_safe_drgn[mu])

        print(
            f"DRGN unseen seed {seed}: "
            f"AUROC {md2['roc_auc']:.6f}->{msafe['roc_auc']:.6f} "
            f"(Δ {msafe['roc_auc']-md2['roc_auc']:+.6f}) | "
            f"AUPRC {md2['pr_auc']:.6f}->{msafe['pr_auc']:.6f} "
            f"(Δ {msafe['pr_auc']-md2['pr_auc']:+.6f}) | "
            f"F1 {md2['f1']:.6f}->{msafe['f1']:.6f} "
            f"(Δ {msafe['f1']-md2['f1']:+.6f}) | "
            f"MCC {md2['mcc']:.6f}->{msafe['mcc']:.6f} "
            f"(Δ {msafe['mcc']-md2['mcc']:+.6f})"
        )

        f_d2 = metrics(y_five[mf], p_d2_five[mf], z_d2_five[mf])
        f_safe = metrics(y_five[mf], p_safe_five[mf], z_safe_five[mf])

        print(
            f"Five-Gene unseen seed {seed}: "
            f"F1 Δ {f_safe['f1']-f_d2['f1']:+.6f} | "
            f"MCC Δ {f_safe['mcc']-f_d2['mcc']:+.6f} | "
            f"AUROC Δ {f_safe['roc_auc']-f_d2['roc_auc']:+.6f}"
        )

    # -------------------------------------------------------------------------
    # [5/9] Aggregate
    # -------------------------------------------------------------------------
    print("\n[5/9] AGGREGATE METRICS + DELTAS")

    metric_df = pd.DataFrame(metric_rows)
    delta_df = add_delta_rows(metric_df)
    agg_metric = aggregate_metrics(metric_df)
    agg_delta = aggregate_deltas(delta_df)
    gate_df = pd.DataFrame(gate_rows)
    rescue_df = pd.DataFrame(rescue_rows)
    seed_summary_df = pd.DataFrame(seed_summaries)

    metric_df.to_csv(out_root / "per_seed_metrics.csv", index=False)
    delta_df.to_csv(out_root / "paired_deltas.csv", index=False)
    agg_metric.to_csv(out_root / "aggregate_metrics.csv", index=False)
    agg_delta.to_csv(out_root / "aggregate_deltas.csv", index=False)
    gate_df.to_csv(out_root / "gate_behavior.csv", index=False)
    rescue_df.to_csv(out_root / "rescue_summary.csv", index=False)
    seed_summary_df.to_csv(out_root / "seed_training_summary.csv", index=False)

    # -------------------------------------------------------------------------
    # [6/9] Figures
    # -------------------------------------------------------------------------
    print("\n[6/9] SAVE SVG FIGURES")
    save_delta_figure(agg_delta, svg_dir)
    save_gate_behavior_figure(gate_df, svg_dir)

    # -------------------------------------------------------------------------
    # [7/9] Console headline
    # -------------------------------------------------------------------------
    print("\n" + "=" * 170)
    print("STAGE 43B — INTERNAL CANONICAL VALIDATION")
    print("=" * 170)

    cols_show = [
        "benchmark",
        "scope",
        "comparison",
        "delta_bce_loss_mean",
        "delta_roc_auc_mean",
        "delta_pr_auc_mean",
        "delta_f1_mean",
        "delta_mcc_mean",
        "delta_recall_mean",
    ]
    internal_head = agg_delta[
        (agg_delta["benchmark"] == "internal")
        & (agg_delta["scope"] == "canonical_val_662")
    ]
    print(
        internal_head[
            [c for c in cols_show if c in internal_head.columns]
        ].to_string(index=False)
    )

    print("\n" + "=" * 170)
    print("STAGE 43B — EXTERNAL MUTATION-UNSEEN HEADLINE")
    print("=" * 170)

    external_head = agg_delta[
        (
            (agg_delta["benchmark"] == "five_gene")
            & (agg_delta["scope"] == "unseen_mutation_461")
        )
        |
        (
            (agg_delta["benchmark"] == "drgn")
            & (agg_delta["scope"] == "mutation_unseen_1662")
        )
    ].copy()

    print(
        external_head[
            [c for c in cols_show if c in external_head.columns]
        ].to_string(index=False)
    )

    print("\n" + "=" * 170)
    print("STAGE 43B — GATE TRAINING SUMMARY")
    print("=" * 170)
    print(
        seed_summary_df[
            [
                "seed",
                "best_source",
                "identity_fallback",
                "best_epoch",
                "current_biod2deep_val_bce",
                "best_safegate_val_bce",
                "delta_val_bce",
                "n_gate_train",
                "n_gate_val",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 170)
    print("STAGE 43B — EXTERNAL GATE BEHAVIOR")
    print("=" * 170)

    gate_head = (
        gate_df[
            gate_df["scope"].isin(
                ["unseen_mutation_461", "mutation_unseen_1662"]
            )
        ]
        .groupby(["benchmark", "scope"], as_index=False)
        .agg(
            gate_mean=("gate_mean", "mean"),
            gate_sd_across_seeds=("gate_mean", "std"),
            frac_gate_lt_095=("frac_gate_lt_095", "mean"),
            frac_gate_lt_080=("frac_gate_lt_080", "mean"),
        )
    )
    print(gate_head.to_string(index=False))

    # -------------------------------------------------------------------------
    # [8/9] Summary JSON
    # -------------------------------------------------------------------------
    summary = {
        "stage": "43B",
        "experiment": "Conservative Reliability-Aware SafeGate",
        "protocol": PROTOCOL,
        "split_seed": SPLIT_SEED,
        "model_seeds": [int(x) for x in args.model_seeds],
        "strength_ceiling": STRENGTH,
        "gate_features": GATE_FEATURES,
        "gate_architecture": "11-16-8-1 sigmoid",
        "gate_init_bias": args.gate_init_bias,
        "training_policy": (
            "Gate trained only on internal canonical-grouped context-complete rows; "
            "context-incomplete validation rows preserve CurrentBioD2Deep; "
            "Five-Gene and DRGN are frozen external evaluation only."
        ),
        "identity_safe_fallback": True,
        "n_training_rows": EXPECTED_TRAINING_ROWS,
        "n_context_complete_internal": int(len(complete_indices)),
        "n_gate_train": int(len(complete_train)),
        "n_gate_val": int(len(complete_val)),
        "aggregate_deltas": agg_delta.to_dict(orient="records"),
        "seed_training_summary": seed_summary_df.to_dict(orient="records"),
    }

    (out_root / "stage43b_summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # [9/9] Saved files
    # -------------------------------------------------------------------------
    print("\n[9/9] SAVED OUTPUTS")
    for p in [
        out_root / "per_seed_metrics.csv",
        out_root / "paired_deltas.csv",
        out_root / "aggregate_metrics.csv",
        out_root / "aggregate_deltas.csv",
        out_root / "gate_behavior.csv",
        out_root / "rescue_summary.csv",
        out_root / "seed_training_summary.csv",
        out_root / "stage43b_summary.json",
        svg_dir / "stage43b_unseen_metric_delta.svg",
        svg_dir / "stage43b_gate_behavior.svg",
    ]:
        print(p)

    print("\n" + "=" * 170)
    print("STAGE 43B: COMPLETE")
    print("=" * 170)


if __name__ == "__main__":
    main()
