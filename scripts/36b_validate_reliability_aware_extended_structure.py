#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
36b_validate_reliability_aware_extended_structure.py

Stage 36B — Extended Structure Role Reassignment

Purpose
-------
Stage 36A showed that the direct Extended-Structure Expert was redundant:
removing it improved AUROC/AUPRC/loss while preserving F1/MCC.

This experiment does NOT re-introduce a full structure expert.
Instead, the remaining extended-structure fields are assigned explicit roles:

Biological signal:
    rsa_raw
    rsa_x_gemme

Reliability / availability:
    aligned
    structure_weight_from_output

The selected Stage-36A semantic model is frozen:
    Evolution-Semantics Expert
    + Regional-Context Expert
    + Adaptive Gate
    + no direct Extended-Structure semantic inputs

A tiny bounded correction is added on top:

    delta_ext =
        reliability
        * (w1 * rsa_z + w2 * rsa_x_gemme_z + b)

    z_final =
        z_d2deep
        + strength * tanh(
            r_core
            + delta_semantic
            + tanh(delta_ext)
        )

The new linear layer is zero initialized, so epoch 0 is EXACTLY the
selected Stage-36A baseline.

Variants
--------
1) interaction_reliability
   signal: rsa_x_gemme only
   gate: aligned * structure_weight

2) rsa_plus_interaction_reliability
   signal: rsa + rsa_x_gemme
   gate: aligned * structure_weight

3) interaction_aligned_only
   signal: rsa_x_gemme
   gate: aligned only

4) interaction_weight_only
   signal: rsa_x_gemme
   gate: structure_weight only

5) ungated_interaction
   signal: rsa_x_gemme
   gate: availability only

All trainable variants use the SAME 2->1 linear layer (3 parameters).
Inactive signal slots are zeroed, so parameter count is matched.

Interpretation
--------------
If reliability-aware variants beat ungated_interaction, that supports the
idea that aligned / structure_weight_from_output are better treated as
reliability rather than direct pathogenicity predictors.

Default
-------
mutation_grouped / split42 / upstream seed45 / core refiner seed45 /
semantic model seed45 / model seed45 / strength0.2

Run
---
python scripts/36b_validate_reliability_aware_extended_structure.py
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


# ============================================================================
# Constants
# ============================================================================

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

GROUP_SPECS = {
    "evolution_semantics": {
        "standardized": [],
        "unit_interval": [],
        "binary": [],
        "categorical": [
            "variant_class",
            "residue_class",
        ],
    },
    "extended_structure": {
        "standardized": [
            "rsa_raw",
            "rsa_x_gemme",
            "structure_weight_from_output",
        ],
        "unit_interval": [],
        "binary": [
            "aligned",
        ],
        "categorical": [],
    },
    "regional_context": {
        "standardized": [
            "gemme_segment_mean",
        ],
        "unit_interval": [
            "plddt_segment_mean",
        ],
        "binary": [],
        "categorical": [
            "gemme_segment_state",
            "plddt_segment_state",
        ],
    },
}

DEFAULT_PROTOCOL = "mutation_grouped"
DEFAULT_SPLIT_SEED = 42
DEFAULT_UPSTREAM_MODEL_SEED = 45
DEFAULT_CORE_REFINER_SEED = 45
DEFAULT_SEMANTIC_MODEL_SEED = 45
DEFAULT_MODEL_SEED = 45
DEFAULT_STRENGTH = 0.2
DEFAULT_EPOCHS = 400
DEFAULT_LR = 0.01
DEFAULT_PATIENCE = 70
THRESHOLD = 0.5

CORE_REFINER_INPUT = 6
CORE_REFINER_HIDDEN = 8
CORE_ANCHOR_DIM = 4
EXPERT_HIDDEN = 8


VARIANTS = {
    "interaction_reliability": {
        "use_rsa": False,
        "use_interaction": True,
        "gate_mode": "aligned_x_weight",
    },
    "rsa_plus_interaction_reliability": {
        "use_rsa": True,
        "use_interaction": True,
        "gate_mode": "aligned_x_weight",
    },
    "interaction_aligned_only": {
        "use_rsa": False,
        "use_interaction": True,
        "gate_mode": "aligned",
    },
    "interaction_weight_only": {
        "use_rsa": False,
        "use_interaction": True,
        "gate_mode": "weight",
    },
    "ungated_interaction": {
        "use_rsa": False,
        "use_interaction": True,
        "gate_mode": "availability",
    },
}


# ============================================================================
# Frozen upstream models
# ============================================================================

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

    def forward(self, x, availability):
        return availability * self.linear(x)


class StructureReliabilityConditioner(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, burial_z, reliability, availability):
        return availability * reliability * self.linear(burial_z)


class NoPairwiseCoreRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.local_encoder = nn.Linear(CORE_REFINER_INPUT, CORE_REFINER_HIDDEN)
        self.output = nn.Linear(CORE_REFINER_HIDDEN, 1)

    def forward(self, r_phys, r_evo, r_struct):
        zero = torch.zeros_like(r_phys)
        q = torch.cat(
            [r_phys, r_evo, r_struct, zero, zero, zero],
            dim=1,
        )
        h = torch.tanh(self.local_encoder(q))
        return torch.tanh(self.output(h))


class ScalarExpert(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Linear(input_dim, EXPERT_HIDDEN)
        self.output = nn.Linear(EXPERT_HIDDEN, 1)

    def forward(self, x):
        h = torch.tanh(self.encoder(x))
        return torch.tanh(self.output(h))


class SemanticExpertFusion(nn.Module):
    def __init__(self, group_dims):
        super().__init__()

        self.group_names = [
            "evolution_semantics",
            "extended_structure",
            "regional_context",
        ]

        self.experts = nn.ModuleDict({
            g: ScalarExpert(CORE_ANCHOR_DIM + group_dims[g])
            for g in self.group_names
        })

        self.gate = nn.Linear(CORE_ANCHOR_DIM, 3)

    def forward(self, core_anchors, group_inputs, return_details=False):
        outs = []

        for g in self.group_names:
            x = torch.cat(
                [core_anchors, group_inputs[g]],
                dim=1,
            )
            outs.append(
                self.experts[g](x)
            )

        outs = torch.cat(
            outs,
            dim=1,
        )

        gates = torch.softmax(
            self.gate(core_anchors),
            dim=1,
        )

        delta = torch.sum(
            gates * outs,
            dim=1,
            keepdim=True,
        )

        if return_details:
            return delta, gates, outs

        return delta


# ============================================================================
# New tiny extended-structure correction
# ============================================================================

class ReliabilityAwareExtendedStructure(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 1)

        # Exact selected semantic baseline at epoch 0.
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, signal_2d, reliability):
        raw = self.linear(signal_2d)
        return reliability * torch.tanh(raw)


# ============================================================================
# Utilities
# ============================================================================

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
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-x))


def bool_to_float(series):
    num = pd.to_numeric(series, errors="coerce")

    if num.notna().sum() == series.notna().sum():
        return (
            num.fillna(0).to_numpy(np.float32) > 0
        ).astype(np.float32)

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
            raise ValueError(
                f"Unknown boolean value: {v!r}"
            )

    return np.asarray(out, dtype=np.float32)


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
        raise ValueError(
            f"Unexpected {name} range max={mx}"
        )

    return np.clip(x, 0.0, 1.0)


def robust_weight_to_01(raw, train_idx):
    """
    Convert structure_weight_from_output into a monotonic reliability score.

    - If training values already lie approximately in [0,1], clip directly.
    - Otherwise use train-only 5th/95th percentile scaling and clip.
    Missing values become 0 reliability.
    """
    x = np.asarray(raw, dtype=np.float64).copy()

    train = x[train_idx]
    train = train[np.isfinite(train)]

    if len(train) == 0:
        return np.zeros_like(x, dtype=np.float32), {
            "mode": "all_missing",
        }

    lo_raw = float(np.min(train))
    hi_raw = float(np.max(train))

    if lo_raw >= -1e-6 and hi_raw <= 1.000001:
        out = np.clip(x, 0.0, 1.0)
        mode = "clip_0_1"
        meta = {
            "mode": mode,
            "train_min": lo_raw,
            "train_max": hi_raw,
        }
    else:
        q05 = float(np.quantile(train, 0.05))
        q95 = float(np.quantile(train, 0.95))

        if q95 <= q05 + 1e-12:
            q05 = float(np.min(train))
            q95 = float(np.max(train))

        if q95 <= q05 + 1e-12:
            out = np.ones_like(x, dtype=np.float64)
            mode = "constant_to_one"
        else:
            out = (x - q05) / (q95 - q05)
            out = np.clip(out, 0.0, 1.0)
            mode = "train_q05_q95_scale"

        meta = {
            "mode": mode,
            "q05": q05,
            "q95": q95,
            "train_min": lo_raw,
            "train_max": hi_raw,
        }

    out[~np.isfinite(out)] = 0.0

    return out.astype(np.float32), meta


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    pred = (p >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1],
    ).ravel()

    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
    }


def bce_logits(y, z):
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)

    return float(
        np.mean(
            np.maximum(z, 0)
            - z * y
            + np.log1p(
                np.exp(-np.abs(z))
            )
        )
    )


def infer_logits(model, X, device, batch_size=256):
    model.eval()
    out = []

    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(
                X[start:start + batch_size]
            ).to(device)

            out.append(
                model(xb)
                .squeeze(1)
                .cpu()
                .numpy()
            )

    return np.concatenate(out).astype(np.float64)


def extract_physchem_state(path):
    obj = torch.load(
        path,
        map_location="cpu",
    )

    state = obj.get(
        "model_state_dict",
        obj,
    )

    candidates = [
        (k, v)
        for k, v in state.items()
        if torch.is_tensor(v)
        and tuple(v.shape) == (1, 15)
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            "Could not identify PhysChem 15->1 layer."
        )

    wk, wt = candidates[0]
    bk = wk.rsplit(".", 1)[0] + ".bias"

    return (
        wt.detach()
        .cpu()
        .numpy()
        .reshape(15)
        .astype(np.float64),
        float(
            state[bk]
            .detach()
            .cpu()
            .reshape(-1)[0]
            .item()
        ),
    )


def build_evolution_features(pool, prep_path):
    prep = json.loads(
        prep_path.read_text(
            encoding="utf-8"
        )
    )

    raw = (
        pool[EVOL_CONT_COLS]
        .apply(
            pd.to_numeric,
            errors="coerce",
        )
        .to_numpy(np.float64)
    )

    availability = (
        np.isfinite(raw)
        .all(axis=1)
        .astype(np.float32)
    )

    x = raw.copy()

    for j, col in enumerate(EVOL_CONT_COLS):
        info = prep["fields"][col]

        median = float(
            info["median_for_missing"]
        )
        mean = float(
            info["mean"]
        )
        std = max(
            float(info["std"]),
            1e-12,
        )

        miss = ~np.isfinite(
            x[:, j]
        )

        x[miss, j] = median
        x[:, j] = (
            x[:, j] - mean
        ) / std

    confidence = bool_to_float(
        pool[CONF_COL]
    )

    X = np.column_stack(
        [x, confidence]
    ).astype(np.float32)

    return X, availability


def tensor_col(x, idx, device):
    return torch.from_numpy(
        np.asarray(
            x[idx],
            dtype=np.float32,
        ).reshape(-1, 1)
    ).to(device)


def build_group_matrices(pool, train_idx):
    matrices = {}
    feature_names = {}

    for group_name, spec in GROUP_SPECS.items():
        parts = []
        names = []

        for col in spec["standardized"]:
            raw = pd.to_numeric(
                pool[col],
                errors="coerce",
            ).to_numpy(np.float64)

            obs = raw[train_idx]
            obs = obs[np.isfinite(obs)]

            if len(obs) == 0:
                raise ValueError(
                    f"No finite train values for {col}"
                )

            median = float(np.median(obs))
            mean = float(np.mean(obs))
            std = float(np.std(obs))

            if std < 1e-12:
                std = 1.0

            missing = (
                ~np.isfinite(raw)
            ).astype(np.float32)

            filled = raw.copy()
            filled[
                ~np.isfinite(filled)
            ] = median

            z = (
                (filled - mean) / std
            ).astype(np.float32)

            parts += [
                z.reshape(-1, 1),
                missing.reshape(-1, 1),
            ]

            names += [
                f"{col}_z",
                f"{col}_missing",
            ]

        for col in spec["unit_interval"]:
            raw = pd.to_numeric(
                pool[col],
                errors="coerce",
            ).to_numpy(np.float64)

            x01 = normalize_01(
                raw,
                col,
            )

            missing = (
                ~np.isfinite(x01)
            ).astype(np.float32)

            x01[
                ~np.isfinite(x01)
            ] = 0.0

            parts += [
                x01.astype(np.float32).reshape(-1, 1),
                missing.reshape(-1, 1),
            ]

            names += [
                f"{col}_01",
                f"{col}_missing",
            ]

        for col in spec["binary"]:
            x = bool_to_float(
                pool[col]
            )

            parts.append(
                x.reshape(-1, 1)
            )

            names.append(col)

        for col in spec["categorical"]:
            raw = (
                pool[col]
                .astype("string")
                .fillna("__MISSING__")
                .astype(str)
                .to_numpy()
            )

            categories = sorted(
                set(
                    raw[train_idx]
                    .tolist()
                )
            )

            if "__MISSING__" not in categories:
                categories.append(
                    "__MISSING__"
                )

            if "__UNK__" not in categories:
                categories.append(
                    "__UNK__"
                )

            lookup = {
                c: i
                for i, c in enumerate(categories)
            }

            onehot = np.zeros(
                (len(pool), len(categories)),
                dtype=np.float32,
            )

            for i, value in enumerate(raw):
                key = (
                    value
                    if value in lookup
                    else "__UNK__"
                )
                onehot[i, lookup[key]] = 1.0

            parts.append(onehot)

            names += [
                f"{col}={c}"
                for c in categories
            ]

        matrices[group_name] = np.concatenate(
            parts,
            axis=1,
        ).astype(np.float32)

        feature_names[group_name] = names

    return matrices, feature_names


# ============================================================================
# Train one tiny correction
# ============================================================================

def train_variant(
    *,
    variant_name,
    config,
    rsa_z,
    interaction_z,
    aligned,
    weight01,
    availability,
    z_d2,
    r_selected,
    y,
    train_idx,
    val_idx,
    strength,
    model_seed,
    epochs,
    lr,
    patience,
    device,
    out_dir,
):
    seed_all(model_seed)

    signal = np.column_stack([
        rsa_z if config["use_rsa"] else np.zeros_like(rsa_z),
        interaction_z if config["use_interaction"] else np.zeros_like(interaction_z),
    ]).astype(np.float32)

    if config["gate_mode"] == "aligned_x_weight":
        reliability = (
            availability
            * aligned
            * weight01
        )
    elif config["gate_mode"] == "aligned":
        reliability = (
            availability
            * aligned
        )
    elif config["gate_mode"] == "weight":
        reliability = (
            availability
            * weight01
        )
    elif config["gate_mode"] == "availability":
        reliability = availability.copy()
    else:
        raise ValueError(
            config["gate_mode"]
        )

    model = ReliabilityAwareExtendedStructure().to(
        device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4,
    )

    loss_fn = nn.BCEWithLogitsLoss()

    xtr = torch.from_numpy(
        signal[train_idx]
    ).to(device)

    xva = torch.from_numpy(
        signal[val_idx]
    ).to(device)

    reltr = tensor_col(
        reliability,
        train_idx,
        device,
    )

    relva = tensor_col(
        reliability,
        val_idx,
        device,
    )

    zdtr = tensor_col(
        z_d2,
        train_idx,
        device,
    )

    zdva = tensor_col(
        z_d2,
        val_idx,
        device,
    )

    rstr = tensor_col(
        r_selected,
        train_idx,
        device,
    )

    rsva = tensor_col(
        r_selected,
        val_idx,
        device,
    )

    ytr = torch.from_numpy(
        y[train_idx]
        .astype(np.float32)
        .reshape(-1, 1)
    ).to(device)

    yva = torch.from_numpy(
        y[val_idx]
        .astype(np.float32)
        .reshape(-1, 1)
    ).to(device)

    baseline_loss = bce_logits(
        y[val_idx],
        z_d2[val_idx]
        + strength
        * np.tanh(
            r_selected[val_idx]
        ),
    )

    best_loss = baseline_loss
    best_epoch = 0

    best_state = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
    }

    no_improve = 0
    history = []

    for epoch in range(
        1,
        epochs + 1,
    ):
        model.train()
        optimizer.zero_grad(
            set_to_none=True
        )

        delta = model(
            xtr,
            reltr,
        )

        z = (
            zdtr
            + strength
            * torch.tanh(
                rstr + delta
            )
        )

        train_loss = loss_fn(
            z,
            ytr,
        )

        train_loss.backward()
        optimizer.step()

        model.eval()

        with torch.no_grad():
            dval = model(
                xva,
                relva,
            )

            zval = (
                zdva
                + strength
                * torch.tanh(
                    rsva + dval
                )
            )

            val_loss = float(
                loss_fn(
                    zval,
                    yva,
                )
                .cpu()
                .item()
            )

            pval = (
                torch.sigmoid(
                    zval
                )
                .squeeze(1)
                .cpu()
                .numpy()
            )

        vm = metrics(
            y[val_idx],
            pval,
        )

        history.append({
            "epoch": epoch,
            "train_loss": float(
                train_loss
                .detach()
                .cpu()
                .item()
            ),
            "val_loss": val_loss,
            "roc_auc": vm["roc_auc"],
            "pr_auc": vm["pr_auc"],
            "f1": vm["f1"],
            "mcc": vm["mcc"],
        })

        if val_loss < best_loss - 1e-8:
            best_loss = val_loss
            best_epoch = epoch

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    model.load_state_dict(
        best_state
    )
    model.eval()

    with torch.no_grad():
        dval = model(
            xva,
            relva,
        )

        zval = (
            zdva
            + strength
            * torch.tanh(
                rsva + dval
            )
        )

        pval = (
            torch.sigmoid(
                zval
            )
            .squeeze(1)
            .cpu()
            .numpy()
        )

        dval_np = (
            dval
            .squeeze(1)
            .cpu()
            .numpy()
        )

    vm = metrics(
        y[val_idx],
        pval,
    )

    state = best_state

    w = (
        state["linear.weight"]
        .detach()
        .cpu()
        .numpy()
        .reshape(-1)
    )

    b = float(
        state["linear.bias"]
        .detach()
        .cpu()
        .reshape(-1)[0]
        .item()
    )

    run_dir = (
        out_dir
        / variant_name
    )
    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(
        history
    ).to_csv(
        run_dir / "history.csv",
        index=False,
    )

    torch.save(
        {
            "variant": variant_name,
            "configuration": config,
            "best_epoch": int(best_epoch),
            "model_state_dict": best_state,
            "strength": float(strength),
        },
        run_dir / "best_model.pt",
    )

    pd.DataFrame({
        "training_row_index": val_idx,
        "label": y[val_idx],
        "probability": pval,
        "extended_structure_delta": dval_np,
        "reliability": reliability[val_idx],
        "rsa_z": rsa_z[val_idx],
        "rsa_x_gemme_z": interaction_z[val_idx],
    }).to_csv(
        run_dir / "validation_predictions.csv",
        index=False,
    )

    result = {
        "variant": variant_name,
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_loss),
        "weight_rsa": float(w[0]),
        "weight_rsa_x_gemme": float(w[1]),
        "bias": b,
        "mean_reliability_val": float(
            reliability[val_idx].mean()
        ),
        "mean_abs_delta_val": float(
            np.mean(
                np.abs(dval_np)
            )
        ),
        **vm,
    }

    (
        run_dir / "metrics.json"
    ).write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return result


# ============================================================================
# Main
# ============================================================================

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )

    ap.add_argument(
        "--protocol",
        choices=[
            "row_stratified",
            "mutation_grouped",
            "canonical_grouped",
        ],
        default=DEFAULT_PROTOCOL,
    )

    ap.add_argument(
        "--split-seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
    )

    ap.add_argument(
        "--upstream-model-seed",
        type=int,
        default=DEFAULT_UPSTREAM_MODEL_SEED,
    )

    ap.add_argument(
        "--core-refiner-seed",
        type=int,
        default=DEFAULT_CORE_REFINER_SEED,
    )

    ap.add_argument(
        "--semantic-model-seed",
        type=int,
        default=DEFAULT_SEMANTIC_MODEL_SEED,
    )

    ap.add_argument(
        "--model-seed",
        type=int,
        default=DEFAULT_MODEL_SEED,
    )

    ap.add_argument(
        "--strength",
        type=float,
        default=DEFAULT_STRENGTH,
    )

    ap.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
    )

    ap.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LR,
    )

    ap.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_PATIENCE,
    )

    args = ap.parse_args()

    root = args.project_root.resolve()

    tag = (
        f"{args.protocol}_"
        f"split{args.split_seed}_"
        f"model{args.upstream_model_seed}"
    )

    pool_path = (
        root
        / "data/processed/training/d2deep_training_pool_2200.csv"
    )

    feat_path = (
        root
        / "data/features/d2deep/d2deep_official_2200.npz"
    )

    split_path = (
        root
        / "data/processed/splits"
        / f"d2deep_split_indices_seed{args.split_seed}.npz"
    )

    d2_dir = (
        root
        / "outputs/training_v2/original_d2deep"
        / tag
    )

    phys_dir = (
        root
        / "outputs/training_v3/physchem_linear_residual"
        / tag
    )

    evo_dir = (
        root
        / "outputs/final"
        / f"seed{args.upstream_model_seed}"
        / "proteocast_local_evolution"
        / tag
    )

    struct_dir = (
        root
        / "outputs/final"
        / f"seed{args.upstream_model_seed}"
        / "proteocast_structure_v2"
        / tag
    )

    core_dir = (
        root
        / "outputs/final"
        / f"seed{args.upstream_model_seed}"
        / "fusion_architecture_multiseed"
        / f"{args.protocol}_split{args.split_seed}"
        / "no_pairwise"
        / f"refiner_seed{args.core_refiner_seed}"
    )

    semantic_dir = (
        root
        / "outputs/final"
        / f"seed{args.upstream_model_seed}"
        / "semantic_expert_ablations"
        / tag
        / "no_extended_structure"
    )

    required = [
        pool_path,
        feat_path,
        split_path,
        d2_dir / "best_model.pt",
        phys_dir / "best_model.pt",
        evo_dir / "best_evolution_conditioner.pt",
        evo_dir / "evolution_preprocessing.json",
        struct_dir / "best_structure_reliability_conditioner.pt",
        struct_dir / "structure_preprocessing.json",
        core_dir / "best_model.pt",
        semantic_dir / "best_model.pt",
    ]

    for p in required:
        if not p.exists():
            raise FileNotFoundError(p)

    out_dir = (
        root
        / "outputs/final"
        / f"seed{args.upstream_model_seed}"
        / "extended_structure_role_reassignment"
        / tag
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------------

    pool = pd.read_csv(
        pool_path
    ).reset_index(drop=True)

    d = np.load(
        feat_path
    )

    Xd = d["X"].astype(
        np.float32
    )

    y = d["y"].astype(
        np.int64
    )

    splits = np.load(
        split_path
    )

    train_idx, val_idx = get_indices(
        splits,
        args.protocol,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # ------------------------------------------------------------------------
    # D2Deep
    # ------------------------------------------------------------------------

    seed_all(
        args.upstream_model_seed
    )

    d2_model = OriginalD2Deep().to(
        device
    )

    d2_obj = torch.load(
        d2_dir / "best_model.pt",
        map_location=device,
    )

    d2_model.load_state_dict(
        d2_obj["model_state_dict"]
    )

    z_d2 = infer_logits(
        d2_model,
        Xd,
        device,
    )

    # ------------------------------------------------------------------------
    # PhysChem
    # ------------------------------------------------------------------------

    Xp_raw = (
        pool[PHYS_COLS]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .to_numpy(np.float64)
    )

    scaler = StandardScaler().fit(
        Xp_raw[train_idx]
    )

    Xp = scaler.transform(
        Xp_raw
    )

    wp, bp = extract_physchem_state(
        phys_dir / "best_model.pt"
    )

    r_phys = Xp @ wp + bp

    # ------------------------------------------------------------------------
    # Evolution
    # ------------------------------------------------------------------------

    Xe, evo_available = build_evolution_features(
        pool,
        evo_dir / "evolution_preprocessing.json",
    )

    evo_model = EvolutionConditioner().to(
        device
    )

    evo_obj = torch.load(
        evo_dir / "best_evolution_conditioner.pt",
        map_location=device,
    )

    evo_model.load_state_dict(
        evo_obj["model_state_dict"]
    )

    evo_model.eval()

    with torch.no_grad():
        r_evo = (
            evo_model(
                torch.from_numpy(
                    Xe
                ).to(device),
                torch.from_numpy(
                    evo_available
                    .reshape(-1, 1)
                ).to(device),
            )
            .squeeze(1)
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    # ------------------------------------------------------------------------
    # StructureV2
    # ------------------------------------------------------------------------

    struct_prep = json.loads(
        (
            struct_dir
            / "structure_preprocessing.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    burial_raw = pd.to_numeric(
        pool[BURIAL_COL],
        errors="coerce",
    ).to_numpy(np.float64)

    plddt_raw = pd.to_numeric(
        pool[PLDDT_COL],
        errors="coerce",
    ).to_numpy(np.float64)

    plddt = normalize_01(
        plddt_raw,
        PLDDT_COL,
    )

    struct_available = (
        np.isfinite(burial_raw)
        & np.isfinite(plddt)
    ).astype(np.float32)

    med = float(
        struct_prep["burial_training_median"]
    )
    mean = float(
        struct_prep["burial_training_mean"]
    )
    std = max(
        float(
            struct_prep["burial_training_std"]
        ),
        1e-12,
    )

    burial = burial_raw.copy()
    burial[
        ~np.isfinite(burial)
    ] = med

    burial_z = (
        (burial - mean) / std
    ).astype(
        np.float32
    ).reshape(-1, 1)

    plddt[
        ~np.isfinite(plddt)
    ] = 0.0

    plddt = plddt.astype(
        np.float32
    ).reshape(-1, 1)

    struct_model = (
        StructureReliabilityConditioner()
        .to(device)
    )

    struct_obj = torch.load(
        struct_dir
        / "best_structure_reliability_conditioner.pt",
        map_location=device,
    )

    struct_model.load_state_dict(
        struct_obj["model_state_dict"]
    )

    struct_model.eval()

    with torch.no_grad():
        r_struct = (
            struct_model(
                torch.from_numpy(
                    burial_z
                ).to(device),
                torch.from_numpy(
                    plddt
                ).to(device),
                torch.from_numpy(
                    struct_available
                    .reshape(-1, 1)
                ).to(device),
            )
            .squeeze(1)
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    # ------------------------------------------------------------------------
    # Frozen no-pairwise core
    # ------------------------------------------------------------------------

    core_model = (
        NoPairwiseCoreRefiner()
        .to(device)
    )

    core_obj = torch.load(
        core_dir / "best_model.pt",
        map_location=device,
    )

    core_model.load_state_dict(
        core_obj["model_state_dict"]
    )

    core_model.eval()

    def all_col(x):
        return torch.from_numpy(
            np.asarray(
                x,
                dtype=np.float32,
            ).reshape(-1, 1)
        ).to(device)

    with torch.no_grad():
        delta_core = (
            core_model(
                all_col(r_phys),
                all_col(r_evo),
                all_col(r_struct),
            )
            .squeeze(1)
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    r_core = (
        r_phys
        + r_evo
        + r_struct
        + delta_core
    )

    # ------------------------------------------------------------------------
    # Reconstruct selected Stage-36A semantic baseline:
    # no_extended_structure
    # ------------------------------------------------------------------------

    group_mats, feature_names = build_group_matrices(
        pool,
        train_idx,
    )

    group_dims = {
        g: int(x.shape[1])
        for g, x in group_mats.items()
    }

    semantic_model = SemanticExpertFusion(
        group_dims
    ).to(device)

    sem_obj = torch.load(
        semantic_dir / "best_model.pt",
        map_location=device,
    )

    semantic_model.load_state_dict(
        sem_obj["model_state_dict"]
    )

    semantic_model.eval()

    core_anchor_np = np.column_stack(
        [
            r_phys,
            r_evo,
            r_struct,
            delta_core,
        ]
    ).astype(np.float32)

    all_core_anchor = torch.from_numpy(
        core_anchor_np
    ).to(device)

    semantic_inputs = {
        "evolution_semantics": torch.from_numpy(
            group_mats["evolution_semantics"]
        ).to(device),

        # IMPORTANT: no_extended_structure = zero extended-structure group.
        "extended_structure": torch.zeros(
            (
                len(pool),
                group_dims["extended_structure"],
            ),
            dtype=torch.float32,
            device=device,
        ),

        "regional_context": torch.from_numpy(
            group_mats["regional_context"]
        ).to(device),
    }

    with torch.no_grad():
        delta_semantic = (
            semantic_model(
                all_core_anchor,
                semantic_inputs,
            )
            .squeeze(1)
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    r_selected = (
        r_core
        + delta_semantic
    )

    z_selected = (
        z_d2
        + args.strength
        * np.tanh(
            r_selected
        )
    )

    p_selected = sigmoid_np(
        z_selected
    )

    selected_metrics = metrics(
        y[val_idx],
        p_selected[val_idx],
    )

    selected_loss = bce_logits(
        y[val_idx],
        z_selected[val_idx],
    )

    # ------------------------------------------------------------------------
    # Prepare reassigned structure roles
    # ------------------------------------------------------------------------

    rsa_raw = pd.to_numeric(
        pool["rsa_raw"],
        errors="coerce",
    ).to_numpy(np.float64)

    interaction_raw = pd.to_numeric(
        pool["rsa_x_gemme"],
        errors="coerce",
    ).to_numpy(np.float64)

    aligned = bool_to_float(
        pool["aligned"]
    )

    weight_raw = pd.to_numeric(
        pool["structure_weight_from_output"],
        errors="coerce",
    ).to_numpy(np.float64)

    availability = (
        np.isfinite(rsa_raw)
        & np.isfinite(interaction_raw)
    ).astype(np.float32)

    def train_z(raw, name):
        obs = raw[train_idx]
        obs = obs[np.isfinite(obs)]

        if len(obs) == 0:
            raise ValueError(
                f"No finite training values for {name}"
            )

        median = float(np.median(obs))
        mean = float(np.mean(obs))
        std = float(np.std(obs))

        if std < 1e-12:
            std = 1.0

        x = raw.copy()
        x[
            ~np.isfinite(x)
        ] = median

        z = (
            (x - mean) / std
        ).astype(np.float32)

        return z, {
            "median": median,
            "mean": mean,
            "std": std,
        }

    rsa_z, rsa_prep = train_z(
        rsa_raw,
        "rsa_raw",
    )

    interaction_z, interaction_prep = train_z(
        interaction_raw,
        "rsa_x_gemme",
    )

    weight01, weight_meta = robust_weight_to_01(
        weight_raw,
        train_idx,
    )

    preprocessing = {
        "rsa_raw": rsa_prep,
        "rsa_x_gemme": interaction_prep,
        "structure_weight_from_output": weight_meta,
        "aligned_role": "binary reliability gate",
        "availability_role": (
            "requires finite rsa_raw and rsa_x_gemme"
        ),
    }

    (
        out_dir / "preprocessing.json"
    ).write_text(
        json.dumps(
            preprocessing,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------------
    # Train variants
    # ------------------------------------------------------------------------

    results = []

    for variant_name, config in VARIANTS.items():
        print()
        print("=" * 130)
        print(
            f"EXTENDED STRUCTURE ROLE VARIANT: {variant_name}"
        )
        print(
            f"Config: {config}"
        )
        print("=" * 130)

        row = train_variant(
            variant_name=variant_name,
            config=config,
            rsa_z=rsa_z,
            interaction_z=interaction_z,
            aligned=aligned,
            weight01=weight01,
            availability=availability,
            z_d2=z_d2,
            r_selected=r_selected,
            y=y,
            train_idx=train_idx,
            val_idx=val_idx,
            strength=args.strength,
            model_seed=args.model_seed,
            epochs=args.epochs,
            lr=args.lr,
            patience=args.patience,
            device=device,
            out_dir=out_dir,
        )

        results.append(row)

        print(
            f"{variant_name}: "
            f"AUC={row['roc_auc']:.6f} | "
            f"AUPRC={row['pr_auc']:.6f} | "
            f"F1={row['f1']:.6f} | "
            f"MCC={row['mcc']:.6f} | "
            f"loss={row['best_val_loss']:.6f} | "
            f"epoch={row['best_epoch']} | "
            f"w_rsa={row['weight_rsa']:.4f} | "
            f"w_int={row['weight_rsa_x_gemme']:.4f}"
        )

    table = pd.DataFrame(
        results
    )

    table.to_csv(
        out_dir
        / "extended_structure_role_metrics.csv",
        index=False,
    )

    metric_cols = [
        "roc_auc",
        "pr_auc",
        "f1",
        "mcc",
        "accuracy",
        "precision",
        "recall",
        "specificity",
    ]

    delta_rows = []

    for _, row in table.iterrows():
        drow = {
            "variant": row["variant"],
            "best_val_loss_change_vs_selected": float(
                row["best_val_loss"]
                - selected_loss
            ),
        }

        for m in metric_cols:
            drow[
                f"delta_{m}_vs_selected"
            ] = float(
                row[m]
                - selected_metrics[m]
            )

        delta_rows.append(drow)

    delta_df = pd.DataFrame(
        delta_rows
    )

    delta_df.to_csv(
        out_dir
        / "deltas_vs_selected_semantic.csv",
        index=False,
    )

    summary = {
        "experiment": (
            "Stage 36B - Extended Structure Role Reassignment"
        ),
        "protocol": args.protocol,
        "split_seed": int(args.split_seed),
        "upstream_model_seed": int(args.upstream_model_seed),
        "core_refiner_seed": int(args.core_refiner_seed),
        "semantic_model_seed": int(args.semantic_model_seed),
        "model_seed": int(args.model_seed),
        "selected_semantic_baseline": (
            "Stage36A no_extended_structure"
        ),
        "selected_semantic_val_loss": float(
            selected_loss
        ),
        "selected_semantic_metrics": selected_metrics,
        "field_roles": {
            "rsa_raw": "biological structural signal",
            "rsa_x_gemme": (
                "structure x evolution biological interaction"
            ),
            "aligned": "structure mapping reliability gate",
            "structure_weight_from_output": (
                "continuous structure reliability gate"
            ),
        },
        "variants": VARIANTS,
        "results": results,
        "deltas_vs_selected": delta_rows,
    }

    (
        out_dir
        / "extended_structure_role_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 170)
    print(
        "STAGE 36B — EXTENDED STRUCTURE ROLE REASSIGNMENT SUMMARY"
    )
    print("=" * 170)

    print()
    print("SELECTED STAGE-36A SEMANTIC BASELINE")
    print("-" * 170)

    print(
        pd.DataFrame([
            {
                "val_loss": selected_loss,
                **selected_metrics,
            }
        ]).to_string(
            index=False
        )
    )

    print()
    print("ABSOLUTE PERFORMANCE")
    print("-" * 170)

    display_cols = [
        "variant",
        "best_epoch",
        "best_val_loss",
        "roc_auc",
        "pr_auc",
        "f1",
        "mcc",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "weight_rsa",
        "weight_rsa_x_gemme",
        "bias",
        "mean_reliability_val",
        "mean_abs_delta_val",
    ]

    print(
        table[
            display_cols
        ].to_string(
            index=False
        )
    )

    print()
    print("DELTAS VS SELECTED SEMANTIC BASELINE")
    print("-" * 170)

    print(
        delta_df.to_string(
            index=False
        )
    )

    print()
    print("PREPROCESSING / ROLE INFO")
    print("-" * 170)

    print(
        json.dumps(
            preprocessing,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("=" * 170)


if __name__ == "__main__":
    main()
