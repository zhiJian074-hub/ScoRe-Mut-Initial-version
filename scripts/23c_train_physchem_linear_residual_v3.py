#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 23C — PhysChem V3A: Conservative Linear Logit Residual

Scientific motivation
---------------------
Step 23A:
    PhysChem improves ranking (AUROC/AUPRC) in 4/5 model seeds,
    but F1/MCC are not stable.

Step 23B:
    The five-gene external set shows only modest physicochemical
    distribution shift, and PhysChem-harmed vs PhysChem-rescued cases
    have similar OOD scores.

Therefore the first stabilization experiment should reduce fusion
capacity rather than add more physicochemical dimensions.

V3A design
----------
1) Load the already-trained Original D2Deep V2 checkpoint.
2) Freeze D2Deep completely.
3) Precompute its logits for all 6608 mutations once.
4) Fit ONLY a 16-parameter PhysChem residual:

       raw_delta = w^T x_phys + b
       delta_logit = max_delta * tanh(raw_delta)
       final_logit = frozen_d2deep_logit + delta_logit

   Default max_delta = 0.5.

5) The residual layer is initialized exactly to zero, so before training:

       D2Deep + PhysChem V3A == D2Deep

6) StandardScaler is fitted on training rows only.

Why this is conservative
------------------------
The previous V2 PhysChem branch projected 15D -> 128 -> 4096 gate/delta
and was jointly trained with the D2Deep representation.

V3A:
    - cannot rewrite the 4096D D2Deep hidden representation;
    - cannot move a logit by more than +/- 0.5;
    - has only 16 trainable parameters;
    - gives directly interpretable standardized PhysChem coefficients.

This script performs INTERNAL validation only.
Do NOT use the five-gene external benchmark for checkpoint selection.

Default experiment:
    mutation_grouped / split42 / model42

Run
---
python scripts/23c_train_physchem_linear_residual_v3.py \
    --protocol mutation_grouped \
    --split-seed 42 \
    --model-seed 42

Outputs
-------
outputs/training_v3/physchem_linear_residual/
mutation_grouped_split42_model42/

    best_model.pt
    last_model.pt
    history.csv
    metrics.json
    config.json
    validation_predictions.csv
    physicochemical_scaler.json
    physchem_coefficients.csv
    frozen_base_validation_metrics.json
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


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------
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

PHYS_COLUMNS = []
for p in PROPERTIES:
    PHYS_COLUMNS.extend(
        [f"WT_{p}", f"MUT_{p}", f"DELTA_{p}"]
    )

DEFAULT_SPLIT_SEED = 42
DEFAULT_MODEL_SEED = 42
DEFAULT_BATCH_SIZE = 128
DEFAULT_EPOCHS = 200
DEFAULT_LR = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-2
DEFAULT_MAX_DELTA = 0.5
DEFAULT_PATIENCE = 30


# ---------------------------------------------------------------------
# Exact Original D2Deep V2 architecture
# ---------------------------------------------------------------------
class OriginalD2Deep(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(
            D2DEEP_DIM,
            H1,
        )
        self.bn1 = nn.BatchNorm1d(
            H1
        )

        self.fc2 = nn.Linear(
            H1,
            H2,
        )
        self.bn2 = nn.BatchNorm1d(
            H2
        )

        self.out = nn.Linear(
            H2,
            1,
        )

        self.relu = nn.ReLU()
        self.drop = nn.Dropout(
            DROPOUT
        )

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


# ---------------------------------------------------------------------
# Conservative PhysChem adapter
# ---------------------------------------------------------------------
class PhysChemLinearResidual(nn.Module):
    """
    15 standardized physicochemical features -> one bounded logit correction.

    Trainable parameters:
        15 weights + 1 bias = 16.
    """

    def __init__(
        self,
        max_delta: float = DEFAULT_MAX_DELTA,
    ):
        super().__init__()

        self.linear = nn.Linear(
            len(PHYS_COLUMNS),
            1,
        )

        self.max_delta = float(
            max_delta
        )

        # Exact D2Deep behavior at initialization.
        nn.init.zeros_(
            self.linear.weight
        )
        nn.init.zeros_(
            self.linear.bias
        )

    def forward(
        self,
        base_logit,
        x_phys,
        return_delta=False,
    ):
        raw_delta = self.linear(
            x_phys
        )

        delta_logit = (
            self.max_delta
            * torch.tanh(
                raw_delta
            )
        )

        final_logit = (
            base_logit
            + delta_logit
        )

        if return_delta:
            return (
                final_logit,
                delta_logit,
                raw_delta,
            )

        return final_logit


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=(
            Path(__file__)
            .resolve()
            .parents[1]
        ),
    )

    ap.add_argument(
        "--protocol",
        choices=[
            "row_stratified",
            "mutation_grouped",
            "canonical_grouped",
        ],
        default="mutation_grouped",
    )

    ap.add_argument(
        "--split-seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
    )

    ap.add_argument(
        "--model-seed",
        type=int,
        default=DEFAULT_MODEL_SEED,
    )

    ap.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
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
        "--weight-decay",
        type=float,
        default=DEFAULT_WEIGHT_DECAY,
    )

    ap.add_argument(
        "--max-delta",
        type=float,
        default=DEFAULT_MAX_DELTA,
    )

    ap.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_PATIENCE,
    )

    ap.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    return ap.parse_args()


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def robust_torch_load(
    path: Path,
    device,
):
    try:
        return torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            path,
            map_location=device,
        )


def get_protocol_indices(
    split_npz,
    protocol: str,
):
    prefix = {
        "row_stratified": "row",
        "mutation_grouped": "mutation",
        "canonical_grouped": "canonical",
    }[protocol]

    return (
        split_npz[
            f"{prefix}_train_idx"
        ].astype(np.int64),
        split_npz[
            f"{prefix}_val_idx"
        ].astype(np.int64),
    )


def compute_metrics(
    labels,
    probs,
    loss=None,
):
    labels = np.asarray(
        labels,
        dtype=int,
    )

    probs = np.asarray(
        probs,
        dtype=float,
    )

    pred = (
        probs >= 0.5
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        pred,
        labels=[0, 1],
    ).ravel()

    out = {
        "accuracy": float(
            accuracy_score(
                labels,
                pred,
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                labels,
                probs,
            )
        ),
        "pr_auc": float(
            average_precision_score(
                labels,
                probs,
            )
        ),
        "f1": float(
            f1_score(
                labels,
                pred,
                zero_division=0,
            )
        ),
        "precision": float(
            precision_score(
                labels,
                pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                labels,
                pred,
                zero_division=0,
            )
        ),
        "mcc": float(
            matthews_corrcoef(
                labels,
                pred,
            )
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    if loss is not None:
        out["loss"] = float(
            loss
        )

    return out


def precompute_base_logits(
    model,
    X,
    device,
    batch_size=256,
):
    model.eval()

    parts = []

    with torch.no_grad():
        for start in range(
            0,
            len(X),
            batch_size,
        ):
            xb = torch.from_numpy(
                X[
                    start:
                    start + batch_size
                ]
            ).to(
                device
            )

            logits = model(
                xb
            ).squeeze(1)

            parts.append(
                logits.cpu()
                .numpy()
            )

    return np.concatenate(
        parts
    ).astype(
        np.float32
    )


def evaluate_adapter(
    adapter,
    loader,
    criterion,
    device,
):
    adapter.eval()

    labels = []
    probs = []
    indices = []
    deltas = []
    raw_deltas = []

    loss_sum = 0.0
    n_sum = 0

    with torch.no_grad():
        for (
            base_logit,
            x_phys,
            y,
            idx,
        ) in loader:

            base_logit = (
                base_logit
                .to(
                    device
                )
                .view(
                    -1,
                    1,
                )
            )

            x_phys = x_phys.to(
                device
            )

            y = y.to(
                device
            )

            (
                logits,
                delta,
                raw_delta,
            ) = adapter(
                base_logit,
                x_phys,
                return_delta=True,
            )

            loss = criterion(
                logits,
                y.view(-1, 1),
            )

            n = y.size(0)

            loss_sum += (
                loss.item()
                * n
            )
            n_sum += n

            p = torch.sigmoid(
                logits
            ).squeeze(1)

            labels.extend(
                y.cpu()
                .numpy()
                .tolist()
            )

            probs.extend(
                p.cpu()
                .numpy()
                .tolist()
            )

            indices.extend(
                idx.cpu()
                .numpy()
                .tolist()
            )

            deltas.extend(
                delta.squeeze(1)
                .cpu()
                .numpy()
                .tolist()
            )

            raw_deltas.extend(
                raw_delta.squeeze(1)
                .cpu()
                .numpy()
                .tolist()
            )

    labels = np.asarray(
        labels,
        dtype=int,
    )

    probs = np.asarray(
        probs,
        dtype=float,
    )

    indices = np.asarray(
        indices,
        dtype=int,
    )

    deltas = np.asarray(
        deltas,
        dtype=float,
    )

    raw_deltas = np.asarray(
        raw_deltas,
        dtype=float,
    )

    metrics = compute_metrics(
        labels,
        probs,
        loss=(
            loss_sum
            / max(
                1,
                n_sum,
            )
        ),
    )

    metrics.update(
        {
            "delta_logit_mean": float(
                deltas.mean()
            ),
            "delta_logit_mean_abs": float(
                np.abs(
                    deltas
                ).mean()
            ),
            "delta_logit_max_abs": float(
                np.abs(
                    deltas
                ).max()
            ),
            "delta_logit_std": float(
                deltas.std()
            ),
        }
    )

    pred = (
        probs >= 0.5
    ).astype(int)

    return (
        metrics,
        labels,
        probs,
        pred,
        indices,
        deltas,
        raw_deltas,
    )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    args = parse_args()

    root = (
        args.project_root
        .resolve()
    )

    tag = (
        f"{args.protocol}"
        f"_split{args.split_seed}"
        f"_model{args.model_seed}"
    )

    d2deep_path = (
        root
        / "data"
        / "features"
        / "d2deep"
        / "d2deep_official_2200.npz"
    )

    pool_path = (
        root
        / "data"
        / "processed"
        / "training"
        / "d2deep_training_pool_2200.csv"
    )

    split_path = (
        root
        / "data"
        / "processed"
        / "splits"
        / (
            f"d2deep_split_indices_"
            f"seed{args.split_seed}.npz"
        )
    )

    base_checkpoint = (
        root
        / "outputs"
        / "training_v2"
        / "original_d2deep"
        / tag
        / "best_model.pt"
    )

    outdir = (
        root
        / "outputs"
        / "training_v3"
        / "physchem_linear_residual"
        / tag
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for path in [
        d2deep_path,
        pool_path,
        split_path,
        base_checkpoint,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    seed_all(
        args.model_seed
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # -------------------------------------------------------------
    # Load official D2Deep representation / labels
    # -------------------------------------------------------------
    d = np.load(
        d2deep_path
    )

    X_d2deep = d[
        "X"
    ].astype(
        np.float32
    )

    y = d[
        "y"
    ].astype(
        np.int64
    )

    row_ids = d[
        "row_ids"
    ].astype(
        np.int64
    )

    if X_d2deep.shape != (
        6608,
        D2DEEP_DIM,
    ):
        raise ValueError(
            "Expected D2Deep matrix "
            f"(6608,{D2DEEP_DIM}), "
            f"got {X_d2deep.shape}"
        )

    # -------------------------------------------------------------
    # Aligned training pool + PhysChem
    # -------------------------------------------------------------
    pool = pd.read_csv(
        pool_path
    ).reset_index(
        drop=True
    )

    required = (
        [
            "d2deep_row_id",
            "label",
        ]
        + PHYS_COLUMNS
    )

    missing = [
        c
        for c in required
        if c not in pool.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if len(pool) != 6608:
        raise ValueError(
            f"Expected 6608 pool rows, "
            f"got {len(pool)}"
        )

    pool_ids = pd.to_numeric(
        pool[
            "d2deep_row_id"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.int64
    )

    pool_y = pd.to_numeric(
        pool[
            "label"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.int64
    )

    if not np.array_equal(
        pool_ids,
        row_ids,
    ):
        raise AssertionError(
            "d2deep_row_id alignment mismatch."
        )

    if not np.array_equal(
        pool_y,
        y,
    ):
        raise AssertionError(
            "label alignment mismatch."
        )

    # -------------------------------------------------------------
    # Same fixed Step08 split
    # -------------------------------------------------------------
    split_npz = np.load(
        split_path
    )

    (
        train_idx,
        val_idx,
    ) = get_protocol_indices(
        split_npz,
        args.protocol,
    )

    if len(
        set(
            train_idx
        )
        & set(
            val_idx
        )
    ) != 0:
        raise AssertionError(
            "Train/validation overlap."
        )

    # -------------------------------------------------------------
    # Training-only PhysChem scaling
    # -------------------------------------------------------------
    X_phys_raw = (
        pool[
            PHYS_COLUMNS
        ]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .to_numpy(
            dtype=np.float32
        )
    )

    if not np.isfinite(
        X_phys_raw
    ).all():
        raise ValueError(
            "PhysChem contains NaN/Inf."
        )

    scaler = StandardScaler()

    scaler.fit(
        X_phys_raw[
            train_idx
        ]
    )

    X_phys = (
        scaler
        .transform(
            X_phys_raw
        )
        .astype(
            np.float32
        )
    )

    (
        outdir
        / "physicochemical_scaler.json"
    ).write_text(
        json.dumps(
            {
                "protocol": args.protocol,
                "split_seed": args.split_seed,
                "fit_rows": int(
                    len(
                        train_idx
                    )
                ),
                "columns": PHYS_COLUMNS,
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
                "var": scaler.var_.tolist(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # -------------------------------------------------------------
    # Frozen paired Original-D2Deep checkpoint
    # -------------------------------------------------------------
    base_model = (
        OriginalD2Deep()
        .to(
            device
        )
    )

    base_ckpt = robust_torch_load(
        base_checkpoint,
        device,
    )

    base_model.load_state_dict(
        base_ckpt[
            "model_state_dict"
        ],
        strict=True,
    )

    base_model.eval()

    for p in base_model.parameters():
        p.requires_grad = False

    # Precompute once: training the adapter becomes extremely cheap.
    base_logits = precompute_base_logits(
        base_model,
        X_d2deep,
        device,
        batch_size=256,
    )

    base_probs = 1.0 / (
        1.0
        + np.exp(
            -base_logits
        )
    )

    base_val_metrics = compute_metrics(
        y[
            val_idx
        ],
        base_probs[
            val_idx
        ],
    )

    (
        outdir
        / "frozen_base_validation_metrics.json"
    ).write_text(
        json.dumps(
            base_val_metrics,
            indent=2,
        ),
        encoding="utf-8",
    )

    # -------------------------------------------------------------
    # Tiny adapter datasets
    # -------------------------------------------------------------
    def make_dataset(
        indices,
    ):
        return TensorDataset(
            torch.from_numpy(
                base_logits[
                    indices
                ]
            ),
            torch.from_numpy(
                X_phys[
                    indices
                ]
            ),
            torch.from_numpy(
                y[
                    indices
                ]
            ).float(),
            torch.from_numpy(
                indices
            ),
        )

    train_ds = make_dataset(
        train_idx
    )

    val_ds = make_dataset(
        val_idx
    )

    generator = torch.Generator()

    generator.manual_seed(
        args.model_seed
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        drop_last=False,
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

    # -------------------------------------------------------------
    # PhysChem V3A
    # -------------------------------------------------------------
    adapter = (
        PhysChemLinearResidual(
            max_delta=args.max_delta,
        )
        .to(
            device
        )
    )

    trainable_params = sum(
        p.numel()
        for p in adapter.parameters()
        if p.requires_grad
    )

    if trainable_params != 16:
        raise AssertionError(
            f"Expected exactly 16 trainable "
            f"parameters, got {trainable_params}"
        )

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    config = {
        "experiment": (
            "PhysChem V3A - "
            "Conservative Linear Logit Residual"
        ),
        "protocol": args.protocol,
        "split_seed": args.split_seed,
        "model_seed": args.model_seed,
        "base_checkpoint": str(
            base_checkpoint
        ),
        "base_checkpoint_epoch": int(
            base_ckpt.get(
                "epoch",
                -1,
            )
        ),
        "base_frozen": True,
        "physchem": {
            "input_dim": 15,
            "adapter": (
                "delta = max_delta * "
                "tanh(w^T x + b)"
            ),
            "fusion": (
                "final_logit = "
                "frozen_d2deep_logit + delta"
            ),
            "max_abs_logit_delta": float(
                args.max_delta
            ),
            "zero_initialized": True,
            "trainable_parameters": int(
                trainable_params
            ),
        },
        "physchem_scaling": (
            "StandardScaler fit on "
            "training split only"
        ),
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "optimizer": "AdamW",
        "loss": "BCEWithLogitsLoss",
        "selection_rule": (
            "minimum validation loss"
        ),
        "threshold": 0.5,
        "external_data_used_for_training": False,
    }

    (
        outdir
        / "config.json"
    ).write_text(
        json.dumps(
            config,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        "=" * 108
    )
    print(
        "STEP 23C — PHYSCHEM V3A / "
        "CONSERVATIVE LINEAR LOGIT RESIDUAL"
    )
    print(
        "=" * 108
    )
    print(
        f"Protocol:                         "
        f"{args.protocol}"
    )
    print(
        f"Split seed:                       "
        f"{args.split_seed}"
    )
    print(
        f"Model seed:                       "
        f"{args.model_seed}"
    )
    print(
        f"Device:                           "
        f"{device}"
    )
    print(
        f"Frozen D2Deep epoch:              "
        f"{int(base_ckpt.get('epoch', -1))}"
    )
    print(
        f"Train / Val rows:                 "
        f"{len(train_idx)} / {len(val_idx)}"
    )
    print(
        f"PhysChem trainable parameters:    "
        f"{trainable_params}"
    )
    print(
        f"Max |delta logit|:                "
        f"{args.max_delta}"
    )
    print(
        f"Adapter initialization:           "
        f"exactly zero"
    )
    print()

    print(
        "FROZEN D2DEEP VALIDATION"
    )
    print(
        f"ROC-AUC:                          "
        f"{base_val_metrics['roc_auc']:.4f}"
    )
    print(
        f"PR-AUC:                           "
        f"{base_val_metrics['pr_auc']:.4f}"
    )
    print(
        f"F1:                               "
        f"{base_val_metrics['f1']:.4f}"
    )
    print(
        f"MCC:                              "
        f"{base_val_metrics['mcc']:.4f}"
    )
    print(
        "-" * 108
    )

    # -------------------------------------------------------------
    # Train adapter
    # -------------------------------------------------------------
    history = []

    best_val_loss = float(
        "inf"
    )
    best_epoch = -1
    epochs_without_improvement = 0

    for epoch in range(
        1,
        args.epochs + 1,
    ):
        adapter.train()

        train_loss_sum = 0.0
        train_n = 0

        for (
            base_logit,
            x_phys,
            yb,
            _,
        ) in train_loader:

            base_logit = (
                base_logit
                .to(
                    device
                )
                .view(
                    -1,
                    1,
                )
            )

            x_phys = x_phys.to(
                device
            )

            yb = yb.to(
                device
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = adapter(
                base_logit,
                x_phys,
            )

            loss = criterion(
                logits,
                yb.view(
                    -1,
                    1,
                ),
            )

            loss.backward()

            optimizer.step()

            n = yb.size(
                0
            )

            train_loss_sum += (
                loss.item()
                * n
            )
            train_n += n

        train_loss = (
            train_loss_sum
            / max(
                1,
                train_n,
            )
        )

        (
            vm,
            _,
            _,
            _,
            _,
            _,
            _,
        ) = evaluate_adapter(
            adapter,
            val_loader,
            criterion,
            device,
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(
                    train_loss
                ),
                "val_loss": vm[
                    "loss"
                ],
                "val_roc_auc": vm[
                    "roc_auc"
                ],
                "val_pr_auc": vm[
                    "pr_auc"
                ],
                "val_f1": vm[
                    "f1"
                ],
                "val_mcc": vm[
                    "mcc"
                ],
                "delta_logit_mean_abs": vm[
                    "delta_logit_mean_abs"
                ],
            }
        )

        improved = (
            vm["loss"]
            < best_val_loss
            - 1e-8
        )

        if improved:
            best_val_loss = vm[
                "loss"
            ]
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": (
                        adapter.state_dict()
                    ),
                    "optimizer_state_dict": (
                        optimizer.state_dict()
                    ),
                    "val_metrics": vm,
                    "config": config,
                },
                outdir
                / "best_model.pt",
            )

        else:
            epochs_without_improvement += 1

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": (
                    adapter.state_dict()
                ),
                "optimizer_state_dict": (
                    optimizer.state_dict()
                ),
                "val_metrics": vm,
                "config": config,
            },
            outdir
            / "last_model.pt",
        )

        if (
            epoch == 1
            or epoch % 10 == 0
            or improved
        ):
            print(
                f"Epoch {epoch:03d} | "
                f"train {train_loss:.6f} | "
                f"val {vm['loss']:.6f} | "
                f"AUC {vm['roc_auc']:.4f} | "
                f"PR {vm['pr_auc']:.4f} | "
                f"F1 {vm['f1']:.4f} | "
                f"MCC {vm['mcc']:.4f} | "
                f"|delta| {vm['delta_logit_mean_abs']:.4f}"
            )

        if (
            args.patience > 0
            and epochs_without_improvement
            >= args.patience
        ):
            print(
                f"Early stop after "
                f"{args.patience} epochs "
                f"without val-loss improvement."
            )
            break

    pd.DataFrame(
        history
    ).to_csv(
        outdir
        / "history.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Best checkpoint / final validation
    # -------------------------------------------------------------
    best_ckpt = robust_torch_load(
        outdir
        / "best_model.pt",
        device,
    )

    adapter.load_state_dict(
        best_ckpt[
            "model_state_dict"
        ],
        strict=True,
    )

    (
        fm,
        labels,
        probs,
        pred,
        indices,
        deltas,
        raw_deltas,
    ) = evaluate_adapter(
        adapter,
        val_loader,
        criterion,
        device,
    )

    fm.update(
        {
            "best_epoch": int(
                best_epoch
            ),
            "experiment": (
                "PhysChem V3A - "
                "Conservative Linear Logit Residual"
            ),
            "protocol": args.protocol,
            "split_seed": int(
                args.split_seed
            ),
            "model_seed": int(
                args.model_seed
            ),
            "trainable_parameters": int(
                trainable_params
            ),
            "max_abs_logit_delta": float(
                args.max_delta
            ),
            "base_frozen": True,
            "base_roc_auc": float(
                base_val_metrics[
                    "roc_auc"
                ]
            ),
            "base_pr_auc": float(
                base_val_metrics[
                    "pr_auc"
                ]
            ),
            "base_f1": float(
                base_val_metrics[
                    "f1"
                ]
            ),
            "base_mcc": float(
                base_val_metrics[
                    "mcc"
                ]
            ),
            "delta_roc_auc": float(
                fm[
                    "roc_auc"
                ]
                - base_val_metrics[
                    "roc_auc"
                ]
            ),
            "delta_pr_auc": float(
                fm[
                    "pr_auc"
                ]
                - base_val_metrics[
                    "pr_auc"
                ]
            ),
            "delta_f1": float(
                fm[
                    "f1"
                ]
                - base_val_metrics[
                    "f1"
                ]
            ),
            "delta_mcc": float(
                fm[
                    "mcc"
                ]
                - base_val_metrics[
                    "mcc"
                ]
            ),
        }
    )

    (
        outdir
        / "metrics.json"
    ).write_text(
        json.dumps(
            fm,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    base_val_probs = base_probs[
        indices
    ]

    base_val_pred = (
        base_val_probs >= 0.5
    ).astype(int)

    pd.DataFrame(
        {
            "training_row_index": indices,
            "d2deep_row_id": row_ids[
                indices
            ],
            "label": labels,
            "base_probability": base_val_probs,
            "base_prediction": base_val_pred,
            "v3_probability": probs,
            "v3_prediction": pred,
            "delta_logit": deltas,
            "raw_delta": raw_deltas,
        }
    ).to_csv(
        outdir
        / "validation_predictions.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Standardized coefficient interpretation
    # -------------------------------------------------------------
    w = (
        adapter.linear.weight
        .detach()
        .cpu()
        .numpy()
        .reshape(-1)
    )

    b = float(
        adapter.linear.bias
        .detach()
        .cpu()
        .item()
    )

    coef = pd.DataFrame(
        {
            "feature": PHYS_COLUMNS,
            "standardized_linear_weight": w,
            "abs_weight": np.abs(
                w
            ),
        }
    ).sort_values(
        "abs_weight",
        ascending=False,
    )

    coef.to_csv(
        outdir
        / "physchem_coefficients.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Console summary
    # -------------------------------------------------------------
    print()
    print(
        "=" * 108
    )
    print(
        "BEST VALIDATION RESULT — "
        "PHYSCHEM V3A"
    )
    print(
        "=" * 108
    )

    print(
        f"Best epoch:                         "
        f"{best_epoch}"
    )
    print(
        f"Validation loss:                    "
        f"{fm['loss']:.6f}"
    )
    print()

    print(
        f"{'Metric':22s}"
        f"{'Frozen D2Deep':>18s}"
        f"{'V3A':>18s}"
        f"{'Delta':>18s}"
    )

    rows = [
        (
            "ROC-AUC",
            base_val_metrics[
                "roc_auc"
            ],
            fm[
                "roc_auc"
            ],
        ),
        (
            "PR-AUC",
            base_val_metrics[
                "pr_auc"
            ],
            fm[
                "pr_auc"
            ],
        ),
        (
            "F1",
            base_val_metrics[
                "f1"
            ],
            fm[
                "f1"
            ],
        ),
        (
            "MCC",
            base_val_metrics[
                "mcc"
            ],
            fm[
                "mcc"
            ],
        ),
        (
            "Precision",
            base_val_metrics[
                "precision"
            ],
            fm[
                "precision"
            ],
        ),
        (
            "Recall",
            base_val_metrics[
                "recall"
            ],
            fm[
                "recall"
            ],
        ),
    ]

    for name, base_v, new_v in rows:
        print(
            f"{name:22s}"
            f"{base_v:18.6f}"
            f"{new_v:18.6f}"
            f"{new_v-base_v:+18.6f}"
        )

    print(
        "-" * 108
    )
    print(
        "Frozen D2Deep TN/FP/FN/TP:          "
        f"{base_val_metrics['tn']}/"
        f"{base_val_metrics['fp']}/"
        f"{base_val_metrics['fn']}/"
        f"{base_val_metrics['tp']}"
    )
    print(
        "V3A TN/FP/FN/TP:                    "
        f"{fm['tn']}/"
        f"{fm['fp']}/"
        f"{fm['fn']}/"
        f"{fm['tp']}"
    )
    print(
        f"Mean |delta logit|:                 "
        f"{fm['delta_logit_mean_abs']:.6f}"
    )
    print(
        f"Max |delta logit| in validation:    "
        f"{fm['delta_logit_max_abs']:.6f}"
    )
    print(
        f"Linear bias:                        "
        f"{b:.6f}"
    )

    print(
        "-" * 108
    )
    print(
        "TOP STANDARDIZED PHYSCHEM WEIGHTS"
    )
    print(
        coef.head(
            8
        ).to_string(
            index=False
        )
    )

    print(
        "-" * 108
    )
    print(
        f"Outputs: {outdir}"
    )
    print()
    print(
        "NEXT DECISION:"
    )
    print(
        "First inspect seed42 only."
    )
    print(
        "If V3A preserves or improves AUROC/AUPRC "
        "without harming F1/MCC, then run seeds 43-46."
    )
    print(
        "Do NOT evaluate the five-gene external set yet."
    )
    print(
        "=" * 108
    )


if __name__ == "__main__":
    main()
