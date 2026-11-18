#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 17B: D2Deep + PhysChem Gated Residual under Training Protocol V2

This is the fair V2 counterpart to Step 17A.

Architecture
------------
D2Deep:
    2200 -> 4096 = h_epi

PhysChem:
    15 -> 128
    gate = sigmoid(W_g h_phys)
    delta = W_d h_phys

Fusion:
    h_fused = h_epi + alpha_phys * gate * delta

Classifier:
    4096 -> 2048 -> 1

Training Protocol V2
--------------------
1) split seed and model seed are separated
2) training DataLoader uses deterministic shuffle=True
3) warmup_steps default = 100

Everything else is kept aligned with Step 17A / Step 12:
- same Step 08 split
- same official D2Deep 2200D features
- PhysChem StandardScaler fit on training rows only
- lr=3e-5
- batch size=64
- epochs=200
- AdamW
- BCEWithLogitsLoss
- best checkpoint = minimum validation loss
- threshold=0.5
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


D2DEEP_DIM = 2200
D2DEEP_HIDDEN = 4096
PHYS_HIDDEN = 128
CLASSIFIER_HIDDEN = 2048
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
DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS = 200
DEFAULT_LR = 3e-5
DEFAULT_WARMUP_STEPS = 100


class D2DeepPhysChemGated(nn.Module):
    def __init__(self):
        super().__init__()

        self.d2deep_fc = nn.Linear(
            D2DEEP_DIM,
            D2DEEP_HIDDEN,
        )
        self.d2deep_bn = nn.BatchNorm1d(
            D2DEEP_HIDDEN
        )

        self.phys_fc = nn.Linear(
            len(PHYS_COLUMNS),
            PHYS_HIDDEN,
        )
        self.phys_bn = nn.BatchNorm1d(
            PHYS_HIDDEN
        )

        self.gate_fc = nn.Linear(
            PHYS_HIDDEN,
            D2DEEP_HIDDEN,
        )
        self.delta_fc = nn.Linear(
            PHYS_HIDDEN,
            D2DEEP_HIDDEN,
        )

        self.alpha_phys = nn.Parameter(
            torch.tensor(0.1, dtype=torch.float32)
        )

        self.classifier_fc = nn.Linear(
            D2DEEP_HIDDEN,
            CLASSIFIER_HIDDEN,
        )
        self.classifier_bn = nn.BatchNorm1d(
            CLASSIFIER_HIDDEN
        )

        self.output_fc = nn.Linear(
            CLASSIFIER_HIDDEN,
            1,
        )

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(DROPOUT)

    def forward(
        self,
        x_d2deep,
        x_phys,
        return_gate=False,
    ):
        h_epi = self.d2deep_fc(x_d2deep)
        h_epi = self.d2deep_bn(h_epi)
        h_epi = self.dropout(h_epi)
        h_epi = self.relu(h_epi)

        h_phys = self.phys_fc(x_phys)
        h_phys = self.phys_bn(h_phys)
        h_phys = self.relu(h_phys)
        h_phys = self.dropout(h_phys)

        gate = torch.sigmoid(
            self.gate_fc(h_phys)
        )
        delta = self.delta_fc(
            h_phys
        )

        h_fused = (
            h_epi
            + self.alpha_phys
            * gate
            * delta
        )

        h = self.classifier_fc(h_fused)
        h = self.classifier_bn(h)
        h = self.relu(h)
        h = self.dropout(h)

        logits = self.output_fc(h)

        if return_gate:
            return logits, gate

        return logits


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def init_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def build_optimizer(model, lr: float):
    no_decay = [
        "bias",
        "LayerNorm.bias",
        "LayerNorm.weight",
    ]

    named_params = list(
        model.named_parameters()
    )

    groups = [
        {
            "params": [
                p
                for n, p in named_params
                if not any(
                    nd in n
                    for nd in no_decay
                )
            ],
            "weight_decay": 0.001,
        },
        {
            "params": [
                p
                for n, p in named_params
                if any(
                    nd in n
                    for nd in no_decay
                )
            ],
            "weight_decay": 0.02,
        },
    ]

    return torch.optim.AdamW(
        groups,
        lr=lr,
    )


def build_scheduler(
    optimizer,
    warmup_steps: int,
    total_steps: int,
):
    def lr_lambda(step: int):
        if step < warmup_steps:
            return (
                float(step)
                / float(max(1, warmup_steps))
            )

        return max(
            0.0,
            float(total_steps - step)
            / float(
                max(
                    1,
                    total_steps - warmup_steps,
                )
            ),
        )

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda,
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


def evaluate(
    model,
    loader,
    criterion,
    device,
):
    model.eval()

    loss_sum = 0.0
    n_sum = 0

    labels = []
    probs = []
    indices = []
    gate_means = []

    with torch.no_grad():
        for (
            x_d2deep,
            x_phys,
            y,
            idx,
        ) in loader:

            x_d2deep = x_d2deep.to(
                device,
                non_blocking=True,
            )
            x_phys = x_phys.to(
                device,
                non_blocking=True,
            )
            y = y.to(
                device,
                non_blocking=True,
            )

            logits, gate = model(
                x_d2deep,
                x_phys,
                return_gate=True,
            )

            loss = criterion(
                logits,
                y.view(-1, 1),
            )

            n = y.size(0)
            loss_sum += loss.item() * n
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

            gate_means.extend(
                gate.mean(dim=1)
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

    pred = (
        probs >= 0.5
    ).astype(int)

    indices = np.asarray(
        indices,
        dtype=int,
    )

    gate_means = np.asarray(
        gate_means,
        dtype=float,
    )

    tn, fp, fn, tp = confusion_matrix(
        labels,
        pred,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "loss": float(
            loss_sum
            / max(1, n_sum)
        ),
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
        "gate_mean": float(
            gate_means.mean()
        ),
        "gate_std_sample_mean": float(
            gate_means.std()
        ),
    }

    return (
        metrics,
        labels,
        probs,
        pred,
        indices,
        gate_means,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project-root",
        type=Path,
        default=(
            Path(__file__)
            .resolve()
            .parents[1]
        ),
    )

    parser.add_argument(
        "--protocol",
        choices=[
            "row_stratified",
            "mutation_grouped",
            "canonical_grouped",
        ],
        default="row_stratified",
    )

    parser.add_argument(
        "--split-seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
    )

    parser.add_argument(
        "--model-seed",
        type=int,
        default=DEFAULT_MODEL_SEED,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LR,
    )

    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=DEFAULT_WARMUP_STEPS,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    root = args.project_root.resolve()

    d2deep_path = (
        root
        / "data/features/d2deep"
        / "d2deep_official_2200.npz"
    )

    pool_path = (
        root
        / "data/processed/training"
        / "d2deep_training_pool_2200.csv"
    )

    split_path = (
        root
        / "data/processed/splits"
        / (
            f"d2deep_split_indices_"
            f"seed{args.split_seed}.npz"
        )
    )

    for path in [
        d2deep_path,
        pool_path,
        split_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    output_dir = (
        root
        / "outputs"
        / "training_v2"
        / "physchem_gated"
        / (
            f"{args.protocol}"
            f"_split{args.split_seed}"
            f"_model{args.model_seed}"
        )
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    seed_all(
        args.model_seed
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # ------------------------------------------------------------
    # Official D2Deep representation
    # ------------------------------------------------------------
    d2d = np.load(
        d2deep_path
    )

    X_d2deep = d2d[
        "X"
    ].astype(
        np.float32
    )

    y = d2d[
        "y"
    ].astype(
        np.int64
    )

    row_ids = d2d[
        "row_ids"
    ].astype(
        np.int64
    )

    if X_d2deep.shape != (
        6608,
        D2DEEP_DIM,
    ):
        raise ValueError(
            "Expected official D2Deep matrix "
            f"(6608,{D2DEEP_DIM}), "
            f"got {X_d2deep.shape}"
        )

    # ------------------------------------------------------------
    # Aligned pool + PhysChem
    # ------------------------------------------------------------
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
            f"Expected 6608 rows, got {len(pool)}"
        )

    pool_ids = pd.to_numeric(
        pool["d2deep_row_id"],
        errors="raise",
    ).to_numpy(
        dtype=np.int64
    )

    pool_y = pd.to_numeric(
        pool["label"],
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

    # ------------------------------------------------------------
    # Fixed Step 08 split
    # ------------------------------------------------------------
    split_npz = np.load(
        split_path
    )

    train_idx, val_idx = (
        get_protocol_indices(
            split_npz,
            args.protocol,
        )
    )

    if len(
        set(train_idx)
        & set(val_idx)
    ) != 0:
        raise AssertionError(
            "Train/validation overlap."
        )

    if (
        len(train_idx)
        + len(val_idx)
        != 6608
    ):
        raise AssertionError(
            "Split does not cover all rows."
        )

    # ------------------------------------------------------------
    # PhysChem training-only scaling
    # ------------------------------------------------------------
    X_phys_raw = (
        pool[PHYS_COLUMNS]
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
        output_dir
        / "physicochemical_scaler.json"
    ).write_text(
        json.dumps(
            {
                "protocol": args.protocol,
                "split_seed": args.split_seed,
                "fit_rows": int(
                    len(train_idx)
                ),
                "columns": PHYS_COLUMNS,
                "mean": (
                    scaler
                    .mean_
                    .tolist()
                ),
                "scale": (
                    scaler
                    .scale_
                    .tolist()
                ),
                "var": (
                    scaler
                    .var_
                    .tolist()
                ),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------
    # DataLoader
    # ------------------------------------------------------------
    train_dataset = TensorDataset(
        torch.from_numpy(
            X_d2deep[
                train_idx
            ]
        ),
        torch.from_numpy(
            X_phys[
                train_idx
            ]
        ),
        torch.from_numpy(
            y[
                train_idx
            ]
        ).float(),
        torch.from_numpy(
            train_idx
        ),
    )

    val_dataset = TensorDataset(
        torch.from_numpy(
            X_d2deep[
                val_idx
            ]
        ),
        torch.from_numpy(
            X_phys[
                val_idx
            ]
        ),
        torch.from_numpy(
            y[
                val_idx
            ]
        ).float(),
        torch.from_numpy(
            val_idx
        ),
    )

    shuffle_generator = torch.Generator()
    shuffle_generator.manual_seed(
        args.model_seed
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=shuffle_generator,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    # ------------------------------------------------------------
    # Model / optimization
    # ------------------------------------------------------------
    model = D2DeepPhysChemGated().to(
        device
    )

    model.apply(
        init_weights
    )

    with torch.no_grad():
        model.alpha_phys.fill_(0.1)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = build_optimizer(
        model,
        args.lr,
    )

    steps_per_epoch = len(
        train_loader
    )

    total_steps = (
        steps_per_epoch
        * args.epochs
    )

    scheduler = build_scheduler(
        optimizer,
        args.warmup_steps,
        total_steps,
    )

    warmup_epochs = (
        args.warmup_steps
        / max(
            1,
            steps_per_epoch,
        )
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    config = {
        "experiment": (
            "D2Deep + PhysChem Gated "
            "- Training Protocol V2"
        ),
        "protocol": args.protocol,
        "split_seed": args.split_seed,
        "model_seed": args.model_seed,
        "architecture": {
            "d2deep": "2200 -> 4096",
            "physchem": (
                "15 -> 128 -> "
                "gate/delta 4096"
            ),
            "fusion": (
                "h_epi + "
                "alpha_phys*gate*delta"
            ),
            "classifier": (
                "4096 -> 2048 -> 1"
            ),
            "alpha_phys_initial": 0.1,
        },
        "dropout": DROPOUT,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "warmup_steps": args.warmup_steps,
        "steps_per_epoch": int(
            steps_per_epoch
        ),
        "warmup_epochs_equivalent": float(
            warmup_epochs
        ),
        "shuffle_train": True,
        "shuffle_seed": args.model_seed,
        "physchem_scaling": (
            "StandardScaler fit on training "
            "split only"
        ),
        "optimizer": "AdamW",
        "loss": "BCEWithLogitsLoss",
        "selection_rule": (
            "minimum validation loss"
        ),
        "threshold": 0.5,
        "trainable_parameters": int(
            trainable_params
        ),
    }

    (
        output_dir
        / "config.json"
    ).write_text(
        json.dumps(
            config,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("=" * 96)
    print(
        "STEP 17B - D2DEEP + PHYSCHEM GATED / "
        "TRAINING PROTOCOL V2"
    )
    print("=" * 96)

    print(
        f"Protocol:                     "
        f"{args.protocol}"
    )
    print(
        f"Split seed:                   "
        f"{args.split_seed}"
    )
    print(
        f"Model seed:                   "
        f"{args.model_seed}"
    )
    print(
        f"Device:                       "
        f"{device}"
    )
    print(
        f"Train / Val rows:             "
        f"{len(train_idx)} / {len(val_idx)}"
    )
    print(
        f"Steps per epoch:              "
        f"{steps_per_epoch}"
    )
    print(
        f"Warmup steps:                 "
        f"{args.warmup_steps}"
    )
    print(
        f"Warmup ~= epochs:             "
        f"{warmup_epochs:.2f}"
    )
    print(
        "Training shuffle:             "
        "True"
    )
    print(
        f"Shuffle seed:                 "
        f"{args.model_seed}"
    )
    print()

    # ------------------------------------------------------------
    # Train
    # ------------------------------------------------------------
    history = []
    best_val_loss = float("inf")
    best_epoch = -1

    for epoch in range(
        1,
        args.epochs + 1,
    ):
        model.train()

        train_loss_sum = 0.0
        train_n = 0

        train_labels = []
        train_probs = []

        for (
            x_d2d,
            x_phys,
            yb,
            _,
        ) in train_loader:

            x_d2d = x_d2d.to(
                device,
                non_blocking=True,
            )
            x_phys = x_phys.to(
                device,
                non_blocking=True,
            )
            yb = yb.to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(
                x_d2d,
                x_phys,
            )

            loss = criterion(
                logits,
                yb.view(-1, 1),
            )

            loss.backward()
            optimizer.step()
            scheduler.step()

            n = yb.size(0)

            train_loss_sum += (
                loss.item() * n
            )

            train_n += n

            p = torch.sigmoid(
                logits
            ).squeeze(1)

            train_labels.extend(
                yb.detach()
                .cpu()
                .numpy()
                .tolist()
            )

            train_probs.extend(
                p.detach()
                .cpu()
                .numpy()
                .tolist()
            )

        train_labels = np.asarray(
            train_labels,
            dtype=int,
        )

        train_probs = np.asarray(
            train_probs,
            dtype=float,
        )

        train_pred = (
            train_probs >= 0.5
        ).astype(int)

        train_loss = (
            train_loss_sum
            / max(
                1,
                train_n,
            )
        )

        train_accuracy = accuracy_score(
            train_labels,
            train_pred,
        )

        (
            val_metrics,
            _,
            _,
            _,
            _,
            _,
        ) = evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        current_lr = float(
            optimizer
            .param_groups[0]["lr"]
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(
                    train_loss
                ),
                "train_accuracy": float(
                    train_accuracy
                ),
                "val_loss": (
                    val_metrics["loss"]
                ),
                "val_accuracy": (
                    val_metrics["accuracy"]
                ),
                "val_roc_auc": (
                    val_metrics["roc_auc"]
                ),
                "val_pr_auc": (
                    val_metrics["pr_auc"]
                ),
                "val_f1": (
                    val_metrics["f1"]
                ),
                "val_mcc": (
                    val_metrics["mcc"]
                ),
                "gate_mean": (
                    val_metrics["gate_mean"]
                ),
                "alpha_phys": float(
                    model.alpha_phys
                    .detach()
                    .cpu()
                    .item()
                ),
                "learning_rate": (
                    current_lr
                ),
            }
        )

        if (
            val_metrics["loss"]
            < best_val_loss
        ):
            best_val_loss = (
                val_metrics["loss"]
            )
            best_epoch = epoch

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": (
                        model.state_dict()
                    ),
                    "optimizer_state_dict": (
                        optimizer.state_dict()
                    ),
                    "val_metrics": (
                        val_metrics
                    ),
                    "config": config,
                },
                output_dir
                / "best_model.pt",
            )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": (
                    model.state_dict()
                ),
                "optimizer_state_dict": (
                    optimizer.state_dict()
                ),
                "val_metrics": (
                    val_metrics
                ),
                "config": config,
            },
            output_dir
            / "last_model.pt",
        )

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train loss {train_loss:.5f} | "
            f"val loss {val_metrics['loss']:.5f} | "
            f"AUC {val_metrics['roc_auc']:.4f} | "
            f"PR-AUC {val_metrics['pr_auc']:.4f} | "
            f"F1 {val_metrics['f1']:.4f} | "
            f"MCC {val_metrics['mcc']:.4f} | "
            f"alpha {model.alpha_phys.detach().cpu().item():.4f} | "
            f"lr {current_lr:.8f}"
        )

    pd.DataFrame(
        history
    ).to_csv(
        output_dir
        / "history.csv",
        index=False,
    )

    # ------------------------------------------------------------
    # Best checkpoint
    # ------------------------------------------------------------
    checkpoint = torch.load(
        output_dir
        / "best_model.pt",
        map_location=device,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    (
        final_metrics,
        labels,
        probs,
        pred,
        indices,
        gate_means,
    ) = evaluate(
        model,
        val_loader,
        criterion,
        device,
    )

    final_metrics.update(
        {
            "best_epoch": int(
                best_epoch
            ),
            "experiment": (
                "D2Deep + PhysChem Gated "
                "- Training Protocol V2"
            ),
            "protocol": args.protocol,
            "split_seed": int(
                args.split_seed
            ),
            "model_seed": int(
                args.model_seed
            ),
            "warmup_steps": int(
                args.warmup_steps
            ),
            "warmup_epochs_equivalent": float(
                warmup_epochs
            ),
            "shuffle_train": True,
            "alpha_phys": float(
                model.alpha_phys
                .detach()
                .cpu()
                .item()
            ),
            "trainable_parameters": int(
                trainable_params
            ),
        }
    )

    (
        output_dir
        / "metrics.json"
    ).write_text(
        json.dumps(
            final_metrics,
            indent=2,
        ),
        encoding="utf-8",
    )

    pd.DataFrame(
        {
            "training_row_index": indices,
            "d2deep_row_id": (
                row_ids[indices]
            ),
            "label": labels,
            "probability": probs,
            "prediction": pred,
            "gate_mean": gate_means,
        }
    ).to_csv(
        output_dir
        / "validation_predictions.csv",
        index=False,
    )

    print()
    print("=" * 96)
    print("BEST VALIDATION RESULT")
    print("=" * 96)
    print(
        f"Best epoch:                    "
        f"{best_epoch}"
    )
    print(
        f"Validation loss:               "
        f"{final_metrics['loss']:.6f}"
    )
    print(
        f"Accuracy:                      "
        f"{final_metrics['accuracy']:.4f}"
    )
    print(
        f"ROC-AUC:                       "
        f"{final_metrics['roc_auc']:.4f}"
    )
    print(
        f"PR-AUC:                        "
        f"{final_metrics['pr_auc']:.4f}"
    )
    print(
        f"F1:                            "
        f"{final_metrics['f1']:.4f}"
    )
    print(
        f"Precision:                     "
        f"{final_metrics['precision']:.4f}"
    )
    print(
        f"Recall:                        "
        f"{final_metrics['recall']:.4f}"
    )
    print(
        f"MCC:                           "
        f"{final_metrics['mcc']:.4f}"
    )
    print(
        "Confusion matrix TN/FP/FN/TP: "
        f"{final_metrics['tn']}/"
        f"{final_metrics['fp']}/"
        f"{final_metrics['fn']}/"
        f"{final_metrics['tp']}"
    )
    print(
        f"Gate mean:                     "
        f"{final_metrics['gate_mean']:.4f}"
    )
    print(
        f"Learned alpha_phys:            "
        f"{final_metrics['alpha_phys']:.4f}"
    )
    print(
        f"Split seed:                    "
        f"{args.split_seed}"
    )
    print(
        f"Model seed:                    "
        f"{args.model_seed}"
    )
    print(
        f"Warmup steps:                  "
        f"{args.warmup_steps}"
    )
    print(
        f"Warmup ~= epochs:              "
        f"{warmup_epochs:.2f}"
    )
    print(
        "Training shuffle:              "
        "True"
    )
    print()
    print("[OUTPUT]")
    print(
        output_dir
        / "best_model.pt"
    )
    print(
        output_dir
        / "history.csv"
    )
    print(
        output_dir
        / "validation_predictions.csv"
    )
    print(
        output_dir
        / "metrics.json"
    )
    print(
        output_dir
        / "physicochemical_scaler.json"
    )
    print(
        output_dir
        / "config.json"
    )


if __name__ == "__main__":
    main()
