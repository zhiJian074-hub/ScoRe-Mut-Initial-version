#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 16: D2Deep + PhysChem + ProteoCast Regional Context

Goal
----
Evaluate regional context independently from Local Evolution and Structure.

This experiment starts from Step 12:
    D2Deep + PhysChem Gated Residual

Regional design
---------------
Biological regional signal:
    gemme_segment_mean

Regional reliability:
    plddt_segment_mean

Fusion:
    h_plus =
        h_epi
        + alpha_phys * gate_phys * delta_phys
        + alpha_region
          * availability
          * region_reliability
          * gate_region
          * delta_region

Rationale
---------
- gemme_segment_mean summarizes regional/segment-level evolutionary sensitivity.
- plddt_segment_mean is used only as a regional structural-confidence weight.
- No mutation-level gemme_variant_score or gemme_mean is used in this step.
- No residue-level plddt or burial_weight is used in this step.

Data rules
----------
- no rows dropped for missing regional context
- availability requires both regional fields finite
- gemme_segment_mean is imputed/scaled using training-only statistics
- plddt_segment_mean is kept on [0,1] and used only as a reliability multiplier
- missing regional rows are hard-masked to zero residual
- PhysChem scaling is training-only
- official D2Deep 2200D features remain unchanged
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
REGION_HIDDEN = 16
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

REGION_SIGNAL = "gemme_segment_mean"
REGION_RELIABILITY = "plddt_segment_mean"

DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS = 200
DEFAULT_LR = 3e-5
DEFAULT_WARMUP_STEPS = 1000


class D2DeepPlusRegion(nn.Module):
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
        self.phys_gate_fc = nn.Linear(
            PHYS_HIDDEN,
            D2DEEP_HIDDEN,
        )
        self.phys_delta_fc = nn.Linear(
            PHYS_HIDDEN,
            D2DEEP_HIDDEN,
        )

        # Regional branch:
        # only gemme_segment_mean is encoded as biological regional signal.
        self.region_fc = nn.Linear(
            1,
            REGION_HIDDEN,
        )
        self.region_bn = nn.BatchNorm1d(
            REGION_HIDDEN
        )
        self.region_gate_fc = nn.Linear(
            REGION_HIDDEN,
            D2DEEP_HIDDEN,
        )
        self.region_delta_fc = nn.Linear(
            REGION_HIDDEN,
            D2DEEP_HIDDEN,
        )

        self.alpha_phys = nn.Parameter(
            torch.tensor(0.1, dtype=torch.float32)
        )
        self.alpha_region = nn.Parameter(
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
        x_region,
        region_reliability,
        region_available,
        return_context=False,
    ):
        h_epi = self.d2deep_fc(x_d2deep)
        h_epi = self.d2deep_bn(h_epi)
        h_epi = self.dropout(h_epi)
        h_epi = self.relu(h_epi)

        h_phys = self.phys_fc(x_phys)
        h_phys = self.phys_bn(h_phys)
        h_phys = self.relu(h_phys)
        h_phys = self.dropout(h_phys)

        gate_phys = torch.sigmoid(
            self.phys_gate_fc(h_phys)
        )
        delta_phys = self.phys_delta_fc(
            h_phys
        )

        h_region = self.region_fc(x_region)
        h_region = self.region_bn(h_region)
        h_region = self.relu(h_region)
        h_region = self.dropout(h_region)

        gate_region = torch.sigmoid(
            self.region_gate_fc(h_region)
        )
        delta_region = self.region_delta_fc(
            h_region
        )

        phys_residual = (
            self.alpha_phys
            * gate_phys
            * delta_phys
        )

        region_residual = (
            self.alpha_region
            * region_available
            * region_reliability
            * gate_region
            * delta_region
        )

        h_plus = (
            h_epi
            + phys_residual
            + region_residual
        )

        h = self.classifier_fc(h_plus)
        h = self.classifier_bn(h)
        h = self.relu(h)
        h = self.dropout(h)

        logits = self.output_fc(h)

        if return_context:
            return (
                logits,
                gate_phys,
                gate_region,
            )

        return logits


def set_seed(seed: int):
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


def build_optimizer(model, lr):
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
    warmup_steps,
    total_steps,
):
    def lr_lambda(step):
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
    protocol,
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


def preprocess_region(
    pool,
    train_idx,
):
    signal_raw = pd.to_numeric(
        pool[REGION_SIGNAL],
        errors="coerce",
    ).to_numpy(
        dtype=np.float64
    )

    reliability_raw = pd.to_numeric(
        pool[REGION_RELIABILITY],
        errors="coerce",
    ).to_numpy(
        dtype=np.float64
    )

    available = (
        np.isfinite(signal_raw)
        & np.isfinite(reliability_raw)
    ).astype(
        np.float32
    )

    observed = signal_raw[
        train_idx
    ]
    observed = observed[
        np.isfinite(observed)
    ]

    if len(observed) == 0:
        raise ValueError(
            "No observed training "
            f"{REGION_SIGNAL} values."
        )

    median = float(
        np.median(observed)
    )
    mean = float(
        np.mean(observed)
    )
    std = float(
        np.std(
            observed,
            ddof=0,
        )
    )

    if (
        not np.isfinite(std)
        or std < 1e-12
    ):
        std = 1.0

    signal = signal_raw.copy()
    signal[
        ~np.isfinite(signal)
    ] = median

    signal = (
        (signal - mean) / std
    ).astype(
        np.float32
    ).reshape(-1, 1)

    # Prepared pLDDT segment mean should already be [0,1].
    # Use as reliability only.
    reliability = reliability_raw.copy()
    reliability[
        ~np.isfinite(reliability)
    ] = 0.0

    reliability = np.clip(
        reliability,
        0.0,
        1.0,
    ).astype(
        np.float32
    ).reshape(-1, 1)

    available = available.reshape(
        -1,
        1,
    )

    info = {
        "regional_signal": REGION_SIGNAL,
        "regional_reliability": REGION_RELIABILITY,
        "signal_role": (
            "segment-level evolutionary/regional context predictor"
        ),
        "reliability_role": (
            "segment-level structural-confidence weight only"
        ),
        "availability_rule": (
            "both gemme_segment_mean and "
            "plddt_segment_mean finite"
        ),
        "training_only_signal_median": median,
        "training_only_signal_mean": mean,
        "training_only_signal_scale": std,
        "reliability_processing": (
            "prepared value clipped to [0,1]; "
            "not standardized"
        ),
        "missing_policy": (
            "rows retained; regional residual "
            "hard-masked to zero when unavailable"
        ),
    }

    return (
        signal,
        reliability,
        available,
        info,
    )


def evaluate(
    model,
    loader,
    criterion,
    device,
):
    model.eval()

    total_loss = 0.0
    total_n = 0

    labels = []
    probs = []
    indices = []

    availabilities = []
    reliabilities = []
    phys_gate_means = []
    region_gate_means = []

    with torch.no_grad():
        for (
            x_d2d,
            x_phys,
            x_region,
            region_rel,
            region_avail,
            y,
            idx,
        ) in loader:

            x_d2d = x_d2d.to(
                device,
                non_blocking=True,
            )
            x_phys = x_phys.to(
                device,
                non_blocking=True,
            )
            x_region = x_region.to(
                device,
                non_blocking=True,
            )
            region_rel = region_rel.to(
                device,
                non_blocking=True,
            )
            region_avail = region_avail.to(
                device,
                non_blocking=True,
            )
            y = y.to(
                device,
                non_blocking=True,
            )

            (
                logits,
                gate_phys,
                gate_region,
            ) = model(
                x_d2d,
                x_phys,
                x_region,
                region_rel,
                region_avail,
                return_context=True,
            )

            loss = criterion(
                logits,
                y.view(-1, 1),
            )

            n = y.size(0)
            total_loss += (
                loss.item() * n
            )
            total_n += n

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

            availabilities.extend(
                region_avail
                .squeeze(1)
                .cpu()
                .numpy()
                .tolist()
            )

            reliabilities.extend(
                region_rel
                .squeeze(1)
                .cpu()
                .numpy()
                .tolist()
            )

            phys_gate_means.extend(
                gate_phys
                .mean(dim=1)
                .cpu()
                .numpy()
                .tolist()
            )

            region_gate_means.extend(
                gate_region
                .mean(dim=1)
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

    tn, fp, fn, tp = confusion_matrix(
        labels,
        pred,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "loss": float(
            total_loss
            / max(1, total_n)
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
        "region_available_fraction": float(
            np.mean(availabilities)
        ),
        "region_reliability_mean": float(
            np.mean(reliabilities)
        ),
        "phys_gate_mean": float(
            np.mean(phys_gate_means)
        ),
        "region_gate_mean": float(
            np.mean(region_gate_means)
        ),
    }

    return (
        metrics,
        labels,
        probs,
        pred,
        indices,
        availabilities,
        reliabilities,
        phys_gate_means,
        region_gate_means,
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
        "--seed",
        type=int,
        default=DEFAULT_SEED,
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

    d2deep_npz_path = (
        root
        / "data/features/d2deep"
        / "d2deep_official_2200.npz"
    )

    pool_csv = (
        root
        / "data/processed/training"
        / "d2deep_training_pool_2200.csv"
    )

    split_npz_path = (
        root
        / "data/processed/splits"
        / f"d2deep_split_indices_seed{args.seed}.npz"
    )

    for path in [
        d2deep_npz_path,
        pool_csv,
        split_npz_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    output_dir = (
        root
        / "outputs"
        / "d2deep_physchem_region"
        / f"{args.protocol}_seed{args.seed}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    set_seed(
        args.seed
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # ------------------------------------------------------------
    # D2Deep
    # ------------------------------------------------------------
    d2d = np.load(
        d2deep_npz_path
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
            "Expected official D2Deep "
            f"(6608,{D2DEEP_DIM}), "
            f"got {X_d2deep.shape}"
        )

    # ------------------------------------------------------------
    # Pool
    # ------------------------------------------------------------
    pool = pd.read_csv(
        pool_csv
    ).reset_index(
        drop=True
    )

    required = (
        [
            "d2deep_row_id",
            "label",
            REGION_SIGNAL,
            REGION_RELIABILITY,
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
            "Training pool missing required "
            f"columns: {missing}"
        )

    if len(pool) != 6608:
        raise ValueError(
            "Expected 6608 pool rows, "
            f"got {len(pool)}"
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
            "d2deep_row_id mismatch."
        )

    if not np.array_equal(
        pool_y,
        y,
    ):
        raise AssertionError(
            "label mismatch."
        )

    # ------------------------------------------------------------
    # Split
    # ------------------------------------------------------------
    split_npz = np.load(
        split_npz_path
    )

    train_idx, val_idx = (
        get_protocol_indices(
            split_npz,
            args.protocol,
        )
    )

    # ------------------------------------------------------------
    # PhysChem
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

    phys_scaler = StandardScaler()
    phys_scaler.fit(
        X_phys_raw[
            train_idx
        ]
    )

    X_phys = (
        phys_scaler
        .transform(
            X_phys_raw
        )
        .astype(
            np.float32
        )
    )

    # ------------------------------------------------------------
    # Regional context
    # ------------------------------------------------------------
    (
        X_region,
        region_reliability,
        region_available,
        region_info,
    ) = preprocess_region(
        pool,
        train_idx,
    )

    region_info.update(
        {
            "available_total": int(
                region_available.sum()
            ),
            "available_train": int(
                region_available[
                    train_idx
                ].sum()
            ),
            "available_val": int(
                region_available[
                    val_idx
                ].sum()
            ),
            "reliability_mean_train_available": float(
                region_reliability[
                    train_idx
                ][
                    region_available[
                        train_idx
                    ].reshape(-1) > 0
                ].mean()
            ),
            "reliability_mean_val_available": float(
                region_reliability[
                    val_idx
                ][
                    region_available[
                        val_idx
                    ].reshape(-1) > 0
                ].mean()
            ),
        }
    )

    (
        output_dir
        / "region_preprocessing.json"
    ).write_text(
        json.dumps(
            region_info,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    def build_dataset(idx):
        return TensorDataset(
            torch.from_numpy(
                X_d2deep[idx]
            ),
            torch.from_numpy(
                X_phys[idx]
            ),
            torch.from_numpy(
                X_region[idx]
            ),
            torch.from_numpy(
                region_reliability[
                    idx
                ]
            ),
            torch.from_numpy(
                region_available[
                    idx
                ]
            ),
            torch.from_numpy(
                y[idx]
            ).float(),
            torch.from_numpy(
                idx
            ),
        )

    train_loader = DataLoader(
        build_dataset(
            train_idx
        ),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        build_dataset(
            val_idx
        ),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    # ------------------------------------------------------------
    # Model
    # ------------------------------------------------------------
    model = D2DeepPlusRegion().to(
        device
    )

    model.apply(
        init_weights
    )

    with torch.no_grad():
        model.alpha_phys.fill_(0.1)
        model.alpha_region.fill_(0.1)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = build_optimizer(
        model,
        args.lr,
    )

    scheduler = build_scheduler(
        optimizer,
        args.warmup_steps,
        len(train_loader)
        * args.epochs,
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    config = {
        "experiment": (
            "D2Deep + PhysChem + "
            "ProteoCast Regional Context"
        ),
        "protocol": args.protocol,
        "seed": args.seed,
        "regional_signal": REGION_SIGNAL,
        "regional_reliability": REGION_RELIABILITY,
        "architecture": {
            "d2deep": "2200 -> 4096",
            "physchem": (
                "15 -> 128 -> "
                "gate/delta 4096"
            ),
            "region": (
                "gemme_segment_mean -> "
                "16 -> gate/delta 4096"
            ),
            "region_reliability": (
                "plddt_segment_mean "
                "multiplicative weight"
            ),
            "fusion": (
                "h_epi + "
                "alpha_phys*gate_phys*delta_phys + "
                "alpha_region*availability*"
                "region_reliability*"
                "gate_region*delta_region"
            ),
            "classifier": "4096 -> 2048 -> 1",
            "trainable_parameters": int(
                trainable_params
            ),
        },
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "warmup_steps": args.warmup_steps,
        "selection_rule": (
            "minimum validation loss"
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
        "STEP 16 - D2DEEP + PHYSCHEM + "
        "PROTEOCAST REGIONAL CONTEXT"
    )
    print("=" * 96)
    print(
        f"Protocol:                     "
        f"{args.protocol}"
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
        f"Regional signal:              "
        f"{REGION_SIGNAL}"
    )
    print(
        f"Regional reliability:         "
        f"{REGION_RELIABILITY}"
    )
    print(
        f"Region available total:       "
        f"{region_info['available_total']} / 6608"
    )
    print(
        f"Region available train:       "
        f"{region_info['available_train']} / "
        f"{len(train_idx)}"
    )
    print(
        f"Region available val:         "
        f"{region_info['available_val']} / "
        f"{len(val_idx)}"
    )
    print(
        f"Reliability train/val:        "
        f"{region_info['reliability_mean_train_available']:.4f} / "
        f"{region_info['reliability_mean_val_available']:.4f}"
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
            x_region,
            region_rel,
            region_avail,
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
            x_region = x_region.to(
                device,
                non_blocking=True,
            )
            region_rel = region_rel.to(
                device,
                non_blocking=True,
            )
            region_avail = region_avail.to(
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
                x_region,
                region_rel,
                region_avail,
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
            / max(1, train_n)
        )

        train_accuracy = accuracy_score(
            train_labels,
            train_pred,
        )

        val_metrics, *_ = evaluate(
            model,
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
                "train_accuracy": float(
                    train_accuracy
                ),
                "val_loss": val_metrics["loss"],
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
                "alpha_phys": float(
                    model.alpha_phys
                    .detach()
                    .cpu()
                    .item()
                ),
                "alpha_region": float(
                    model.alpha_region
                    .detach()
                    .cpu()
                    .item()
                ),
                "phys_gate_mean": (
                    val_metrics[
                        "phys_gate_mean"
                    ]
                ),
                "region_gate_mean": (
                    val_metrics[
                        "region_gate_mean"
                    ]
                ),
                "learning_rate": float(
                    optimizer
                    .param_groups[0]["lr"]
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
                    "val_metrics": val_metrics,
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
                "val_metrics": val_metrics,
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
            f"aP {model.alpha_phys.detach().cpu().item():.4f} | "
            f"aR {model.alpha_region.detach().cpu().item():.4f}"
        )

    pd.DataFrame(
        history
    ).to_csv(
        output_dir
        / "history.csv",
        index=False,
    )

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
        availabilities,
        reliabilities,
        phys_gate_means,
        region_gate_means,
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
                "D2Deep + PhysChem + "
                "ProteoCast Regional Context"
            ),
            "protocol": args.protocol,
            "seed": args.seed,
            "alpha_phys": float(
                model.alpha_phys
                .detach()
                .cpu()
                .item()
            ),
            "alpha_region": float(
                model.alpha_region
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
            "region_available": (
                availabilities
            ),
            "region_reliability": (
                reliabilities
            ),
            "phys_gate_mean": (
                phys_gate_means
            ),
            "region_gate_mean": (
                region_gate_means
            ),
        }
    ).to_csv(
        output_dir
        / "validation_predictions.csv",
        index=False,
    )

    print()
    print("=" * 96)
    print(
        "BEST VALIDATION RESULT"
    )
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
        f"Region available (val):        "
        f"{final_metrics['region_available_fraction']:.4f}"
    )
    print(
        f"Region reliability mean (val): "
        f"{final_metrics['region_reliability_mean']:.4f}"
    )
    print(
        f"Phys gate mean:                "
        f"{final_metrics['phys_gate_mean']:.4f}"
    )
    print(
        f"Region gate mean:              "
        f"{final_metrics['region_gate_mean']:.4f}"
    )
    print(
        f"Learned alpha_phys:            "
        f"{final_metrics['alpha_phys']:.4f}"
    )
    print(
        f"Learned alpha_region:          "
        f"{final_metrics['alpha_region']:.4f}"
    )


if __name__ == "__main__":
    main()
