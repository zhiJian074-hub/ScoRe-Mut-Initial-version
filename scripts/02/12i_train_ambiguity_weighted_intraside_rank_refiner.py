#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage12I — Ambiguity-Weighted Intra-Side Rank Refiner

Scientific goal
---------------
Final success means BioD2Deep outperforms D2Deep on AUROC, AUPRC, F1 and
MCC across Internal canonical validation, Five-Gene unseen mutation and
DRGN mutation-unseen.

Why this stage exists
---------------------
Stage12G tested a selective rollback from CurrentBio toward D2Deep. The gate
collapsed toward zero, showing that INTERNAL training does not support a
simple D2Deep-interpolation correction.

Stage12I keeps frozen CurrentBio as the decision-rescue path but changes only
the score geometry within each CurrentBio decision side.

Model
-----
A ProteoCast-aware network predicts a strictly positive scale:

    scale = 2 * sigmoid(MLP(context))   in (0, 2)

and applies:

    z_new = z_current * scale

Because scale is positive:

    sign(z_new) == sign(z_current)

so every per-seed threshold-0.5 CurrentBio decision is preserved exactly.
The model can still reorder samples that lie on the same decision side by
changing their logit magnitudes.

Inputs
------
Biological branches:
    Evolution: r_evo, GEMME variant score, GEMME segment mean,
               local confidence
    Structure: r_struct, pLDDT
    Core: delta_core
    Semantic: delta_semantic

State branch:
    z_D2Deep, z_CurrentBio, biological correction,
    D2Deep uncertainty, abs(z_CurrentBio)

D2Deep is an input/state reference only. Stage12I does NOT force scores to
move toward D2Deep.

Training objective
------------------
Only positive-negative pairs that are on the SAME frozen CurrentBio decision
side are ranked. These are precisely the pairs that can be reordered without
changing binary decisions.

    L = lambda_rank * L_intraside_rank
        + lambda_preserve * mean((scale - 1)^2)

The coefficients are the already-frozen Stage43C values. No new lambda grid
is introduced.

Checkpoint selection
--------------------
INTERNAL canonical validation only.

A checkpoint must keep all four core metrics at or above same-seed D2Deep.
Among eligible checkpoints, prioritize:
    1) weakest of AUROC/AUPRC deltas vs D2Deep
    2) mean AUROC/AUPRC delta
    3) mean four-core delta

Five-Gene and DRGN labels are evaluation only. No external threshold fitting,
checkpoint selection or hyperparameter tuning is allowed.

Recommended first run
---------------------
cd D:\\1\\D2Deep-PLUS\\pythonProject

python .\\scripts\\02\\12i_train_ambiguity_weighted_intraside_rank_refiner.py `
  --model-seeds 42
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


PROTOCOL = "canonical_grouped"

DEFAULT_MODEL_SEEDS = [42]
FULL_MODEL_SEEDS = [42, 43, 44, 45, 46]

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_VAL_ROWS = 662
EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662

DEFAULT_EPOCHS = 80
DEFAULT_BATCH_SIZE = 256
DEFAULT_LR = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_DROPOUT = 0.10

MIN_COMPOSITE_IMPROVEMENT = 1e-5

FROZEN_LAMBDAS = {
    42: (0.20, 0.02),
    43: (0.05, 0.05),
    44: (0.20, 0.05),
    45: (0.05, 0.05),
    46: (0.10, 0.02),
}

CORE_METRICS = [
    "roc_auc",
    "pr_auc",
    "f1",
    "mcc",
]

EVO_FEATURES = [
    "r_evo",
    "gemme_variant_score",
    "gemme_segment_mean",
    "local_confidence",
]

STRUCT_FEATURES = [
    "r_struct",
    "plddt_01",
]

CORE_FEATURES = [
    "delta_core",
]

SEMANTIC_FEATURES = [
    "delta_semantic",
]

ALL_BIO_FEATURES = (
    EVO_FEATURES
    + STRUCT_FEATURES
    + CORE_FEATURES
    + SEMANTIC_FEATURES
)


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )

    ap.add_argument(
        "--model-seeds",
        nargs="+",
        type=int,
        default=DEFAULT_MODEL_SEEDS,
    )

    ap.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
    )

    ap.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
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
        "--dropout",
        type=float,
        default=DEFAULT_DROPOUT,
    )

    ap.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    ap.add_argument(
        "--reconstruction-tolerance",
        type=float,
        default=3e-5,
    )

    return ap.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def import_module(name: str, path: Path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import {path}"
        )

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    return mod


def sigmoid_np(z):
    z = np.asarray(
        z,
        dtype=np.float64,
    )

    return (
        1.0
        / (
            1.0
            + np.exp(
                -np.clip(
                    z,
                    -60.0,
                    60.0,
                )
            )
        )
    )


def numeric_frame(
    df: pd.DataFrame,
    columns: list[str],
):
    missing = [
        c
        for c in columns
        if c not in df.columns
    ]

    if missing:
        raise RuntimeError(
            f"Missing required columns: {missing}. "
            f"Available={list(df.columns)}"
        )

    X = (
        df[
            columns
        ]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .to_numpy(
            np.float64
        )
    )

    if not np.all(
        np.isfinite(
            X
        )
    ):
        raise RuntimeError(
            f"Non-finite values in columns={columns}"
        )

    return X


def fit_standardizer(
    X: np.ndarray,
    train_mask: np.ndarray,
):
    X = np.asarray(
        X,
        dtype=np.float64,
    )

    train_mask = np.asarray(
        train_mask,
        dtype=bool,
    )

    Xt = X[
        train_mask
    ]

    if len(
        Xt
    ) == 0:
        raise RuntimeError(
            "No INTERNAL train rows available for preprocessing."
        )

    mean = np.mean(
        Xt,
        axis=0,
    )

    std = np.std(
        Xt,
        axis=0,
        ddof=0,
    )

    std = np.where(
        std < 1e-8,
        1.0,
        std,
    )

    return {
        "mean": mean.astype(
            np.float64
        ),
        "std": std.astype(
            np.float64
        ),
    }


def d2_uncertainty(z_d2):
    p = sigmoid_np(
        z_d2
    )

    return (
        4.0
        * p
        * (
            1.0 - p
        )
    )


def make_state_features(
    z_d2: np.ndarray,
    z_current: np.ndarray,
):
    z_d2 = np.asarray(
        z_d2,
        dtype=np.float64,
    )

    z_current = np.asarray(
        z_current,
        dtype=np.float64,
    )

    correction = (
        z_current
        - z_d2
    )

    return np.stack(
        [
            z_d2,
            z_current,
            correction,
            d2_uncertainty(
                z_d2
            ),
            np.abs(
                z_current
            ),
        ],
        axis=1,
    )


def fit_preprocessing(
    raw_internal: pd.DataFrame,
    z_d2_internal: np.ndarray,
    z_current_internal: np.ndarray,
    train_mask: np.ndarray,
):
    bio_raw = numeric_frame(
        raw_internal,
        ALL_BIO_FEATURES,
    )

    state_raw = make_state_features(
        z_d2_internal,
        z_current_internal,
    )

    bio_scaler = fit_standardizer(
        bio_raw,
        train_mask,
    )

    state_scaler = fit_standardizer(
        state_raw,
        train_mask,
    )

    return {
        "bio_columns": list(
            ALL_BIO_FEATURES
        ),
        "bio_mean": bio_scaler[
            "mean"
        ],
        "bio_std": bio_scaler[
            "std"
        ],
        "state_columns": [
            "z_d2",
            "z_current",
            "bio_correction",
            "d2_uncertainty",
            "abs_z_current",
        ],
        "state_mean": state_scaler[
            "mean"
        ],
        "state_std": state_scaler[
            "std"
        ],
    }


def transform_inputs(
    raw: pd.DataFrame,
    z_d2: np.ndarray,
    z_current: np.ndarray,
    prep: dict,
):
    bio_raw = numeric_frame(
        raw,
        prep[
            "bio_columns"
        ],
    )

    bio = (
        (
            bio_raw
            - prep[
                "bio_mean"
            ]
        )
        / prep[
            "bio_std"
        ]
    ).astype(
        np.float32
    )

    index = {
        name: i
        for i, name
        in enumerate(
            prep[
                "bio_columns"
            ]
        )
    }

    def select(cols):
        return bio[
            :,
            [
                index[
                    c
                ]
                for c in cols
            ],
        ]

    state_raw = make_state_features(
        z_d2,
        z_current,
    )

    state = (
        (
            state_raw
            - prep[
                "state_mean"
            ]
        )
        / prep[
            "state_std"
        ]
    ).astype(
        np.float32
    )

    return {
        "evo": select(
            EVO_FEATURES
        ),
        "struct": select(
            STRUCT_FEATURES
        ),
        "core": select(
            CORE_FEATURES
        ),
        "semantic": select(
            SEMANTIC_FEATURES
        ),
        "state": state,
    }


def prep_to_jsonable(prep):
    return {
        "bio_columns": list(
            prep[
                "bio_columns"
            ]
        ),
        "bio_mean": np.asarray(
            prep[
                "bio_mean"
            ]
        ).astype(
            float
        ).tolist(),
        "bio_std": np.asarray(
            prep[
                "bio_std"
            ]
        ).astype(
            float
        ).tolist(),
        "state_columns": list(
            prep[
                "state_columns"
            ]
        ),
        "state_mean": np.asarray(
            prep[
                "state_mean"
            ]
        ).astype(
            float
        ).tolist(),
        "state_std": np.asarray(
            prep[
                "state_std"
            ]
        ).astype(
            float
        ).tolist(),
    }


class Branch(nn.Module):
    def __init__(
        self,
        in_dim,
        hidden_dim,
        out_dim,
        dropout,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(
                in_dim,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                hidden_dim,
                out_dim,
            ),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(
            x
        )


class DecisionPreservingIntraSideRankRefiner(
    nn.Module
):
    """Positive context-aware logit scaler preserving CurrentBio decisions."""

    def __init__(self, dropout=DEFAULT_DROPOUT):
        super().__init__()
        self.evo_branch = Branch(4, 8, 4, dropout)
        self.struct_branch = Branch(2, 4, 2, dropout)
        self.core_branch = Branch(1, 4, 2, dropout)
        self.semantic_branch = Branch(1, 4, 2, dropout)
        self.state_branch = Branch(5, 8, 4, dropout)
        self.scale_mlp = nn.Sequential(
            nn.Linear(14, 8),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(8, 1),
        )
        final = self.scale_mlp[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(self, x_evo, x_struct, x_core, x_semantic, x_state):
        h = torch.cat([
            self.evo_branch(x_evo),
            self.struct_branch(x_struct),
            self.core_branch(x_core),
            self.semantic_branch(x_semantic),
            self.state_branch(x_state),
        ], dim=1)
        raw = self.scale_mlp(h).squeeze(1)
        return 2.0 * torch.sigmoid(raw)


def ambiguity_weighted_intraside_losses(
    logits,
    labels,
    frozen_current_logits,
):
    """
    Conservative same-side ranking for Stage12I.

    For each positive-negative pair on the SAME CurrentBio decision side:

        gap_ref = z_current_pos - z_current_neg
        gap_new = z_new_pos - z_new_neg

        ambiguity_weight = exp(-abs(gap_ref))
        confidence_weight = 1 - ambiguity_weight

    Close CurrentBio pairs receive stronger supervised ranking pressure,
    whereas already well-separated pairs are preferentially preserved.

    This is continuous: there is NO hard pair-gap threshold and NO new
    tunable hyperparameter.
    """
    rank_num = logits.new_tensor(0.0)
    rank_den = logits.new_tensor(0.0)

    preserve_num = logits.new_tensor(0.0)
    preserve_den = logits.new_tensor(0.0)

    ambiguity_sum = logits.new_tensor(0.0)
    pair_count = 0

    for positive_side in (False, True):
        side = (
            frozen_current_logits >= 0.0
            if positive_side
            else frozen_current_logits < 0.0
        )

        pos_mask = side & (labels > 0.5)
        neg_mask = side & (labels <= 0.5)

        z_new_pos = logits[pos_mask]
        z_new_neg = logits[neg_mask]

        z_ref_pos = frozen_current_logits[pos_mask]
        z_ref_neg = frozen_current_logits[neg_mask]

        if z_new_pos.numel() == 0 or z_new_neg.numel() == 0:
            continue

        gap_new = z_new_pos[:, None] - z_new_neg[None, :]
        gap_ref = (
            z_ref_pos[:, None] - z_ref_neg[None, :]
        ).detach()

        ambiguity_weight = torch.exp(
            -torch.abs(gap_ref)
        )
        confidence_weight = 1.0 - ambiguity_weight

        rank_matrix = F.softplus(-gap_new)

        rank_num = rank_num + torch.sum(
            ambiguity_weight * rank_matrix
        )
        rank_den = rank_den + torch.sum(
            ambiguity_weight
        )

        preserve_matrix = (gap_new - gap_ref) ** 2
        preserve_num = preserve_num + torch.sum(
            confidence_weight * preserve_matrix
        )
        preserve_den = preserve_den + torch.sum(
            confidence_weight
        )

        ambiguity_sum = ambiguity_sum + torch.sum(
            ambiguity_weight
        )
        pair_count += int(gap_ref.numel())

    if pair_count == 0:
        zero = logits.new_tensor(0.0)
        return zero, zero, zero

    rank_loss = rank_num / torch.clamp(
        rank_den,
        min=1e-12,
    )

    geometry_preserve = preserve_num / torch.clamp(
        preserve_den,
        min=1e-12,
    )

    mean_ambiguity_weight = ambiguity_sum / float(
        pair_count
    )

    return (
        rank_loss,
        geometry_preserve,
        mean_ambiguity_weight,
    )


def pairwise_label_rank_loss(
    logits,
    labels,
):
    pos = logits[
        labels > 0.5
    ]

    neg = logits[
        labels <= 0.5
    ]

    if (
        pos.numel() == 0
        or neg.numel() == 0
    ):
        return logits.new_tensor(
            0.0
        )

    gaps = (
        pos[
            :,
            None
        ]
        - neg[
            None,
            :
        ]
    )

    return F.softplus(
        -gaps
    ).mean()


def compute_loss(
    *,
    z_new,
    z_current,
    scale,
    labels,
    lambda_rank,
    lambda_preserve,
):
    """
    Stage12I objective:

        L_rank =
            ambiguity-weighted same-side supervised ranking.

        L_scale =
            pointwise scale-to-identity preservation.

        L_geometry =
            confident-pair CurrentBio geometry preservation.

        L_preserve =
            0.5 * (L_scale + L_geometry)

        L_total =
            lambda_rank * L_rank
            + lambda_preserve * L_preserve

    lambda_rank and lambda_preserve are the already frozen Stage43C
    coefficients. No new coefficient is introduced.
    """
    (
        rank,
        geometry,
        ambiguity_mean,
    ) = ambiguity_weighted_intraside_losses(
        z_new,
        labels,
        z_current,
    )

    scale_preserve = torch.mean(
        (scale - 1.0) ** 2
    )

    preserve = 0.5 * (
        scale_preserve
        + geometry
    )

    total = (
        lambda_rank * rank
        + lambda_preserve * preserve
    )

    return {
        "total": total,
        "rank": rank,
        "preserve": preserve,
        "scale_preserve": scale_preserve,
        "geometry_preserve": geometry,
        "ambiguity_mean": ambiguity_mean,
    }


def metrics_from_logits(
    audit,
    y,
    z,
):
    return audit.safe_metrics(
        np.asarray(
            y,
            dtype=np.int64,
        ),
        sigmoid_np(
            z
        ),
    )


def metric_deltas(
    left,
    right,
):
    return {
        metric: float(
            left[
                metric
            ]
            - right[
                metric
            ]
        )
        for metric in CORE_METRICS
    }


def eligible_internal_checkpoint(candidate_metrics, d2deep_metrics):
    delta = metric_deltas(candidate_metrics, d2deep_metrics)
    eligible = all(delta[m] >= -1e-12 for m in CORE_METRICS)
    min_rank = float(min(delta["roc_auc"], delta["pr_auc"]))
    mean_rank = float(0.5 * (delta["roc_auc"] + delta["pr_auc"]))
    mean_core = float(np.mean([delta[m] for m in CORE_METRICS]))
    return eligible, min_rank, mean_rank, mean_core, delta


def prepare_currentbio_dataset(
    *,
    seed,
    benchmark,
    df,
    result,
    plddt_mode,
    audit,
    mod43b,
    tolerance,
):
    raw, _ = (
        mod43b.build_gate_raw_frame(
            df,
            result,
            plddt_mode=(
                plddt_mode
            ),
        )
    )

    sources, qc = (
        audit.build_grouped_sources(
            seed=seed,
            benchmark=benchmark,
            result=result,
            raw_frame=raw,
            tolerance=tolerance,
        )
    )

    z_d2 = np.asarray(
        result[
            "z_d2"
        ],
        dtype=np.float64,
    )

    z_current = np.asarray(
        result[
            "z_final"
        ],
        dtype=np.float64,
    )

    r_phys = np.asarray(
        sources[
            "r_phys"
        ],
        dtype=np.float64,
    )

    r_pc = np.asarray(
        sources[
            "r_proteocast"
        ],
        dtype=np.float64,
    )

    z_recon = (
        z_d2
        + 0.2
        * np.tanh(
            r_phys
            + r_pc
        )
    )

    recon_error = float(
        np.max(
            np.abs(
                z_recon
                - z_current
            )
        )
    )

    if recon_error > tolerance:
        raise RuntimeError(
            f"{benchmark} CurrentBio reconstruction failed: "
            f"{recon_error:.3e}"
        )

    return {
        "raw": raw,
        "sources": sources,
        "z_d2": z_d2,
        "z_current": z_current,
        "r_phys": r_phys,
        "r_pc": r_pc,
        "qc": qc,
        "reconstruction_error": recon_error,
    }


def make_loader(
    *,
    inputs,
    z_d2,
    z_current,
    y,
    indices,
    batch_size,
    seed,
    shuffle,
    num_workers,
):
    idx = np.asarray(
        indices,
        dtype=np.int64,
    )

    ds = TensorDataset(
        torch.from_numpy(
            inputs[
                "evo"
            ][
                idx
            ]
        ),
        torch.from_numpy(
            inputs[
                "struct"
            ][
                idx
            ]
        ),
        torch.from_numpy(
            inputs[
                "core"
            ][
                idx
            ]
        ),
        torch.from_numpy(
            inputs[
                "semantic"
            ][
                idx
            ]
        ),
        torch.from_numpy(
            inputs[
                "state"
            ][
                idx
            ]
        ),
        torch.from_numpy(
            np.asarray(
                z_d2,
                dtype=np.float32,
            )[
                idx
            ]
        ),
        torch.from_numpy(
            np.asarray(
                z_current,
                dtype=np.float32,
            )[
                idx
            ]
        ),
        torch.from_numpy(
            np.asarray(
                y,
                dtype=np.float32,
            )[
                idx
            ]
        ),
    )

    generator = torch.Generator()
    generator.manual_seed(
        seed
    )

    return DataLoader(
        ds,
        batch_size=(
            batch_size
        ),
        shuffle=(
            shuffle
        ),
        generator=(
            generator
            if shuffle
            else None
        ),
        drop_last=False,
        num_workers=(
            num_workers
        ),
        pin_memory=(
            torch.cuda.is_available()
        ),
    )


@torch.no_grad()
def infer_refiner(model, *, inputs, z_d2, z_current, device, batch_size):
    model.eval()
    z_out, scale_out = [], []
    n = len(z_current)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        tensors = [torch.from_numpy(inputs[k][start:end]).to(device, non_blocking=True)
                   for k in ["evo", "struct", "core", "semantic", "state"]]
        scale = model(*tensors)
        scale_np = scale.detach().cpu().numpy().astype(np.float64)
        zc = np.asarray(z_current[start:end], dtype=np.float64)
        z_out.append(zc * scale_np)
        scale_out.append(scale_np)
    z_new = np.concatenate(z_out)
    scale = np.concatenate(scale_out)
    decision_change_count = int(np.sum((z_new >= 0.0) != (np.asarray(z_current) >= 0.0)))
    return z_new, scale, decision_change_count


def replace_context_complete_val(
    *,
    z_current_val_all,
    z_candidate_complete,
    local_val_mask,
    internal_global_indices,
    val_global_indices,
):
    z_out = np.asarray(
        z_current_val_all,
        dtype=np.float64,
    ).copy()

    val_position = {
        int(
            g
        ): i
        for i, g
        in enumerate(
            np.asarray(
                val_global_indices,
                dtype=np.int64,
            ).tolist()
        )
    }

    for local_pos in np.where(
        local_val_mask
    )[0]:
        global_idx = int(
            internal_global_indices[
                local_pos
            ]
        )

        if global_idx not in val_position:
            raise RuntimeError(
                f"Validation alignment missing row {global_idx}"
            )

        z_out[
            val_position[
                global_idx
            ]
        ] = float(
            z_candidate_complete[
                local_pos
            ]
        )

    return z_out


def count_decision_changes(
    z_a,
    z_b,
):
    return int(
        np.sum(
            (
                np.asarray(
                    z_a
                )
                >= 0.0
            )
            != (
                np.asarray(
                    z_b
                )
                >= 0.0
            )
        )
    )


def summarize_scale(scale):
    scale = np.asarray(scale, dtype=np.float64)
    return {
        "scale_mean": float(np.mean(scale)),
        "scale_std": float(np.std(scale, ddof=0)),
        "scale_p10": float(np.quantile(scale, 0.10)),
        "scale_p50": float(np.quantile(scale, 0.50)),
        "scale_p90": float(np.quantile(scale, 0.90)),
        "mean_abs_change_from_identity": float(np.mean(np.abs(scale - 1.0))),
    }


def main():
    args = parse_args()

    root = args.project_root.resolve()

    for seed in args.model_seeds:
        if seed not in FROZEN_LAMBDAS:
            raise ValueError(
                f"Unsupported seed {seed}; "
                f"expected {sorted(FROZEN_LAMBDAS)}"
            )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 194)
    print(
        "STAGE 12I — AMBIGUITY-WEIGHTED INTRA-SIDE RANK REFINER"
    )
    print("=" * 194)
    print(f"Device:              {device}")
    print(f"Protocol:            {PROTOCOL}")
    print(f"Model seeds:         {args.model_seeds}")
    print("Decision path:       frozen CurrentBio")
    print("Ranking operation:   ambiguity-weighted within-side logit rescaling")
    print("Trainable module:    ProteoCast-aware conservative magnitude scaler")
    print("Decision guarantee:  positive scaling preserves CurrentBio decisions")
    print("Training/selection:  INTERNAL canonical only")
    print("External fitting:    NONE")
    print("Hyperparameter grid: NONE")

    stage7c = import_module(
        "stage7c",
        root
        / "scripts/02/43d7c_train_physchem_only_signed_gate.py",
    )

    audit = import_module(
        "stage8a",
        root
        / "scripts/02/43d8a_audit_grouped_source_complementarity.py",
    )

    mod43b, _ = stage7c.import_stage43b(
        root
    )

    (
        reference,
        helper,
        _,
        _,
    ) = mod43b.import_references(
        root
    )

    reference.PROTOCOL = (
        PROTOCOL
    )

    pool = pd.read_csv(
        root
        / "data/processed/training/d2deep_training_pool_2200.csv"
    ).reset_index(
        drop=True
    )

    if len(
        pool
    ) != EXPECTED_TRAINING_ROWS:
        raise RuntimeError(
            "Training row mismatch."
        )

    d = np.load(
        root
        / "data/features/d2deep/d2deep_official_2200.npz",
        allow_pickle=False,
    )

    X_training = d[
        "X"
    ].astype(
        np.float32
    )

    y_training = d[
        "y"
    ].astype(
        np.int64
    )

    splits = np.load(
        root
        / "data/processed/splits/d2deep_split_indices_seed42.npz",
        allow_pickle=False,
    )

    train_idx, val_idx = (
        mod43b.get_canonical_indices(
            splits
        )
    )

    if len(
        val_idx
    ) != EXPECTED_VAL_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_VAL_ROWS} validation rows."
        )

    complete_mask = (
        mod43b.complete_context_mask(
            pool
        )
    )

    complete_idx = np.where(
        complete_mask
    )[0].astype(
        np.int64
    )

    internal_df = (
        pool
        .iloc[
            complete_idx
        ]
        .copy()
        .reset_index()
        .rename(
            columns={
                "index":
                "training_row_index"
            }
        )
    )

    internal_global = (
        internal_df[
            "training_row_index"
        ]
        .to_numpy(
            np.int64
        )
    )

    local_train_mask = np.isin(
        internal_global,
        train_idx,
    )

    local_val_mask = np.isin(
        internal_global,
        val_idx,
    )

    local_train_idx = np.where(
        local_train_mask
    )[0].astype(
        np.int64
    )

    y_internal_complete = (
        y_training[
            internal_global
        ]
    )

    (
        X_five,
        five_df,
        _,
        _,
    ) = reference.load_external_inputs(
        root
    )

    if len(
        five_df
    ) != EXPECTED_FIVE:
        raise RuntimeError(
            "Five-Gene row mismatch."
        )

    prosite = (
        reference.load_prositehunter_table(
            root
            / "data/raw/prositehunter/labeled_features_meiler2001new.csv"
        )
    )

    five_phys = (
        reference.build_physchem_raw(
            five_df,
            prosite,
        )
    )

    y_five = pd.to_numeric(
        five_df[
            "binary_label"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    five_unseen = (
        five_df[
            "generalization_membership"
        ]
        .astype(str)
        .str.strip()
        .eq(
            "seen_protein_unseen_mutation"
        )
        .to_numpy(
            bool
        )
    )

    if int(
        five_unseen.sum()
    ) != EXPECTED_FIVE_UNSEEN:
        raise RuntimeError(
            "Five-Gene unseen mismatch."
        )

    drgn = helper.load_drgn_inputs(
        root,
        reference,
    )

    X_drgn = (
        drgn[
            "X_external"
        ]
    )

    drgn_df = (
        drgn[
            "external_df"
        ]
    )

    drgn_phys = (
        drgn[
            "external_phys_raw"
        ]
    )

    y_drgn = pd.to_numeric(
        drgn_df[
            "binary_label"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    drgn_unseen = (
        helper.evaluation_scopes(
            drgn_df
        )[
            "mutation_unseen_1662"
        ]
    )

    if (
        len(
            drgn_df
        )
        != EXPECTED_DRGN_READY
        or int(
            drgn_unseen.sum()
        )
        != EXPECTED_DRGN_UNSEEN
    ):
        raise RuntimeError(
            "DRGN contract mismatch."
        )

    stage9a_root = (
        root
        / "outputs/final/stage43d9a_grouped_proteocast_representation_expert"
    )

    out_root = (
        root
        / "outputs/final/stage12i_ambiguity_weighted_intraside_rank_refiner"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    ensemble_store = {
        (
            "internal",
            "canonical_val_662",
        ): {
            "y": y_training[
                val_idx
            ].copy(),
            "d2": [],
            "current": [],
            "stage12i": [],
        },
        (
            "five_gene",
            "unseen_mutation_461",
        ): {
            "y": y_five[
                five_unseen
            ].copy(),
            "d2": [],
            "current": [],
            "stage12i": [],
        },
        (
            "drgn",
            "mutation_unseen_1662",
        ): {
            "y": y_drgn[
                drgn_unseen
            ].copy(),
            "d2": [],
            "current": [],
            "stage12i": [],
        },
    }

    per_seed_rows = []

    print(
        "\n[1/6] INTERNAL-ONLY DECISION-PRESERVING TRAINING"
    )

    for seed in [
        int(
            x
        )
        for x in args.model_seeds
    ]:
        set_seed(
            seed
        )

        lambda_rank, lambda_preserve = (
            FROZEN_LAMBDAS[
                seed
            ]
        )

        print(
            "\n"
            + "#" * 194
        )
        print(
            f"SEED {seed}"
        )
        print(
            "#" * 194
        )

        seed_dir = (
            out_root
            / f"seed{seed}"
        )

        seed_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Reuse Stage9A preprocessing metadata ONLY for pLDDT mode so the
        # frozen raw-context reconstruction follows the established pipeline.
        pc_prep = json.loads(
            (
                stage9a_root
                / f"seed{seed}"
                / "proteocast_preprocessing.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        plddt_mode = pc_prep[
            "plddt_mode"
        ]

        paths = reference.checkpoint_paths(
            root,
            seed,
        )

        internal_phys = (
            pool
            .iloc[
                complete_idx
            ][
                reference.PHYS_COLS
            ]
            .apply(
                pd.to_numeric,
                errors="raise",
            )
            .to_numpy(
                np.float64
            )
        )

        result_internal = (
            reference.compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=(
                    X_training[
                        complete_idx
                    ]
                ),
                external_df=(
                    internal_df
                ),
                external_phys_raw=(
                    internal_phys
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        frozen_internal = (
            prepare_currentbio_dataset(
                seed=seed,
                benchmark="internal",
                df=internal_df,
                result=result_internal,
                plddt_mode=(
                    plddt_mode
                ),
                audit=audit,
                mod43b=mod43b,
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        prep = fit_preprocessing(
            frozen_internal[
                "raw"
            ],
            frozen_internal[
                "z_d2"
            ],
            frozen_internal[
                "z_current"
            ],
            local_train_mask,
        )

        inputs_internal = transform_inputs(
            frozen_internal[
                "raw"
            ],
            frozen_internal[
                "z_d2"
            ],
            frozen_internal[
                "z_current"
            ],
            prep,
        )

        (
            z_d2_val_all,
            z_current_val_all,
            y_val_all,
        ) = (
            mod43b.load_stored_validation(
                paths,
                val_idx,
                y_training,
            )
        )

        z_d2_val_all = np.asarray(
            z_d2_val_all,
            dtype=np.float64,
        )

        z_current_val_all = np.asarray(
            z_current_val_all,
            dtype=np.float64,
        )

        d2_val_metrics = metrics_from_logits(
            audit,
            y_val_all,
            z_d2_val_all,
        )

        current_val_metrics = metrics_from_logits(
            audit,
            y_val_all,
            z_current_val_all,
        )

        model = (
            DecisionPreservingIntraSideRankRefiner(
                dropout=(
                    args.dropout
                )
            )
            .to(
                device
            )
        )

        train_loader = make_loader(
            inputs=(
                inputs_internal
            ),
            z_d2=(
                frozen_internal[
                    "z_d2"
                ]
            ),
            z_current=(
                frozen_internal[
                    "z_current"
                ]
            ),
            y=(
                y_internal_complete
            ),
            indices=(
                local_train_idx
            ),
            batch_size=(
                args.batch_size
            ),
            seed=(
                seed
            ),
            shuffle=True,
            num_workers=(
                args.num_workers
            ),
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=(
                args.lr
            ),
            weight_decay=(
                args.weight_decay
            ),
        )

        best = None
        history = []

        for epoch in range(
            1,
            args.epochs
            + 1,
        ):
            model.train()

            acc = {
                "total": 0.0,
                "rank": 0.0,
                "preserve": 0.0,
                "scale_preserve": 0.0,
                "geometry_preserve": 0.0,
                "ambiguity_mean": 0.0,
                "n": 0,
            }

            for batch in train_loader:
                (
                    x_evo,
                    x_struct,
                    x_core,
                    x_sem,
                    x_state,
                    z_d2_batch,
                    z_current_batch,
                    y_batch,
                ) = [
                    t.to(
                        device,
                        non_blocking=True,
                    )
                    for t in batch
                ]

                optimizer.zero_grad(
                    set_to_none=True
                )

                scale = model(
                    x_evo, x_struct, x_core, x_sem, x_state
                )
                z_new = z_current_batch * scale
                losses = compute_loss(
                    z_new=z_new,
                    z_current=z_current_batch,
                    scale=scale,
                    labels=y_batch,
                    lambda_rank=lambda_rank,
                    lambda_preserve=lambda_preserve,
                )

                losses[
                    "total"
                ].backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0,
                )

                optimizer.step()

                n_batch = int(
                    len(
                        y_batch
                    )
                )

                acc[
                    "n"
                ] += (
                    n_batch
                )

                for key in [
                    "total",
                    "rank",
                    "preserve",
                    "scale_preserve",
                    "geometry_preserve",
                    "ambiguity_mean",
                ]:
                    acc[
                        key
                    ] += (
                        float(
                            losses[
                                key
                            ]
                            .detach()
                            .cpu()
                        )
                        * n_batch
                    )

            (
                z_candidate_complete,
                scale_complete,
                decision_changes_complete,
            ) = infer_refiner(
                model,
                inputs=(
                    inputs_internal
                ),
                z_d2=(
                    frozen_internal[
                        "z_d2"
                    ]
                ),
                z_current=(
                    frozen_internal[
                        "z_current"
                    ]
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
            )

            if decision_changes_complete != 0:
                raise RuntimeError(
                    f"Decision-preservation failed during epoch {epoch}: "
                    f"{decision_changes_complete} changes."
                )

            z_candidate_val_all = (
                replace_context_complete_val(
                    z_current_val_all=(
                        z_current_val_all
                    ),
                    z_candidate_complete=(
                        z_candidate_complete
                    ),
                    local_val_mask=(
                        local_val_mask
                    ),
                    internal_global_indices=(
                        internal_global
                    ),
                    val_global_indices=(
                        val_idx
                    ),
                )
            )

            val_decision_changes = count_decision_changes(
                z_candidate_val_all,
                z_current_val_all,
            )

            if val_decision_changes != 0:
                raise RuntimeError(
                    f"Full validation decision-preservation failed: "
                    f"{val_decision_changes}"
                )

            candidate_metrics = metrics_from_logits(
                audit,
                y_val_all,
                z_candidate_val_all,
            )

            (
                eligible,
                min_rank_advantage,
                mean_rank_advantage,
                mean_core_advantage,
                delta_vs_d2,
            ) = eligible_internal_checkpoint(
                candidate_metrics,
                d2_val_metrics,
            )

            delta_vs_current = metric_deltas(
                candidate_metrics,
                current_val_metrics,
            )

            row = {
                "epoch": (
                    epoch
                ),
                "eligible": int(
                    eligible
                ),
                "min_rank_advantage_vs_d2deep": (
                    min_rank_advantage
                ),
                "mean_rank_advantage_vs_d2deep": (
                    mean_rank_advantage
                ),
                "mean_core_advantage_vs_d2deep": (
                    mean_core_advantage
                ),
                "decision_changes_vs_currentbio": (
                    val_decision_changes
                ),
                "scale_mean": float(np.mean(scale_complete)),
                "scale_p90": float(np.quantile(scale_complete, 0.90)),
                **{
                    f"train_{k}": (
                        acc[
                            k
                        ]
                        / max(
                            1,
                            acc[
                                "n"
                            ],
                        )
                    )
                    for k in [
                        "total",
                        "rank",
                        "preserve",
                        "scale_preserve",
                        "geometry_preserve",
                        "ambiguity_mean",
                    ]
                },
                **{
                    f"val_{m}": (
                        candidate_metrics[
                            m
                        ]
                    )
                    for m in CORE_METRICS
                },
                **{
                    f"delta_{m}_vs_d2deep": (
                        delta_vs_d2[
                            m
                        ]
                    )
                    for m in CORE_METRICS
                },
                **{
                    f"delta_{m}_vs_currentbio": (
                        delta_vs_current[
                            m
                        ]
                    )
                    for m in CORE_METRICS
                },
            }

            history.append(
                row
            )

            if eligible:
                key = (
                    min_rank_advantage,
                    mean_rank_advantage,
                    mean_core_advantage,
                )

                if (
                    best is None
                    or key > (
                        best["min_rank_advantage"],
                        best["mean_rank_advantage"],
                        best["mean_core_advantage"],
                    )
                ):
                    best = {
                        "epoch": epoch,
                        "min_rank_advantage": min_rank_advantage,
                        "mean_rank_advantage": mean_rank_advantage,
                        "mean_core_advantage": mean_core_advantage,
                        "metrics": (
                            candidate_metrics
                        ),
                        "delta_vs_d2deep": (
                            delta_vs_d2
                        ),
                        "delta_vs_currentbio": (
                            delta_vs_current
                        ),
                        "state_dict": deepcopy(
                            {
                                k: v.detach()
                                .cpu()
                                .clone()
                                for k, v
                                in model.state_dict().items()
                            }
                        ),
                    }

            if (
                epoch == 1
                or epoch % 5 == 0
                or epoch == args.epochs
            ):
                print(
                    f"[Epoch {epoch:03d}/{args.epochs:03d}] "
                    f"Loss={acc['total']/max(1,acc['n']):.6f} | "
                    f"AmbRank={acc['rank']/max(1,acc['n']):.6f} | "
                    f"GeomPres={acc['geometry_preserve']/max(1,acc['n']):.6f} | "
                    f"AmbW={acc['ambiguity_mean']/max(1,acc['n']):.4f} | "
                    f"ScaleMean={np.mean(scale_complete):.4f} | "
                    f"MinRank_vsD2={min_rank_advantage:+.6f} | "
                    f"ΔAUROC_vsD2={delta_vs_d2['roc_auc']:+.6f} | "
                    f"ΔAUPRC_vsD2={delta_vs_d2['pr_auc']:+.6f} | "
                    f"ΔF1_vsD2={delta_vs_d2['f1']:+.6f} | "
                    f"ΔMCC_vsD2={delta_vs_d2['mcc']:+.6f} | "
                    f"DecisionChanges=0 | "
                    f"ELIGIBLE={'YES' if eligible else 'NO'}"
                )

        pd.DataFrame(
            history
        ).to_csv(
            seed_dir
            / "training_history.csv",
            index=False,
        )

        learned = (
            best is not None
        )

        if learned:
            model.load_state_dict(
                best[
                    "state_dict"
                ]
            )

            model.to(
                device
            )

            model.eval()

            torch.save(
                model.state_dict(),
                seed_dir
                / "selected_model.pt",
            )

            selected_epoch = int(
                best[
                    "epoch"
                ]
            )

            selected_source = (
                "learned_ambiguity_weighted_intraside_rank_refiner"
            )
        else:
            selected_epoch = 0

            selected_source = (
                "currentbio_fallback"
            )

        # ----------------------------------------------------------
        # Internal selected
        # ----------------------------------------------------------
        if learned:
            (
                z_internal_complete,
                scale_internal,
                decision_changes_internal_complete,
            ) = infer_refiner(
                model,
                inputs=(
                    inputs_internal
                ),
                z_d2=(
                    frozen_internal[
                        "z_d2"
                    ]
                ),
                z_current=(
                    frozen_internal[
                        "z_current"
                    ]
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
            )

            z_internal_selected = (
                replace_context_complete_val(
                    z_current_val_all=(
                        z_current_val_all
                    ),
                    z_candidate_complete=(
                        z_internal_complete
                    ),
                    local_val_mask=(
                        local_val_mask
                    ),
                    internal_global_indices=(
                        internal_global
                    ),
                    val_global_indices=(
                        val_idx
                    ),
                )
            )
        else:
            z_internal_selected = (
                z_current_val_all.copy()
            )

            scale_internal = np.ones(
                len(frozen_internal["z_d2"]),
                dtype=np.float64,
            )

            decision_changes_internal_complete = (
                0
            )

        internal_decision_changes = count_decision_changes(
            z_internal_selected,
            z_current_val_all,
        )

        if internal_decision_changes != 0:
            raise RuntimeError(
                "Selected Internal model changed CurrentBio decisions."
            )

        internal_metrics = metrics_from_logits(
            audit,
            y_val_all,
            z_internal_selected,
        )

        internal_vs_d2 = metric_deltas(
            internal_metrics,
            d2_val_metrics,
        )

        internal_vs_current = metric_deltas(
            internal_metrics,
            current_val_metrics,
        )

        # ----------------------------------------------------------
        # Five-Gene
        # ----------------------------------------------------------
        result_five = (
            reference.compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=(
                    X_five
                ),
                external_df=(
                    five_df
                ),
                external_phys_raw=(
                    five_phys
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        frozen_five = (
            prepare_currentbio_dataset(
                seed=seed,
                benchmark="five_gene",
                df=five_df,
                result=result_five,
                plddt_mode=(
                    plddt_mode
                ),
                audit=audit,
                mod43b=mod43b,
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        inputs_five = transform_inputs(
            frozen_five[
                "raw"
            ],
            frozen_five[
                "z_d2"
            ],
            frozen_five[
                "z_current"
            ],
            prep,
        )

        if learned:
            (
                z_five_selected,
                scale_five,
                five_decision_changes,
            ) = infer_refiner(
                model,
                inputs=(
                    inputs_five
                ),
                z_d2=(
                    frozen_five[
                        "z_d2"
                    ]
                ),
                z_current=(
                    frozen_five[
                        "z_current"
                    ]
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
            )
        else:
            z_five_selected = (
                frozen_five[
                    "z_current"
                ].copy()
            )

            scale_five = np.ones(
                len(z_five_selected),
                dtype=np.float64,
            )

            five_decision_changes = 0

        if five_decision_changes != 0:
            raise RuntimeError(
                "Five-Gene decision-preservation failed."
            )

        five_scope = (
            five_unseen
        )

        five_d2_metrics = metrics_from_logits(
            audit,
            y_five[
                five_scope
            ],
            frozen_five[
                "z_d2"
            ][
                five_scope
            ],
        )

        five_current_metrics = metrics_from_logits(
            audit,
            y_five[
                five_scope
            ],
            frozen_five[
                "z_current"
            ][
                five_scope
            ],
        )

        five_metrics = metrics_from_logits(
            audit,
            y_five[
                five_scope
            ],
            z_five_selected[
                five_scope
            ],
        )

        five_vs_d2 = metric_deltas(
            five_metrics,
            five_d2_metrics,
        )

        five_vs_current = metric_deltas(
            five_metrics,
            five_current_metrics,
        )

        # ----------------------------------------------------------
        # DRGN
        # ----------------------------------------------------------
        result_drgn = (
            reference.compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=(
                    X_drgn
                ),
                external_df=(
                    drgn_df
                ),
                external_phys_raw=(
                    drgn_phys
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        frozen_drgn = (
            prepare_currentbio_dataset(
                seed=seed,
                benchmark="drgn",
                df=drgn_df,
                result=result_drgn,
                plddt_mode=(
                    plddt_mode
                ),
                audit=audit,
                mod43b=mod43b,
                tolerance=(
                    args.reconstruction_tolerance
                ),
            )
        )

        inputs_drgn = transform_inputs(
            frozen_drgn[
                "raw"
            ],
            frozen_drgn[
                "z_d2"
            ],
            frozen_drgn[
                "z_current"
            ],
            prep,
        )

        if learned:
            (
                z_drgn_selected,
                scale_drgn,
                drgn_decision_changes,
            ) = infer_refiner(
                model,
                inputs=(
                    inputs_drgn
                ),
                z_d2=(
                    frozen_drgn[
                        "z_d2"
                    ]
                ),
                z_current=(
                    frozen_drgn[
                        "z_current"
                    ]
                ),
                device=device,
                batch_size=(
                    args.batch_size
                ),
            )
        else:
            z_drgn_selected = (
                frozen_drgn[
                    "z_current"
                ].copy()
            )

            scale_drgn = np.ones(
                len(z_drgn_selected),
                dtype=np.float64,
            )

            drgn_decision_changes = 0

        if drgn_decision_changes != 0:
            raise RuntimeError(
                "DRGN decision-preservation failed."
            )

        drgn_scope = (
            drgn_unseen
        )

        drgn_d2_metrics = metrics_from_logits(
            audit,
            y_drgn[
                drgn_scope
            ],
            frozen_drgn[
                "z_d2"
            ][
                drgn_scope
            ],
        )

        drgn_current_metrics = metrics_from_logits(
            audit,
            y_drgn[
                drgn_scope
            ],
            frozen_drgn[
                "z_current"
            ][
                drgn_scope
            ],
        )

        drgn_metrics = metrics_from_logits(
            audit,
            y_drgn[
                drgn_scope
            ],
            z_drgn_selected[
                drgn_scope
            ],
        )

        drgn_vs_d2 = metric_deltas(
            drgn_metrics,
            drgn_d2_metrics,
        )

        drgn_vs_current = metric_deltas(
            drgn_metrics,
            drgn_current_metrics,
        )

        # ----------------------------------------------------------
        # Save seed diagnostics.
        # ----------------------------------------------------------
        (
            seed_dir
            / "preprocessing.json"
        ).write_text(
            json.dumps(
                prep_to_jsonable(
                    prep
                ),
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        scale_summary = {
            "internal_context_complete": summarize_scale(scale_internal),
            "five_gene_all": summarize_scale(scale_five),
            "drgn_context_ready": summarize_scale(scale_drgn),
        }

        (
            seed_dir
            / "scale_summary.json"
        ).write_text(
            json.dumps(
                scale_summary,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        np.savez_compressed(
            seed_dir
            / "selected_predictions.npz",
            internal_y=(
                y_val_all
            ),
            internal_z_d2=(
                z_d2_val_all
            ),
            internal_z_current=(
                z_current_val_all
            ),
            internal_z_stage12i=(
                z_internal_selected
            ),
            five_y=(
                y_five[
                    five_scope
                ]
            ),
            five_z_d2=(
                frozen_five[
                    "z_d2"
                ][
                    five_scope
                ]
            ),
            five_z_current=(
                frozen_five[
                    "z_current"
                ][
                    five_scope
                ]
            ),
            five_z_stage12i=(
                z_five_selected[
                    five_scope
                ]
            ),
            drgn_y=(
                y_drgn[
                    drgn_scope
                ]
            ),
            drgn_z_d2=(
                frozen_drgn[
                    "z_d2"
                ][
                    drgn_scope
                ]
            ),
            drgn_z_current=(
                frozen_drgn[
                    "z_current"
                ][
                    drgn_scope
                ]
            ),
            drgn_z_stage12i=(
                z_drgn_selected[
                    drgn_scope
                ]
            ),
        )

        selected_config = {
            "stage": (
                "12I"
            ),
            "seed": (
                seed
            ),
            "selected_source": (
                selected_source
            ),
            "selected_epoch": (
                selected_epoch
            ),
            "genuine_learned_checkpoint": bool(
                learned
            ),
            "decision_path": (
                "frozen CurrentBio"
            ),
            "d2deep_role": (
                "state/input reference only; not an interpolation target"
            ),
            "decision_preserving_formula": (
                "z_new = z_current * scale; scale = 2*sigmoid(MLP(context)) > 0"
            ),
            "lambda_rank": (
                lambda_rank
            ),
            "lambda_preserve": (
                lambda_preserve
            ),
            "selection": (
                "Internal canonical only; all four core metrics >= D2Deep; "
                "maximize weakest AUROC/AUPRC advantage vs D2Deep"
            ),
            "external_labels_usage": (
                "evaluation only"
            ),
        }

        (
            seed_dir
            / "selected_config.json"
        ).write_text(
            json.dumps(
                selected_config,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print(
            "Reconstruction QC: "
            f"source="
            f"{frozen_internal['qc']['source_reconstruction_max_abs_error']:.3e} "
            f"| CurrentBio="
            f"{frozen_internal['reconstruction_error']:.3e}"
        )

        print(
            f"SELECTED: {selected_source} "
            f"| epoch={selected_epoch}"
        )

        print(
            "Internal vs D2Deep: "
            f"AUROC Δ {internal_vs_d2['roc_auc']:+.6f} | "
            f"AUPRC Δ {internal_vs_d2['pr_auc']:+.6f} | "
            f"F1 Δ {internal_vs_d2['f1']:+.6f} | "
            f"MCC Δ {internal_vs_d2['mcc']:+.6f}"
        )

        print(
            "Five-Gene vs D2Deep: "
            f"AUROC Δ {five_vs_d2['roc_auc']:+.6f} | "
            f"AUPRC Δ {five_vs_d2['pr_auc']:+.6f} | "
            f"F1 Δ {five_vs_d2['f1']:+.6f} | "
            f"MCC Δ {five_vs_d2['mcc']:+.6f}"
        )

        print(
            "DRGN vs D2Deep: "
            f"AUROC Δ {drgn_vs_d2['roc_auc']:+.6f} | "
            f"AUPRC Δ {drgn_vs_d2['pr_auc']:+.6f} | "
            f"F1 Δ {drgn_vs_d2['f1']:+.6f} | "
            f"MCC Δ {drgn_vs_d2['mcc']:+.6f}"
        )

        print(
            "DRGN vs CurrentBio: "
            f"AUROC Δ {drgn_vs_current['roc_auc']:+.6f} | "
            f"AUPRC Δ {drgn_vs_current['pr_auc']:+.6f} | "
            f"F1 Δ {drgn_vs_current['f1']:+.6f} | "
            f"MCC Δ {drgn_vs_current['mcc']:+.6f}"
        )

        print(
            "Decision preservation: "
            f"Internal={internal_decision_changes} | "
            f"FiveGene={five_decision_changes} | "
            f"DRGN={drgn_decision_changes}"
        )

        ensemble_store[
            (
                "internal",
                "canonical_val_662",
            )
        ][
            "d2"
        ].append(
            z_d2_val_all
        )

        ensemble_store[
            (
                "internal",
                "canonical_val_662",
            )
        ][
            "current"
        ].append(
            z_current_val_all
        )

        ensemble_store[
            (
                "internal",
                "canonical_val_662",
            )
        ][
            "stage12i"
        ].append(
            z_internal_selected
        )

        ensemble_store[
            (
                "five_gene",
                "unseen_mutation_461",
            )
        ][
            "d2"
        ].append(
            frozen_five[
                "z_d2"
            ][
                five_scope
            ]
        )

        ensemble_store[
            (
                "five_gene",
                "unseen_mutation_461",
            )
        ][
            "current"
        ].append(
            frozen_five[
                "z_current"
            ][
                five_scope
            ]
        )

        ensemble_store[
            (
                "five_gene",
                "unseen_mutation_461",
            )
        ][
            "stage12i"
        ].append(
            z_five_selected[
                five_scope
            ]
        )

        ensemble_store[
            (
                "drgn",
                "mutation_unseen_1662",
            )
        ][
            "d2"
        ].append(
            frozen_drgn[
                "z_d2"
            ][
                drgn_scope
            ]
        )

        ensemble_store[
            (
                "drgn",
                "mutation_unseen_1662",
            )
        ][
            "current"
        ].append(
            frozen_drgn[
                "z_current"
            ][
                drgn_scope
            ]
        )

        ensemble_store[
            (
                "drgn",
                "mutation_unseen_1662",
            )
        ][
            "stage12i"
        ].append(
            z_drgn_selected[
                drgn_scope
            ]
        )

        per_seed_rows.append({
            "seed": (
                seed
            ),
            "learned_checkpoint": int(
                learned
            ),
            "selected_epoch": (
                selected_epoch
            ),
            "selected_source": (
                selected_source
            ),
            "internal_decision_changes": (
                internal_decision_changes
            ),
            "five_decision_changes": (
                five_decision_changes
            ),
            "drgn_decision_changes": (
                drgn_decision_changes
            ),
            **{
                f"internal_delta_{m}_vs_d2deep": (
                    internal_vs_d2[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"five_delta_{m}_vs_d2deep": (
                    five_vs_d2[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"drgn_delta_{m}_vs_d2deep": (
                    drgn_vs_d2[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"drgn_delta_{m}_vs_currentbio": (
                    drgn_vs_current[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
        })

    print(
        "\n[2/6] SAVE PER-SEED OUTPUTS"
    )

    per_seed_df = pd.DataFrame(
        per_seed_rows
    )

    per_seed_df.to_csv(
        out_root
        / "per_seed_summary.csv",
        index=False,
    )

    print(
        "\n[3/6] FAIR MEAN-LOGIT ENSEMBLE"
    )

    ensemble_rows = []

    for (
        benchmark,
        scope,
    ), payload in ensemble_store.items():
        y = payload[
            "y"
        ]

        z_d2 = np.mean(
            np.stack(
                payload[
                    "d2"
                ],
                axis=0,
            ),
            axis=0,
        )

        z_current = np.mean(
            np.stack(
                payload[
                    "current"
                ],
                axis=0,
            ),
            axis=0,
        )

        z_12g = np.mean(
            np.stack(
                payload[
                    "stage12i"
                ],
                axis=0,
            ),
            axis=0,
        )

        m_d2 = metrics_from_logits(
            audit,
            y,
            z_d2,
        )

        m_current = metrics_from_logits(
            audit,
            y,
            z_current,
        )

        m_12g = metrics_from_logits(
            audit,
            y,
            z_12g,
        )

        d_vs_d2 = metric_deltas(
            m_12g,
            m_d2,
        )

        d_vs_current = metric_deltas(
            m_12g,
            m_current,
        )

        ensemble_rows.append({
            "benchmark": (
                benchmark
            ),
            "scope": (
                scope
            ),
            "seed_count": int(
                len(
                    args.model_seeds
                )
            ),
            **{
                f"stage12i_{m}": (
                    m_12g[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"delta_{m}_vs_d2deep": (
                    d_vs_d2[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
            **{
                f"delta_{m}_vs_currentbio": (
                    d_vs_current[
                        m
                    ]
                )
                for m in CORE_METRICS
            },
        })

    ensemble_df = pd.DataFrame(
        ensemble_rows
    )

    ensemble_df.to_csv(
        out_root
        / "mean_logit_ensemble_summary.csv",
        index=False,
    )

    print(
        "\nMEAN-LOGIT · Stage12I vs D2Deep"
    )

    print(
        ensemble_df[
            [
                "benchmark",
                "scope",
                "delta_roc_auc_vs_d2deep",
                "delta_pr_auc_vs_d2deep",
                "delta_f1_vs_d2deep",
                "delta_mcc_vs_d2deep",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\nMEAN-LOGIT · Stage12I vs CurrentBio"
    )

    print(
        ensemble_df[
            [
                "benchmark",
                "scope",
                "delta_roc_auc_vs_currentbio",
                "delta_pr_auc_vs_currentbio",
                "delta_f1_vs_currentbio",
                "delta_mcc_vs_currentbio",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n[4/6] DECISION-PRESERVATION AUDIT"
    )

    print(
        per_seed_df[
            [
                "seed",
                "internal_decision_changes",
                "five_decision_changes",
                "drgn_decision_changes",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\n[5/6] HARD ACCEPTANCE"
    )

    full_five_seed = (
        sorted(
            [
                int(
                    x
                )
                for x in args.model_seeds
            ]
        )
        == FULL_MODEL_SEEDS
    )

    lookup = {
        row[
            "benchmark"
        ]: row
        for _, row
        in ensemble_df.iterrows()
    }

    if full_five_seed:
        def all_four_positive(row):
            return bool(
                float(
                    row[
                        "delta_roc_auc_vs_d2deep"
                    ]
                )
                > 0.0
                and float(
                    row[
                        "delta_pr_auc_vs_d2deep"
                    ]
                )
                > 0.0
                and float(
                    row[
                        "delta_f1_vs_d2deep"
                    ]
                )
                > 0.0
                and float(
                    row[
                        "delta_mcc_vs_d2deep"
                    ]
                )
                > 0.0
            )

        internal_pass = all_four_positive(
            lookup[
                "internal"
            ]
        )

        five_pass = all_four_positive(
            lookup[
                "five_gene"
            ]
        )

        drgn_pass = all_four_positive(
            lookup[
                "drgn"
            ]
        )

        decision_qc_pass = bool(
            (
                per_seed_df[
                    [
                        "internal_decision_changes",
                        "five_decision_changes",
                        "drgn_decision_changes",
                    ]
                ]
                .to_numpy(
                    np.int64
                )
                == 0
            ).all()
        )

        hard_pass = bool(
            internal_pass
            and five_pass
            and drgn_pass
            and decision_qc_pass
        )

        verdict = (
            "PASS"
            if hard_pass
            else "REJECT"
        )

        decision = (
            "FREEZE_STAGE12I"
            if hard_pass
            else "DO_NOT_FREEZE_STAGE12I"
        )
    else:
        verdict = (
            "SMOKE_ONLY"
        )

        decision = (
            "PENDING_SEED42_DIRECTION_CHECK"
        )

    print(
        f"Verdict:  {verdict}"
    )

    print(
        f"Decision: {decision}"
    )

    print(
        "\n[6/6] SAVE SUMMARY"
    )

    summary = {
        "stage": (
            "12I"
        ),
        "experiment": (
            "Ambiguity-Weighted Intra-Side Rank Refiner"
        ),
        "training": True,
        "decision_path": (
            "frozen CurrentBio"
        ),
        "d2deep_role": (
            "state/input reference only; not an interpolation target"
        ),
        "trainable_module": (
            "ProteoCast-aware positive logit-magnitude scaler with "
            "ambiguity-weighted same-side ranking"
        ),
        "formula": (
            "z_new = z_current * scale; scale = 2*sigmoid(MLP(context))"
        ),
        "decision_preservation": (
            "positive scaling preserves every per-seed CurrentBio threshold decision"
        ),
        "training_loss": (
            "frozen lambda_rank*ambiguity-weighted same-side ranking + "
            "frozen lambda_preserve*0.5*(scale-identity + confident-pair "
            "CurrentBio geometry preservation)"
        ),
        "ambiguity_weight": (
            "exp(-abs(CurrentBio positive-negative pair gap)); continuous, "
            "no hard gap threshold and no new hyperparameter"
        ),
        "checkpoint_selection": (
            "Internal canonical only; all four core metrics >= D2Deep; "
            "maximize weakest AUROC/AUPRC advantage vs D2Deep"
        ),
        "model_seeds": [
            int(
                x
            )
            for x in args.model_seeds
        ],
        "ensemble_protocol": (
            "mean_logit"
        ),
        "verdict": (
            verdict
        ),
        "decision": (
            decision
        ),
        "hard_target": (
            "BioD2Deep > D2Deep on AUROC/AUPRC/F1/MCC for Internal, "
            "Five-Gene and DRGN"
        ),
        "external_labels_usage": (
            "evaluation only; no fitting, checkpoint selection, "
            "threshold fitting, architecture tuning, or hyperparameter tuning"
        ),
        "new_hyperparameter_grid": False,
    }

    (
        out_root
        / "stage12i_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(
        "Output:",
        out_root,
    )


if __name__ == "__main__":
    main()
