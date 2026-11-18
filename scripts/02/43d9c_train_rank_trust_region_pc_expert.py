#!/usr/bin/env python3
# -*- coding: utf-8 -*-

r"""
Stage 43D-9C — Rank-Trust-Region ProteoCast Representation Expert

Purpose
-------
Keep the successful Stage43D-9A grouped ProteoCast representation expert, but
constrain its learned nonlinear residual so that it does not unnecessarily
distort the pairwise ordering already established by CurrentBioD2Deep.

NO NEW HYPERPARAMETER GRID.

Architecture
------------
Exactly Stage43D-9A:

    r_pc_new = r_pc_base + delta_pc

    z_new =
        z_d2
        + 0.2*tanh(
            r_phys
            + r_pc_new
        )

The expert input remains ProteoCast-only 8D.
PhysChem is NOT an expert input.
Final layer is zero initialized -> exact CurrentBio identity at initialization.

Training objective
------------------
Frozen Stage43C coefficients are retained.

Label ranking loss:
    L_label_rank

New CurrentBio rank-trust loss:
    L_anchor_rank

The rank coefficient is NOT increased. Instead:

    L_rank_robust =
        0.5 * (
            L_label_rank
            + L_anchor_rank
        )

and:

    L =
        L_BCE
        + lambda_rank(seed) * L_rank_robust
        + lambda_preserve(seed) * L_preserve

Thus there is no new lambda.

Rank-trust definition
---------------------
Within each internal training batch:

    d_current(i,j) =
        z_current(i) - z_current(j)

    d_new(i,j) =
        z_new(i) - z_new(j)

We use confidence weights:

    w(i,j) =
        tanh(
            abs(d_current(i,j))
        )

and preserve the pairwise geometry with weighted Smooth-L1:

    L_anchor_rank =
        weighted_smooth_l1(
            d_new,
            d_current
        )

This uses INTERNAL TRAIN predictions only.
No external labels/features influence fitting or selection.

Selection
---------
Internal canonical validation only.

Run
---
cd D:\1\D2Deep-PLUS\pythonProject

Smoke:
python .\scripts\02\43d9c_train_rank_trust_region_pc_expert.py --model-seeds 42

Full:
python .\scripts\02\43d9c_train_rank_trust_region_pc_expert.py
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


PROTOCOL = "canonical_grouped"
SPLIT_SEED = 42
DEFAULT_SEEDS = [42, 43, 44, 45, 46]

STAGE43C_SELECTED_LAMBDAS = {
    42: (0.20, 0.02),
    43: (0.05, 0.05),
    44: (0.20, 0.05),
    45: (0.05, 0.05),
    46: (0.10, 0.02),
}

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662

STRENGTH = 0.2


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
        default=DEFAULT_SEEDS,
    )

    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--patience", type=int, default=20)

    ap.add_argument(
        "--preserve-margin",
        type=float,
        default=0.50,
    )

    ap.add_argument(
        "--preserve-epsilon",
        type=float,
        default=0.02,
    )

    ap.add_argument(
        "--rank-tolerance",
        type=float,
        default=1e-4,
    )

    ap.add_argument(
        "--decision-tolerance",
        type=float,
        default=0.002,
    )

    ap.add_argument(
        "--bce-tolerance",
        type=float,
        default=0.002,
    )

    ap.add_argument(
        "--min-composite-gain",
        type=float,
        default=1e-5,
    )

    ap.add_argument(
        "--reconstruction-tolerance",
        type=float,
        default=3e-5,
    )

    args = ap.parse_args()

    unsupported = [
        int(seed)
        for seed in args.model_seeds
        if int(seed) not in STAGE43C_SELECTED_LAMBDAS
    ]

    if unsupported:
        raise ValueError(
            f"Unsupported seeds: {unsupported}"
        )

    return args


def import_module_from_path(
    name: str,
    path: Path,
):
    if not path.exists():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Cannot import: {path}"
        )

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    return mod


def seed_all(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pairwise_rank_trust_loss(
    z_new: torch.Tensor,
    z_current: torch.Tensor,
) -> torch.Tensor:
    """
    Preserve CurrentBio pairwise logit geometry without a new threshold/lambda.

    Confidence weights:
        tanh(abs(current pairwise gap))

    Larger CurrentBio gaps are trusted more strongly.
    """
    if z_new.ndim != 1:
        z_new = z_new.reshape(-1)

    if z_current.ndim != 1:
        z_current = z_current.reshape(-1)

    n = z_new.shape[0]

    if n < 2:
        return z_new.new_tensor(
            0.0
        )

    d_new = (
        z_new[:, None]
        - z_new[None, :]
    )

    d_current = (
        z_current[:, None]
        - z_current[None, :]
    ).detach()

    mask = torch.triu(
        torch.ones(
            (
                n,
                n,
            ),
            device=z_new.device,
            dtype=torch.bool,
        ),
        diagonal=1,
    )

    d_new = d_new[
        mask
    ]

    d_current = d_current[
        mask
    ]

    weights = torch.tanh(
        torch.abs(
            d_current
        )
    )

    per_pair = F.smooth_l1_loss(
        d_new,
        d_current,
        reduction="none",
    )

    denom = torch.clamp(
        weights.sum(),
        min=1e-8,
    )

    return (
        weights
        * per_pair
    ).sum() / denom


def train_one_seed(
    *,
    stage9a,
    mod43b,
    seed: int,
    lambda_rank: float,
    lambda_preserve: float,
    X_pc: np.ndarray,
    z_d2: np.ndarray,
    r_phys: np.ndarray,
    r_pc_base: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    val_global_indices: np.ndarray,
    internal_global_indices: np.ndarray,
    z_current_val_all: np.ndarray,
    y_val_all: np.ndarray,
    baseline_val_metrics: dict,
    device,
    args,
):
    seed_all(
        seed
    )

    X_pc = np.asarray(
        X_pc,
        dtype=np.float32,
    )

    z_d2 = np.asarray(
        z_d2,
        dtype=np.float32,
    )

    r_phys = np.asarray(
        r_phys,
        dtype=np.float32,
    )

    r_pc_base = np.asarray(
        r_pc_base,
        dtype=np.float32,
    )

    y = np.asarray(
        y,
        dtype=np.float32,
    )

    z_current_complete = (
        z_d2
        + STRENGTH
        * np.tanh(
            r_phys
            + r_pc_base
        )
    ).astype(
        np.float32
    )

    train_local = np.where(
        np.asarray(
            train_mask,
            dtype=bool,
        )
    )[0]

    val_mask = np.asarray(
        val_mask,
        dtype=bool,
    )

    model = (
        stage9a.GroupedProteoCastResidualExpert(
            dropout=args.dropout,
        )
        .to(device)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    bce_fn = torch.nn.BCEWithLogitsLoss()

    baseline_composite = (
        stage9a.composite_score(
            baseline_val_metrics
        )
    )

    best_state = None
    best_epoch = 0
    best_metrics = dict(
        baseline_val_metrics
    )
    best_composite = float(
        baseline_composite
    )
    best_source = (
        "identity_current_biod2deep"
    )

    history = []
    bad_epochs = 0

    for epoch in range(
        1,
        args.epochs + 1,
    ):
        model.train()

        order = train_local.copy()

        rng = np.random.default_rng(
            seed
            * 100000
            + epoch
        )

        rng.shuffle(
            order
        )

        epoch_total = []
        epoch_bce = []
        epoch_label_rank = []
        epoch_anchor_rank = []
        epoch_preserve = []
        epoch_delta_abs = []

        for start in range(
            0,
            len(order),
            args.batch_size,
        ):
            idx = order[
                start:
                start
                + args.batch_size
            ]

            xb = torch.from_numpy(
                X_pc[
                    idx
                ]
            ).to(
                device
            )

            zdb = torch.from_numpy(
                z_d2[
                    idx
                ]
            ).to(
                device
            )

            rpb = torch.from_numpy(
                r_phys[
                    idx
                ]
            ).to(
                device
            )

            rpcb = torch.from_numpy(
                r_pc_base[
                    idx
                ]
            ).to(
                device
            )

            zcurb = torch.from_numpy(
                z_current_complete[
                    idx
                ]
            ).to(
                device
            )

            yb = torch.from_numpy(
                y[
                    idx
                ]
            ).to(
                device
            )

            delta_pc = model(
                xb
            )

            z_new = (
                zdb
                + STRENGTH
                * torch.tanh(
                    rpb
                    + rpcb
                    + delta_pc
                )
            )

            loss_bce = bce_fn(
                z_new,
                yb,
            )

            loss_label_rank = (
                stage9a.pairwise_ranking_loss(
                    z_new,
                    yb,
                )
            )

            loss_anchor_rank = (
                pairwise_rank_trust_loss(
                    z_new,
                    zcurb,
                )
            )

            loss_rank_robust = (
                0.5
                * (
                    loss_label_rank
                    + loss_anchor_rank
                )
            )

            (
                loss_preserve,
                _,
            ) = stage9a.preserve_d2deep_loss(
                z_new,
                zdb,
                yb,
                preserve_margin=(
                    args.preserve_margin
                ),
                preserve_epsilon=(
                    args.preserve_epsilon
                ),
            )

            loss = (
                loss_bce
                + lambda_rank
                * loss_rank_robust
                + lambda_preserve
                * loss_preserve
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()
            optimizer.step()

            epoch_total.append(
                float(
                    loss.detach()
                    .cpu()
                )
            )

            epoch_bce.append(
                float(
                    loss_bce.detach()
                    .cpu()
                )
            )

            epoch_label_rank.append(
                float(
                    loss_label_rank.detach()
                    .cpu()
                )
            )

            epoch_anchor_rank.append(
                float(
                    loss_anchor_rank.detach()
                    .cpu()
                )
            )

            epoch_preserve.append(
                float(
                    loss_preserve.detach()
                    .cpu()
                )
            )

            epoch_delta_abs.append(
                float(
                    torch.abs(
                        delta_pc.detach()
                    )
                    .mean()
                    .cpu()
                )
            )

        model.eval()

        (
            _,
            z_val,
            p_val,
        ) = stage9a.make_full_validation_logits(
            mod43b=mod43b,
            model=model,
            identity_fallback=False,
            X_pc=X_pc,
            z_d2_complete=z_d2,
            r_phys_complete=r_phys,
            r_pc_base_complete=(
                r_pc_base
            ),
            val_local_mask=(
                val_mask
            ),
            internal_global_indices=(
                internal_global_indices
            ),
            val_global_indices=(
                val_global_indices
            ),
            z_current_val_all=(
                z_current_val_all
            ),
            device=device,
        )

        val_metrics = mod43b.metrics(
            y_val_all,
            p_val,
            z_val,
        )

        val_composite = (
            stage9a.composite_score(
                val_metrics
            )
        )

        acceptable = (
            stage9a.candidate_is_acceptable(
                val_metrics,
                baseline_val_metrics,
                rank_tolerance=(
                    args.rank_tolerance
                ),
                decision_tolerance=(
                    args.decision_tolerance
                ),
                bce_tolerance=(
                    args.bce_tolerance
                ),
            )
        )

        history.append({
            "epoch": epoch,
            "lambda_rank": float(
                lambda_rank
            ),
            "lambda_preserve": float(
                lambda_preserve
            ),
            "train_total_loss": float(
                np.mean(
                    epoch_total
                )
            ),
            "train_bce": float(
                np.mean(
                    epoch_bce
                )
            ),
            "train_label_rank_loss": float(
                np.mean(
                    epoch_label_rank
                )
            ),
            "train_anchor_rank_loss": float(
                np.mean(
                    epoch_anchor_rank
                )
            ),
            "train_preserve_loss": float(
                np.mean(
                    epoch_preserve
                )
            ),
            "train_delta_pc_abs_mean": float(
                np.mean(
                    epoch_delta_abs
                )
            ),
            "val_bce": (
                val_metrics[
                    "bce_loss"
                ]
            ),
            "val_roc_auc": (
                val_metrics[
                    "roc_auc"
                ]
            ),
            "val_pr_auc": (
                val_metrics[
                    "pr_auc"
                ]
            ),
            "val_f1": (
                val_metrics[
                    "f1"
                ]
            ),
            "val_mcc": (
                val_metrics[
                    "mcc"
                ]
            ),
            "val_composite": (
                val_composite
            ),
            "acceptable": int(
                acceptable
            ),
        })

        improved = (
            acceptable
            and (
                val_composite
                > best_composite
                + args.min_composite_gain
            )
        )

        if improved:
            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_epoch = int(
                epoch
            )

            best_metrics = dict(
                val_metrics
            )

            best_composite = float(
                val_composite
            )

            best_source = (
                "learned_rank_trust_region_proteocast_expert"
            )

            bad_epochs = 0

        else:
            bad_epochs += 1

        if (
            best_state is not None
            and bad_epochs
            >= args.patience
        ):
            break

        if (
            best_state is None
            and bad_epochs
            >= max(
                2
                * args.patience,
                40,
            )
        ):
            break

    if best_state is not None:
        model.load_state_dict(
            best_state
        )

        model.eval()

    return {
        "model": model,
        "identity_fallback": (
            best_state is None
        ),
        "best_source": best_source,
        "best_epoch": (
            best_epoch
        ),
        "best_metrics": (
            best_metrics
        ),
        "best_composite": (
            best_composite
        ),
        "baseline_composite": (
            baseline_composite
        ),
        "composite_gain": (
            best_composite
            - baseline_composite
        ),
        "history": pd.DataFrame(
            history
        ),
    }


def append_metrics(
    rows,
    *,
    audit,
    seed,
    benchmark,
    scope,
    model,
    y,
    p,
):
    m = audit.safe_metrics(
        y,
        p,
    )

    rows.append({
        "seed": int(seed),
        "benchmark": benchmark,
        "scope": scope,
        "model": model,
        "n": int(len(y)),
        **m,
    })


def main():
    args = parse_args()

    root = args.project_root.resolve()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 184)
    print(
        "STAGE 43D-9C — RANK-TRUST-REGION PROTEOCAST REPRESENTATION EXPERT"
    )
    print("=" * 184)
    print(
        f"Device:          {device}"
    )
    print(
        f"Protocol:        {PROTOCOL}"
    )
    print(
        f"Model seeds:     {args.model_seeds}"
    )
    print(
        "Expert input:    ProteoCast-only 8D"
    )
    print(
        "New lambda grid: NONE"
    )
    print(
        "Rank objective:  0.5*label_rank + 0.5*CurrentBio_pairwise_trust"
    )
    print(
        "Selection:       internal canonical only"
    )

    stage9a_path = (
        root
        / "scripts"
        / "02"
        / "43d9a_train_grouped_proteocast_representation_expert.py"
    )

    stage8a_path = (
        root
        / "scripts"
        / "02"
        / "43d8a_audit_grouped_source_complementarity.py"
    )

    stage7c_path = (
        root
        / "scripts"
        / "02"
        / "43d7c_train_physchem_only_signed_gate.py"
    )

    stage9a = import_module_from_path(
        "stage9a_parent",
        stage9a_path,
    )

    audit = import_module_from_path(
        "stage8a_parent",
        stage8a_path,
    )

    stage7c = import_module_from_path(
        "stage7c_parent",
        stage7c_path,
    )

    mod43b, _ = (
        stage7c.import_stage43b(
            root
        )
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

    training_pool = pd.read_csv(
        root
        / "data/processed/training"
        / "d2deep_training_pool_2200.csv"
    ).reset_index(
        drop=True
    )

    if len(
        training_pool
    ) != EXPECTED_TRAINING_ROWS:
        raise RuntimeError(
            "Training row mismatch."
        )

    d = np.load(
        root
        / "data/features/d2deep"
        / "d2deep_official_2200.npz",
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
        / "data/processed/splits"
        / f"d2deep_split_indices_seed{SPLIT_SEED}.npz",
        allow_pickle=False,
    )

    train_idx, val_idx = (
        mod43b.get_canonical_indices(
            splits
        )
    )

    complete_mask = (
        mod43b.complete_context_mask(
            training_pool
        )
    )

    complete_indices = np.where(
        complete_mask
    )[0].astype(
        np.int64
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
            / "data/raw/prositehunter"
            / "labeled_features_meiler2001new.csv"
        )
    )

    five_phys_raw = (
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

    five_membership = (
        five_df[
            "generalization_membership"
        ]
        .astype(str)
        .str.strip()
    )

    five_unseen = (
        five_membership
        == "seen_protein_unseen_mutation"
    ).to_numpy(
        bool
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

    X_drgn = drgn[
        "X_external"
    ]

    drgn_df = drgn[
        "external_df"
    ]

    drgn_phys_raw = drgn[
        "external_phys_raw"
    ]

    y_drgn = pd.to_numeric(
        drgn_df[
            "binary_label"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    drgn_scopes = (
        helper.evaluation_scopes(
            drgn_df
        )
    )

    drgn_unseen = (
        drgn_scopes[
            "mutation_unseen_1662"
        ]
    )

    if (
        len(drgn_df)
        != EXPECTED_DRGN_READY
        or int(
            drgn_unseen.sum()
        )
        != EXPECTED_DRGN_UNSEEN
    ):
        raise RuntimeError(
            "DRGN contract mismatch."
        )

    out_root = (
        root
        / "outputs/final"
        / "stage43d9c_rank_trust_region_pc_expert"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected_rows = []
    metric_rows = []
    behavior_rows = []

    for seed in [
        int(x)
        for x in args.model_seeds
    ]:
        print(
            "\n"
            + "#" * 184
        )
        print(
            f"SEED {seed}"
        )
        print(
            "#" * 184
        )

        seed_dir = (
            out_root
            / f"seed{seed}"
        )

        seed_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        reference.PROTOCOL = (
            PROTOCOL
        )

        paths = reference.checkpoint_paths(
            root,
            seed,
        )

        internal_df = (
            training_pool
            .iloc[
                complete_indices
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

        internal_phys_raw = (
            training_pool
            .iloc[
                complete_indices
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
                training_pool=training_pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=(
                    X_training[
                        complete_indices
                    ]
                ),
                external_df=internal_df,
                external_phys_raw=(
                    internal_phys_raw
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

        (
            raw_internal,
            plddt_mode,
        ) = mod43b.build_gate_raw_frame(
            internal_df,
            result_internal,
            plddt_mode=None,
        )

        (
            sources_internal,
            qc,
        ) = audit.build_grouped_sources(
            seed=seed,
            benchmark="internal",
            result=result_internal,
            raw_frame=raw_internal,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        print(
            "Reconstruction QC: "
            f"source={qc['source_reconstruction_max_abs_error']:.3e} | "
            f"final={qc['final_logit_reconstruction_max_abs_error']:.3e}"
        )

        pc_frame_internal = (
            stage9a.extract_pc_feature_frame(
                raw_internal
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

        pc_prep = (
            stage9a.fit_pc_preprocessor(
                pc_frame_internal,
                local_train_mask,
            )
        )

        pc_prep[
            "plddt_mode"
        ] = plddt_mode

        X_pc_internal = (
            stage9a.transform_pc_features(
                pc_frame_internal,
                pc_prep,
            )
        )

        (
            z_d2_val_all,
            z_current_val_all,
            y_val_all,
        ) = mod43b.load_stored_validation(
            paths,
            val_idx,
            y_training,
        )

        p_current_val_all = (
            mod43b.sigmoid_np(
                z_current_val_all
            )
        )

        baseline_val_metrics = (
            mod43b.metrics(
                y_val_all,
                p_current_val_all,
                z_current_val_all,
            )
        )

        (
            lambda_rank,
            lambda_preserve,
        ) = STAGE43C_SELECTED_LAMBDAS[
            seed
        ]

        selected = train_one_seed(
            stage9a=stage9a,
            mod43b=mod43b,
            seed=seed,
            lambda_rank=(
                lambda_rank
            ),
            lambda_preserve=(
                lambda_preserve
            ),
            X_pc=X_pc_internal,
            z_d2=(
                result_internal[
                    "z_d2"
                ]
            ),
            r_phys=(
                sources_internal[
                    "r_phys"
                ]
            ),
            r_pc_base=(
                sources_internal[
                    "r_proteocast"
                ]
            ),
            y=(
                y_training[
                    internal_global
                ]
            ),
            train_mask=(
                local_train_mask
            ),
            val_mask=(
                local_val_mask
            ),
            val_global_indices=(
                val_idx
            ),
            internal_global_indices=(
                internal_global
            ),
            z_current_val_all=(
                z_current_val_all
            ),
            y_val_all=(
                y_val_all
            ),
            baseline_val_metrics=(
                baseline_val_metrics
            ),
            device=device,
            args=args,
        )

        model = selected[
            "model"
        ]

        identity_fallback = bool(
            selected[
                "identity_fallback"
            ]
        )

        print(
            "SELECTED INTERNAL CHECKPOINT: "
            f"source={selected['best_source']} | "
            f"epoch={selected['best_epoch']} | "
            f"ΔComposite={selected['composite_gain']:+.6f} | "
            f"AUROC={selected['best_metrics']['roc_auc']:.6f} | "
            f"AUPRC={selected['best_metrics']['pr_auc']:.6f}"
        )

        config = {
            "seed": seed,
            "lambda_rank": (
                lambda_rank
            ),
            "lambda_preserve": (
                lambda_preserve
            ),
            "best_source": (
                selected[
                    "best_source"
                ]
            ),
            "identity_fallback": (
                identity_fallback
            ),
            "best_epoch": (
                selected[
                    "best_epoch"
                ]
            ),
            "best_composite": (
                selected[
                    "best_composite"
                ]
            ),
            "baseline_composite": (
                selected[
                    "baseline_composite"
                ]
            ),
            "composite_gain": (
                selected[
                    "composite_gain"
                ]
            ),
        }

        selected_rows.append(
            config
        )

        (
            seed_dir
            / "selected_config.json"
        ).write_text(
            json.dumps(
                config,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        (
            seed_dir
            / "proteocast_preprocessing.json"
        ).write_text(
            json.dumps(
                pc_prep,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        selected[
            "history"
        ].to_csv(
            seed_dir
            / "selected_training_history.csv",
            index=False,
        )

        if not identity_fallback:
            torch.save(
                model.state_dict(),
                seed_dir
                / "selected_model.pt",
            )

        # --------------------------------------------------------------
        # INTERNAL
        # --------------------------------------------------------------
        (
            delta_internal,
            z_selected_val,
            p_selected_val,
        ) = stage9a.make_full_validation_logits(
            mod43b=mod43b,
            model=model,
            identity_fallback=(
                identity_fallback
            ),
            X_pc=X_pc_internal,
            z_d2_complete=(
                result_internal[
                    "z_d2"
                ]
            ),
            r_phys_complete=(
                sources_internal[
                    "r_phys"
                ]
            ),
            r_pc_base_complete=(
                sources_internal[
                    "r_proteocast"
                ]
            ),
            val_local_mask=(
                local_val_mask
            ),
            internal_global_indices=(
                internal_global
            ),
            val_global_indices=(
                val_idx
            ),
            z_current_val_all=(
                z_current_val_all
            ),
            device=device,
        )

        for (
            model_name,
            prob,
        ) in [
            (
                "D2Deep",
                mod43b.sigmoid_np(
                    z_d2_val_all
                ),
            ),
            (
                "CurrentBioD2Deep",
                p_current_val_all,
            ),
            (
                "RankTrustExpert43D9C",
                p_selected_val,
            ),
        ]:
            append_metrics(
                metric_rows,
                audit=audit,
                seed=seed,
                benchmark="internal",
                scope="canonical_val_662",
                model=model_name,
                y=y_val_all,
                p=prob,
            )

        # --------------------------------------------------------------
        # FIVE-GENE
        # --------------------------------------------------------------
        result_five = (
            reference.compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=training_pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=X_five,
                external_df=five_df,
                external_phys_raw=(
                    five_phys_raw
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

        (
            raw_five,
            _,
        ) = mod43b.build_gate_raw_frame(
            five_df,
            result_five,
            plddt_mode=(
                plddt_mode
            ),
        )

        (
            sources_five,
            _,
        ) = audit.build_grouped_sources(
            seed=seed,
            benchmark="five_gene",
            result=result_five,
            raw_frame=raw_five,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        X_pc_five = (
            stage9a.transform_pc_features(
                stage9a.extract_pc_feature_frame(
                    raw_five
                ),
                pc_prep,
            )
        )

        (
            delta_five,
            _,
            z_five,
            p_five,
        ) = stage9a.infer_expert(
            model=model,
            identity_fallback=(
                identity_fallback
            ),
            X_pc=X_pc_five,
            z_d2=(
                result_five[
                    "z_d2"
                ]
            ),
            r_phys=(
                sources_five[
                    "r_phys"
                ]
            ),
            r_pc_base=(
                sources_five[
                    "r_proteocast"
                ]
            ),
            device=device,
        )

        for (
            model_name,
            prob,
        ) in [
            (
                "D2Deep",
                mod43b.sigmoid_np(
                    result_five[
                        "z_d2"
                    ]
                ),
            ),
            (
                "CurrentBioD2Deep",
                mod43b.sigmoid_np(
                    result_five[
                        "z_final"
                    ]
                ),
            ),
            (
                "RankTrustExpert43D9C",
                p_five,
            ),
        ]:
            append_metrics(
                metric_rows,
                audit=audit,
                seed=seed,
                benchmark="five_gene",
                scope="unseen_mutation_461",
                model=model_name,
                y=(
                    y_five[
                        five_unseen
                    ]
                ),
                p=(
                    prob[
                        five_unseen
                    ]
                ),
            )

        behavior_rows.append({
            "seed": seed,
            "benchmark": "five_gene",
            "scope": "unseen_mutation_461",
            "delta_pc_mean": float(
                np.mean(
                    delta_five[
                        five_unseen
                    ]
                )
            ),
            "delta_pc_abs_mean": float(
                np.mean(
                    np.abs(
                        delta_five[
                            five_unseen
                        ]
                    )
                )
            ),
            "frac_delta_negative": float(
                np.mean(
                    delta_five[
                        five_unseen
                    ]
                    < 0.0
                )
            ),
        })

        # --------------------------------------------------------------
        # DRGN
        # --------------------------------------------------------------
        result_drgn = (
            reference.compute_frozen_pipeline(
                seed=seed,
                root=root,
                training_pool=training_pool,
                X_training=X_training,
                y_training=y_training,
                train_idx=train_idx,
                val_idx=val_idx,
                X_external=X_drgn,
                external_df=drgn_df,
                external_phys_raw=(
                    drgn_phys_raw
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

        (
            raw_drgn,
            _,
        ) = mod43b.build_gate_raw_frame(
            drgn_df,
            result_drgn,
            plddt_mode=(
                plddt_mode
            ),
        )

        (
            sources_drgn,
            _,
        ) = audit.build_grouped_sources(
            seed=seed,
            benchmark="drgn",
            result=result_drgn,
            raw_frame=raw_drgn,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        X_pc_drgn = (
            stage9a.transform_pc_features(
                stage9a.extract_pc_feature_frame(
                    raw_drgn
                ),
                pc_prep,
            )
        )

        (
            delta_drgn,
            _,
            z_drgn,
            p_drgn,
        ) = stage9a.infer_expert(
            model=model,
            identity_fallback=(
                identity_fallback
            ),
            X_pc=X_pc_drgn,
            z_d2=(
                result_drgn[
                    "z_d2"
                ]
            ),
            r_phys=(
                sources_drgn[
                    "r_phys"
                ]
            ),
            r_pc_base=(
                sources_drgn[
                    "r_proteocast"
                ]
            ),
            device=device,
        )

        for (
            model_name,
            prob,
        ) in [
            (
                "D2Deep",
                mod43b.sigmoid_np(
                    result_drgn[
                        "z_d2"
                    ]
                ),
            ),
            (
                "CurrentBioD2Deep",
                mod43b.sigmoid_np(
                    result_drgn[
                        "z_final"
                    ]
                ),
            ),
            (
                "RankTrustExpert43D9C",
                p_drgn,
            ),
        ]:
            append_metrics(
                metric_rows,
                audit=audit,
                seed=seed,
                benchmark="drgn",
                scope="mutation_unseen_1662",
                model=model_name,
                y=(
                    y_drgn[
                        drgn_unseen
                    ]
                ),
                p=(
                    prob[
                        drgn_unseen
                    ]
                ),
            )

        behavior_rows.append({
            "seed": seed,
            "benchmark": "drgn",
            "scope": "mutation_unseen_1662",
            "delta_pc_mean": float(
                np.mean(
                    delta_drgn[
                        drgn_unseen
                    ]
                )
            ),
            "delta_pc_abs_mean": float(
                np.mean(
                    np.abs(
                        delta_drgn[
                            drgn_unseen
                        ]
                    )
                )
            ),
            "frac_delta_negative": float(
                np.mean(
                    delta_drgn[
                        drgn_unseen
                    ]
                    < 0.0
                )
            ),
        })

        drgn_new = audit.safe_metrics(
            y_drgn[
                drgn_unseen
            ],
            p_drgn[
                drgn_unseen
            ],
        )

        drgn_d2 = audit.safe_metrics(
            y_drgn[
                drgn_unseen
            ],
            mod43b.sigmoid_np(
                result_drgn[
                    "z_d2"
                ]
            )[
                drgn_unseen
            ],
        )

        print(
            "DRGN unseen selected: "
            f"AUROC Δ {drgn_new['roc_auc'] - drgn_d2['roc_auc']:+.6f} | "
            f"AUPRC Δ {drgn_new['pr_auc'] - drgn_d2['pr_auc']:+.6f} | "
            f"F1 Δ {drgn_new['f1'] - drgn_d2['f1']:+.6f} | "
            f"MCC Δ {drgn_new['mcc'] - drgn_d2['mcc']:+.6f}"
        )

        five_out = five_df.copy()
        five_out[
            "ranktrust43d9c_probability"
        ] = p_five
        five_out[
            "ranktrust43d9c_delta_pc"
        ] = delta_five
        five_out.to_csv(
            seed_dir
            / "five_gene_predictions.csv",
            index=False,
        )

        drgn_out = drgn_df.copy()
        drgn_out[
            "ranktrust43d9c_probability"
        ] = p_drgn
        drgn_out[
            "ranktrust43d9c_delta_pc"
        ] = delta_drgn
        drgn_out.to_csv(
            seed_dir
            / "drgn_predictions.csv",
            index=False,
        )

    selected_df = pd.DataFrame(
        selected_rows
    )

    metric_df = pd.DataFrame(
        metric_rows
    )

    behavior_df = pd.DataFrame(
        behavior_rows
    )

    selected_df.to_csv(
        out_root
        / "selected_configs.csv",
        index=False,
    )

    metric_df.to_csv(
        out_root
        / "per_seed_metrics.csv",
        index=False,
    )

    behavior_df.to_csv(
        out_root
        / "expert_behavior.csv",
        index=False,
    )

    delta_rows = []

    for (
        seed,
        benchmark,
        scope,
    ), sub in metric_df.groupby(
        [
            "seed",
            "benchmark",
            "scope",
        ],
        sort=False,
    ):
        lookup = {
            row["model"]: row
            for _, row
            in sub.iterrows()
        }

        for comparison, left, right in [
            (
                "RankTrustExpert43D9C_minus_D2Deep",
                "RankTrustExpert43D9C",
                "D2Deep",
            ),
            (
                "RankTrustExpert43D9C_minus_CurrentBioD2Deep",
                "RankTrustExpert43D9C",
                "CurrentBioD2Deep",
            ),
        ]:
            delta_rows.append({
                "seed": int(seed),
                "benchmark": benchmark,
                "scope": scope,
                "comparison": comparison,
                "delta_roc_auc": float(
                    lookup[left]["roc_auc"]
                    - lookup[right]["roc_auc"]
                ),
                "delta_pr_auc": float(
                    lookup[left]["pr_auc"]
                    - lookup[right]["pr_auc"]
                ),
                "delta_f1": float(
                    lookup[left]["f1"]
                    - lookup[right]["f1"]
                ),
                "delta_mcc": float(
                    lookup[left]["mcc"]
                    - lookup[right]["mcc"]
                ),
            })

    delta_df = pd.DataFrame(
        delta_rows
    )

    aggregate_delta_df = (
        delta_df
        .groupby(
            [
                "benchmark",
                "scope",
                "comparison",
            ],
            as_index=False,
        )
        .agg(
            seed_count=(
                "seed",
                "nunique",
            ),
            delta_roc_auc_mean=(
                "delta_roc_auc",
                "mean",
            ),
            delta_pr_auc_mean=(
                "delta_pr_auc",
                "mean",
            ),
            delta_f1_mean=(
                "delta_f1",
                "mean",
            ),
            delta_mcc_mean=(
                "delta_mcc",
                "mean",
            ),
        )
    )

    aggregate_delta_df.to_csv(
        out_root
        / "aggregate_deltas.csv",
        index=False,
    )

    print(
        "\nHEADLINES"
    )

    print(
        aggregate_delta_df[
            aggregate_delta_df[
                "comparison"
            ]
            == "RankTrustExpert43D9C_minus_D2Deep"
        ].to_string(
            index=False
        )
    )

    learned_count = int(
        np.sum(
            ~selected_df[
                "identity_fallback"
            ].astype(bool)
        )
    )

    summary = {
        "stage": "43D-9C",
        "experiment": (
            "Rank-Trust-Region ProteoCast Representation Expert"
        ),
        "training": True,
        "new_hyperparameter_grid": False,
        "rank_objective": (
            "0.5*label_pairwise_rank + "
            "0.5*CurrentBio_pairwise_geometry_trust"
        ),
        "expert_input": (
            "ProteoCast-only 8D"
        ),
        "physchem_is_expert_input": False,
        "selection": (
            "internal canonical only"
        ),
        "learned_checkpoints": (
            learned_count
        ),
        "external_labels_usage": (
            "repeated development evaluation only"
        ),
        "next_rule": (
            "Run seed42 smoke first. If the expert learns a nontrivial residual "
            "and internal validation improves without obvious collapse, run full "
            "five seeds and then a fair mean-logit ensemble."
        ),
    }

    (
        out_root
        / "stage43d9c_summary.json"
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
