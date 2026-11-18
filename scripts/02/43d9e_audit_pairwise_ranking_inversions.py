#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 43D-9E — Pairwise Ranking Inversion & Source Attribution Audit

NO TRAINING.
NO MODEL SELECTION.
NO HYPERPARAMETER TUNING.

Goal
----
Explain exactly why DRGN AUROC decreases while preserving the already verified
Internal/Five-Gene gains.

For every positive-negative pair:

    contribution = 1.0   if score_pos > score_neg
                 = 0.5   if tie
                 = 0.0   if score_pos < score_neg

Therefore:

    AUROC = mean(pairwise contribution)

and for any comparison A - B:

    ΔAUROC =
        mean(
            contribution_A
            - contribution_B
        )

This script decomposes ΔAUROC into:

    rescued pair contribution
    harmed pair contribution
    net contribution

and attributes ranking changes to:

    PhysChemOnly - D2Deep
    ProteoCastOnly - D2Deep
    CurrentBio - D2Deep
    FullExpert43D9A - CurrentBio
    FullExpert43D9A - D2Deep

Frozen source definitions
-------------------------
    z_phys =
        z_D
        + 0.2*tanh(r_phys)

    z_pc =
        z_D
        + 0.2*tanh(r_proteocast)

    z_current =
        z_D
        + 0.2*tanh(
            r_phys
            + r_proteocast
        )

    z_expert =
        Stage43D-9A frozen selected expert

No source is removed from training because there is NO training here.

D2Deep-margin audit
-------------------
For each comparison, changed positive-negative pairs are binned using the
absolute reference logit gap:

    [0, 0.25)
    [0.25, 0.50)
    [0.50, 1.00)
    [1.00, 2.00)
    [2.00, +inf)

This is descriptive diagnosis only.

Hard future-model guardrail
---------------------------
Any later candidate is acceptable only if:

1. DRGN Mutation-Unseen vs D2Deep:
       ΔAUROC >= 0
       ΔAUPRC >= 0
       ΔF1 > 0
       ΔMCC > 0

2. Internal and Five-Gene:
       do not sacrifice the four core metrics already obtained by the
       frozen Stage43D-9A fair mean-logit reference.

No external labels may be used to fit or select a future correction.

Run
---
cd D:\\1\\D2Deep-PLUS\\pythonProject

python .\\scripts\\02\\43d9e_audit_pairwise_ranking_inversions.py

Outputs
-------
outputs/final/stage43d9e_pairwise_ranking_inversions/
    per_seed_pairwise_summary.csv
    aggregate_pairwise_summary.csv
    margin_bin_attribution.csv
    source_ranking_diagnosis.csv
    stage43d9e_summary.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


PROTOCOL = "canonical_grouped"
SPLIT_SEED = 42
SEEDS = [42, 43, 44, 45, 46]

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_FIVE = 594
EXPECTED_FIVE_UNSEEN = 461
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662

STRENGTH = 0.2

MARGIN_BINS = [
    (0.0, 0.25, "[0,0.25)"),
    (0.25, 0.50, "[0.25,0.50)"),
    (0.50, 1.00, "[0.50,1.00)"),
    (1.00, 2.00, "[1.00,2.00)"),
    (2.00, np.inf, "[2.00,+inf)"),
]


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
        default=SEEDS,
    )

    ap.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    ap.add_argument(
        "--reconstruction-tolerance",
        type=float,
        default=3e-5,
    )

    return ap.parse_args()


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

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import {path}"
        )

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    return mod


def sigmoid_np(
    z: np.ndarray,
) -> np.ndarray:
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


def pairwise_contribution(
    gap: np.ndarray,
) -> np.ndarray:
    """
    Exact AUROC pair contribution.

    1.0 : positive score > negative score
    0.5 : tie
    0.0 : positive score < negative score
    """
    gap = np.asarray(
        gap,
        dtype=np.float64,
    )

    out = np.zeros_like(
        gap,
        dtype=np.float64,
    )

    out[
        gap > 0.0
    ] = 1.0

    out[
        gap == 0.0
    ] = 0.5

    return out


def make_pairwise_arrays(
    y: np.ndarray,
    z_reference: np.ndarray,
    z_candidate: np.ndarray,
):
    y = np.asarray(
        y,
        dtype=np.int64,
    )

    z_reference = np.asarray(
        z_reference,
        dtype=np.float64,
    )

    z_candidate = np.asarray(
        z_candidate,
        dtype=np.float64,
    )

    pos = np.where(
        y == 1
    )[0]

    neg = np.where(
        y == 0
    )[0]

    if (
        len(pos) == 0
        or len(neg) == 0
    ):
        raise RuntimeError(
            "Need both positive and negative samples."
        )

    ref_gap = (
        z_reference[
            pos
        ][
            :,
            None
        ]
        - z_reference[
            neg
        ][
            None,
            :
        ]
    )

    cand_gap = (
        z_candidate[
            pos
        ][
            :,
            None
        ]
        - z_candidate[
            neg
        ][
            None,
            :
        ]
    )

    ref_contrib = (
        pairwise_contribution(
            ref_gap
        )
    )

    cand_contrib = (
        pairwise_contribution(
            cand_gap
        )
    )

    delta = (
        cand_contrib
        - ref_contrib
    )

    return {
        "ref_gap": ref_gap,
        "cand_gap": cand_gap,
        "ref_contrib": ref_contrib,
        "cand_contrib": cand_contrib,
        "delta": delta,
        "n_pos": int(
            len(pos)
        ),
        "n_neg": int(
            len(neg)
        ),
        "pair_count": int(
            len(pos)
            * len(neg)
        ),
    }


def summarize_pairwise(
    arrays: dict,
):
    delta = arrays[
        "delta"
    ]

    ref_gap = arrays[
        "ref_gap"
    ]

    cand_gap = arrays[
        "cand_gap"
    ]

    rescued_mask = (
        delta > 0.0
    )

    harmed_mask = (
        delta < 0.0
    )

    changed_mask = (
        delta != 0.0
    )

    rescued_contribution = float(
        np.sum(
            delta[
                rescued_mask
            ]
        )
    )

    harmed_contribution = float(
        -np.sum(
            delta[
                harmed_mask
            ]
        )
    )

    net_contribution = float(
        np.sum(
            delta
        )
    )

    pair_count = int(
        arrays[
            "pair_count"
        ]
    )

    auroc_reference = float(
        np.mean(
            arrays[
                "ref_contrib"
            ]
        )
    )

    auroc_candidate = float(
        np.mean(
            arrays[
                "cand_contrib"
            ]
        )
    )

    out = {
        "n_pos": arrays[
            "n_pos"
        ],
        "n_neg": arrays[
            "n_neg"
        ],
        "pair_count": pair_count,
        "auroc_reference_pairwise": (
            auroc_reference
        ),
        "auroc_candidate_pairwise": (
            auroc_candidate
        ),
        "delta_auroc_exact": (
            auroc_candidate
            - auroc_reference
        ),
        "rescued_pair_count": int(
            np.sum(
                rescued_mask
            )
        ),
        "harmed_pair_count": int(
            np.sum(
                harmed_mask
            )
        ),
        "changed_pair_count": int(
            np.sum(
                changed_mask
            )
        ),
        "rescued_contribution": (
            rescued_contribution
        ),
        "harmed_contribution": (
            harmed_contribution
        ),
        "net_contribution": (
            net_contribution
        ),
        "rescued_auroc_share": (
            rescued_contribution
            / pair_count
        ),
        "harmed_auroc_share": (
            harmed_contribution
            / pair_count
        ),
        "net_auroc_share": (
            net_contribution
            / pair_count
        ),
        "net_rescued_minus_harmed_pairs": (
            int(
                np.sum(
                    rescued_mask
                )
            )
            - int(
                np.sum(
                    harmed_mask
                )
            )
        ),
    }

    if np.any(
        rescued_mask
    ):
        rescued_abs_margin = np.abs(
            ref_gap[
                rescued_mask
            ]
        )

        out[
            "rescued_reference_abs_margin_mean"
        ] = float(
            np.mean(
                rescued_abs_margin
            )
        )

        out[
            "rescued_reference_abs_margin_median"
        ] = float(
            np.median(
                rescued_abs_margin
            )
        )

        out[
            "rescued_candidate_gap_change_mean"
        ] = float(
            np.mean(
                (
                    cand_gap
                    - ref_gap
                )[
                    rescued_mask
                ]
            )
        )
    else:
        out[
            "rescued_reference_abs_margin_mean"
        ] = np.nan

        out[
            "rescued_reference_abs_margin_median"
        ] = np.nan

        out[
            "rescued_candidate_gap_change_mean"
        ] = np.nan

    if np.any(
        harmed_mask
    ):
        harmed_abs_margin = np.abs(
            ref_gap[
                harmed_mask
            ]
        )

        out[
            "harmed_reference_abs_margin_mean"
        ] = float(
            np.mean(
                harmed_abs_margin
            )
        )

        out[
            "harmed_reference_abs_margin_median"
        ] = float(
            np.median(
                harmed_abs_margin
            )
        )

        out[
            "harmed_candidate_gap_change_mean"
        ] = float(
            np.mean(
                (
                    cand_gap
                    - ref_gap
                )[
                    harmed_mask
                ]
            )
        )
    else:
        out[
            "harmed_reference_abs_margin_mean"
        ] = np.nan

        out[
            "harmed_reference_abs_margin_median"
        ] = np.nan

        out[
            "harmed_candidate_gap_change_mean"
        ] = np.nan

    return out


def margin_bin_rows(
    *,
    seed: int,
    benchmark: str,
    scope: str,
    comparison: str,
    arrays: dict,
):
    ref_gap = arrays[
        "ref_gap"
    ]

    delta = arrays[
        "delta"
    ]

    abs_margin = np.abs(
        ref_gap
    )

    rows = []

    for lo, hi, label in MARGIN_BINS:
        mask = (
            abs_margin >= lo
        )

        if np.isfinite(
            hi
        ):
            mask &= (
                abs_margin < hi
            )

        pair_count = int(
            np.sum(
                mask
            )
        )

        if pair_count == 0:
            continue

        rescued = (
            mask
            & (
                delta > 0.0
            )
        )

        harmed = (
            mask
            & (
                delta < 0.0
            )
        )

        net = float(
            np.sum(
                delta[
                    mask
                ]
            )
        )

        rows.append({
            "seed": int(
                seed
            ),
            "benchmark": benchmark,
            "scope": scope,
            "comparison": comparison,
            "margin_bin": label,
            "pair_count": pair_count,
            "rescued_pair_count": int(
                np.sum(
                    rescued
                )
            ),
            "harmed_pair_count": int(
                np.sum(
                    harmed
                )
            ),
            "net_contribution": (
                net
            ),
            "net_auroc_within_all_pairs": (
                net
                / arrays[
                    "pair_count"
                ]
            ),
            "changed_fraction_within_bin": float(
                np.mean(
                    delta[
                        mask
                    ]
                    != 0.0
                )
            ),
        })

    return rows


def load_stage9a_model(
    *,
    stage9a,
    seed_dir: Path,
    device,
):
    config_path = (
        seed_dir
        / "selected_config.json"
    )

    prep_path = (
        seed_dir
        / "proteocast_preprocessing.json"
    )

    config = json.loads(
        config_path.read_text(
            encoding="utf-8"
        )
    )

    prep = json.loads(
        prep_path.read_text(
            encoding="utf-8"
        )
    )

    fallback = bool(
        config[
            "identity_fallback"
        ]
    )

    model = (
        stage9a.GroupedProteoCastResidualExpert(
            dropout=0.10
        )
        .to(device)
    )

    if not fallback:
        state = torch.load(
            seed_dir
            / "selected_model.pt",
            map_location=device,
        )

        model.load_state_dict(
            state
        )

        model.eval()

    return (
        model,
        fallback,
        prep,
    )


def build_arms(
    *,
    stage9a,
    model,
    fallback: bool,
    pc_prep: dict,
    mod43b,
    audit,
    seed: int,
    benchmark: str,
    df: pd.DataFrame,
    result: dict,
    device,
    tolerance: float,
):
    raw, _ = mod43b.build_gate_raw_frame(
        df,
        result,
        plddt_mode=(
            pc_prep[
                "plddt_mode"
            ]
        ),
    )

    sources, qc = audit.build_grouped_sources(
        seed=seed,
        benchmark=benchmark,
        result=result,
        raw_frame=raw,
        tolerance=tolerance,
    )

    z_d2 = np.asarray(
        result[
            "z_d2"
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

    z_phys = (
        z_d2
        + STRENGTH
        * np.tanh(
            r_phys
        )
    )

    z_pc = (
        z_d2
        + STRENGTH
        * np.tanh(
            r_pc
        )
    )

    z_current = np.asarray(
        result[
            "z_final"
        ],
        dtype=np.float64,
    )

    X_pc = (
        stage9a.transform_pc_features(
            stage9a.extract_pc_feature_frame(
                raw
            ),
            pc_prep,
        )
    )

    (
        _,
        _,
        z_expert,
        _,
    ) = stage9a.infer_expert(
        model=model,
        identity_fallback=fallback,
        X_pc=X_pc,
        z_d2=z_d2,
        r_phys=r_phys,
        r_pc_base=r_pc,
        device=device,
    )

    return {
        "D2Deep": z_d2,
        "PhysChemOnly": z_phys,
        "ProteoCastOnly": z_pc,
        "CurrentBio": z_current,
        "FullExpert43D9A": np.asarray(
            z_expert,
            dtype=np.float64,
        ),
        "_qc": qc,
    }


def evaluate_scope(
    *,
    seed: int,
    benchmark: str,
    scope: str,
    y: np.ndarray,
    arms: dict,
    index_mask: np.ndarray | None,
    summary_rows: list,
    margin_rows_out: list,
):
    if (
        index_mask
        is None
    ):
        mask = np.ones(
            len(y),
            dtype=bool,
        )
    else:
        mask = np.asarray(
            index_mask,
            dtype=bool,
        )

    y_scope = np.asarray(
        y,
        dtype=np.int64,
    )[
        mask
    ]

    scoped = {
        key: (
            np.asarray(
                value,
                dtype=np.float64,
            )[
                mask
            ]
        )
        for key, value
        in arms.items()
        if not key.startswith(
            "_"
        )
    }

    comparisons = [
        (
            "PhysChemOnly_minus_D2Deep",
            "D2Deep",
            "PhysChemOnly",
        ),
        (
            "ProteoCastOnly_minus_D2Deep",
            "D2Deep",
            "ProteoCastOnly",
        ),
        (
            "CurrentBio_minus_D2Deep",
            "D2Deep",
            "CurrentBio",
        ),
        (
            "FullExpert43D9A_minus_CurrentBio",
            "CurrentBio",
            "FullExpert43D9A",
        ),
        (
            "FullExpert43D9A_minus_D2Deep",
            "D2Deep",
            "FullExpert43D9A",
        ),
    ]

    for (
        comparison,
        reference_name,
        candidate_name,
    ) in comparisons:
        arrays = make_pairwise_arrays(
            y_scope,
            scoped[
                reference_name
            ],
            scoped[
                candidate_name
            ],
        )

        summary = summarize_pairwise(
            arrays
        )

        summary_rows.append({
            "seed": int(
                seed
            ),
            "benchmark": benchmark,
            "scope": scope,
            "comparison": comparison,
            "reference": reference_name,
            "candidate": candidate_name,
            **summary,
        })

        margin_rows_out.extend(
            margin_bin_rows(
                seed=seed,
                benchmark=benchmark,
                scope=scope,
                comparison=comparison,
                arrays=arrays,
            )
        )


def main():
    args = parse_args()

    root = args.project_root.resolve()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 178)
    print(
        "STAGE 43D-9E — PAIRWISE RANKING INVERSION & SOURCE ATTRIBUTION AUDIT"
    )
    print("=" * 178)
    print("Training: NONE")
    print("Selection: NONE")
    print("Hyperparameter tuning: NONE")
    print(f"Device: {device}")
    print(f"Protocol: {PROTOCOL}")
    print(f"Seeds: {args.model_seeds}")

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
        / "d2deep_split_indices_seed42.npz",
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

    stage9a_root = (
        root
        / "outputs/final"
        / "stage43d9a_grouped_proteocast_representation_expert"
    )

    out_root = (
        root
        / "outputs/final"
        / "stage43d9e_pairwise_ranking_inversions"
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_rows = []
    margin_rows_all = []

    print(
        "\n[1/4] FIVE-SEED SOURCE ATTRIBUTION"
    )

    for seed in [
        int(x)
        for x in args.model_seeds
    ]:
        print(
            "\n"
            + "#" * 178
        )
        print(
            f"SEED {seed}"
        )
        print(
            "#" * 178
        )

        seed_dir = (
            stage9a_root
            / f"seed{seed}"
        )

        (
            model,
            fallback,
            pc_prep,
        ) = load_stage9a_model(
            stage9a=stage9a,
            seed_dir=seed_dir,
            device=device,
        )

        reference.PROTOCOL = (
            PROTOCOL
        )

        # --------------------------------------------------------------
        # INTERNAL CONTEXT-COMPLETE VAL
        # --------------------------------------------------------------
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

        arms_internal = build_arms(
            stage9a=stage9a,
            model=model,
            fallback=fallback,
            pc_prep=pc_prep,
            mod43b=mod43b,
            audit=audit,
            seed=seed,
            benchmark="internal",
            df=internal_df,
            result=result_internal,
            device=device,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        local_val = np.isin(
            internal_global,
            val_idx,
        )

        evaluate_scope(
            seed=seed,
            benchmark="internal",
            scope="canonical_val_context_complete",
            y=(
                y_training[
                    internal_global
                ]
            ),
            arms=arms_internal,
            index_mask=local_val,
            summary_rows=(
                summary_rows
            ),
            margin_rows_out=(
                margin_rows_all
            ),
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

        arms_five = build_arms(
            stage9a=stage9a,
            model=model,
            fallback=fallback,
            pc_prep=pc_prep,
            mod43b=mod43b,
            audit=audit,
            seed=seed,
            benchmark="five_gene",
            df=five_df,
            result=result_five,
            device=device,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        evaluate_scope(
            seed=seed,
            benchmark="five_gene",
            scope="unseen_mutation_461",
            y=y_five,
            arms=arms_five,
            index_mask=five_unseen,
            summary_rows=(
                summary_rows
            ),
            margin_rows_out=(
                margin_rows_all
            ),
        )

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

        arms_drgn = build_arms(
            stage9a=stage9a,
            model=model,
            fallback=fallback,
            pc_prep=pc_prep,
            mod43b=mod43b,
            audit=audit,
            seed=seed,
            benchmark="drgn",
            df=drgn_df,
            result=result_drgn,
            device=device,
            tolerance=(
                args.reconstruction_tolerance
            ),
        )

        evaluate_scope(
            seed=seed,
            benchmark="drgn",
            scope="mutation_unseen_1662",
            y=y_drgn,
            arms=arms_drgn,
            index_mask=drgn_unseen,
            summary_rows=(
                summary_rows
            ),
            margin_rows_out=(
                margin_rows_all
            ),
        )

        qc = arms_drgn[
            "_qc"
        ]

        print(
            "QC PASS | "
            f"source_error="
            f"{qc['source_reconstruction_max_abs_error']:.2e}"
        )

    print(
        "\n[2/4] AGGREGATE PAIRWISE ATTRIBUTION"
    )

    per_seed_df = pd.DataFrame(
        summary_rows
    )

    aggregate_df = (
        per_seed_df
        .groupby(
            [
                "benchmark",
                "scope",
                "comparison",
                "reference",
                "candidate",
            ],
            as_index=False,
        )
        .agg(
            seed_count=(
                "seed",
                "nunique",
            ),
            pair_count=(
                "pair_count",
                "first",
            ),
            delta_auroc_exact_mean=(
                "delta_auroc_exact",
                "mean",
            ),
            rescued_pair_count_mean=(
                "rescued_pair_count",
                "mean",
            ),
            harmed_pair_count_mean=(
                "harmed_pair_count",
                "mean",
            ),
            changed_pair_count_mean=(
                "changed_pair_count",
                "mean",
            ),
            rescued_auroc_share_mean=(
                "rescued_auroc_share",
                "mean",
            ),
            harmed_auroc_share_mean=(
                "harmed_auroc_share",
                "mean",
            ),
            net_auroc_share_mean=(
                "net_auroc_share",
                "mean",
            ),
            harmed_reference_abs_margin_mean=(
                "harmed_reference_abs_margin_mean",
                "mean",
            ),
            rescued_reference_abs_margin_mean=(
                "rescued_reference_abs_margin_mean",
                "mean",
            ),
        )
    )

    drgn_head = aggregate_df[
        (
            aggregate_df[
                "benchmark"
            ]
            == "drgn"
        )
        & (
            aggregate_df[
                "scope"
            ]
            == "mutation_unseen_1662"
        )
    ][
        [
            "comparison",
            "delta_auroc_exact_mean",
            "rescued_pair_count_mean",
            "harmed_pair_count_mean",
            "rescued_auroc_share_mean",
            "harmed_auroc_share_mean",
            "harmed_reference_abs_margin_mean",
            "rescued_reference_abs_margin_mean",
        ]
    ]

    print(
        "\nDRGN PAIRWISE RANKING ATTRIBUTION"
    )

    print(
        drgn_head.to_string(
            index=False
        )
    )

    print(
        "\n[3/4] MARGIN-BIN ATTRIBUTION"
    )

    margin_df = pd.DataFrame(
        margin_rows_all
    )

    margin_aggregate = (
        margin_df
        .groupby(
            [
                "benchmark",
                "scope",
                "comparison",
                "margin_bin",
            ],
            as_index=False,
            sort=False,
        )
        .agg(
            seed_count=(
                "seed",
                "nunique",
            ),
            pair_count_mean=(
                "pair_count",
                "mean",
            ),
            rescued_pair_count_mean=(
                "rescued_pair_count",
                "mean",
            ),
            harmed_pair_count_mean=(
                "harmed_pair_count",
                "mean",
            ),
            net_auroc_within_all_pairs_mean=(
                "net_auroc_within_all_pairs",
                "mean",
            ),
            changed_fraction_within_bin_mean=(
                "changed_fraction_within_bin",
                "mean",
            ),
        )
    )

    drgn_margin = margin_aggregate[
        (
            margin_aggregate[
                "benchmark"
            ]
            == "drgn"
        )
        & (
            margin_aggregate[
                "scope"
            ]
            == "mutation_unseen_1662"
        )
        & (
            margin_aggregate[
                "comparison"
            ].isin(
                [
                    "CurrentBio_minus_D2Deep",
                    "FullExpert43D9A_minus_CurrentBio",
                ]
            )
        )
    ]

    print(
        drgn_margin.to_string(
            index=False
        )
    )

    print(
        "\n[4/4] SAVE + DIAGNOSIS"
    )

    per_seed_df.to_csv(
        out_root
        / "per_seed_pairwise_summary.csv",
        index=False,
    )

    aggregate_df.to_csv(
        out_root
        / "aggregate_pairwise_summary.csv",
        index=False,
    )

    margin_aggregate.to_csv(
        out_root
        / "margin_bin_attribution.csv",
        index=False,
    )

    # --------------------------------------------------------------
    # Programmatic source diagnosis.
    # --------------------------------------------------------------
    drgn_lookup = {
        row[
            "comparison"
        ]: row
        for _, row
        in aggregate_df[
            (
                aggregate_df[
                    "benchmark"
                ]
                == "drgn"
            )
            & (
                aggregate_df[
                    "scope"
                ]
                == "mutation_unseen_1662"
            )
        ].iterrows()
    }

    current_delta = float(
        drgn_lookup[
            "CurrentBio_minus_D2Deep"
        ][
            "delta_auroc_exact_mean"
        ]
    )

    expert_delta = float(
        drgn_lookup[
            "FullExpert43D9A_minus_CurrentBio"
        ][
            "delta_auroc_exact_mean"
        ]
    )

    phys_delta = float(
        drgn_lookup[
            "PhysChemOnly_minus_D2Deep"
        ][
            "delta_auroc_exact_mean"
        ]
    )

    pc_delta = float(
        drgn_lookup[
            "ProteoCastOnly_minus_D2Deep"
        ][
            "delta_auroc_exact_mean"
        ]
    )

    if (
        current_delta < 0.0
        and expert_delta < 0.0
    ):
        verdict = (
            "TWO_STAGE_RANKING_HARM"
        )

        interpretation = (
            "DRGN ranking loss is created at two levels: "
            "the frozen CurrentBio context fusion already loses AUROC versus "
            "D2Deep, and the learned Stage43D-9A expert introduces additional "
            "ranking loss. A future correction must therefore preserve the "
            "useful base ProteoCast/PhysChem gains while controlling both base "
            "fusion and nonlinear-expert ranking perturbations."
        )

    elif (
        current_delta < 0.0
        and expert_delta >= 0.0
    ):
        verdict = (
            "BASE_FUSION_RANKING_HARM_DOMINANT"
        )

        interpretation = (
            "The main DRGN ranking loss is already present in CurrentBio. "
            "The learned expert does not create additional net AUROC harm. "
            "Future work should modify base source fusion rather than further "
            "regularizing the expert."
        )

    elif (
        current_delta >= 0.0
        and expert_delta < 0.0
    ):
        verdict = (
            "NONLINEAR_EXPERT_RANKING_HARM_DOMINANT"
        )

        interpretation = (
            "Base BioD2Deep fusion preserves/improves DRGN ranking, but the "
            "learned nonlinear ProteoCast expert creates the ranking loss. "
            "Future work should constrain the expert residual."
        )

    else:
        verdict = (
            "PAIRWISE_RANKING_HARM_NOT_DOMINANT"
        )

        interpretation = (
            "Neither base fusion nor expert residual shows negative net DRGN "
            "pairwise AUROC contribution in this audit. Re-check downstream "
            "metric reconstruction before changing architecture."
        )

    diagnosis_df = pd.DataFrame([
        {
            "source_or_stage": "PhysChemOnly_vs_D2Deep",
            "drgn_delta_auroc": (
                phys_delta
            ),
        },
        {
            "source_or_stage": "ProteoCastOnly_vs_D2Deep",
            "drgn_delta_auroc": (
                pc_delta
            ),
        },
        {
            "source_or_stage": "CurrentBio_vs_D2Deep",
            "drgn_delta_auroc": (
                current_delta
            ),
        },
        {
            "source_or_stage": "Expert9A_vs_CurrentBio",
            "drgn_delta_auroc": (
                expert_delta
            ),
        },
    ])

    diagnosis_df.to_csv(
        out_root
        / "source_ranking_diagnosis.csv",
        index=False,
    )

    summary = {
        "stage": "43D-9E",
        "experiment": (
            "Pairwise Ranking Inversion & Source Attribution Audit"
        ),
        "training": False,
        "selection": False,
        "hyperparameter_tuning": False,
        "verdict": verdict,
        "interpretation": interpretation,
        "future_candidate_guardrail": {
            "drgn_vs_d2deep": {
                "delta_auroc": ">= 0",
                "delta_auprc": ">= 0",
                "delta_f1": "> 0",
                "delta_mcc": "> 0",
            },
            "internal_and_five_gene": (
                "no degradation of the four frozen core metrics "
                "relative to Stage43D-9A fair mean-logit reference"
            ),
        },
        "external_labels_usage": (
            "post-hoc mechanism diagnosis only; no fitting or selection"
        ),
    }

    (
        out_root
        / "stage43d9e_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        diagnosis_df.to_string(
            index=False
        )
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
