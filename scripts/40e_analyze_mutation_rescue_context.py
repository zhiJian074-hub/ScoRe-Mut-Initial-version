#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
40e_analyze_mutation_rescue_context.py

Stage 40E — Mutation Rescue & Context Mechanism Analysis
=========================================================

Purpose
-------
Analyze WHY the final frozen BioD2Deep improves the five-gene downstream
benchmark after Stage 40D.

Input
-----
outputs/final/five_gene_biod2deep/final_multiseed/
    per_seed_predictions.csv

data/processed/external/five_gene_clinvar/
    five_gene_biod2deep_final_input_table.csv

No model training is performed.

Core questions
--------------
1. Which variants are rescued?
   D2Deep wrong -> BioD2Deep correct

2. Which variants are harmed?
   D2Deep correct -> BioD2Deep wrong

3. Are rescued mutations concentrated in:
   - TP53?
   - seen mutations?
   - unseen mutations?
   - D2Deep-uncertain cases?

4. What context accompanies rescue?
   - r_phys
   - r_evo
   - r_struct
   - delta_core
   - delta_semantic
   - evolution / regional expert gates
   - raw GEMME / structure / regional features

5. Which mutations are the strongest candidates for a later biological
   case-study figure?

Outputs
-------
outputs/final/five_gene_biod2deep/rescue_context/
    per_seed_transitions.csv
    per_seed_transition_summary.csv
    mutation_level_summary.csv
    group_rescue_summary.csv
    mechanism_group_summary.csv
    top_rescued_all.csv
    top_rescued_unseen.csv
    top_rescued_tp53.csv
    hard_sample_summary.csv
    stage40e_summary.json

SVG
---
svg/
    stage40e_top_rescued_probability_dumbbell.svg
    stage40e_rescued_context_heatmap.svg
    stage40e_gene_net_rescue.svg

Run
---
python scripts/40e_analyze_mutation_rescue_context.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


EXPECTED_SEEDS = [42, 43, 44, 45, 46]
GENE_ORDER = ["AR", "BRAF", "CHEK2", "PTEN", "TP53"]
THRESHOLD = 0.5

STATIC_CONTEXT_FIELDS = [
    "gemme_variant_score",
    "gemme_mean",
    "local_confidence",
    "burial_weight",
    "plddt",
    "variant_class",
    "residue_class",
    "gemme_segment_mean",
    "gemme_segment_state",
    "plddt_segment_mean",
    "plddt_segment_state",
]

DYNAMIC_CONTEXT_FIELDS = [
    "r_phys",
    "r_evo",
    "r_struct",
    "delta_core",
    "r_core",
    "delta_semantic",
    "gate_evolution_semantics",
    "gate_regional_context",
    "expert_evolution_semantics",
    "expert_regional_context",
]

HEATMAP_NUMERIC_FIELDS = [
    "gemme_variant_score",
    "gemme_mean",
    "burial_weight",
    "plddt",
    "gemme_segment_mean",
    "plddt_segment_mean",
    "gate_evolution_semantics_mean",
    "gate_regional_context_mean",
    "directional_logit_correction_mean",
]


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )

    ap.add_argument(
        "--uncertain-low",
        type=float,
        default=0.40,
    )

    ap.add_argument(
        "--uncertain-high",
        type=float,
        default=0.60,
    )

    ap.add_argument(
        "--top-k",
        type=int,
        default=15,
    )

    return ap.parse_args()


def require_columns(df, cols, name):
    missing = [
        c
        for c in cols
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} missing columns: {missing}"
        )


def transition_label(row):
    y = int(row["binary_label"])
    d = int(row["d2deep_prediction"])
    b = int(row["biod2deep_prediction"])

    if d == b:
        if d == y:
            return "unchanged_correct"
        return "unchanged_wrong"

    if y == 1 and d == 0 and b == 1:
        return "FN_to_TP"

    if y == 0 and d == 1 and b == 0:
        return "FP_to_TN"

    if y == 1 and d == 1 and b == 0:
        return "TP_to_FN"

    if y == 0 and d == 0 and b == 1:
        return "TN_to_FP"

    return "other_transition"


def group_role(row):
    rescued = int(row["rescued_seed_count"])
    harmed = int(row["harmed_seed_count"])

    if rescued == 5 and harmed == 0:
        return "consistently_rescued_5of5"

    if rescued >= 3 and rescued > harmed:
        return "majority_rescued"

    if harmed == 5 and rescued == 0:
        return "consistently_harmed_5of5"

    if harmed >= 3 and harmed > rescued:
        return "majority_harmed"

    if rescued > 0 and harmed == 0:
        return "occasionally_rescued"

    if harmed > 0 and rescued == 0:
        return "occasionally_harmed"

    if rescued > 0 and harmed > 0:
        return "seed_dependent_switch"

    return "no_threshold_change"


def mutation_display(row):
    return (
        f"{row['source_gene']} "
        f"{row['AA_orig']}{int(row['position'])}{row['AA_targ']}"
    )


def summarize_group(
    df,
    group_cols,
):
    rows = []

    for keys, sub in df.groupby(
        group_cols,
        dropna=False,
        sort=False,
    ):
        if not isinstance(keys, tuple):
            keys = (keys,)

        row = {
            col: value
            for col, value in zip(
                group_cols,
                keys,
            )
        }

        row.update({
            "n_seed_rows": int(len(sub)),
            "n_unique_mutations": int(
                sub["mutation_key"].nunique()
            ),
            "rescued_transitions": int(
                sub["rescued"].sum()
            ),
            "harmed_transitions": int(
                sub["harmed"].sum()
            ),
            "net_rescue_transitions": int(
                sub["rescued"].sum()
                - sub["harmed"].sum()
            ),
            "fn_to_tp": int(
                (
                    sub["transition"]
                    == "FN_to_TP"
                ).sum()
            ),
            "fp_to_tn": int(
                (
                    sub["transition"]
                    == "FP_to_TN"
                ).sum()
            ),
            "tp_to_fn": int(
                (
                    sub["transition"]
                    == "TP_to_FN"
                ).sum()
            ),
            "tn_to_fp": int(
                (
                    sub["transition"]
                    == "TN_to_FP"
                ).sum()
            ),
            "mean_directional_logit_correction": float(
                sub[
                    "directional_logit_correction"
                ].mean()
            ),
            "mean_directional_probability_correction": float(
                sub[
                    "directional_probability_correction"
                ].mean()
            ),
        })

        rows.append(row)

    return pd.DataFrame(rows)


def create_probability_dumbbell(
    top_df,
    svg_path,
):
    if top_df.empty:
        return

    plot_df = top_df.head(15).copy()
    plot_df = plot_df.sort_values(
        "biod2deep_probability_mean"
    )

    labels = [
        mutation_display(row)
        for _, row in plot_df.iterrows()
    ]

    y = np.arange(
        len(plot_df)
    )

    d2 = plot_df[
        "d2deep_probability_mean"
    ].to_numpy(float)

    bio = plot_df[
        "biod2deep_probability_mean"
    ].to_numpy(float)

    fig, ax = plt.subplots(
        figsize=(
            10.5,
            max(
                5.5,
                0.45 * len(plot_df),
            ),
        )
    )

    for i in range(
        len(plot_df)
    ):
        ax.plot(
            [d2[i], bio[i]],
            [y[i], y[i]],
            linewidth=1.3,
        )

    ax.scatter(
        d2,
        y,
        marker="o",
        facecolors="none",
        s=64,
        label="D2Deep",
    )

    ax.scatter(
        bio,
        y,
        marker="s",
        s=54,
        label="BioD2Deep",
    )

    ax.axvline(
        THRESHOLD,
        linestyle="--",
        linewidth=1.0,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1)
    ax.set_xlabel(
        "Mean deleterious probability across five seeds"
    )
    ax.set_title(
        "Top mutation-level rescue candidates"
    )
    ax.legend(
        frameon=False
    )

    ax.spines[
        "top"
    ].set_visible(
        False
    )
    ax.spines[
        "right"
    ].set_visible(
        False
    )

    fig.tight_layout()

    fig.savefig(
        svg_path,
        format="svg",
        bbox_inches="tight",
    )

    plt.close(fig)


def create_context_heatmap(
    top_df,
    svg_path,
):
    if top_df.empty:
        return

    cols = [
        c
        for c in HEATMAP_NUMERIC_FIELDS
        if c in top_df.columns
    ]

    if not cols:
        return

    plot_df = top_df.head(12).copy()

    matrix = (
        plot_df[
            cols
        ]
        .apply(
            pd.to_numeric,
            errors="coerce",
        )
        .to_numpy(
            float
        )
    )

    # Visualization-only z scoring across selected mutation cases.
    z = np.zeros_like(
        matrix,
        dtype=float,
    )

    for j in range(
        matrix.shape[1]
    ):
        col = matrix[:, j]
        finite = np.isfinite(col)

        if finite.sum() == 0:
            continue

        mean = np.nanmean(col)
        std = np.nanstd(col)

        if (
            not np.isfinite(std)
            or std < 1e-12
        ):
            std = 1.0

        z[:, j] = (
            col - mean
        ) / std

        z[
            ~finite,
            j,
        ] = 0.0

    labels = [
        mutation_display(row)
        for _, row in plot_df.iterrows()
    ]

    fig, ax = plt.subplots(
        figsize=(
            max(
                10,
                1.0 * len(cols),
            ),
            max(
                5,
                0.45 * len(plot_df),
            ),
        )
    )

    im = ax.imshow(
        z,
        aspect="auto",
    )

    ax.set_xticks(
        np.arange(
            len(cols)
        )
    )

    ax.set_xticklabels(
        cols,
        rotation=45,
        ha="right",
    )

    ax.set_yticks(
        np.arange(
            len(labels)
        )
    )

    ax.set_yticklabels(
        labels
    )

    ax.set_title(
        "Biological context of top rescued mutations\n"
        "(visualization-only z scores across selected cases)"
    )

    fig.colorbar(
        im,
        ax=ax,
        fraction=0.035,
        pad=0.02,
        label="Relative z score",
    )

    fig.tight_layout()

    fig.savefig(
        svg_path,
        format="svg",
        bbox_inches="tight",
    )

    plt.close(fig)


def create_gene_net_rescue(
    gene_summary,
    svg_path,
):
    if gene_summary.empty:
        return

    plot_df = gene_summary.copy()

    plot_df["source_gene"] = pd.Categorical(
        plot_df["source_gene"],
        categories=GENE_ORDER,
        ordered=True,
    )

    plot_df = plot_df.sort_values(
        "source_gene"
    )

    y = np.arange(
        len(plot_df)
    )

    net = plot_df[
        "net_rescue_transitions"
    ].to_numpy(float)

    fig, ax = plt.subplots(
        figsize=(8.5, 4.8)
    )

    ax.axvline(
        0,
        linewidth=1.0,
    )

    for i, value in enumerate(net):
        ax.plot(
            [0, value],
            [y[i], y[i]],
            linewidth=1.4,
        )

    ax.scatter(
        net,
        y,
        s=70,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(
        plot_df[
            "source_gene"
        ].astype(str)
    )

    ax.set_xlabel(
        "Net rescued threshold decisions across five seeds"
    )

    ax.set_title(
        "Gene-specific net mutation rescue"
    )

    ax.spines[
        "top"
    ].set_visible(
        False
    )

    ax.spines[
        "right"
    ].set_visible(
        False
    )

    fig.tight_layout()

    fig.savefig(
        svg_path,
        format="svg",
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    args = parse_args()

    root = args.project_root.resolve()

    pred_path = (
        root
        / "outputs/final/five_gene_biod2deep/final_multiseed"
        / "per_seed_predictions.csv"
    )

    context_path = (
        root
        / "data/processed/external/five_gene_clinvar"
        / "five_gene_biod2deep_final_input_table.csv"
    )

    for path in [
        pred_path,
        context_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    out_dir = (
        root
        / "outputs/final/five_gene_biod2deep/rescue_context"
    )

    svg_dir = (
        root
        / "svg"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    svg_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    pred = pd.read_csv(
        pred_path
    )

    context = pd.read_csv(
        context_path
    )

    required_pred = [
        "seed",
        "source_gene",
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
        "binary_label",
        "mutation_key",
        "generalization_membership",
        "d2deep_logit",
        "d2deep_probability",
        "d2deep_prediction",
        "biod2deep_logit",
        "biod2deep_probability",
        "biod2deep_prediction",
        "rescued",
        "harmed",
        *DYNAMIC_CONTEXT_FIELDS,
    ]

    require_columns(
        pred,
        required_pred,
        "per_seed_predictions",
    )

    require_columns(
        context,
        [
            "mutation_key",
            *STATIC_CONTEXT_FIELDS,
        ],
        "final_input_table",
    )

    seeds = sorted(
        pd.to_numeric(
            pred[
                "seed"
            ],
            errors="raise",
        )
        .astype(int)
        .unique()
        .tolist()
    )

    if seeds != EXPECTED_SEEDS:
        raise ValueError(
            f"Expected seeds {EXPECTED_SEEDS}, "
            f"got {seeds}"
        )

    if len(
        pred
    ) != (
        594
        * len(
            EXPECTED_SEEDS
        )
    ):
        raise ValueError(
            f"Expected {594 * len(EXPECTED_SEEDS)} "
            f"seed-mutation rows, got {len(pred)}"
        )

    counts = (
        pred.groupby(
            "seed"
        )[
            "mutation_key"
        ]
        .nunique()
    )

    if not (
        counts
        == 594
    ).all():
        raise ValueError(
            f"Per-seed mutation counts invalid:\n{counts}"
        )

    # -------------------------------------------------------------------------
    # Per-seed transition annotation
    # -------------------------------------------------------------------------

    pred = pred.copy()

    pred[
        "transition"
    ] = pred.apply(
        transition_label,
        axis=1,
    )

    truth_direction = (
        2
        * pd.to_numeric(
            pred[
                "binary_label"
            ],
            errors="raise",
        ).to_numpy(
            int
        )
        - 1
    )

    pred[
        "delta_logit"
    ] = (
        pd.to_numeric(
            pred[
                "biod2deep_logit"
            ],
            errors="raise",
        )
        - pd.to_numeric(
            pred[
                "d2deep_logit"
            ],
            errors="raise",
        )
    )

    pred[
        "directional_logit_correction"
    ] = (
        truth_direction
        * pred[
            "delta_logit"
        ].to_numpy(
            float
        )
    )

    pred[
        "directional_probability_correction"
    ] = (
        truth_direction
        * (
            pd.to_numeric(
                pred[
                    "biod2deep_probability"
                ],
                errors="raise",
            ).to_numpy(
                float
            )
            - pd.to_numeric(
                pred[
                    "d2deep_probability"
                ],
                errors="raise",
            ).to_numpy(
                float
            )
        )
    )

    pred[
        "d2deep_uncertain"
    ] = (
        pd.to_numeric(
            pred[
                "d2deep_probability"
            ],
            errors="raise",
        )
        .between(
            args.uncertain_low,
            args.uncertain_high,
            inclusive="both",
        )
        .astype(int)
    )

    pred[
        "d2deep_wrong"
    ] = (
        pd.to_numeric(
            pred[
                "d2deep_prediction"
            ],
            errors="raise",
        ).to_numpy(
            int
        )
        != pd.to_numeric(
            pred[
                "binary_label"
            ],
            errors="raise",
        ).to_numpy(
            int
        )
    ).astype(
        int
    )

    pred[
        "biod2deep_wrong"
    ] = (
        pd.to_numeric(
            pred[
                "biod2deep_prediction"
            ],
            errors="raise",
        ).to_numpy(
            int
        )
        != pd.to_numeric(
            pred[
                "binary_label"
            ],
            errors="raise",
        ).to_numpy(
            int
        )
    ).astype(
        int
    )

    per_seed_path = (
        out_dir
        / "per_seed_transitions.csv"
    )

    pred.to_csv(
        per_seed_path,
        index=False,
    )

    # -------------------------------------------------------------------------
    # Transition summaries
    # -------------------------------------------------------------------------

    overall_transition = summarize_group(
        pred,
        [
            "seed",
        ],
    )

    membership_transition = summarize_group(
        pred,
        [
            "seed",
            "generalization_membership",
        ],
    )

    gene_transition = summarize_group(
        pred,
        [
            "seed",
            "source_gene",
        ],
    )

    transition_summary = pd.concat(
        [
            overall_transition.assign(
                summary_level="overall"
            ),
            membership_transition.assign(
                summary_level="membership"
            ),
            gene_transition.assign(
                summary_level="gene"
            ),
        ],
        ignore_index=True,
        sort=False,
    )

    transition_summary_path = (
        out_dir
        / "per_seed_transition_summary.csv"
    )

    transition_summary.to_csv(
        transition_summary_path,
        index=False,
    )

    # -------------------------------------------------------------------------
    # Mutation-level aggregation across five seeds
    # -------------------------------------------------------------------------

    identity_cols = [
        "source_gene",
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
        "binary_label",
        "mutation_key",
        "generalization_membership",
    ]

    agg_spec = {
        "d2deep_probability_mean": (
            "d2deep_probability",
            "mean",
        ),
        "d2deep_probability_sd": (
            "d2deep_probability",
            "std",
        ),
        "biod2deep_probability_mean": (
            "biod2deep_probability",
            "mean",
        ),
        "biod2deep_probability_sd": (
            "biod2deep_probability",
            "std",
        ),
        "delta_probability_mean": (
            "delta_probability",
            "mean",
        ),
        "delta_probability_sd": (
            "delta_probability",
            "std",
        ),
        "delta_logit_mean": (
            "delta_logit",
            "mean",
        ),
        "directional_logit_correction_mean": (
            "directional_logit_correction",
            "mean",
        ),
        "directional_probability_correction_mean": (
            "directional_probability_correction",
            "mean",
        ),
        "improved_probability_seed_count": (
            "directional_probability_correction",
            lambda s: int(
                (
                    pd.to_numeric(
                        s,
                        errors="coerce",
                    )
                    > 0
                ).sum()
            ),
        ),
        "rescued_seed_count": (
            "rescued",
            "sum",
        ),
        "harmed_seed_count": (
            "harmed",
            "sum",
        ),
        "d2deep_wrong_seed_count": (
            "d2deep_wrong",
            "sum",
        ),
        "biod2deep_wrong_seed_count": (
            "biod2deep_wrong",
            "sum",
        ),
        "d2deep_uncertain_seed_count": (
            "d2deep_uncertain",
            "sum",
        ),
    }

    for field in DYNAMIC_CONTEXT_FIELDS:
        agg_spec[
            f"{field}_mean"
        ] = (
            field,
            "mean",
        )

        agg_spec[
            f"{field}_sd"
        ] = (
            field,
            "std",
        )

    mutation_summary = (
        pred.groupby(
            identity_cols,
            as_index=False,
            sort=False,
        )
        .agg(
            **agg_spec
        )
    )

    mutation_summary[
        "net_rescue_seed_count"
    ] = (
        mutation_summary[
            "rescued_seed_count"
        ]
        - mutation_summary[
            "harmed_seed_count"
        ]
    )

    mutation_summary[
        "rescue_role"
    ] = mutation_summary.apply(
        group_role,
        axis=1,
    )

    mutation_summary[
        "majority_d2deep_error"
    ] = (
        mutation_summary[
            "d2deep_wrong_seed_count"
        ]
        >= 3
    ).astype(
        int
    )

    mutation_summary[
        "majority_d2deep_uncertain"
    ] = (
        mutation_summary[
            "d2deep_uncertain_seed_count"
        ]
        >= 3
    ).astype(
        int
    )

    mutation_summary[
        "mutation_display"
    ] = mutation_summary.apply(
        mutation_display,
        axis=1,
    )

    # Static biological context is one row per mutation.
    context_keep = [
        "mutation_key",
        *STATIC_CONTEXT_FIELDS,
    ]

    context_unique = (
        context[
            context_keep
        ]
        .drop_duplicates(
            "mutation_key"
        )
    )

    mutation_summary = mutation_summary.merge(
        context_unique,
        on="mutation_key",
        how="left",
        validate="one_to_one",
    )

    mutation_summary_path = (
        out_dir
        / "mutation_level_summary.csv"
    )

    mutation_summary.to_csv(
        mutation_summary_path,
        index=False,
    )

    # -------------------------------------------------------------------------
    # Group rescue summary across all five seed decisions
    # -------------------------------------------------------------------------

    group_rows = []

    group_definitions = [
        (
            "overall",
            [],
        ),
        (
            "generalization_membership",
            [
                "generalization_membership"
            ],
        ),
        (
            "gene",
            [
                "source_gene"
            ],
        ),
        (
            "gene_x_membership",
            [
                "source_gene",
                "generalization_membership",
            ],
        ),
    ]

    for level, cols in group_definitions:
        if not cols:
            groups = [
                (
                    "ALL",
                    pred,
                )
            ]
        else:
            groups = pred.groupby(
                cols,
                dropna=False,
                sort=False,
            )

        for keys, sub in groups:
            row = {
                "summary_level": level,
                "n_seed_rows": int(
                    len(sub)
                ),
                "n_unique_mutations": int(
                    sub[
                        "mutation_key"
                    ].nunique()
                ),
                "rescued_transitions": int(
                    sub[
                        "rescued"
                    ].sum()
                ),
                "harmed_transitions": int(
                    sub[
                        "harmed"
                    ].sum()
                ),
                "net_rescue_transitions": int(
                    sub[
                        "rescued"
                    ].sum()
                    - sub[
                        "harmed"
                    ].sum()
                ),
                "fn_to_tp": int(
                    (
                        sub[
                            "transition"
                        ]
                        == "FN_to_TP"
                    ).sum()
                ),
                "fp_to_tn": int(
                    (
                        sub[
                            "transition"
                        ]
                        == "FP_to_TN"
                    ).sum()
                ),
                "tp_to_fn": int(
                    (
                        sub[
                            "transition"
                        ]
                        == "TP_to_FN"
                    ).sum()
                ),
                "tn_to_fp": int(
                    (
                        sub[
                            "transition"
                        ]
                        == "TN_to_FP"
                    ).sum()
                ),
                "mean_directional_logit_correction": float(
                    sub[
                        "directional_logit_correction"
                    ].mean()
                ),
            }

            if not cols:
                row[
                    "group"
                ] = "ALL"
            else:
                if not isinstance(
                    keys,
                    tuple,
                ):
                    keys = (
                        keys,
                    )

                for col, value in zip(
                    cols,
                    keys,
                ):
                    row[
                        col
                    ] = value

            group_rows.append(
                row
            )

    group_summary = pd.DataFrame(
        group_rows
    )

    group_summary_path = (
        out_dir
        / "group_rescue_summary.csv"
    )

    group_summary.to_csv(
        group_summary_path,
        index=False,
    )

    # -------------------------------------------------------------------------
    # Mechanism-level comparison
    # -------------------------------------------------------------------------

    numeric_mechanism_fields = [
        "gemme_variant_score",
        "gemme_mean",
        "burial_weight",
        "plddt",
        "gemme_segment_mean",
        "plddt_segment_mean",
        "r_phys_mean",
        "r_evo_mean",
        "r_struct_mean",
        "delta_core_mean",
        "delta_semantic_mean",
        "gate_evolution_semantics_mean",
        "gate_regional_context_mean",
        "expert_evolution_semantics_mean",
        "expert_regional_context_mean",
        "directional_logit_correction_mean",
        "directional_probability_correction_mean",
    ]

    mechanism_rows = []

    for role, sub in mutation_summary.groupby(
        "rescue_role",
        sort=False,
    ):
        row = {
            "rescue_role": role,
            "n_mutations": int(
                len(sub)
            ),
        }

        for field in numeric_mechanism_fields:
            if field not in sub.columns:
                continue

            x = pd.to_numeric(
                sub[
                    field
                ],
                errors="coerce",
            )

            row[
                f"{field}_mean"
            ] = float(
                x.mean()
            )

            row[
                f"{field}_median"
            ] = float(
                x.median()
            )

        mechanism_rows.append(
            row
        )

    mechanism_summary = pd.DataFrame(
        mechanism_rows
    )

    mechanism_path = (
        out_dir
        / "mechanism_group_summary.csv"
    )

    mechanism_summary.to_csv(
        mechanism_path,
        index=False,
    )

    # -------------------------------------------------------------------------
    # Hard samples
    # -------------------------------------------------------------------------

    hard = mutation_summary[
        (
            mutation_summary[
                "majority_d2deep_error"
            ]
            == 1
        )
        | (
            mutation_summary[
                "majority_d2deep_uncertain"
            ]
            == 1
        )
    ].copy()

    hard = hard.sort_values(
        [
            "rescued_seed_count",
            "directional_logit_correction_mean",
        ],
        ascending=[
            False,
            False,
        ],
    )

    hard_path = (
        out_dir
        / "hard_sample_summary.csv"
    )

    hard.to_csv(
        hard_path,
        index=False,
    )

    # -------------------------------------------------------------------------
    # Top rescue candidates
    # -------------------------------------------------------------------------

    candidate_sort = [
        "rescued_seed_count",
        "improved_probability_seed_count",
        "directional_logit_correction_mean",
    ]

    top_all = (
        mutation_summary[
            mutation_summary[
                "rescued_seed_count"
            ]
            > 0
        ]
        .sort_values(
            candidate_sort,
            ascending=[
                False,
                False,
                False,
            ],
        )
        .copy()
    )

    top_unseen = top_all[
        top_all[
            "generalization_membership"
        ]
        == "seen_protein_unseen_mutation"
    ].copy()

    top_tp53 = top_all[
        top_all[
            "source_gene"
        ]
        == "TP53"
    ].copy()

    top_all_path = (
        out_dir
        / "top_rescued_all.csv"
    )

    top_unseen_path = (
        out_dir
        / "top_rescued_unseen.csv"
    )

    top_tp53_path = (
        out_dir
        / "top_rescued_tp53.csv"
    )

    top_all.to_csv(
        top_all_path,
        index=False,
    )

    top_unseen.to_csv(
        top_unseen_path,
        index=False,
    )

    top_tp53.to_csv(
        top_tp53_path,
        index=False,
    )

    # -------------------------------------------------------------------------
    # Figures — SVG only
    # -------------------------------------------------------------------------

    dumbbell_path = (
        svg_dir
        / "stage40e_top_rescued_probability_dumbbell.svg"
    )

    heatmap_path = (
        svg_dir
        / "stage40e_rescued_context_heatmap.svg"
    )

    gene_svg_path = (
        svg_dir
        / "stage40e_gene_net_rescue.svg"
    )

    create_probability_dumbbell(
        top_all.head(
            args.top_k
        ),
        dumbbell_path,
    )

    create_context_heatmap(
        top_all.head(
            args.top_k
        ),
        heatmap_path,
    )

    gene_rows = group_summary[
        group_summary[
            "summary_level"
        ]
        == "gene"
    ].copy()

    create_gene_net_rescue(
        gene_rows,
        gene_svg_path,
    )

    # -------------------------------------------------------------------------
    # Console summary
    # -------------------------------------------------------------------------

    role_counts = (
        mutation_summary[
            "rescue_role"
        ]
        .value_counts()
        .rename_axis(
            "rescue_role"
        )
        .reset_index(
            name="n"
        )
    )

    seed_transition_counts = (
        pred.groupby(
            [
                "seed",
                "transition",
            ]
        )
        .size()
        .unstack(
            fill_value=0
        )
        .reset_index()
    )

    print()
    print("=" * 170)
    print(
        "STAGE 40E — MUTATION RESCUE & CONTEXT MECHANISM ANALYSIS"
    )
    print("=" * 170)

    print()
    print(
        "RESCUE ROLE COUNTS"
    )
    print(
        "-" * 170
    )
    print(
        role_counts.to_string(
            index=False
        )
    )

    print()
    print(
        "PER-SEED DECISION TRANSITIONS"
    )
    print(
        "-" * 170
    )
    print(
        seed_transition_counts.to_string(
            index=False
        )
    )

    print()
    print(
        "GENE-LEVEL NET RESCUE"
    )
    print(
        "-" * 170
    )
    print(
        gene_rows[
            [
                c
                for c in [
                    "source_gene",
                    "n_unique_mutations",
                    "rescued_transitions",
                    "harmed_transitions",
                    "net_rescue_transitions",
                    "fn_to_tp",
                    "fp_to_tn",
                    "tp_to_fn",
                    "tn_to_fp",
                ]
                if c in gene_rows.columns
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print(
        "GENERALIZATION-SUBGROUP NET RESCUE"
    )
    print(
        "-" * 170
    )

    membership_rows = group_summary[
        group_summary[
            "summary_level"
        ]
        == "generalization_membership"
    ]

    print(
        membership_rows[
            [
                c
                for c in [
                    "generalization_membership",
                    "n_unique_mutations",
                    "rescued_transitions",
                    "harmed_transitions",
                    "net_rescue_transitions",
                    "fn_to_tp",
                    "fp_to_tn",
                    "tp_to_fn",
                    "tn_to_fp",
                ]
                if c in membership_rows.columns
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print(
        "TOP RESCUED MUTATIONS"
    )
    print(
        "-" * 170
    )

    display_cols = [
        c
        for c in [
            "mutation_display",
            "generalization_membership",
            "binary_label",
            "rescued_seed_count",
            "harmed_seed_count",
            "d2deep_wrong_seed_count",
            "d2deep_probability_mean",
            "biod2deep_probability_mean",
            "directional_logit_correction_mean",
            "gate_evolution_semantics_mean",
            "gate_regional_context_mean",
            "variant_class",
            "residue_class",
        ]
        if c in top_all.columns
    ]

    print(
        top_all[
            display_cols
        ]
        .head(
            args.top_k
        )
        .to_string(
            index=False
        )
    )

    summary = {
        "experiment": (
            "Stage 40E - Mutation Rescue & Context Mechanism Analysis"
        ),
        "n_mutations": int(
            mutation_summary[
                "mutation_key"
            ].nunique()
        ),
        "n_seeds": int(
            pred[
                "seed"
            ].nunique()
        ),
        "uncertainty_window": [
            float(
                args.uncertain_low
            ),
            float(
                args.uncertain_high
            ),
        ],
        "rescue_role_counts": (
            role_counts.to_dict(
                orient="records"
            )
        ),
        "outputs": {
            "per_seed_transitions": str(
                per_seed_path
            ),
            "per_seed_transition_summary": str(
                transition_summary_path
            ),
            "mutation_level_summary": str(
                mutation_summary_path
            ),
            "group_rescue_summary": str(
                group_summary_path
            ),
            "mechanism_group_summary": str(
                mechanism_path
            ),
            "top_rescued_all": str(
                top_all_path
            ),
            "top_rescued_unseen": str(
                top_unseen_path
            ),
            "top_rescued_tp53": str(
                top_tp53_path
            ),
            "hard_sample_summary": str(
                hard_path
            ),
            "top_rescued_probability_svg": str(
                dumbbell_path
            ),
            "rescued_context_heatmap_svg": str(
                heatmap_path
            ),
            "gene_net_rescue_svg": str(
                gene_svg_path
            ),
        },
    }

    summary_path = (
        out_dir
        / "stage40e_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print(
        "SAVED FILES"
    )
    print(
        "-" * 170
    )

    for path in [
        per_seed_path,
        transition_summary_path,
        mutation_summary_path,
        group_summary_path,
        mechanism_path,
        top_all_path,
        top_unseen_path,
        top_tp53_path,
        hard_path,
        summary_path,
        dumbbell_path,
        heatmap_path,
        gene_svg_path,
    ]:
        print(
            path
        )

    print("=" * 170)


if __name__ == "__main__":
    main()
