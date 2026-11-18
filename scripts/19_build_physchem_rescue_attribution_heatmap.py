#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 19 - PhysChem rescue-case attribution heatmap

Scientific question
-------------------
Which explicit physicochemical changes help D2Deep + PhysChem correct
deleterious mutations that Original D2Deep misclassifies?

Default analysis:
    protocol = mutation_grouped
    split_seed = 42
    model_seed = 42
    select top 6 rescued deleterious mutations:

        true label = 1
        Original D2Deep prediction = 0   (FN)
        D2Deep + PhysChem prediction = 1 (TP)

For every selected mutation, this script shows two aligned rows:

    Input       : standardized 15D PhysChem vector
    Attribution : Integrated Gradients attribution of each PhysChem
                  dimension to the deleterious-class logit

The 15D vector is:
    WT  5D
    MUT 5D
    Δ = MUT - WT 5D

Integrated Gradients baseline
-----------------------------
A zero vector in standardized PhysChem space, i.e. the training-set mean
physicochemical context after StandardScaler.

Positive attribution:
    pushes the model toward deleterious prediction

Negative attribution:
    pushes the model toward benign prediction

Outputs
-------
outputs/interpretability/physchem_rescue/
    mutation_grouped_split42_model42/
        selected_rescued_cases.csv
        physchem_input_zscores.csv
        physchem_integrated_gradients.csv
        figure_physchem_rescue_attribution.png
        figure_physchem_rescue_attribution.pdf
        figure_physchem_rescue_attribution.svg
        metadata.json

Important
---------
This analysis uses the frozen Step 17B model and does NOT retrain anything.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable


# ---------------------------------------------------------------------
# Model constants: MUST match Step 17B exactly
# ---------------------------------------------------------------------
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

# Step 17B stores columns interleaved by property:
# WT_property, MUT_property, DELTA_property.
# For biological visualization, reorder them as:
# WT five properties | MUT five properties | DELTA five properties.
PLOT_COLUMNS = (
    [f"WT_{p}" for p in PROPERTIES]
    + [f"MUT_{p}" for p in PROPERTIES]
    + [f"DELTA_{p}" for p in PROPERTIES]
)

DISPLAY_FEATURES = [
    "Steric", "Polar.", "Volume", "Hydroph.", "pI",
    "Steric", "Polar.", "Volume", "Hydroph.", "pI",
    "ΔSteric", "ΔPolar.", "ΔVolume", "ΔHydroph.", "ΔpI",
]


class D2DeepPhysChemGated(nn.Module):
    """
    Exact Step 17B architecture.
    """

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

    def forward(self, x_d2deep, x_phys):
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
        delta = self.delta_fc(h_phys)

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

        return self.output_fc(h)


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def robust_torch_load(path, device):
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


def load_step17b_model(checkpoint_path, device):
    checkpoint = robust_torch_load(
        checkpoint_path,
        device,
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state = checkpoint[
            "model_state_dict"
        ]
    else:
        state = checkpoint

    # Safety for DataParallel checkpoints.
    if any(
        k.startswith("module.")
        for k in state.keys()
    ):
        state = {
            k.replace("module.", "", 1): v
            for k, v in state.items()
        }

    model = D2DeepPhysChemGated().to(device)
    model.load_state_dict(
        state,
        strict=True,
    )
    model.eval()

    return model


def load_scaler_json(path):
    info = json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )

    columns = info.get(
        "columns",
        PHYS_COLUMNS,
    )

    mean = np.asarray(
        info["mean"],
        dtype=np.float64,
    )

    scale = np.asarray(
        info["scale"],
        dtype=np.float64,
    )

    if len(columns) != 15:
        raise ValueError(
            f"Expected 15 scaler columns, got {len(columns)}"
        )

    if len(mean) != 15 or len(scale) != 15:
        raise ValueError(
            "Scaler mean/scale must each contain 15 values."
        )

    return columns, mean, scale


def standardize_physchem(
    pool,
    scaler_columns,
    mean,
    scale,
):
    raw = (
        pool[scaler_columns]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .to_numpy(
            dtype=np.float64
        )
    )

    if not np.isfinite(raw).all():
        raise ValueError(
            "PhysChem table contains NaN/Inf."
        )

    safe_scale = scale.copy()
    safe_scale[
        np.abs(safe_scale) < 1e-12
    ] = 1.0

    z = (
        (raw - mean)
        / safe_scale
    ).astype(
        np.float32
    )

    return z


def reorder_features(
    matrix,
    source_columns,
):
    source_index = {
        c: i
        for i, c in enumerate(
            source_columns
        )
    }

    missing = [
        c
        for c in PLOT_COLUMNS
        if c not in source_index
    ]

    if missing:
        raise ValueError(
            f"Missing PhysChem columns for plot: {missing}"
        )

    order = [
        source_index[c]
        for c in PLOT_COLUMNS
    ]

    return matrix[:, order]


def mutation_name(row):
    aa0 = str(
        row.get(
            "AA_orig",
            "?",
        )
    )

    pos = row.get(
        "position",
        "?",
    )

    aa1 = str(
        row.get(
            "AA_targ",
            "?",
        )
    )

    try:
        pos = int(float(pos))
    except Exception:
        pass

    mut = f"{aa0}{pos}{aa1}"

    protein = row.get(
        "uniprot",
        "",
    )

    if (
        pd.notna(protein)
        and str(protein).strip()
    ):
        return (
            f"{str(protein).strip()} "
            f"{mut}"
        )

    return mut


# ---------------------------------------------------------------------
# Integrated Gradients
# ---------------------------------------------------------------------
def integrated_gradients_physchem(
    model,
    x_d2deep,
    x_phys,
    steps=128,
):
    """
    Integrated Gradients for PhysChem input only.

    Baseline:
        zero vector in standardized PhysChem space.

    Target:
        positive/deleterious logit.

    Returns:
        15D attribution vector.
    """
    if steps < 2:
        raise ValueError(
            "Integrated Gradients steps must be >= 2."
        )

    model.eval()

    x_d2deep = x_d2deep.detach()
    x_phys = x_phys.detach()

    baseline = torch.zeros_like(
        x_phys
    )

    alphas = torch.linspace(
        0.0,
        1.0,
        steps,
        device=x_phys.device,
        dtype=x_phys.dtype,
    )

    gradients = []

    for alpha in alphas:
        interp = (
            baseline
            + alpha
            * (x_phys - baseline)
        ).detach()

        interp.requires_grad_(
            True
        )

        model.zero_grad(
            set_to_none=True
        )

        logit = model(
            x_d2deep,
            interp,
        )

        grad = torch.autograd.grad(
            outputs=logit.sum(),
            inputs=interp,
            retain_graph=False,
            create_graph=False,
        )[0]

        gradients.append(
            grad.detach()
        )

    gradients = torch.stack(
        gradients,
        dim=0,
    )

    # Trapezoidal integration.
    avg_grad = (
        (
            gradients[:-1]
            + gradients[1:]
        )
        / 2.0
    ).mean(
        dim=0
    )

    attribution = (
        (x_phys - baseline)
        * avg_grad
    )

    return attribution


# ---------------------------------------------------------------------
# Case selection
# ---------------------------------------------------------------------
def select_rescued_cases(
    original_pred,
    physchem_pred,
    n_cases,
):
    required = {
        "training_row_index",
        "d2deep_row_id",
        "label",
        "probability",
        "prediction",
    }

    for name, df in [
        ("Original", original_pred),
        ("PhysChem", physchem_pred),
    ]:
        missing = required - set(
            df.columns
        )
        if missing:
            raise ValueError(
                f"{name} predictions missing columns: {sorted(missing)}"
            )

    orig = original_pred.copy()
    phys = physchem_pred.copy()

    orig = orig.rename(
        columns={
            "probability": "original_probability",
            "prediction": "original_prediction",
        }
    )

    phys = phys.rename(
        columns={
            "probability": "physchem_probability",
            "prediction": "physchem_prediction",
        }
    )

    keep_phys = [
        "training_row_index",
        "d2deep_row_id",
        "label",
        "physchem_probability",
        "physchem_prediction",
    ]

    merged = orig.merge(
        phys[keep_phys],
        on=[
            "training_row_index",
            "d2deep_row_id",
            "label",
        ],
        how="inner",
        validate="one_to_one",
    )

    rescued = merged[
        (merged["label"] == 1)
        & (merged["original_prediction"] == 0)
        & (merged["physchem_prediction"] == 1)
    ].copy()

    rescued[
        "probability_gain"
    ] = (
        rescued[
            "physchem_probability"
        ]
        - rescued[
            "original_probability"
        ]
    )

    rescued[
        "distance_across_threshold"
    ] = (
        (
            0.5
            - rescued[
                "original_probability"
            ]
        )
        + (
            rescued[
                "physchem_probability"
            ]
            - 0.5
        )
    )

    rescued = rescued.sort_values(
        by=[
            "probability_gain",
            "physchem_probability",
        ],
        ascending=[
            False,
            False,
        ],
    )

    if len(rescued) == 0:
        raise ValueError(
            "No rescued deleterious mutations were found."
        )

    return rescued.head(
        min(
            n_cases,
            len(rescued),
        )
    ).reset_index(
        drop=True
    ), len(rescued)


# ---------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------
def robust_symmetric_limit(
    values,
    percentile=98.0,
    floor=1e-6,
):
    values = np.asarray(
        values,
        dtype=float,
    )

    finite = np.abs(
        values[
            np.isfinite(values)
        ]
    )

    if len(finite) == 0:
        return 1.0

    lim = float(
        np.percentile(
            finite,
            percentile,
        )
    )

    return max(
        lim,
        floor,
    )


def build_paired_heatmap(
    input_z,
    attribution,
    case_labels,
    original_probs,
    physchem_probs,
    output_base,
):
    """
    Figure inspired by mutation-by-feature biological heatmaps:
    each mutation has two aligned rows:
        input
        attribution

    Different row types use different normalizations/colorbars.
    """
    n = len(case_labels)

    if input_z.shape != (
        n,
        15,
    ):
        raise ValueError(
            f"Expected input_z shape ({n},15), got {input_z.shape}"
        )

    if attribution.shape != (
        n,
        15,
    ):
        raise ValueError(
            f"Expected attribution shape ({n},15), got {attribution.shape}"
        )

    # Robust symmetric scales.
    input_lim = robust_symmetric_limit(
        input_z,
        percentile=98.0,
    )

    attr_lim = robust_symmetric_limit(
        attribution,
        percentile=98.0,
    )

    input_norm = TwoSlopeNorm(
        vmin=-input_lim,
        vcenter=0.0,
        vmax=input_lim,
    )

    attr_norm = TwoSlopeNorm(
        vmin=-attr_lim,
        vcenter=0.0,
        vmax=attr_lim,
    )

    input_cmap = plt.get_cmap(
        "coolwarm"
    )

    attr_cmap = plt.get_cmap(
        "RdBu_r"
    )

    # RGBA image lets Input and Attribution rows use separate normalizations.
    rgba = np.ones(
        (
            2 * n,
            15,
            4,
        ),
        dtype=float,
    )

    for i in range(n):
        rgba[
            2 * i,
            :,
            :,
        ] = input_cmap(
            input_norm(
                input_z[i]
            )
        )

        rgba[
            2 * i + 1,
            :,
            :,
        ] = attr_cmap(
            attr_norm(
                attribution[i]
            )
        )

    fig_height = max(
        5.8,
        1.0 * n + 3.0,
    )

    fig = plt.figure(
        figsize=(
            15.5,
            fig_height,
        )
    )

    gs = fig.add_gridspec(
        nrows=2,
        ncols=2,
        width_ratios=[
            12.0,
            2.7,
        ],
        height_ratios=[
            16.0,
            1.5,
        ],
        wspace=0.10,
        hspace=0.28,
    )

    ax = fig.add_subplot(
        gs[0, 0]
    )

    prob_ax = fig.add_subplot(
        gs[0, 1]
    )

    cbar_ax_1 = fig.add_subplot(
        gs[1, 0]
    )

    # Main paired heatmap.
    ax.imshow(
        rgba,
        aspect="auto",
        interpolation="nearest",
    )

    # Thin gridlines.
    for y in np.arange(
        -0.5,
        2 * n,
        1.0,
    ):
        ax.axhline(
            y,
            linewidth=0.45,
            alpha=0.35,
        )

    # Stronger separators between mutations.
    for y in np.arange(
        1.5,
        2 * n,
        2.0,
    ):
        ax.axhline(
            y,
            linewidth=1.2,
            alpha=0.75,
        )

    # WT / MUT / DELTA group separators.
    ax.axvline(
        4.5,
        linewidth=1.4,
        alpha=0.75,
    )

    ax.axvline(
        9.5,
        linewidth=1.4,
        alpha=0.75,
    )

    ax.set_xticks(
        np.arange(15)
    )

    ax.set_xticklabels(
        DISPLAY_FEATURES,
        rotation=90,
        fontsize=9,
    )

    # Top labels for the 3 biological feature groups.
    top = ax.secondary_xaxis(
        "top"
    )

    top.set_xticks(
        [
            2,
            7,
            12,
        ]
    )

    top.set_xticklabels(
        [
            "WT residue",
            "MUT residue",
            "Δ = MUT − WT",
        ],
        fontsize=11,
    )

    top.tick_params(
        length=0,
        pad=8,
    )

    y_ticks = np.arange(
        2 * n
    )

    y_labels = []

    for name in case_labels:
        y_labels.extend(
            [
                f"{name}   Input",
                "Attribution",
            ]
        )

    ax.set_yticks(
        y_ticks
    )

    ax.set_yticklabels(
        y_labels,
        fontsize=9.5,
    )

    ax.set_xlabel(
        "Physicochemical dimensions",
        fontsize=11,
    )

    ax.set_title(
        "Physicochemical perturbation and model attribution",
        loc="left",
        fontsize=13,
        pad=14,
    )

    # Probability-shift panel.
    prob_ax.set_xlim(
        0.0,
        1.0,
    )

    prob_ax.set_ylim(
        -0.5,
        n - 0.5,
    )

    prob_ax.axvline(
        0.5,
        linestyle="--",
        linewidth=1.0,
        alpha=0.65,
    )

    y_case = np.arange(
        n
    )

    for i in range(n):
        prob_ax.plot(
            [
                original_probs[i],
                physchem_probs[i],
            ],
            [
                i,
                i,
            ],
            linewidth=1.3,
            alpha=0.8,
        )

        prob_ax.scatter(
            original_probs[i],
            i,
            s=32,
            marker="o",
            zorder=3,
            label=(
                "Original"
                if i == 0
                else None
            ),
        )

        prob_ax.scatter(
            physchem_probs[i],
            i,
            s=38,
            marker="s",
            zorder=3,
            label=(
                "+PhysChem"
                if i == 0
                else None
            ),
        )

        prob_ax.text(
            1.02,
            i,
            (
                f"{original_probs[i]:.2f}"
                f"→"
                f"{physchem_probs[i]:.2f}"
            ),
            va="center",
            fontsize=9,
            transform=prob_ax.get_yaxis_transform(
                which="grid"
            ),
        )

    prob_ax.set_yticks(
        y_case
    )

    prob_ax.set_yticklabels(
        case_labels,
        fontsize=8.5,
    )

    prob_ax.invert_yaxis()

    prob_ax.set_xlabel(
        "Predicted deleterious probability",
        fontsize=10,
    )

    prob_ax.set_title(
        "Original FN → PhysChem TP",
        fontsize=11,
        pad=14,
    )

    prob_ax.legend(
        frameon=False,
        fontsize=8.5,
        loc="lower right",
    )

    # Two horizontal colorbars in the bottom area.
    cbar_ax_1.axis(
        "off"
    )

    pos = cbar_ax_1.get_position()

    cb1_ax = fig.add_axes(
        [
            pos.x0,
            pos.y0 + 0.020,
            pos.width * 0.43,
            0.018,
        ]
    )

    cb2_ax = fig.add_axes(
        [
            pos.x0 + pos.width * 0.54,
            pos.y0 + 0.020,
            pos.width * 0.43,
            0.018,
        ]
    )

    sm1 = ScalarMappable(
        norm=input_norm,
        cmap=input_cmap,
    )

    sm2 = ScalarMappable(
        norm=attr_norm,
        cmap=attr_cmap,
    )

    cb1 = fig.colorbar(
        sm1,
        cax=cb1_ax,
        orientation="horizontal",
    )

    cb1.set_label(
        "Standardized PhysChem input (z-score)",
        fontsize=9.5,
    )

    cb1.ax.tick_params(
        labelsize=8,
    )

    cb2 = fig.colorbar(
        sm2,
        cax=cb2_ax,
        orientation="horizontal",
    )

    cb2.set_label(
        "Integrated Gradients attribution to deleterious logit",
        fontsize=9.5,
    )

    cb2.ax.tick_params(
        labelsize=8,
    )

    fig.suptitle(
        "PhysChem rescues deleterious mutations missed by Original D2Deep",
        fontsize=15,
        y=0.995,
    )

    output_base = Path(
        output_base
    )

    fig.savefig(
        output_base.with_suffix(
            ".png"
        ),
        dpi=400,
        bbox_inches="tight",
    )

    fig.savefig(
        output_base.with_suffix(
            ".pdf"
        ),
        bbox_inches="tight",
    )

    fig.savefig(
        output_base.with_suffix(
            ".svg"
        ),
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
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
        default="mutation_grouped",
    )

    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--model-seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--n-cases",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--ig-steps",
        type=int,
        default=128,
    )

    args = parser.parse_args()

    root = args.project_root.resolve()

    tag = (
        f"{args.protocol}"
        f"_split{args.split_seed}"
        f"_model{args.model_seed}"
    )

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

    original_dir = (
        root
        / "outputs/training_v2/original_d2deep"
        / tag
    )

    physchem_dir = (
        root
        / "outputs/training_v2/physchem_gated"
        / tag
    )

    original_pred_path = (
        original_dir
        / "validation_predictions.csv"
    )

    physchem_pred_path = (
        physchem_dir
        / "validation_predictions.csv"
    )

    scaler_path = (
        physchem_dir
        / "physicochemical_scaler.json"
    )

    checkpoint_path = (
        physchem_dir
        / "best_model.pt"
    )

    required_paths = [
        d2deep_path,
        pool_path,
        original_pred_path,
        physchem_pred_path,
        scaler_path,
        checkpoint_path,
    ]

    for p in required_paths:
        if not p.exists():
            raise FileNotFoundError(
                p
            )

    output_dir = (
        root
        / "outputs/interpretability/physchem_rescue"
        / tag
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------
    d2d = np.load(
        d2deep_path
    )

    X_d2deep = d2d[
        "X"
    ].astype(
        np.float32
    )

    d2deep_row_ids = d2d[
        "row_ids"
    ].astype(
        np.int64
    )

    pool = pd.read_csv(
        pool_path
    ).reset_index(
        drop=True
    )

    if len(pool) != len(
        X_d2deep
    ):
        raise ValueError(
            "Pool/D2Deep row count mismatch."
        )

    pool_ids = pd.to_numeric(
        pool["d2deep_row_id"],
        errors="raise",
    ).to_numpy(
        dtype=np.int64
    )

    if not np.array_equal(
        pool_ids,
        d2deep_row_ids,
    ):
        raise AssertionError(
            "d2deep_row_id alignment mismatch."
        )

    original_pred = pd.read_csv(
        original_pred_path
    )

    physchem_pred = pd.read_csv(
        physchem_pred_path
    )

    selected, total_rescued = (
        select_rescued_cases(
            original_pred,
            physchem_pred,
            args.n_cases,
        )
    )

    # ------------------------------------------------------------
    # PhysChem standardization
    # ------------------------------------------------------------
    (
        scaler_columns,
        scaler_mean,
        scaler_scale,
    ) = load_scaler_json(
        scaler_path
    )

    X_phys_z = standardize_physchem(
        pool,
        scaler_columns,
        scaler_mean,
        scaler_scale,
    )

    # ------------------------------------------------------------
    # Model + IG
    # ------------------------------------------------------------
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = load_step17b_model(
        checkpoint_path,
        device,
    )

    selected_indices = (
        selected[
            "training_row_index"
        ]
        .astype(int)
        .to_numpy()
    )

    selected_input = (
        X_phys_z[
            selected_indices
        ]
    )

    attributions = []

    for idx in selected_indices:
        xd = torch.from_numpy(
            X_d2deep[
                idx:idx + 1
            ]
        ).to(
            device
        )

        xp = torch.from_numpy(
            X_phys_z[
                idx:idx + 1
            ]
        ).to(
            device
        )

        ig = (
            integrated_gradients_physchem(
                model,
                xd,
                xp,
                steps=args.ig_steps,
            )
            .detach()
            .cpu()
            .numpy()[0]
        )

        attributions.append(
            ig
        )

    attributions = np.asarray(
        attributions,
        dtype=np.float32,
    )

    # Reorder to WT | MUT | DELTA for plotting.
    input_plot = reorder_features(
        selected_input,
        scaler_columns,
    )

    attr_plot = reorder_features(
        attributions,
        scaler_columns,
    )

    # ------------------------------------------------------------
    # Human-readable case metadata
    # ------------------------------------------------------------
    case_labels = []

    for idx in selected_indices:
        case_labels.append(
            mutation_name(
                pool.iloc[
                    idx
                ]
            )
        )

    selected[
        "mutation_name"
    ] = case_labels

    selected_out = selected[
        [
            "training_row_index",
            "d2deep_row_id",
            "mutation_name",
            "label",
            "original_probability",
            "original_prediction",
            "physchem_probability",
            "physchem_prediction",
            "probability_gain",
        ]
    ].copy()

    selected_out.to_csv(
        output_dir
        / "selected_rescued_cases.csv",
        index=False,
    )

    pd.DataFrame(
        input_plot,
        index=case_labels,
        columns=PLOT_COLUMNS,
    ).to_csv(
        output_dir
        / "physchem_input_zscores.csv"
    )

    pd.DataFrame(
        attr_plot,
        index=case_labels,
        columns=PLOT_COLUMNS,
    ).to_csv(
        output_dir
        / "physchem_integrated_gradients.csv"
    )

    # ------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------
    figure_base = (
        output_dir
        / "figure_physchem_rescue_attribution"
    )

    build_paired_heatmap(
        input_z=input_plot,
        attribution=attr_plot,
        case_labels=case_labels,
        original_probs=selected[
            "original_probability"
        ].to_numpy(
            dtype=float
        ),
        physchem_probs=selected[
            "physchem_probability"
        ].to_numpy(
            dtype=float
        ),
        output_base=figure_base,
    )

    metadata = {
        "protocol": args.protocol,
        "split_seed": args.split_seed,
        "model_seed": args.model_seed,
        "selection": (
            "true deleterious mutations "
            "misclassified by Original D2Deep "
            "and correctly classified by D2Deep + PhysChem"
        ),
        "total_rescued_deleterious_in_validation": int(
            total_rescued
        ),
        "shown_cases": int(
            len(selected)
        ),
        "case_ranking": (
            "descending physchem_probability "
            "- original_probability"
        ),
        "integrated_gradients_steps": int(
            args.ig_steps
        ),
        "integrated_gradients_baseline": (
            "zero vector in standardized PhysChem space "
            "(training-set mean)"
        ),
        "integrated_gradients_target": (
            "deleterious-class logit"
        ),
        "physchem_vector": {
            "WT": 5,
            "MUT": 5,
            "DELTA_MUT_minus_WT": 5,
            "total": 15,
        },
        "plot_column_order": PLOT_COLUMNS,
    }

    (
        output_dir
        / "metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("=" * 96)
    print(
        "STEP 19 - PHYSCHEM RESCUE ATTRIBUTION HEATMAP"
    )
    print("=" * 96)

    print(
        f"Protocol:                      "
        f"{args.protocol}"
    )

    print(
        f"Split / model seed:            "
        f"{args.split_seed} / {args.model_seed}"
    )

    print(
        f"Device:                        "
        f"{device}"
    )

    print(
        f"Total rescued deleterious:     "
        f"{total_rescued}"
    )

    print(
        f"Cases shown:                   "
        f"{len(selected)}"
    )

    print(
        f"Integrated Gradients steps:    "
        f"{args.ig_steps}"
    )

    print()

    print(
        selected_out[
            [
                "mutation_name",
                "original_probability",
                "physchem_probability",
                "probability_gain",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print("[OUTPUT]")

    for name in [
        "selected_rescued_cases.csv",
        "physchem_input_zscores.csv",
        "physchem_integrated_gradients.csv",
        "figure_physchem_rescue_attribution.png",
        "figure_physchem_rescue_attribution.pdf",
        "figure_physchem_rescue_attribution.svg",
        "metadata.json",
    ]:
        print(
            output_dir / name
        )


if __name__ == "__main__":
    main()
