#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 20 - Summarize attribution patterns across all rescued deleterious mutations

Goal
----
Move from the case-study heatmap (Step 19) to cohort-level regularities:
among ALL rescued deleterious mutations in the validation split,
which physicochemical dimensions contribute most often and most strongly?

Default definition of rescued deleterious mutation
--------------------------------------------------
true label = 1
Original D2Deep prediction = 0  (FN)
D2Deep + PhysChem prediction = 1 (TP)

Default protocol
----------------
mutation_grouped, split_seed=42, model_seed=42

Outputs
-------
outputs/interpretability/physchem_rescue_summary/
    mutation_grouped_split42_model42/
        rescued_cases_all.csv
        rescued_cases_physchem_zscores.csv
        rescued_cases_integrated_gradients.csv
        feature_summary.csv
        group_summary.csv
        topk_frequency.csv
        figure_physchem_rescue_summary.png
        figure_physchem_rescue_summary.pdf
        figure_physchem_rescue_summary.svg
        metadata.json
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
    PHYS_COLUMNS.extend([f"WT_{p}", f"MUT_{p}", f"DELTA_{p}"])

# plotting order: WT 5D | MUT 5D | DELTA 5D
PLOT_COLUMNS = (
    [f"WT_{p}" for p in PROPERTIES]
    + [f"MUT_{p}" for p in PROPERTIES]
    + [f"DELTA_{p}" for p in PROPERTIES]
)

DISPLAY_FEATURES = [
    "WT Steric", "WT Polar.", "WT Volume", "WT Hydroph.", "WT pI",
    "MUT Steric", "MUT Polar.", "MUT Volume", "MUT Hydroph.", "MUT pI",
    "ΔSteric", "ΔPolar.", "ΔVolume", "ΔHydroph.", "ΔpI",
]


class D2DeepPhysChemGated(nn.Module):
    def __init__(self):
        super().__init__()
        self.d2deep_fc = nn.Linear(D2DEEP_DIM, D2DEEP_HIDDEN)
        self.d2deep_bn = nn.BatchNorm1d(D2DEEP_HIDDEN)

        self.phys_fc = nn.Linear(len(PHYS_COLUMNS), PHYS_HIDDEN)
        self.phys_bn = nn.BatchNorm1d(PHYS_HIDDEN)

        self.gate_fc = nn.Linear(PHYS_HIDDEN, D2DEEP_HIDDEN)
        self.delta_fc = nn.Linear(PHYS_HIDDEN, D2DEEP_HIDDEN)

        self.alpha_phys = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

        self.classifier_fc = nn.Linear(D2DEEP_HIDDEN, CLASSIFIER_HIDDEN)
        self.classifier_bn = nn.BatchNorm1d(CLASSIFIER_HIDDEN)

        self.output_fc = nn.Linear(CLASSIFIER_HIDDEN, 1)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x_d2deep, x_phys):
        h_epi = self.relu(self.dropout(self.d2deep_bn(self.d2deep_fc(x_d2deep))))

        h_phys = self.dropout(self.relu(self.phys_bn(self.phys_fc(x_phys))))
        gate = torch.sigmoid(self.gate_fc(h_phys))
        delta = self.delta_fc(h_phys)

        h_fused = h_epi + self.alpha_phys * gate * delta
        h = self.dropout(self.relu(self.classifier_bn(self.classifier_fc(h_fused))))
        return self.output_fc(h)


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def robust_torch_load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_model(checkpoint_path, device):
    checkpoint = robust_torch_load(checkpoint_path, device)
    state = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model = D2DeepPhysChemGated().to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def load_scaler_json(path):
    info = json.loads(Path(path).read_text(encoding="utf-8"))
    columns = info.get("columns", PHYS_COLUMNS)
    mean = np.asarray(info["mean"], dtype=np.float64)
    scale = np.asarray(info["scale"], dtype=np.float64)
    return columns, mean, scale


def standardize_physchem(pool, scaler_columns, mean, scale):
    raw = pool[scaler_columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    safe_scale = scale.copy()
    safe_scale[np.abs(safe_scale) < 1e-12] = 1.0
    z = ((raw - mean) / safe_scale).astype(np.float32)
    return z


def reorder_features(matrix, source_columns):
    source_index = {c: i for i, c in enumerate(source_columns)}
    order = [source_index[c] for c in PLOT_COLUMNS]
    return matrix[:, order]


def mutation_name(row):
    aa0 = str(row.get("AA_orig", "?"))
    pos = row.get("position", "?")
    aa1 = str(row.get("AA_targ", "?"))
    try:
        pos = int(float(pos))
    except Exception:
        pass
    mut = f"{aa0}{pos}{aa1}"
    protein = row.get("uniprot", "")
    return f"{str(protein).strip()} {mut}" if pd.notna(protein) and str(protein).strip() else mut


def select_rescued_cases(original_pred, physchem_pred):
    req = {"training_row_index", "d2deep_row_id", "label", "probability", "prediction"}
    for name, df in [("Original", original_pred), ("PhysChem", physchem_pred)]:
        missing = req - set(df.columns)
        if missing:
            raise ValueError(f"{name} predictions missing columns: {sorted(missing)}")

    orig = original_pred.rename(columns={
        "probability": "original_probability",
        "prediction": "original_prediction",
    }).copy()
    phys = physchem_pred.rename(columns={
        "probability": "physchem_probability",
        "prediction": "physchem_prediction",
    }).copy()

    merged = orig.merge(
        phys[["training_row_index", "d2deep_row_id", "label", "physchem_probability", "physchem_prediction"]],
        on=["training_row_index", "d2deep_row_id", "label"],
        how="inner",
        validate="one_to_one",
    )
    rescued = merged[
        (merged["label"] == 1)
        & (merged["original_prediction"] == 0)
        & (merged["physchem_prediction"] == 1)
    ].copy()
    rescued["probability_gain"] = rescued["physchem_probability"] - rescued["original_probability"]
    rescued["distance_across_threshold"] = (0.5 - rescued["original_probability"]) + (rescued["physchem_probability"] - 0.5)
    rescued = rescued.sort_values(["probability_gain", "physchem_probability"], ascending=[False, False]).reset_index(drop=True)
    return rescued


def integrated_gradients_physchem(model, x_d2deep, x_phys, steps=128):
    model.eval()
    baseline = torch.zeros_like(x_phys)
    alphas = torch.linspace(0.0, 1.0, steps, device=x_phys.device, dtype=x_phys.dtype)
    grads = []
    for alpha in alphas:
        interp = (baseline + alpha * (x_phys - baseline)).detach()
        interp.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logit = model(x_d2deep, interp)
        grad = torch.autograd.grad(outputs=logit.sum(), inputs=interp, retain_graph=False, create_graph=False)[0]
        grads.append(grad.detach())
    grads = torch.stack(grads, dim=0)
    avg_grad = ((grads[:-1] + grads[1:]) / 2.0).mean(dim=0)
    attr = (x_phys - baseline) * avg_grad
    return attr


def feature_group(name):
    if name.startswith("WT_"):
        return "WT"
    if name.startswith("MUT_"):
        return "MUT"
    return "DELTA"


def short_property(name):
    s = name
    for prefix in ["WT_", "MUT_", "DELTA_"]:
        s = s.replace(prefix, "")
    return {
        "steric_parameter": "Steric",
        "polarizability": "Polar.",
        "volume": "Volume",
        "hydrophobicity": "Hydroph.",
        "isoelectric_pt": "pI",
    }[s]


# ---------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------
def build_summary_figure(feature_summary, group_summary, topk_frequency, rescued_df, out_base):
    # Data already in plotting order.
    mean_abs = feature_summary["mean_abs_attr"].to_numpy(float)
    mean_signed = feature_summary["mean_signed_attr"].to_numpy(float)
    top1 = topk_frequency["top1_frequency"].to_numpy(float)
    top3 = topk_frequency["top3_frequency"].to_numpy(float)
    labels = feature_summary["display_name"].tolist()
    groups = feature_summary["feature_group"].tolist()

    x = np.arange(len(labels))
    group_colors = {"WT": "#6baed6", "MUT": "#74c476", "DELTA": "#fd8d3c"}
    bar_colors = [group_colors[g] for g in groups]

    fig = plt.figure(figsize=(15.5, 10.5))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.28)

    # a) mean absolute attribution
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.bar(x, mean_abs, color=bar_colors)
    ax1.set_title("a  Mean absolute attribution across rescued deleterious mutations", loc="left", fontsize=12)
    ax1.set_ylabel("Mean |IG attribution|")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=75, ha="right", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.25)

    # group separators
    ax1.axvline(4.5, color="gray", lw=1.0, alpha=0.7)
    ax1.axvline(9.5, color="gray", lw=1.0, alpha=0.7)
    ymax = ax1.get_ylim()[1]
    ax1.text(2, ymax * 0.95, "WT", ha="center", va="top", fontsize=10)
    ax1.text(7, ymax * 0.95, "MUT", ha="center", va="top", fontsize=10)
    ax1.text(12, ymax * 0.95, "Δ = MUT − WT", ha="center", va="top", fontsize=10)

    # b) mean signed attribution
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axhline(0, color="black", lw=0.8)
    ax2.bar(x, mean_signed, color=bar_colors)
    ax2.set_title("b  Mean signed attribution to deleterious logit", loc="left", fontsize=12)
    ax2.set_ylabel("Mean signed IG attribution")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=75, ha="right", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)
    ax2.axvline(4.5, color="gray", lw=1.0, alpha=0.7)
    ax2.axvline(9.5, color="gray", lw=1.0, alpha=0.7)
    ymax2 = ax2.get_ylim()[1]
    ax2.text(2, ymax2 * 0.95 if ymax2 > 0 else ymax2 * 0.7, "WT", ha="center", va="top", fontsize=10)
    ax2.text(7, ymax2 * 0.95 if ymax2 > 0 else ymax2 * 0.7, "MUT", ha="center", va="top", fontsize=10)
    ax2.text(12, ymax2 * 0.95 if ymax2 > 0 else ymax2 * 0.7, "Δ = MUT − WT", ha="center", va="top", fontsize=10)

    # c) top-k frequency
    ax3 = fig.add_subplot(gs[1, 0])
    w = 0.38
    ax3.bar(x - w/2, top1, width=w, color="#6a51a3", label="Top-1 frequency")
    ax3.bar(x + w/2, top3, width=w, color="#9e9ac8", label="Top-3 frequency")
    ax3.set_title("c  How often each feature is selected among strongest positive attributions", loc="left", fontsize=12)
    ax3.set_ylabel("Frequency across rescued cases")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, rotation=75, ha="right", fontsize=8.5)
    ax3.set_ylim(0, 1.0)
    ax3.legend(frameon=False, fontsize=9)
    ax3.grid(axis="y", alpha=0.25)
    ax3.axvline(4.5, color="gray", lw=1.0, alpha=0.7)
    ax3.axvline(9.5, color="gray", lw=1.0, alpha=0.7)

    # d) group summary + gains
    ax4 = fig.add_subplot(gs[1, 1])
    group_order = ["WT", "MUT", "DELTA"]
    gdf = group_summary.set_index("feature_group").loc[group_order].reset_index()

    gx = np.arange(len(group_order))
    ax4.bar(gx, gdf["mean_group_abs_attr"], color=[group_colors[g] for g in group_order], alpha=0.95)
    ax4.set_xticks(gx)
    ax4.set_xticklabels(["WT", "MUT", "Δ"])
    ax4.set_ylabel("Mean group |IG attribution|")
    ax4.set_title("d  Group-level summary and rescued-case statistics", loc="left", fontsize=12)
    ax4.grid(axis="y", alpha=0.25)

    # annotate contribution fractions
    ymax4 = ax4.get_ylim()[1]
    for i, row in gdf.iterrows():
        ax4.text(i, row["mean_group_abs_attr"] + ymax4 * 0.03, f"{row['group_fraction']*100:.1f}%", ha="center", va="bottom", fontsize=9)

    # secondary text box inside the panel
    n = len(rescued_df)
    avg_gain = rescued_df["probability_gain"].mean()
    med_gain = rescued_df["probability_gain"].median()
    txt = (
        f"Rescued deleterious mutations: n = {n}\n"
        f"Mean probability gain: {avg_gain:.3f}\n"
        f"Median probability gain: {med_gain:.3f}\n\n"
        f"Interpretation:\n"
        f"Percentages above bars = fraction of total\n"
        f"absolute attribution carried by each group."
    )
    ax4.text(
        1.02, 0.98, txt, transform=ax4.transAxes,
        va="top", ha="left", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.95, edgecolor="lightgray")
    )

    # figure legend at bottom
    handles = [
        plt.Line2D([0], [0], color=group_colors["WT"], lw=8),
        plt.Line2D([0], [0], color=group_colors["MUT"], lw=8),
        plt.Line2D([0], [0], color=group_colors["DELTA"], lw=8),
    ]
    fig.legend(handles, ["WT residue", "MUT residue", "Δ = MUT − WT"], ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.01), fontsize=10)

    fig.suptitle(
        "Cohort-level attribution summary across rescued deleterious mutations",
        fontsize=15,
        y=0.99
    )

    out_base = Path(out_base)
    fig.savefig(out_base.with_suffix(".png"), dpi=400, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--protocol", choices=["row_stratified", "mutation_grouped", "canonical_grouped"], default="mutation_grouped")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--ig-steps", type=int, default=128)
    parser.add_argument("--topk", type=int, default=3)
    args = parser.parse_args()

    root = args.project_root.resolve()
    tag = f"{args.protocol}_split{args.split_seed}_model{args.model_seed}"

    d2deep_path = root / "data/features/d2deep/d2deep_official_2200.npz"
    pool_path = root / "data/processed/training/d2deep_training_pool_2200.csv"
    original_dir = root / "outputs/training_v2/original_d2deep" / tag
    physchem_dir = root / "outputs/training_v2/physchem_gated" / tag
    original_pred_path = original_dir / "validation_predictions.csv"
    physchem_pred_path = physchem_dir / "validation_predictions.csv"
    scaler_path = physchem_dir / "physicochemical_scaler.json"
    checkpoint_path = physchem_dir / "best_model.pt"

    for p in [d2deep_path, pool_path, original_pred_path, physchem_pred_path, scaler_path, checkpoint_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    out_dir = root / "outputs/interpretability/physchem_rescue_summary" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    d2d = np.load(d2deep_path)
    X_d2deep = d2d["X"].astype(np.float32)
    row_ids = d2d["row_ids"].astype(np.int64)

    pool = pd.read_csv(pool_path).reset_index(drop=True)
    pool_ids = pd.to_numeric(pool["d2deep_row_id"], errors="raise").to_numpy(np.int64)
    if not np.array_equal(pool_ids, row_ids):
        raise AssertionError("d2deep_row_id alignment mismatch")

    original_pred = pd.read_csv(original_pred_path)
    physchem_pred = pd.read_csv(physchem_pred_path)

    rescued = select_rescued_cases(original_pred, physchem_pred)
    if len(rescued) == 0:
        raise ValueError("No rescued deleterious mutations found.")

    scaler_columns, scaler_mean, scaler_scale = load_scaler_json(scaler_path)
    X_phys_z = standardize_physchem(pool, scaler_columns, scaler_mean, scaler_scale)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint_path, device)

    indices = rescued["training_row_index"].astype(int).to_numpy()
    selected_input = X_phys_z[indices]

    attrs = []
    for idx in indices:
        xd = torch.from_numpy(X_d2deep[idx:idx+1]).to(device)
        xp = torch.from_numpy(X_phys_z[idx:idx+1]).to(device)
        ig = integrated_gradients_physchem(model, xd, xp, steps=args.ig_steps).detach().cpu().numpy()[0]
        attrs.append(ig)
    attrs = np.asarray(attrs, dtype=np.float32)

    input_plot = reorder_features(selected_input, scaler_columns)
    attr_plot = reorder_features(attrs, scaler_columns)

    # Enrich case table
    rescued["mutation_name"] = [mutation_name(pool.iloc[idx]) for idx in indices]
    rescued_out = rescued[
        ["training_row_index", "d2deep_row_id", "mutation_name", "label",
         "original_probability", "original_prediction",
         "physchem_probability", "physchem_prediction",
         "probability_gain", "distance_across_threshold"]
    ].copy()
    rescued_out.to_csv(out_dir / "rescued_cases_all.csv", index=False)

    pd.DataFrame(input_plot, index=rescued["mutation_name"], columns=PLOT_COLUMNS).to_csv(out_dir / "rescued_cases_physchem_zscores.csv")
    pd.DataFrame(attr_plot, index=rescued["mutation_name"], columns=PLOT_COLUMNS).to_csv(out_dir / "rescued_cases_integrated_gradients.csv")

    # -----------------------------------------------------------------
    # Summaries
    # -----------------------------------------------------------------
    abs_attr = np.abs(attr_plot)
    mean_abs_attr = abs_attr.mean(axis=0)
    std_abs_attr = abs_attr.std(axis=0, ddof=0)
    mean_signed_attr = attr_plot.mean(axis=0)

    feature_rows = []
    for j, col in enumerate(PLOT_COLUMNS):
        feature_rows.append({
            "plot_column": col,
            "display_name": DISPLAY_FEATURES[j],
            "feature_group": feature_group(col),
            "property": short_property(col),
            "mean_abs_attr": float(mean_abs_attr[j]),
            "std_abs_attr": float(std_abs_attr[j]),
            "mean_signed_attr": float(mean_signed_attr[j]),
        })

    feature_summary = pd.DataFrame(feature_rows)

    # top-k frequency
    top1_counts = np.zeros(len(PLOT_COLUMNS), dtype=int)
    topk_counts = np.zeros(len(PLOT_COLUMNS), dtype=int)

    for row in attr_plot:
        pos = np.maximum(row, 0.0)  # only positive contributions toward deleterious
        # if all non-positive, fallback to absolute attribution
        ranking_source = pos if np.any(pos > 0) else np.abs(row)
        order = np.argsort(ranking_source)[::-1]
        top1_counts[order[0]] += 1
        k = min(args.topk, len(order))
        topk_counts[order[:k]] += 1

    topk_frequency = pd.DataFrame({
        "plot_column": PLOT_COLUMNS,
        "display_name": DISPLAY_FEATURES,
        "top1_count": top1_counts,
        "top1_frequency": top1_counts / len(rescued),
        f"top{args.topk}_count": topk_counts,
        f"top{args.topk}_frequency": topk_counts / len(rescued),
    })

    # unify name expected by plotting helper
    if args.topk != 3:
        topk_frequency = topk_frequency.rename(columns={f"top{args.topk}_frequency": "top3_frequency"})
    else:
        topk_frequency["top3_frequency"] = topk_frequency["top3_frequency"] if "top3_frequency" in topk_frequency.columns else topk_frequency["top3_frequency"]
    if "top1_frequency" not in topk_frequency.columns:
        raise RuntimeError("top1_frequency missing")
    if "top3_frequency" not in topk_frequency.columns:
        topk_frequency["top3_frequency"] = topk_frequency[f"top{args.topk}_frequency"]

    # group summary: WT / MUT / DELTA
    total_abs = mean_abs_attr.sum()
    group_rows = []
    for grp in ["WT", "MUT", "DELTA"]:
        idx = [i for i, c in enumerate(PLOT_COLUMNS) if feature_group(c) == grp]
        group_mean_abs = mean_abs_attr[idx].mean()
        group_total_abs = mean_abs_attr[idx].sum()
        group_rows.append({
            "feature_group": grp,
            "mean_group_abs_attr": float(group_mean_abs),
            "sum_group_abs_attr": float(group_total_abs),
            "group_fraction": float(group_total_abs / total_abs) if total_abs > 0 else np.nan,
        })
    group_summary = pd.DataFrame(group_rows)

    feature_summary.to_csv(out_dir / "feature_summary.csv", index=False)
    group_summary.to_csv(out_dir / "group_summary.csv", index=False)
    topk_frequency.to_csv(out_dir / "topk_frequency.csv", index=False)

    # Figure
    build_summary_figure(
        feature_summary=feature_summary,
        group_summary=group_summary,
        topk_frequency=topk_frequency,
        rescued_df=rescued_out,
        out_base=out_dir / "figure_physchem_rescue_summary"
    )

    # Print useful text summary
    top_mean_abs = feature_summary.sort_values("mean_abs_attr", ascending=False).head(5)
    top_top1 = topk_frequency.sort_values("top1_frequency", ascending=False).head(5)

    metadata = {
        "protocol": args.protocol,
        "split_seed": args.split_seed,
        "model_seed": args.model_seed,
        "selection": "all rescued deleterious mutations: Original FN -> PhysChem TP",
        "n_rescued_cases": int(len(rescued)),
        "integrated_gradients_steps": int(args.ig_steps),
        "integrated_gradients_baseline": "zero vector in standardized PhysChem space (training-set mean)",
        "topk_frequency_definition": f"frequency with which a feature appears among the top-{args.topk} strongest positive attributions for deleterious prediction",
        "plot_column_order": PLOT_COLUMNS,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 96)
    print("STEP 20 - COHORT-LEVEL ATTRIBUTION SUMMARY OF RESCUED DELETERIOUS MUTATIONS")
    print("=" * 96)
    print(f"Protocol:                      {args.protocol}")
    print(f"Split / model seed:            {args.split_seed} / {args.model_seed}")
    print(f"Device:                        {device}")
    print(f"Rescued deleterious mutations: {len(rescued)}")
    print(f"Integrated Gradients steps:    {args.ig_steps}")
    print()
    print("[Top 5 features by mean absolute attribution]")
    print(top_mean_abs[["display_name", "feature_group", "mean_abs_attr", "mean_signed_attr"]].to_string(index=False))
    print()
    print("[Top 5 features by Top-1 frequency]")
    print(top_top1[["display_name", "top1_frequency", "top3_frequency"]].to_string(index=False))
    print()
    print("[Group summary]")
    print(group_summary.to_string(index=False))
    print()
    print("[OUTPUT]")
    for name in [
        "rescued_cases_all.csv",
        "rescued_cases_physchem_zscores.csv",
        "rescued_cases_integrated_gradients.csv",
        "feature_summary.csv",
        "group_summary.csv",
        "topk_frequency.csv",
        "figure_physchem_rescue_summary.png",
        "figure_physchem_rescue_summary.pdf",
        "figure_physchem_rescue_summary.svg",
        "metadata.json",
    ]:
        print(out_dir / name)


if __name__ == "__main__":
    main()
