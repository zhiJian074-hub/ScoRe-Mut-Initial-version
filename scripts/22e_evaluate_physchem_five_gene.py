#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 22e — Five-gene external evaluation of frozen D2Deep + PhysChem.

This script performs NO training and NO threshold tuning.

Inputs
------
1) Official five-gene D2Deep landscape features:
   data/features/d2deep/external/five_gene_clinvar/five_gene_clean_2200.npz

2) Row-aligned metadata:
   data/features/d2deep/external/five_gene_clinvar/
   five_gene_clean_features_with_official_outputs.csv

3) Frozen Step-17B checkpoint:
   outputs/training_v2/physchem_gated/
   mutation_grouped_split42_model42/best_model.pt

4) Training-only PhysChem scaler saved by Step 17B:
   outputs/training_v2/physchem_gated/
   mutation_grouped_split42_model42/physicochemical_scaler.json

5) ProSiteHunter physicochemical source table:
   data/raw/prositehunter/labeled_features_meiler2001new.csv

6) Frozen reproduced-D2Deep predictions from Step 22d:
   outputs/external/five_gene_clinvar/reproduced_d2deep/
   mutation_grouped_split42_model42/predictions_all594.csv

Outputs
-------
outputs/external/five_gene_clinvar/physchem_gated/
mutation_grouped_split42_model42/
    predictions_all594.csv
    metrics_physchem_all594.json
    paired_original_vs_physchem.csv
    per_gene_metrics.csv
    comparison_summary.json

Scientific comparison
---------------------
The FAIR external comparison is:

    frozen reproduced D2Deep
                vs
    frozen reproduced D2Deep + PhysChem

Both use:
- the same 594 mutation-clean external ClinVar mutations
- the same official 2200D landscape vectors
- the same training protocol / split seed / model seed
- threshold = 0.5

The external benchmark is NOT used for model fitting, calibration,
threshold selection, or checkpoint selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ---------------------------------------------------------------------
# Exact Step-17B constants / architecture
# ---------------------------------------------------------------------
D2DEEP_DIM = 2200
D2DEEP_HIDDEN = 4096
PHYS_HIDDEN = 128
CLASSIFIER_HIDDEN = 2048
DROPOUT = 0.3
THRESHOLD = 0.5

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

THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}

STANDARD_AA = set("ARNDCQEGHILKMFPSTWYV")


class D2DeepPhysChemGated(nn.Module):
    """Exact Step-17B model architecture."""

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
            torch.tensor(
                0.1,
                dtype=torch.float32,
            )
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
        self.dropout = nn.Dropout(
            DROPOUT
        )

    def forward(
        self,
        x_d2deep,
        x_phys,
        return_gate=False,
    ):
        h_epi = self.d2deep_fc(
            x_d2deep
        )
        h_epi = self.d2deep_bn(
            h_epi
        )
        h_epi = self.dropout(
            h_epi
        )
        h_epi = self.relu(
            h_epi
        )

        h_phys = self.phys_fc(
            x_phys
        )
        h_phys = self.phys_bn(
            h_phys
        )
        h_phys = self.relu(
            h_phys
        )
        h_phys = self.dropout(
            h_phys
        )

        gate = torch.sigmoid(
            self.gate_fc(
                h_phys
            )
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

        h = self.classifier_fc(
            h_fused
        )
        h = self.classifier_bn(
            h
        )
        h = self.relu(
            h
        )
        h = self.dropout(
            h
        )

        logits = self.output_fc(
            h
        )

        if return_gate:
            return logits, gate

        return logits


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--project-root",
        type=Path,
        default=(
            Path(__file__)
            .resolve()
            .parents[1]
        ),
    )

    p.add_argument(
        "--protocol",
        choices=[
            "row_stratified",
            "mutation_grouped",
            "canonical_grouped",
        ],
        default="mutation_grouped",
    )

    p.add_argument(
        "--split-seed",
        type=int,
        default=42,
    )

    p.add_argument(
        "--model-seed",
        type=int,
        default=42,
    )

    p.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    return p.parse_args()


# ---------------------------------------------------------------------
# PhysChem source / preprocessing
# ---------------------------------------------------------------------
def normalize_residue_name(
    value,
):
    s = str(value).strip().upper()

    if len(s) == 1 and s in STANDARD_AA:
        return s

    if s in THREE_TO_ONE:
        return THREE_TO_ONE[s]

    return None


def load_prositehunter_table(
    path: Path,
):
    df = pd.read_csv(
        path
    )

    required = [
        "residue",
        *PROPERTIES,
    ]

    missing = [
        c
        for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            "ProSiteHunter table missing "
            f"columns: {missing}"
        )

    x = df[
        required
    ].copy()

    x["aa"] = (
        x["residue"]
        .map(
            normalize_residue_name
        )
    )

    x = x[
        x["aa"].notna()
    ].copy()

    if x["aa"].duplicated().any():
        dup = sorted(
            x.loc[
                x["aa"].duplicated(
                    keep=False
                ),
                "aa",
            ]
            .unique()
            .tolist()
        )

        raise ValueError(
            "Duplicate amino-acid entries "
            f"in ProSiteHunter table: {dup}"
        )

    for c in PROPERTIES:
        x[c] = pd.to_numeric(
            x[c],
            errors="raise",
        )

    table = (
        x.set_index("aa")[
            PROPERTIES
        ]
        .to_dict(
            orient="index"
        )
    )

    missing_aa = sorted(
        STANDARD_AA
        - set(table)
    )

    if missing_aa:
        raise ValueError(
            "ProSiteHunter table missing "
            f"standard amino acids: {missing_aa}"
        )

    return table


def build_external_physchem(
    meta: pd.DataFrame,
    table,
):
    rows = []

    for i, r in meta.iterrows():
        wt = str(
            r["AA_orig"]
        ).strip().upper()

        mut = str(
            r["AA_targ"]
        ).strip().upper()

        if wt not in table:
            raise ValueError(
                f"Row {i}: WT amino acid "
                f"{wt!r} unavailable."
            )

        if mut not in table:
            raise ValueError(
                f"Row {i}: MUT amino acid "
                f"{mut!r} unavailable."
            )

        rec = {}

        for prop in PROPERTIES:
            wt_val = float(
                table[wt][prop]
            )
            mut_val = float(
                table[mut][prop]
            )

            rec[
                f"WT_{prop}"
            ] = wt_val

            rec[
                f"MUT_{prop}"
            ] = mut_val

            rec[
                f"DELTA_{prop}"
            ] = (
                mut_val
                - wt_val
            )

        rows.append(
            rec
        )

    out = pd.DataFrame(
        rows,
        columns=PHYS_COLUMNS,
    )

    if out.shape != (
        len(meta),
        15,
    ):
        raise AssertionError(
            f"Expected ({len(meta)},15), "
            f"got {out.shape}"
        )

    return out


def load_and_apply_training_scaler(
    phys_raw: pd.DataFrame,
    scaler_path: Path,
    protocol: str,
    split_seed: int,
):
    info = json.loads(
        scaler_path.read_text(
            encoding="utf-8"
        )
    )

    scaler_protocol = info.get(
        "protocol"
    )

    scaler_split_seed = info.get(
        "split_seed"
    )

    if (
        scaler_protocol is not None
        and scaler_protocol != protocol
    ):
        raise AssertionError(
            "Scaler protocol mismatch: "
            f"{scaler_protocol} vs {protocol}"
        )

    if (
        scaler_split_seed is not None
        and int(
            scaler_split_seed
        ) != split_seed
    ):
        raise AssertionError(
            "Scaler split seed mismatch."
        )

    columns = info.get(
        "columns"
    )

    if columns != PHYS_COLUMNS:
        raise AssertionError(
            "PhysChem scaler columns/order "
            "do not match Step-17B PHYS_COLUMNS.\n"
            f"Scaler: {columns}\n"
            f"Expected: {PHYS_COLUMNS}"
        )

    mean = np.asarray(
        info["mean"],
        dtype=np.float64,
    )

    scale = np.asarray(
        info["scale"],
        dtype=np.float64,
    )

    if (
        mean.shape != (15,)
        or scale.shape != (15,)
    ):
        raise ValueError(
            "Scaler mean/scale must "
            "have shape (15,)."
        )

    raw = (
        phys_raw[
            PHYS_COLUMNS
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    if not np.isfinite(
        raw
    ).all():
        raise ValueError(
            "External raw PhysChem "
            "contains NaN/Inf."
        )

    safe_scale = scale.copy()

    safe_scale[
        np.abs(
            safe_scale
        ) < 1e-12
    ] = 1.0

    z = (
        (raw - mean)
        / safe_scale
    ).astype(
        np.float32
    )

    if not np.isfinite(
        z
    ).all():
        raise ValueError(
            "Standardized external "
            "PhysChem contains NaN/Inf."
        )

    return z, info


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------
def compute_metrics(
    y_true,
    probs,
    threshold=THRESHOLD,
):
    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    probs = np.asarray(
        probs,
        dtype=float,
    )

    pred = (
        probs >= threshold
    ).astype(int)

    tn, fp, fn, tp = (
        confusion_matrix(
            y_true,
            pred,
            labels=[0, 1],
        )
        .ravel()
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    metrics = {
        "n": int(
            len(y_true)
        ),
        "negative_n": int(
            (y_true == 0).sum()
        ),
        "positive_n": int(
            (y_true == 1).sum()
        ),
        "positive_prevalence": float(
            (y_true == 1).mean()
        ),
        "threshold": float(
            threshold
        ),
        "roc_auc": float(
            roc_auc_score(
                y_true,
                probs,
            )
        ),
        "pr_auc": float(
            average_precision_score(
                y_true,
                probs,
            )
        ),
        "accuracy": float(
            accuracy_score(
                y_true,
                pred,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                pred,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                pred,
                zero_division=0,
            )
        ),
        "precision": float(
            precision_score(
                y_true,
                pred,
                zero_division=0,
            )
        ),
        "recall_sensitivity": float(
            recall_score(
                y_true,
                pred,
                zero_division=0,
            )
        ),
        "specificity": (
            float(
                specificity
            )
            if np.isfinite(
                specificity
            )
            else None
        ),
        "mcc": float(
            matthews_corrcoef(
                y_true,
                pred,
            )
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    return metrics, pred


# ---------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------
def robust_torch_load(
    path,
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


def load_model(
    checkpoint_path,
    device,
    protocol,
    split_seed,
    model_seed,
):
    ckpt = robust_torch_load(
        checkpoint_path,
        device,
    )

    if (
        not isinstance(
            ckpt,
            dict,
        )
        or "model_state_dict"
        not in ckpt
    ):
        raise ValueError(
            "Expected Step-17B checkpoint "
            "with model_state_dict."
        )

    config = ckpt.get(
        "config",
        {}
    )

    if (
        config.get("protocol") is not None
        and config["protocol"] != protocol
    ):
        raise AssertionError(
            "Checkpoint protocol mismatch."
        )

    if (
        config.get("split_seed") is not None
        and int(
            config["split_seed"]
        ) != split_seed
    ):
        raise AssertionError(
            "Checkpoint split seed mismatch."
        )

    if (
        config.get("model_seed") is not None
        and int(
            config["model_seed"]
        ) != model_seed
    ):
        raise AssertionError(
            "Checkpoint model seed mismatch."
        )

    state = ckpt[
        "model_state_dict"
    ]

    if any(
        k.startswith(
            "module."
        )
        for k in state
    ):
        state = {
            k.replace(
                "module.",
                "",
                1,
            ): v
            for k, v in state.items()
        }

    model = (
        D2DeepPhysChemGated()
        .to(
            device
        )
    )

    model.load_state_dict(
        state,
        strict=True,
    )

    model.eval()

    return model, ckpt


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

    feature_npz = (
        root
        / "data"
        / "features"
        / "d2deep"
        / "external"
        / "five_gene_clinvar"
        / "five_gene_clean_2200.npz"
    )

    feature_meta = (
        root
        / "data"
        / "features"
        / "d2deep"
        / "external"
        / "five_gene_clinvar"
        / "five_gene_clean_features_with_official_outputs.csv"
    )

    prosite_table = (
        root
        / "data"
        / "raw"
        / "prositehunter"
        / "labeled_features_meiler2001new.csv"
    )

    training_dir = (
        root
        / "outputs"
        / "training_v2"
        / "physchem_gated"
        / tag
    )

    checkpoint = (
        training_dir
        / "best_model.pt"
    )

    scaler_path = (
        training_dir
        / "physicochemical_scaler.json"
    )

    original_predictions_path = (
        root
        / "outputs"
        / "external"
        / "five_gene_clinvar"
        / "reproduced_d2deep"
        / tag
        / "predictions_all594.csv"
    )

    outdir = (
        root
        / "outputs"
        / "external"
        / "five_gene_clinvar"
        / "physchem_gated"
        / tag
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for path in [
        feature_npz,
        feature_meta,
        prosite_table,
        checkpoint,
        scaler_path,
        original_predictions_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    # -------------------------------------------------------------
    # External D2Deep feature matrix / metadata
    # -------------------------------------------------------------
    d = np.load(
        feature_npz
    )

    X_d2deep = d[
        "X"
    ].astype(
        np.float32
    )

    meta = pd.read_csv(
        feature_meta
    ).reset_index(
        drop=True
    )

    if X_d2deep.shape != (
        len(meta),
        D2DEEP_DIM,
    ):
        raise ValueError(
            "D2Deep feature/meta mismatch: "
            f"{X_d2deep.shape} vs {len(meta)}"
        )

    y = pd.to_numeric(
        meta["binary_label"],
        errors="raise",
    ).to_numpy(
        dtype=np.int64
    )

    if len(meta) != 594:
        print(
            "WARNING: expected 594 external "
            f"rows, got {len(meta)}."
        )

    # -------------------------------------------------------------
    # Build EXACT same 15D raw PhysChem definitions as Step 01/17B
    # -------------------------------------------------------------
    table = load_prositehunter_table(
        prosite_table
    )

    phys_raw = build_external_physchem(
        meta,
        table,
    )

    phys_z, scaler_info = (
        load_and_apply_training_scaler(
            phys_raw,
            scaler_path,
            args.protocol,
            args.split_seed,
        )
    )

    phys_export = (
        meta[
            [
                "mutation_key",
                "source_gene",
                "uniprot",
                "AA_orig",
                "position",
                "AA_targ",
                "binary_label",
            ]
        ]
        .copy()
    )

    for c in PHYS_COLUMNS:
        phys_export[
            c
        ] = phys_raw[
            c
        ].to_numpy()

        phys_export[
            f"Z_{c}"
        ] = phys_z[
            :,
            PHYS_COLUMNS.index(
                c
            ),
        ]

    phys_export.to_csv(
        outdir
        / "external_physchem_15d_raw_and_z.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Frozen PhysChem model inference
    # -------------------------------------------------------------
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model, ckpt = load_model(
        checkpoint,
        device,
        args.protocol,
        args.split_seed,
        args.model_seed,
    )

    probs_parts = []
    gate_parts = []

    with torch.no_grad():
        for start in range(
            0,
            len(meta),
            args.batch_size,
        ):
            xd = torch.from_numpy(
                X_d2deep[
                    start:
                    start
                    + args.batch_size
                ]
            ).to(
                device
            )

            xp = torch.from_numpy(
                phys_z[
                    start:
                    start
                    + args.batch_size
                ]
            ).to(
                device
            )

            logits, gate = model(
                xd,
                xp,
                return_gate=True,
            )

            p = torch.sigmoid(
                logits
            ).squeeze(
                1
            )

            probs_parts.append(
                p.cpu()
                .numpy()
            )

            gate_parts.append(
                gate.mean(
                    dim=1
                )
                .cpu()
                .numpy()
            )

    phys_probs = np.concatenate(
        probs_parts
    ).astype(float)

    gate_mean = np.concatenate(
        gate_parts
    ).astype(float)

    phys_metrics, phys_pred = (
        compute_metrics(
            y,
            phys_probs,
            THRESHOLD,
        )
    )

    # -------------------------------------------------------------
    # Load frozen reproduced-D2Deep predictions from Step 22d
    # -------------------------------------------------------------
    original = pd.read_csv(
        original_predictions_path
    ).reset_index(
        drop=True
    )

    if len(original) != len(meta):
        raise ValueError(
            "Original prediction row count "
            "does not match external metadata."
        )

    if (
        "mutation_key"
        not in original.columns
    ):
        raise ValueError(
            "Original predictions missing "
            "mutation_key."
        )

    if not np.array_equal(
        original[
            "mutation_key"
        ].astype(
            str
        ).to_numpy(),
        meta[
            "mutation_key"
        ].astype(
            str
        ).to_numpy(),
    ):
        raise AssertionError(
            "Original predictions and PhysChem "
            "features are not row-aligned."
        )

    orig_probs = pd.to_numeric(
        original[
            "local_d2deep_probability"
        ],
        errors="raise",
    ).to_numpy(
        dtype=float
    )

    orig_pred = pd.to_numeric(
        original[
            "local_d2deep_prediction"
        ],
        errors="raise",
    ).to_numpy(
        dtype=int
    )

    orig_metrics, orig_pred_check = (
        compute_metrics(
            y,
            orig_probs,
            THRESHOLD,
        )
    )

    if not np.array_equal(
        orig_pred,
        orig_pred_check,
    ):
        raise AssertionError(
            "Stored Original predictions "
            "do not match threshold=0.5."
        )

    # -------------------------------------------------------------
    # Paired comparison
    # -------------------------------------------------------------
    paired = (
        meta.copy()
    )

    paired[
        "original_probability"
    ] = orig_probs

    paired[
        "original_prediction"
    ] = orig_pred

    paired[
        "physchem_probability"
    ] = phys_probs

    paired[
        "physchem_prediction"
    ] = phys_pred

    paired[
        "physchem_gate_mean"
    ] = gate_mean

    paired[
        "probability_delta_phys_minus_original"
    ] = (
        phys_probs
        - orig_probs
    )

    paired[
        "original_correct"
    ] = (
        orig_pred
        == y
    ).astype(int)

    paired[
        "physchem_correct"
    ] = (
        phys_pred
        == y
    ).astype(int)

    def transition(
        yy,
        op,
        pp,
    ):
        if (
            yy == 1
            and op == 0
            and pp == 1
        ):
            return "FN_to_TP_rescue"

        if (
            yy == 1
            and op == 1
            and pp == 0
        ):
            return "TP_to_FN_harmed"

        if (
            yy == 0
            and op == 1
            and pp == 0
        ):
            return "FP_to_TN_rescue"

        if (
            yy == 0
            and op == 0
            and pp == 1
        ):
            return "TN_to_FP_harmed"

        if op == pp:
            return "unchanged_prediction"

        return "other"

    paired[
        "prediction_transition"
    ] = [
        transition(
            int(yy),
            int(op),
            int(pp),
        )
        for yy, op, pp
        in zip(
            y,
            orig_pred,
            phys_pred,
        )
    ]

    paired.to_csv(
        outdir
        / "paired_original_vs_physchem.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Per-gene descriptive metrics
    # -------------------------------------------------------------
    gene_rows = []

    for gene, g in paired.groupby(
        "source_gene",
        sort=False,
    ):
        idx = g.index.to_numpy()

        om, _ = compute_metrics(
            y[idx],
            orig_probs[idx],
            THRESHOLD,
        )

        pm, _ = compute_metrics(
            y[idx],
            phys_probs[idx],
            THRESHOLD,
        )

        for method, mm in [
            (
                "D2Deep_reproduced",
                om,
            ),
            (
                "D2Deep_plus_PhysChem",
                pm,
            ),
        ]:
            gene_rows.append(
                {
                    "gene": gene,
                    "method": method,
                    **mm,
                }
            )

    per_gene = pd.DataFrame(
        gene_rows
    )

    per_gene.to_csv(
        outdir
        / "per_gene_metrics.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Summary / deltas
    # -------------------------------------------------------------
    metric_names = [
        "roc_auc",
        "pr_auc",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "precision",
        "recall_sensitivity",
        "specificity",
        "mcc",
    ]

    deltas = {
        m: (
            phys_metrics[m]
            - orig_metrics[m]
        )
        for m in metric_names
        if (
            phys_metrics[m]
            is not None
            and orig_metrics[m]
            is not None
        )
    }

    transitions = {
        str(k): int(v)
        for k, v in paired[
            "prediction_transition"
        ]
        .value_counts()
        .items()
    }

    original_correct = (
        orig_pred == y
    )

    phys_correct = (
        phys_pred == y
    )

    paired_correctness = {
        "both_correct": int(
            (
                original_correct
                & phys_correct
            ).sum()
        ),
        "physchem_only_correct": int(
            (
                ~original_correct
                & phys_correct
            ).sum()
        ),
        "original_only_correct": int(
            (
                original_correct
                & ~phys_correct
            ).sum()
        ),
        "both_wrong": int(
            (
                ~original_correct
                & ~phys_correct
            ).sum()
        ),
        "net_correct_gain": int(
            phys_correct.sum()
            - original_correct.sum()
        ),
    }

    summary = {
        "protocol": args.protocol,
        "split_seed": int(
            args.split_seed
        ),
        "model_seed": int(
            args.model_seed
        ),
        "threshold": THRESHOLD,
        "checkpoint": str(
            checkpoint
        ),
        "checkpoint_epoch": int(
            ckpt.get(
                "epoch",
                -1,
            )
        ),
        "alpha_phys": float(
            model.alpha_phys
            .detach()
            .cpu()
            .item()
        ),
        "scaler": {
            "path": str(
                scaler_path
            ),
            "fit_rows": scaler_info.get(
                "fit_rows"
            ),
            "protocol": scaler_info.get(
                "protocol"
            ),
            "split_seed": scaler_info.get(
                "split_seed"
            ),
            "external_refit": False,
        },
        "original_d2deep": orig_metrics,
        "d2deep_plus_physchem": phys_metrics,
        "delta_physchem_minus_original": deltas,
        "prediction_transitions": transitions,
        "paired_correctness": paired_correctness,
        "external_data_policy": {
            "checkpoint_frozen": True,
            "physchem_scaler_frozen_from_training": True,
            "external_finetuning": False,
            "external_threshold_tuning": False,
            "external_calibration": False,
        },
    }

    with open(
        outdir
        / "metrics_physchem_all594.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            phys_metrics,
            f,
            indent=2,
            ensure_ascii=False,
        )

    with open(
        outdir
        / "comparison_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False,
        )

    predictions = (
        meta.copy()
    )

    predictions[
        "physchem_probability"
    ] = phys_probs

    predictions[
        "physchem_prediction"
    ] = phys_pred

    predictions[
        "physchem_gate_mean"
    ] = gate_mean

    predictions[
        "correct"
    ] = (
        phys_pred == y
    ).astype(int)

    predictions.to_csv(
        outdir
        / "predictions_all594.csv",
        index=False,
    )

    # -------------------------------------------------------------
    # Console
    # -------------------------------------------------------------
    print(
        "=" * 118
    )
    print(
        "STEP 22e — FIVE-GENE EXTERNAL: "
        "D2DEEP vs D2DEEP + PHYSCHEM"
    )
    print(
        "=" * 118
    )

    print(
        f"Protocol/checkpoint:               {tag}"
    )
    print(
        f"PhysChem checkpoint best epoch:    "
        f"{int(ckpt.get('epoch', -1))}"
    )
    print(
        f"alpha_phys:                        "
        f"{float(model.alpha_phys.detach().cpu().item()):.6f}"
    )
    print(
        f"Device:                            {device}"
    )
    print(
        f"External rows:                     {len(meta)}"
    )
    print(
        f"Training-fitted scaler reused:     True"
    )

    print(
        "-" * 118
    )

    print(
        f"{'Metric':28s} "
        f"{'D2Deep':>16s} "
        f"{'+PhysChem':>16s} "
        f"{'Delta':>16s}"
    )

    for m in metric_names:
        ov = orig_metrics[m]
        pv = phys_metrics[m]
        dv = deltas[m]

        print(
            f"{m:28s} "
            f"{ov:16.6f} "
            f"{pv:16.6f} "
            f"{dv:+16.6f}"
        )

    print(
        "-" * 118
    )

    print(
        "D2Deep confusion TN/FP/FN/TP:       "
        f"{orig_metrics['tn']}/"
        f"{orig_metrics['fp']}/"
        f"{orig_metrics['fn']}/"
        f"{orig_metrics['tp']}"
    )

    print(
        "+PhysChem confusion TN/FP/FN/TP:     "
        f"{phys_metrics['tn']}/"
        f"{phys_metrics['fp']}/"
        f"{phys_metrics['fn']}/"
        f"{phys_metrics['tp']}"
    )

    print(
        "-" * 118
    )
    print(
        "PAIRED PREDICTION TRANSITIONS"
    )

    for k, v in transitions.items():
        print(
            f"{k:34s}: {v}"
        )

    print(
        "-" * 118
    )

    print(
        "PAIRED CORRECTNESS"
    )

    for k, v in paired_correctness.items():
        print(
            f"{k:34s}: {v}"
        )

    print(
        "-" * 118
    )

    print(
        "IMPORTANT:"
    )
    print(
        "This is the first fair external comparison of the "
        "frozen reproduced D2Deep baseline and frozen PhysChem model."
    )
    print(
        "Do not modify threshold/checkpoint based on this result."
    )
    print(
        f"Outputs: {outdir}"
    )

    print(
        "=" * 118
    )


if __name__ == "__main__":
    main()
