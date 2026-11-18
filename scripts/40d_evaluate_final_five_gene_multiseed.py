#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
40d_evaluate_final_five_gene_multiseed.py

Stage 40D — Final Five-Gene Multi-Seed Frozen BioD2Deep Evaluation
===================================================================

Purpose
-------
Evaluate the FINAL FROZEN Compact Two-Expert Adaptive BioD2Deep model on the
fixed 594-mutation five-gene ClinVar development downstream benchmark.

NO training.
NO fine-tuning.
NO threshold tuning.
NO calibration.
NO external checkpoint selection.

The benchmark was used during earlier PhysChem development, so this should be
described as a DEVELOPMENT DOWNSTREAM BENCHMARK rather than an untouched
external test.

Fixed benchmark
---------------
AR      111
BRAF     77
CHEK2     9
PTEN    164
TP53    233
TOTAL   594

Generalization membership established by Stage 40B
---------------------------------------------------
Seen protein + seen mutation      : 133
Seen protein + unseen mutation    : 461
Unseen protein + unseen mutation  :   0

Default frozen models
---------------------
protocol    = mutation_grouped
split_seed  = 42
model seeds = 42 43 44 45 46
strength    = 0.2
threshold   = 0.5

For each model seed s the matched frozen pipeline is:

    D2Deep_s
      + PhysChem_s
      + LocalEvolution_s
      + StructureV2_s
      + NoPairwiseCore_s
      + CompactTwoExpertAdaptive_s

Thus each comparison is paired:

    D2Deep_s  <->  BioD2Deep_s

Final model
-----------
r_core =
    r_phys
  + r_evo
  + r_struct
  + delta_core

Evolution semantic expert:
    variant_class
    residue_class

Regional context expert:
    gemme_segment_mean
    gemme_segment_state
    plddt_segment_mean
    plddt_segment_state

Adaptive gate uses:
    [r_phys, r_evo, r_struct, delta_core]

Final:
    z_final =
        z_d2deep
        + 0.2 * tanh(r_core + delta_semantic)

Inputs
------
External D2Deep:
data/features/d2deep/external/five_gene_clinvar/
    five_gene_clean_2200.npz
    five_gene_clean_features_with_official_outputs.csv

Final 594-row biological context:
data/processed/external/five_gene_clinvar/
    five_gene_biod2deep_final_input_table.csv

Training pool / split:
data/processed/training/d2deep_training_pool_2200.csv
data/processed/splits/d2deep_split_indices_seed42.npz

ProSiteHunter physicochemical source:
data/raw/prositehunter/labeled_features_meiler2001new.csv

Outputs
-------
outputs/final/five_gene_biod2deep/final_multiseed/
    per_seed_predictions.csv
    per_seed_metrics.csv
    paired_deltas.csv
    aggregate_metrics.csv
    paired_delta_aggregate.csv
    win_counts.csv
    generalization_summary.csv
    per_gene_summary.csv
    reconstruction_qc.csv
    evaluation_summary.json

Important
---------
The script reconstructs the INTERNAL frozen validation predictions for every
seed and compares them with Stage 37A stored validation predictions before
accepting external predictions. This guards against silent preprocessing or
checkpoint incompatibility.

Run
---
python scripts/40d_evaluate_final_five_gene_multiseed.py
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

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


# =============================================================================
# Frozen configuration
# =============================================================================

PROTOCOL = "mutation_grouped"
SPLIT_SEED = 42
DEFAULT_SEEDS = [42, 43, 44, 45, 46]
STRENGTH = 0.2
THRESHOLD = 0.5

D2DEEP_DIM = 2200
H1 = 4096
H2 = 2048
DROPOUT = 0.3

CORE_REFINER_INPUT = 6
CORE_REFINER_HIDDEN = 8
CORE_ANCHOR_DIM = 4
EXPERT_HIDDEN = 8

GENE_ORDER = ["AR", "BRAF", "CHEK2", "PTEN", "TP53"]

PROPERTIES = [
    "steric_parameter",
    "polarizability",
    "volume",
    "hydrophobicity",
    "isoelectric_pt",
]

PHYS_COLS: List[str] = []
for prop in PROPERTIES:
    PHYS_COLS += [
        f"WT_{prop}",
        f"MUT_{prop}",
        f"DELTA_{prop}",
    ]

EVOL_CONT_COLS = [
    "gemme_variant_score",
    "gemme_mean",
]
CONF_COL = "local_confidence"

BURIAL_COL = "burial_weight"
PLDDT_COL = "plddt"

FINAL_GROUP_SPECS = {
    "evolution_semantics": {
        "standardized": [],
        "unit_interval": [],
        "binary": [],
        "categorical": [
            "variant_class",
            "residue_class",
        ],
    },
    "regional_context": {
        "standardized": [
            "gemme_segment_mean",
        ],
        "unit_interval": [
            "plddt_segment_mean",
        ],
        "binary": [],
        "categorical": [
            "gemme_segment_state",
            "plddt_segment_state",
        ],
    },
}

FINAL_EXPERT_NAMES = [
    "evolution_semantics",
    "regional_context",
]

METRICS = [
    "bce_loss",
    "roc_auc",
    "pr_auc",
    "f1",
    "mcc",
    "accuracy",
    "precision",
    "recall",
    "specificity",
]

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
STANDARD_AA = set("ARNDCQEGHILKMFPSTWYV")


# =============================================================================
# Frozen modules — exact architecture definitions
# =============================================================================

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


class EvolutionConditioner(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(
            3,
            1,
        )

    def forward(
        self,
        x,
        availability,
    ):
        return (
            availability
            * self.linear(x)
        )


class StructureReliabilityConditioner(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(
            1,
            1,
        )

    def forward(
        self,
        burial_z,
        reliability,
        availability,
    ):
        return (
            availability
            * reliability
            * self.linear(
                burial_z
            )
        )


class NoPairwiseCoreRefiner(nn.Module):
    def __init__(self):
        super().__init__()

        self.local_encoder = nn.Linear(
            CORE_REFINER_INPUT,
            CORE_REFINER_HIDDEN,
        )

        self.output = nn.Linear(
            CORE_REFINER_HIDDEN,
            1,
        )

    def forward(
        self,
        r_phys,
        r_evo,
        r_struct,
    ):
        zero = torch.zeros_like(
            r_phys
        )

        q = torch.cat(
            [
                r_phys,
                r_evo,
                r_struct,
                zero,
                zero,
                zero,
            ],
            dim=1,
        )

        h = torch.tanh(
            self.local_encoder(q)
        )

        return torch.tanh(
            self.output(h)
        )


class ScalarExpert(nn.Module):
    def __init__(
        self,
        input_dim,
    ):
        super().__init__()

        self.encoder = nn.Linear(
            input_dim,
            EXPERT_HIDDEN,
        )

        self.output = nn.Linear(
            EXPERT_HIDDEN,
            1,
        )

    def forward(
        self,
        x,
    ):
        h = torch.tanh(
            self.encoder(x)
        )

        return torch.tanh(
            self.output(h)
        )


class CompactTwoExpertAdaptive(nn.Module):
    """
    Exact Stage-37A compact_two_expert_adaptive architecture.
    """

    def __init__(
        self,
        group_dims: Dict[str, int],
    ):
        super().__init__()

        self.expert_names = list(
            FINAL_EXPERT_NAMES
        )

        self.experts = nn.ModuleDict({
            group: ScalarExpert(
                CORE_ANCHOR_DIM
                + group_dims[group]
            )
            for group
            in self.expert_names
        })

        self.gate = nn.Linear(
            CORE_ANCHOR_DIM,
            len(
                self.expert_names
            ),
        )

    def forward(
        self,
        core_anchor,
        group_inputs,
        return_details=False,
    ):
        expert_outputs = []

        for group in self.expert_names:
            x = torch.cat(
                [
                    core_anchor,
                    group_inputs[
                        group
                    ],
                ],
                dim=1,
            )

            expert_outputs.append(
                self.experts[
                    group
                ](x)
            )

        expert_outputs = torch.cat(
            expert_outputs,
            dim=1,
        )

        gates = torch.softmax(
            self.gate(
                core_anchor
            ),
            dim=1,
        )

        delta = torch.sum(
            gates
            * expert_outputs,
            dim=1,
            keepdim=True,
        )

        if return_details:
            return (
                delta,
                gates,
                expert_outputs,
            )

        return delta


# =============================================================================
# Generic helpers
# =============================================================================

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(
            __file__
        ).resolve().parents[
            1
        ],
    )

    ap.add_argument(
        "--model-seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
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


def seed_all(
    seed: int,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            seed
        )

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


def sigmoid_np(
    x,
):
    x = np.asarray(
        x,
        dtype=np.float64,
    )

    # Stable enough for the model-logit ranges expected here.
    return 1.0 / (
        1.0
        + np.exp(
            -x
        )
    )


def bce_logits(
    y,
    z,
) -> float:
    y = np.asarray(
        y,
        dtype=np.float64,
    )

    z = np.asarray(
        z,
        dtype=np.float64,
    )

    return float(
        np.mean(
            np.maximum(
                z,
                0,
            )
            - z * y
            + np.log1p(
                np.exp(
                    -np.abs(
                        z
                    )
                )
            )
        )
    )


def infer_logits(
    model,
    X,
    device,
    batch_size,
):
    model.eval()

    pieces = []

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

            z = model(
                xb
            ).squeeze(
                1
            )

            pieces.append(
                z.detach()
                .cpu()
                .numpy()
            )

    return np.concatenate(
        pieces
    ).astype(
        np.float64
    )


def to_col_tensor(
    x,
    device,
):
    return torch.from_numpy(
        np.asarray(
            x,
            dtype=np.float32,
        ).reshape(
            -1,
            1,
        )
    ).to(
        device
    )


def bool_to_float(
    series: pd.Series,
) -> np.ndarray:
    num = pd.to_numeric(
        series,
        errors="coerce",
    )

    if (
        num.notna().sum()
        == series.notna().sum()
    ):
        return (
            num.fillna(
                0
            ).to_numpy(
                np.float32
            )
            > 0
        ).astype(
            np.float32
        )

    true_set = {
        "true",
        "t",
        "yes",
        "y",
        "1",
    }

    false_set = {
        "false",
        "f",
        "no",
        "n",
        "0",
        "",
        "nan",
        "none",
        "<na>",
    }

    out = []

    for value in series:
        if pd.isna(
            value
        ):
            out.append(
                0.0
            )
            continue

        s = str(
            value
        ).strip().lower()

        if s in true_set:
            out.append(
                1.0
            )

        elif s in false_set:
            out.append(
                0.0
            )

        else:
            raise ValueError(
                f"Unknown boolean value in "
                f"{series.name}: {value!r}"
            )

    return np.asarray(
        out,
        dtype=np.float32,
    )


def mutation_key_series(
    df: pd.DataFrame,
) -> pd.Series:
    required = [
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
    ]

    missing = [
        c
        for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Cannot build mutation key; "
            f"missing columns: {missing}"
        )

    pos = pd.to_numeric(
        df[
            "position"
        ],
        errors="raise",
    ).astype(
        int
    ).astype(
        str
    )

    return (
        df[
            "uniprot"
        ]
        .astype(str)
        .str.strip()
        + "_"
        + df[
            "AA_orig"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
        + pos
        + df[
            "AA_targ"
        ]
        .astype(str)
        .str.upper()
        .str.strip()
    )


def get_train_val_indices(
    split_npz,
):
    return (
        split_npz[
            "mutation_train_idx"
        ].astype(
            np.int64
        ),
        split_npz[
            "mutation_val_idx"
        ].astype(
            np.int64
        ),
    )


# =============================================================================
# Metrics
# =============================================================================

def compute_metrics(
    y,
    p,
    z=None,
) -> Dict[str, float]:
    y = np.asarray(
        y,
        dtype=int,
    )

    p = np.asarray(
        p,
        dtype=float,
    )

    pred = (
        p >= THRESHOLD
    ).astype(
        int
    )

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[
            0,
            1,
        ],
    ).ravel()

    has_both = (
        len(
            np.unique(
                y
            )
        )
        == 2
    )

    result = {
        "n": int(
            len(
                y
            )
        ),
        "label0": int(
            (
                y == 0
            ).sum()
        ),
        "label1": int(
            (
                y == 1
            ).sum()
        ),
        "bce_loss": (
            bce_logits(
                y,
                z,
            )
            if z is not None
            else float(
                np.mean(
                    -(
                        y
                        * np.log(
                            np.clip(
                                p,
                                1e-7,
                                1 - 1e-7,
                            )
                        )
                        + (
                            1 - y
                        )
                        * np.log(
                            np.clip(
                                1 - p,
                                1e-7,
                                1 - 1e-7,
                            )
                        )
                    )
                )
            )
        ),
        "roc_auc": (
            float(
                roc_auc_score(
                    y,
                    p,
                )
            )
            if has_both
            else np.nan
        ),
        "pr_auc": (
            float(
                average_precision_score(
                    y,
                    p,
                )
            )
            if has_both
            else np.nan
        ),
        "f1": float(
            f1_score(
                y,
                pred,
                zero_division=0,
            )
        ),
        "mcc": float(
            matthews_corrcoef(
                y,
                pred,
            )
        ),
        "accuracy": float(
            accuracy_score(
                y,
                pred,
            )
        ),
        "precision": float(
            precision_score(
                y,
                pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y,
                pred,
                zero_division=0,
            )
        ),
        "specificity": float(
            tn / (
                tn + fp
            )
        ) if (
            tn + fp
        ) else np.nan,
        "tn": int(
            tn
        ),
        "fp": int(
            fp
        ),
        "fn": int(
            fn
        ),
        "tp": int(
            tp
        ),
    }

    return result


# =============================================================================
# PhysChem
# =============================================================================

def normalize_residue_name(
    value,
):
    s = str(
        value
    ).strip().upper()

    if (
        len(
            s
        )
        == 1
        and s
        in STANDARD_AA
    ):
        return s

    if s in THREE_TO_ONE:
        return THREE_TO_ONE[
            s
        ]

    return None


def load_prositehunter_table(
    path: Path,
):
    if not path.exists():
        raise FileNotFoundError(
            path
        )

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
            f"ProSiteHunter table missing: "
            f"{missing}"
        )

    x = df[
        required
    ].copy()

    x[
        "aa"
    ] = x[
        "residue"
    ].map(
        normalize_residue_name
    )

    x = x[
        x[
            "aa"
        ].notna()
    ].copy()

    if x[
        "aa"
    ].duplicated().any():
        raise ValueError(
            "Duplicate standard amino-acid "
            "rows in ProSiteHunter table."
        )

    for col in PROPERTIES:
        x[
            col
        ] = pd.to_numeric(
            x[
                col
            ],
            errors="raise",
        )

    table = (
        x.set_index(
            "aa"
        )[
            PROPERTIES
        ]
        .to_dict(
            orient="index"
        )
    )

    if set(
        table
    ) != STANDARD_AA:
        missing_aa = sorted(
            STANDARD_AA
            - set(
                table
            )
        )

        if missing_aa:
            raise ValueError(
                f"ProSiteHunter missing "
                f"amino acids: {missing_aa}"
            )

    return table


def build_physchem_raw(
    df: pd.DataFrame,
    table,
) -> np.ndarray:
    records = []

    for i, row in df.iterrows():
        wt = str(
            row[
                "AA_orig"
            ]
        ).strip().upper()

        mut = str(
            row[
                "AA_targ"
            ]
        ).strip().upper()

        if (
            wt not in table
            or mut not in table
        ):
            raise ValueError(
                f"Row {i}: unsupported amino acid "
                f"{wt}->{mut}"
            )

        rec = {}

        for prop in PROPERTIES:
            wt_value = float(
                table[
                    wt
                ][
                    prop
                ]
            )

            mut_value = float(
                table[
                    mut
                ][
                    prop
                ]
            )

            rec[
                f"WT_{prop}"
            ] = wt_value

            rec[
                f"MUT_{prop}"
            ] = mut_value

            rec[
                f"DELTA_{prop}"
            ] = (
                mut_value
                - wt_value
            )

        records.append(
            rec
        )

    out = pd.DataFrame(
        records,
        columns=PHYS_COLS,
    )

    arr = out.to_numpy(
        np.float64
    )

    if not np.isfinite(
        arr
    ).all():
        raise ValueError(
            "PhysChem external matrix "
            "contains NaN/Inf."
        )

    return arr


def extract_physchem_state(
    path: Path,
):
    obj = robust_torch_load(
        path,
        "cpu",
    )

    state = obj.get(
        "model_state_dict",
        obj,
    )

    candidates = [
        (
            key,
            tensor,
        )
        for key, tensor
        in state.items()
        if torch.is_tensor(
            tensor
        )
        and tuple(
            tensor.shape
        )
        == (
            1,
            15,
        )
    ]

    if len(
        candidates
    ) != 1:
        raise RuntimeError(
            "Could not uniquely identify "
            "PhysChem 15->1 layer."
        )

    weight_key, weight = candidates[
        0
    ]

    bias_key = (
        weight_key.rsplit(
            ".",
            1,
        )[0]
        + ".bias"
    )

    if bias_key not in state:
        raise RuntimeError(
            f"PhysChem bias missing: "
            f"{bias_key}"
        )

    return (
        weight.detach()
        .cpu()
        .numpy()
        .reshape(
            15
        )
        .astype(
            np.float64
        ),
        float(
            state[
                bias_key
            ]
            .detach()
            .cpu()
            .reshape(
                -1
            )[0]
            .item()
        ),
    )


# =============================================================================
# Evolution / structure preprocessing
# =============================================================================

def build_evolution_features_from_prep(
    df: pd.DataFrame,
    prep_path: Path,
):
    prep = json.loads(
        prep_path.read_text(
            encoding="utf-8"
        )
    )

    raw = (
        df[
            EVOL_CONT_COLS
        ]
        .apply(
            pd.to_numeric,
            errors="coerce",
        )
        .to_numpy(
            np.float64
        )
    )

    availability = (
        np.isfinite(
            raw
        )
        .all(
            axis=1
        )
        .astype(
            np.float32
        )
    )

    x = raw.copy()

    for j, col in enumerate(
        EVOL_CONT_COLS
    ):
        info = prep[
            "fields"
        ][
            col
        ]

        median = float(
            info[
                "median_for_missing"
            ]
        )

        mean = float(
            info[
                "mean"
            ]
        )

        std = max(
            float(
                info[
                    "std"
                ]
            ),
            1e-12,
        )

        miss = ~np.isfinite(
            x[
                :,
                j,
            ]
        )

        x[
            miss,
            j,
        ] = median

        x[
            :,
            j,
        ] = (
            x[
                :,
                j,
            ]
            - mean
        ) / std

    confidence = bool_to_float(
        df[
            CONF_COL
        ]
    )

    X = np.column_stack(
        [
            x,
            confidence,
        ]
    ).astype(
        np.float32
    )

    return (
        X,
        availability,
    )


def apply_plddt_mode(
    raw,
    mode: str,
    name: str,
):
    x = np.asarray(
        raw,
        dtype=np.float64,
    ).copy()

    if mode == "already_0_1":
        pass

    elif mode == "divided_by_100":
        x /= 100.0

    elif mode == "unknown":
        finite = x[
            np.isfinite(
                x
            )
        ]

        if len(
            finite
        ):
            max_value = float(
                finite.max()
            )

            if max_value <= 1.5:
                pass
            elif max_value <= 100.5:
                x /= 100.0
            else:
                raise ValueError(
                    f"Unexpected {name} "
                    f"range max={max_value}"
                )

    else:
        raise ValueError(
            f"Unknown pLDDT scale mode: "
            f"{mode}"
        )

    return np.clip(
        x,
        0.0,
        1.0,
    )


def build_structure_features_from_prep(
    df: pd.DataFrame,
    prep_path: Path,
):
    prep = json.loads(
        prep_path.read_text(
            encoding="utf-8"
        )
    )

    burial_raw = pd.to_numeric(
        df[
            BURIAL_COL
        ],
        errors="coerce",
    ).to_numpy(
        np.float64
    )

    plddt_raw = pd.to_numeric(
        df[
            PLDDT_COL
        ],
        errors="coerce",
    ).to_numpy(
        np.float64
    )

    plddt = apply_plddt_mode(
        plddt_raw,
        str(
            prep.get(
                "plddt_scale_mode",
                "unknown",
            )
        ),
        PLDDT_COL,
    )

    availability = (
        np.isfinite(
            burial_raw
        )
        & np.isfinite(
            plddt
        )
    ).astype(
        np.float32
    )

    median = float(
        prep[
            "burial_training_median"
        ]
    )

    mean = float(
        prep[
            "burial_training_mean"
        ]
    )

    std = max(
        float(
            prep[
                "burial_training_std"
            ]
        ),
        1e-12,
    )

    burial = burial_raw.copy()

    burial[
        ~np.isfinite(
            burial
        )
    ] = median

    burial_z = (
        (
            burial
            - mean
        )
        / std
    ).astype(
        np.float32
    ).reshape(
        -1,
        1,
    )

    plddt[
        ~np.isfinite(
            plddt
        )
    ] = 0.0

    reliability = plddt.astype(
        np.float32
    ).reshape(
        -1,
        1,
    )

    return (
        burial_z,
        reliability,
        availability,
    )


# =============================================================================
# Exact Stage-37A semantic preprocessing
# =============================================================================

def infer_unit_interval_mode(
    raw,
    name,
):
    x = np.asarray(
        raw,
        dtype=np.float64,
    )

    finite = x[
        np.isfinite(
            x
        )
    ]

    if len(
        finite
    ) == 0:
        return "unknown"

    max_value = float(
        finite.max()
    )

    if max_value <= 1.5:
        return "already_0_1"

    if max_value <= 100.5:
        return "divided_by_100"

    raise ValueError(
        f"Unexpected {name} range "
        f"max={max_value}"
    )


def fit_semantic_preprocessor(
    training_pool: pd.DataFrame,
    train_idx: np.ndarray,
):
    """
    Reproduce Stage 37A preprocessing decisions using TRAINING data only
    where Stage 37A did so.

    For unit-interval fields, Stage 37A only inferred physical scale
    ([0,1] vs [0,100]); no distributional fitting was performed.
    """
    prep: Dict[str, Any] = {}

    for group_name, spec in FINAL_GROUP_SPECS.items():
        gprep = {
            "standardized": {},
            "unit_interval": {},
            "binary": [],
            "categorical": {},
        }

        for col in spec[
            "standardized"
        ]:
            raw = pd.to_numeric(
                training_pool[
                    col
                ],
                errors="coerce",
            ).to_numpy(
                np.float64
            )

            observed = raw[
                train_idx
            ]

            observed = observed[
                np.isfinite(
                    observed
                )
            ]

            if len(
                observed
            ) == 0:
                raise ValueError(
                    f"No finite training "
                    f"values for {col}"
                )

            median = float(
                np.median(
                    observed
                )
            )

            mean = float(
                np.mean(
                    observed
                )
            )

            std = float(
                np.std(
                    observed
                )
            )

            if (
                not np.isfinite(
                    std
                )
                or std < 1e-12
            ):
                std = 1.0

            gprep[
                "standardized"
            ][
                col
            ] = {
                "median": median,
                "mean": mean,
                "std": std,
            }

        for col in spec[
            "unit_interval"
        ]:
            raw = pd.to_numeric(
                training_pool[
                    col
                ],
                errors="coerce",
            ).to_numpy(
                np.float64
            )

            gprep[
                "unit_interval"
            ][
                col
            ] = {
                "scale_mode": (
                    infer_unit_interval_mode(
                        raw,
                        col,
                    )
                )
            }

        for col in spec[
            "binary"
        ]:
            gprep[
                "binary"
            ].append(
                col
            )

        for col in spec[
            "categorical"
        ]:
            raw = (
                training_pool[
                    col
                ]
                .astype(
                    "string"
                )
                .fillna(
                    "__MISSING__"
                )
                .astype(
                    str
                )
                .to_numpy()
            )

            categories = sorted(
                set(
                    raw[
                        train_idx
                    ].tolist()
                )
            )

            if (
                "__MISSING__"
                not in categories
            ):
                categories.append(
                    "__MISSING__"
                )

            if (
                "__UNK__"
                not in categories
            ):
                categories.append(
                    "__UNK__"
                )

            gprep[
                "categorical"
            ][
                col
            ] = {
                "categories": categories,
            }

        prep[
            group_name
        ] = gprep

    return prep


def transform_semantic_groups(
    df: pd.DataFrame,
    prep: Dict[str, Any],
):
    matrices = {}
    names = {}

    for group_name, spec in FINAL_GROUP_SPECS.items():
        gprep = prep[
            group_name
        ]

        parts = []
        feature_names = []

        for col in spec[
            "standardized"
        ]:
            raw = pd.to_numeric(
                df[
                    col
                ],
                errors="coerce",
            ).to_numpy(
                np.float64
            )

            info = gprep[
                "standardized"
            ][
                col
            ]

            median = float(
                info[
                    "median"
                ]
            )

            mean = float(
                info[
                    "mean"
                ]
            )

            std = max(
                float(
                    info[
                        "std"
                    ]
                ),
                1e-12,
            )

            missing = (
                ~np.isfinite(
                    raw
                )
            ).astype(
                np.float32
            )

            filled = raw.copy()

            filled[
                ~np.isfinite(
                    filled
                )
            ] = median

            z = (
                (
                    filled
                    - mean
                )
                / std
            ).astype(
                np.float32
            )

            parts += [
                z.reshape(
                    -1,
                    1,
                ),
                missing.reshape(
                    -1,
                    1,
                ),
            ]

            feature_names += [
                f"{col}_z",
                f"{col}_missing",
            ]

        for col in spec[
            "unit_interval"
        ]:
            raw = pd.to_numeric(
                df[
                    col
                ],
                errors="coerce",
            ).to_numpy(
                np.float64
            )

            mode = str(
                gprep[
                    "unit_interval"
                ][
                    col
                ][
                    "scale_mode"
                ]
            )

            x01 = apply_plddt_mode(
                raw,
                mode,
                col,
            )

            missing = (
                ~np.isfinite(
                    x01
                )
            ).astype(
                np.float32
            )

            x01[
                ~np.isfinite(
                    x01
                )
            ] = 0.0

            parts += [
                x01.astype(
                    np.float32
                ).reshape(
                    -1,
                    1,
                ),
                missing.reshape(
                    -1,
                    1,
                ),
            ]

            feature_names += [
                f"{col}_01",
                f"{col}_missing",
            ]

        for col in spec[
            "binary"
        ]:
            x = bool_to_float(
                df[
                    col
                ]
            )

            parts.append(
                x.reshape(
                    -1,
                    1,
                )
            )

            feature_names.append(
                col
            )

        for col in spec[
            "categorical"
        ]:
            raw = (
                df[
                    col
                ]
                .astype(
                    "string"
                )
                .fillna(
                    "__MISSING__"
                )
                .astype(
                    str
                )
                .to_numpy()
            )

            categories = list(
                gprep[
                    "categorical"
                ][
                    col
                ][
                    "categories"
                ]
            )

            lookup = {
                category: i
                for i, category
                in enumerate(
                    categories
                )
            }

            onehot = np.zeros(
                (
                    len(
                        df
                    ),
                    len(
                        categories
                    ),
                ),
                dtype=np.float32,
            )

            for i, value in enumerate(
                raw
            ):
                key = (
                    value
                    if value in lookup
                    else "__UNK__"
                )

                onehot[
                    i,
                    lookup[
                        key
                    ],
                ] = 1.0

            parts.append(
                onehot
            )

            feature_names += [
                f"{col}={category}"
                for category
                in categories
            ]

        if not parts:
            raise RuntimeError(
                f"No semantic features "
                f"produced for {group_name}"
            )

        matrices[
            group_name
        ] = np.concatenate(
            parts,
            axis=1,
        ).astype(
            np.float32
        )

        names[
            group_name
        ] = feature_names

    return (
        matrices,
        names,
    )


# =============================================================================
# Input alignment
# =============================================================================

def load_external_inputs(
    root: Path,
):
    feature_npz = (
        root
        / "data/features/d2deep/external/five_gene_clinvar"
        / "five_gene_clean_2200.npz"
    )

    feature_meta_path = (
        root
        / "data/features/d2deep/external/five_gene_clinvar"
        / "five_gene_clean_features_with_official_outputs.csv"
    )

    context_path = (
        root
        / "data/processed/external/five_gene_clinvar"
        / "five_gene_biod2deep_final_input_table.csv"
    )

    for path in [
        feature_npz,
        feature_meta_path,
        context_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    d = np.load(
        feature_npz
    )

    if "X" not in d.files:
        raise KeyError(
            f"{feature_npz} has no X array."
        )

    X_external = d[
        "X"
    ].astype(
        np.float32
    )

    feature_meta = pd.read_csv(
        feature_meta_path
    ).reset_index(
        drop=True
    )

    context = pd.read_csv(
        context_path
    ).reset_index(
        drop=True
    )

    if X_external.shape != (
        len(
            feature_meta
        ),
        D2DEEP_DIM,
    ):
        raise ValueError(
            f"External D2Deep feature/meta mismatch: "
            f"{X_external.shape} vs "
            f"{len(feature_meta)}"
        )

    if len(
        feature_meta
    ) != 594:
        raise ValueError(
            f"Expected 594 external rows, "
            f"got {len(feature_meta)}"
        )

    if not np.isfinite(
        X_external
    ).all():
        raise ValueError(
            "External D2Deep matrix "
            "contains NaN/Inf."
        )

    feature_meta = feature_meta.copy()
    context = context.copy()

    feature_meta[
        "_mutation_key"
    ] = mutation_key_series(
        feature_meta
    )

    if "mutation_key" in context.columns:
        context[
            "_mutation_key"
        ] = context[
            "mutation_key"
        ].astype(
            str
        ).str.strip()
    else:
        context[
            "_mutation_key"
        ] = mutation_key_series(
            context
        )

    if context[
        "_mutation_key"
    ].duplicated().any():
        raise ValueError(
            "Five-gene final context contains "
            "duplicate mutation keys."
        )

    # Reorder final context to exact D2Deep feature order.
    aligned = feature_meta[
        [
            "_mutation_key"
        ]
    ].merge(
        context,
        on="_mutation_key",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if len(
        aligned
    ) != 594:
        raise AssertionError(
            "External context merge changed "
            "row count."
        )

    required_context = [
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
        "generalization_membership",
    ]

    missing = [
        c
        for c in required_context
        if c not in aligned.columns
    ]

    if missing:
        raise ValueError(
            f"Aligned final context missing: "
            f"{missing}"
        )

    # Identity and label consistency.
    if "binary_label" not in feature_meta.columns:
        raise ValueError(
            "External feature metadata lacks "
            "binary_label."
        )

    y_meta = pd.to_numeric(
        feature_meta[
            "binary_label"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    if "binary_label" in aligned.columns:
        y_context = pd.to_numeric(
            aligned[
                "binary_label"
            ],
            errors="raise",
        ).to_numpy(
            np.int64
        )

        if not np.array_equal(
            y_meta,
            y_context,
        ):
            raise AssertionError(
                "Feature metadata and final "
                "context labels differ."
            )

    # Put canonical display metadata in the aligned frame.
    for col in [
        "source_gene",
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
    ]:
        if (
            col not in aligned.columns
            and col in feature_meta.columns
        ):
            aligned[
                col
            ] = feature_meta[
                col
            ].to_numpy()

    aligned[
        "binary_label"
    ] = y_meta

    aligned[
        "mutation_key"
    ] = feature_meta[
        "_mutation_key"
    ].to_numpy()

    return (
        X_external,
        aligned,
        feature_meta_path,
        context_path,
    )


# =============================================================================
# One frozen seed
# =============================================================================

def checkpoint_paths(
    root: Path,
    seed: int,
):
    tag = (
        f"{PROTOCOL}_"
        f"split{SPLIT_SEED}_"
        f"model{seed}"
    )

    d2_dir = (
        root
        / "outputs/training_v2/original_d2deep"
        / tag
    )

    phys_dir = (
        root
        / "outputs/training_v3/physchem_linear_residual"
        / tag
    )

    evo_dir = (
        root
        / "outputs/final"
        / f"seed{seed}"
        / "proteocast_local_evolution"
        / tag
    )

    struct_dir = (
        root
        / "outputs/final"
        / f"seed{seed}"
        / "proteocast_structure_v2"
        / tag
    )

    core_dir = (
        root
        / "outputs/final"
        / f"seed{seed}"
        / "fusion_architecture_multiseed"
        / f"{PROTOCOL}_split{SPLIT_SEED}"
        / "no_pairwise"
        / f"refiner_seed{seed}"
    )

    semantic_dir = (
        root
        / "outputs/final"
        / f"seed{seed}"
        / "compact_semantic_architecture"
        / tag
        / "compact_two_expert_adaptive"
        / f"seed{seed}"
    )

    paths = {
        "d2_ckpt": (
            d2_dir
            / "best_model.pt"
        ),
        "d2_val": (
            d2_dir
            / "validation_predictions.csv"
        ),
        "phys_ckpt": (
            phys_dir
            / "best_model.pt"
        ),
        "evo_ckpt": (
            evo_dir
            / "best_evolution_conditioner.pt"
        ),
        "evo_prep": (
            evo_dir
            / "evolution_preprocessing.json"
        ),
        "struct_ckpt": (
            struct_dir
            / "best_structure_reliability_conditioner.pt"
        ),
        "struct_prep": (
            struct_dir
            / "structure_preprocessing.json"
        ),
        "core_ckpt": (
            core_dir
            / "best_model.pt"
        ),
        "semantic_ckpt": (
            semantic_dir
            / "best_model.pt"
        ),
        "semantic_val": (
            semantic_dir
            / "validation_predictions.csv"
        ),
    }

    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"seed={seed} missing {name}: "
                f"{path}"
            )

    return paths


def compute_frozen_pipeline(
    *,
    seed: int,
    root: Path,
    training_pool: pd.DataFrame,
    X_training: np.ndarray,
    y_training: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    X_external: np.ndarray,
    external_df: pd.DataFrame,
    external_phys_raw: np.ndarray,
    device,
    batch_size: int,
    tolerance: float,
):
    paths = checkpoint_paths(
        root,
        seed,
    )

    seed_all(
        seed
    )

    # -------------------------------------------------------------------------
    # D2Deep
    # -------------------------------------------------------------------------

    d2_model = OriginalD2Deep().to(
        device
    )

    d2_obj = robust_torch_load(
        paths[
            "d2_ckpt"
        ],
        device,
    )

    d2_model.load_state_dict(
        d2_obj[
            "model_state_dict"
        ],
        strict=True,
    )

    z_d2_train = infer_logits(
        d2_model,
        X_training,
        device,
        batch_size,
    )

    z_d2_ext = infer_logits(
        d2_model,
        X_external,
        device,
        batch_size,
    )

    # -------------------------------------------------------------------------
    # PhysChem
    # -------------------------------------------------------------------------

    train_phys_raw = (
        training_pool[
            PHYS_COLS
        ]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .to_numpy(
            np.float64
        )
    )

    scaler = StandardScaler().fit(
        train_phys_raw[
            train_idx
        ]
    )

    train_phys = scaler.transform(
        train_phys_raw
    )

    ext_phys = scaler.transform(
        external_phys_raw
    )

    w_phys, b_phys = extract_physchem_state(
        paths[
            "phys_ckpt"
        ]
    )

    r_phys_train = (
        train_phys
        @ w_phys
        + b_phys
    )

    r_phys_ext = (
        ext_phys
        @ w_phys
        + b_phys
    )

    # -------------------------------------------------------------------------
    # Evolution
    # -------------------------------------------------------------------------

    X_evo_train, evo_avail_train = (
        build_evolution_features_from_prep(
            training_pool,
            paths[
                "evo_prep"
            ],
        )
    )

    X_evo_ext, evo_avail_ext = (
        build_evolution_features_from_prep(
            external_df,
            paths[
                "evo_prep"
            ],
        )
    )

    evo_model = EvolutionConditioner().to(
        device
    )

    evo_obj = robust_torch_load(
        paths[
            "evo_ckpt"
        ],
        device,
    )

    evo_model.load_state_dict(
        evo_obj[
            "model_state_dict"
        ],
        strict=True,
    )

    evo_model.eval()

    with torch.no_grad():
        r_evo_train = (
            evo_model(
                torch.from_numpy(
                    X_evo_train
                ).to(
                    device
                ),
                torch.from_numpy(
                    evo_avail_train
                    .reshape(
                        -1,
                        1,
                    )
                ).to(
                    device
                ),
            )
            .squeeze(
                1
            )
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

        r_evo_ext = (
            evo_model(
                torch.from_numpy(
                    X_evo_ext
                ).to(
                    device
                ),
                torch.from_numpy(
                    evo_avail_ext
                    .reshape(
                        -1,
                        1,
                    )
                ).to(
                    device
                ),
            )
            .squeeze(
                1
            )
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

    # -------------------------------------------------------------------------
    # Structure
    # -------------------------------------------------------------------------

    (
        burial_train,
        plddt_train,
        struct_avail_train,
    ) = build_structure_features_from_prep(
        training_pool,
        paths[
            "struct_prep"
        ],
    )

    (
        burial_ext,
        plddt_ext,
        struct_avail_ext,
    ) = build_structure_features_from_prep(
        external_df,
        paths[
            "struct_prep"
        ],
    )

    struct_model = (
        StructureReliabilityConditioner()
        .to(
            device
        )
    )

    struct_obj = robust_torch_load(
        paths[
            "struct_ckpt"
        ],
        device,
    )

    struct_model.load_state_dict(
        struct_obj[
            "model_state_dict"
        ],
        strict=True,
    )

    struct_model.eval()

    with torch.no_grad():
        r_struct_train = (
            struct_model(
                torch.from_numpy(
                    burial_train
                ).to(
                    device
                ),
                torch.from_numpy(
                    plddt_train
                ).to(
                    device
                ),
                torch.from_numpy(
                    struct_avail_train
                    .reshape(
                        -1,
                        1,
                    )
                ).to(
                    device
                ),
            )
            .squeeze(
                1
            )
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

        r_struct_ext = (
            struct_model(
                torch.from_numpy(
                    burial_ext
                ).to(
                    device
                ),
                torch.from_numpy(
                    plddt_ext
                ).to(
                    device
                ),
                torch.from_numpy(
                    struct_avail_ext
                    .reshape(
                        -1,
                        1,
                    )
                ).to(
                    device
                ),
            )
            .squeeze(
                1
            )
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

    # -------------------------------------------------------------------------
    # No-Pairwise Core
    # -------------------------------------------------------------------------

    core_model = NoPairwiseCoreRefiner().to(
        device
    )

    core_obj = robust_torch_load(
        paths[
            "core_ckpt"
        ],
        device,
    )

    core_model.load_state_dict(
        core_obj[
            "model_state_dict"
        ],
        strict=True,
    )

    core_model.eval()

    with torch.no_grad():
        delta_core_train = (
            core_model(
                to_col_tensor(
                    r_phys_train,
                    device,
                ),
                to_col_tensor(
                    r_evo_train,
                    device,
                ),
                to_col_tensor(
                    r_struct_train,
                    device,
                ),
            )
            .squeeze(
                1
            )
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

        delta_core_ext = (
            core_model(
                to_col_tensor(
                    r_phys_ext,
                    device,
                ),
                to_col_tensor(
                    r_evo_ext,
                    device,
                ),
                to_col_tensor(
                    r_struct_ext,
                    device,
                ),
            )
            .squeeze(
                1
            )
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
        )

    r_core_train = (
        r_phys_train
        + r_evo_train
        + r_struct_train
        + delta_core_train
    )

    r_core_ext = (
        r_phys_ext
        + r_evo_ext
        + r_struct_ext
        + delta_core_ext
    )

    # -------------------------------------------------------------------------
    # Final semantic preprocessing
    # -------------------------------------------------------------------------

    semantic_prep = fit_semantic_preprocessor(
        training_pool,
        train_idx,
    )

    (
        semantic_train,
        semantic_feature_names,
    ) = transform_semantic_groups(
        training_pool,
        semantic_prep,
    )

    (
        semantic_ext,
        semantic_feature_names_ext,
    ) = transform_semantic_groups(
        external_df,
        semantic_prep,
    )

    for group in FINAL_EXPERT_NAMES:
        if (
            semantic_feature_names[
                group
            ]
            != semantic_feature_names_ext[
                group
            ]
        ):
            raise AssertionError(
                f"Semantic feature order mismatch "
                f"for {group}"
            )

    group_dims = {
        group: int(
            semantic_train[
                group
            ].shape[
                1
            ]
        )
        for group in FINAL_EXPERT_NAMES
    }

    # -------------------------------------------------------------------------
    # Final compact semantic model
    # -------------------------------------------------------------------------

    semantic_model = (
        CompactTwoExpertAdaptive(
            group_dims
        )
        .to(
            device
        )
    )

    semantic_obj = robust_torch_load(
        paths[
            "semantic_ckpt"
        ],
        device,
    )

    if (
        semantic_obj.get(
            "variant"
        )
        is not None
        and semantic_obj[
            "variant"
        ]
        != "compact_two_expert_adaptive"
    ):
        raise AssertionError(
            f"Unexpected semantic variant in "
            f"checkpoint seed {seed}: "
            f"{semantic_obj['variant']}"
        )

    semantic_model.load_state_dict(
        semantic_obj[
            "model_state_dict"
        ],
        strict=True,
    )

    semantic_model.eval()

    core_anchor_train = np.column_stack(
        [
            r_phys_train,
            r_evo_train,
            r_struct_train,
            delta_core_train,
        ]
    ).astype(
        np.float32
    )

    core_anchor_ext = np.column_stack(
        [
            r_phys_ext,
            r_evo_ext,
            r_struct_ext,
            delta_core_ext,
        ]
    ).astype(
        np.float32
    )

    group_train_t = {
        group: torch.from_numpy(
            semantic_train[
                group
            ]
        ).to(
            device
        )
        for group in FINAL_EXPERT_NAMES
    }

    group_ext_t = {
        group: torch.from_numpy(
            semantic_ext[
                group
            ]
        ).to(
            device
        )
        for group in FINAL_EXPERT_NAMES
    }

    with torch.no_grad():
        (
            delta_sem_train_t,
            gates_train_t,
            experts_train_t,
        ) = semantic_model(
            torch.from_numpy(
                core_anchor_train
            ).to(
                device
            ),
            group_train_t,
            return_details=True,
        )

        (
            delta_sem_ext_t,
            gates_ext_t,
            experts_ext_t,
        ) = semantic_model(
            torch.from_numpy(
                core_anchor_ext
            ).to(
                device
            ),
            group_ext_t,
            return_details=True,
        )

    delta_sem_train = (
        delta_sem_train_t
        .squeeze(
            1
        )
        .cpu()
        .numpy()
        .astype(
            np.float64
        )
    )

    delta_sem_ext = (
        delta_sem_ext_t
        .squeeze(
            1
        )
        .cpu()
        .numpy()
        .astype(
            np.float64
        )
    )

    gates_train = (
        gates_train_t
        .cpu()
        .numpy()
        .astype(
            np.float64
        )
    )

    gates_ext = (
        gates_ext_t
        .cpu()
        .numpy()
        .astype(
            np.float64
        )
    )

    experts_ext = (
        experts_ext_t
        .cpu()
        .numpy()
        .astype(
            np.float64
        )
    )

    z_final_train = (
        z_d2_train
        + STRENGTH
        * np.tanh(
            r_core_train
            + delta_sem_train
        )
    )

    z_final_ext = (
        z_d2_ext
        + STRENGTH
        * np.tanh(
            r_core_ext
            + delta_sem_ext
        )
    )

    p_d2_ext = sigmoid_np(
        z_d2_ext
    )

    p_final_ext = sigmoid_np(
        z_final_ext
    )

    # -------------------------------------------------------------------------
    # Strong reconstruction checks against stored internal validation.
    # -------------------------------------------------------------------------

    d2_stored = pd.read_csv(
        paths[
            "d2_val"
        ]
    )

    d2_idx = pd.to_numeric(
        d2_stored[
            "training_row_index"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    d2_prob_stored = pd.to_numeric(
        d2_stored[
            "probability"
        ],
        errors="raise",
    ).to_numpy(
        float
    )

    d2_reconstruction_error = float(
        np.max(
            np.abs(
                sigmoid_np(
                    z_d2_train[
                        d2_idx
                    ]
                )
                - d2_prob_stored
            )
        )
    )

    semantic_stored = pd.read_csv(
        paths[
            "semantic_val"
        ]
    )

    semantic_idx = pd.to_numeric(
        semantic_stored[
            "training_row_index"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    semantic_prob_stored = pd.to_numeric(
        semantic_stored[
            "probability"
        ],
        errors="raise",
    ).to_numpy(
        float
    )

    final_reconstruction_error = float(
        np.max(
            np.abs(
                sigmoid_np(
                    z_final_train[
                        semantic_idx
                    ]
                )
                - semantic_prob_stored
            )
        )
    )

    if (
        d2_reconstruction_error
        > tolerance
    ):
        raise AssertionError(
            f"seed={seed}: D2Deep "
            f"reconstruction error "
            f"{d2_reconstruction_error:.8g} "
            f"> {tolerance}"
        )

    if (
        final_reconstruction_error
        > tolerance
    ):
        raise AssertionError(
            f"seed={seed}: final BioD2Deep "
            f"reconstruction error "
            f"{final_reconstruction_error:.8g} "
            f"> {tolerance}"
        )

    # All external context is expected complete after Stage 40B.
    if (
        int(
            evo_avail_ext.sum()
        )
        != len(
            external_df
        )
    ):
        raise AssertionError(
            f"seed={seed}: external "
            f"evolution availability "
            f"{int(evo_avail_ext.sum())}/"
            f"{len(external_df)}"
        )

    if (
        int(
            struct_avail_ext.sum()
        )
        != len(
            external_df
        )
    ):
        raise AssertionError(
            f"seed={seed}: external "
            f"structure availability "
            f"{int(struct_avail_ext.sum())}/"
            f"{len(external_df)}"
        )

    result = {
        "z_d2": z_d2_ext,
        "p_d2": p_d2_ext,
        "r_phys": r_phys_ext,
        "r_evo": r_evo_ext,
        "r_struct": r_struct_ext,
        "delta_core": delta_core_ext,
        "r_core": r_core_ext,
        "delta_semantic": delta_sem_ext,
        "z_final": z_final_ext,
        "p_final": p_final_ext,
        "gate_evolution": gates_ext[
            :,
            0,
        ],
        "gate_region": gates_ext[
            :,
            1,
        ],
        "expert_evolution": experts_ext[
            :,
            0,
        ],
        "expert_region": experts_ext[
            :,
            1,
        ],
        "semantic_feature_names": (
            semantic_feature_names
        ),
        "reconstruction": {
            "seed": int(
                seed
            ),
            "d2deep_validation_max_abs_error": (
                d2_reconstruction_error
            ),
            "final_validation_max_abs_error": (
                final_reconstruction_error
            ),
            "external_evolution_available": int(
                evo_avail_ext.sum()
            ),
            "external_structure_available": int(
                struct_avail_ext.sum()
            ),
        },
    }

    return result


# =============================================================================
# Evaluation scopes / aggregation
# =============================================================================

def evaluation_scopes(
    df: pd.DataFrame,
) -> Dict[str, np.ndarray]:
    scopes: Dict[
        str,
        np.ndarray,
    ] = {}

    scopes[
        "all_594"
    ] = np.ones(
        len(
            df
        ),
        dtype=bool,
    )

    membership = (
        df[
            "generalization_membership"
        ]
        .astype(str)
        .str.strip()
    )

    scopes[
        "seen_mutation_133"
    ] = (
        membership
        == "seen_protein_seen_mutation"
    ).to_numpy(
        dtype=bool
    )

    scopes[
        "unseen_mutation_461"
    ] = (
        membership
        == "seen_protein_unseen_mutation"
    ).to_numpy(
        dtype=bool
    )

    genes = (
        df[
            "source_gene"
        ]
        .astype(str)
        .str.strip()
    )

    for gene in GENE_ORDER:
        scopes[
            f"gene_{gene}"
        ] = (
            genes
            == gene
        ).to_numpy(
            dtype=bool
        )

    return scopes


def metric_rows_for_seed(
    *,
    seed: int,
    y: np.ndarray,
    z_d2: np.ndarray,
    p_d2: np.ndarray,
    z_final: np.ndarray,
    p_final: np.ndarray,
    scopes: Dict[str, np.ndarray],
):
    metric_rows = []
    delta_rows = []

    for scope_name, mask in scopes.items():
        if not mask.any():
            continue

        d2 = compute_metrics(
            y[
                mask
            ],
            p_d2[
                mask
            ],
            z=z_d2[
                mask
            ],
        )

        bio = compute_metrics(
            y[
                mask
            ],
            p_final[
                mask
            ],
            z=z_final[
                mask
            ],
        )

        metric_rows.append({
            "seed": int(
                seed
            ),
            "scope": scope_name,
            "model": "D2Deep",
            **d2,
        })

        metric_rows.append({
            "seed": int(
                seed
            ),
            "scope": scope_name,
            "model": "BioD2Deep_Compact",
            **bio,
        })

        row = {
            "seed": int(
                seed
            ),
            "scope": scope_name,
            "n": int(
                mask.sum()
            ),
            "label0": int(
                (
                    y[
                        mask
                    ]
                    == 0
                ).sum()
            ),
            "label1": int(
                (
                    y[
                        mask
                    ]
                    == 1
                ).sum()
            ),
        }

        for metric in METRICS:
            row[
                f"delta_{metric}"
            ] = (
                bio[
                    metric
                ]
                - d2[
                    metric
                ]
            )

        delta_rows.append(
            row
        )

    return (
        metric_rows,
        delta_rows,
    )


def aggregate_absolute(
    per_seed: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for (
        scope,
        model,
    ), sub in per_seed.groupby(
        [
            "scope",
            "model",
        ],
        sort=False,
    ):
        row = {
            "scope": scope,
            "model": model,
            "n_seeds": int(
                sub[
                    "seed"
                ].nunique()
            ),
            "n": int(
                sub[
                    "n"
                ].iloc[
                    0
                ]
            ),
            "label0": int(
                sub[
                    "label0"
                ].iloc[
                    0
                ]
            ),
            "label1": int(
                sub[
                    "label1"
                ].iloc[
                    0
                ]
            ),
        }

        for metric in METRICS:
            values = pd.to_numeric(
                sub[
                    metric
                ],
                errors="coerce",
            )

            row[
                f"{metric}_mean"
            ] = float(
                values.mean()
            )

            row[
                f"{metric}_sd"
            ] = float(
                values.std(
                    ddof=1
                )
            )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def aggregate_deltas(
    deltas: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for scope, sub in deltas.groupby(
        "scope",
        sort=False,
    ):
        row = {
            "scope": scope,
            "n_seeds": int(
                sub[
                    "seed"
                ].nunique()
            ),
            "n": int(
                sub[
                    "n"
                ].iloc[
                    0
                ]
            ),
            "label0": int(
                sub[
                    "label0"
                ].iloc[
                    0
                ]
            ),
            "label1": int(
                sub[
                    "label1"
                ].iloc[
                    0
                ]
            ),
        }

        for metric in METRICS:
            values = pd.to_numeric(
                sub[
                    f"delta_{metric}"
                ],
                errors="coerce",
            )

            row[
                f"delta_{metric}_mean"
            ] = float(
                values.mean()
            )

            row[
                f"delta_{metric}_sd"
            ] = float(
                values.std(
                    ddof=1
                )
            )

        rows.append(
            row
        )

    return pd.DataFrame(
        rows
    )


def build_win_counts(
    deltas: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for scope, sub in deltas.groupby(
        "scope",
        sort=False,
    ):
        for metric in METRICS:
            x = pd.to_numeric(
                sub[
                    f"delta_{metric}"
                ],
                errors="coerce",
            ).dropna()

            if metric == "bce_loss":
                bio_wins = int(
                    (
                        x < -1e-12
                    ).sum()
                )
                d2_wins = int(
                    (
                        x > 1e-12
                    ).sum()
                )
            else:
                bio_wins = int(
                    (
                        x > 1e-12
                    ).sum()
                )
                d2_wins = int(
                    (
                        x < -1e-12
                    ).sum()
                )

            ties = int(
                len(
                    x
                )
                - bio_wins
                - d2_wins
            )

            rows.append({
                "scope": scope,
                "metric": metric,
                "biod2deep_wins": bio_wins,
                "d2deep_wins": d2_wins,
                "ties": ties,
                "n_valid_seeds": int(
                    len(
                        x
                    )
                ),
            })

    return pd.DataFrame(
        rows
    )


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()

    root = args.project_root.resolve()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print()
    print("=" * 180)
    print(
        "STAGE 40D — FINAL FIVE-GENE MULTI-SEED FROZEN BIOD2DEEP EVALUATION"
    )
    print("=" * 180)
    print(
        f"Device:       {device}"
    )
    print(
        f"Protocol:     {PROTOCOL}"
    )
    print(
        f"Split seed:   {SPLIT_SEED}"
    )
    print(
        f"Model seeds:  {args.model_seeds}"
    )
    print(
        f"Strength:     {STRENGTH}"
    )
    print(
        f"Threshold:    {THRESHOLD}"
    )
    print(
        "External policy: frozen inference only; no tuning/calibration."
    )

    # -------------------------------------------------------------------------
    # Inputs
    # -------------------------------------------------------------------------

    training_pool_path = (
        root
        / "data/processed/training"
        / "d2deep_training_pool_2200.csv"
    )

    training_feature_path = (
        root
        / "data/features/d2deep"
        / "d2deep_official_2200.npz"
    )

    split_path = (
        root
        / "data/processed/splits"
        / f"d2deep_split_indices_seed{SPLIT_SEED}.npz"
    )

    prosite_path = (
        root
        / "data/raw/prositehunter"
        / "labeled_features_meiler2001new.csv"
    )

    for path in [
        training_pool_path,
        training_feature_path,
        split_path,
        prosite_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    training_pool = pd.read_csv(
        training_pool_path
    ).reset_index(
        drop=True
    )

    train_npz = np.load(
        training_feature_path
    )

    X_training = train_npz[
        "X"
    ].astype(
        np.float32
    )

    y_training = train_npz[
        "y"
    ].astype(
        np.int64
    )

    if (
        X_training.shape
        != (
            len(
                training_pool
            ),
            D2DEEP_DIM,
        )
    ):
        raise ValueError(
            f"Training data mismatch: "
            f"X={X_training.shape}, "
            f"pool={len(training_pool)}"
        )

    splits = np.load(
        split_path
    )

    train_idx, val_idx = get_train_val_indices(
        splits
    )

    (
        X_external,
        external_df,
        feature_meta_path,
        context_path,
    ) = load_external_inputs(
        root
    )

    y_external = pd.to_numeric(
        external_df[
            "binary_label"
        ],
        errors="raise",
    ).to_numpy(
        np.int64
    )

    prosite_table = load_prositehunter_table(
        prosite_path
    )

    external_phys_raw = build_physchem_raw(
        external_df,
        prosite_table,
    )

    scopes = evaluation_scopes(
        external_df
    )

    print()
    print(
        "BENCHMARK"
    )
    print(
        "-" * 180
    )

    print(
        f"Rows: {len(external_df)}"
    )

    print(
        external_df[
            "source_gene"
        ]
        .value_counts()
        .reindex(
            GENE_ORDER
        )
        .to_string()
    )

    print()
    print(
        "Generalization membership:"
    )

    print(
        external_df[
            "generalization_membership"
        ]
        .value_counts()
        .to_string()
    )

    # -------------------------------------------------------------------------
    # Run frozen matched seeds
    # -------------------------------------------------------------------------

    prediction_frames = []
    metric_rows = []
    delta_rows = []
    reconstruction_rows = []

    base_meta_cols = [
        col
        for col in [
            "source_gene",
            "uniprot",
            "AA_orig",
            "position",
            "AA_targ",
            "binary_label",
            "mutation_key",
            "generalization_membership",
        ]
        if col in external_df.columns
    ]

    for seed in args.model_seeds:
        print()
        print(
            "#" * 180
        )
        print(
            f"FROZEN SEED {seed}"
        )
        print(
            "#" * 180
        )

        result = compute_frozen_pipeline(
            seed=int(
                seed
            ),
            root=root,
            training_pool=training_pool,
            X_training=X_training,
            y_training=y_training,
            train_idx=train_idx,
            val_idx=val_idx,
            X_external=X_external,
            external_df=external_df,
            external_phys_raw=external_phys_raw,
            device=device,
            batch_size=args.batch_size,
            tolerance=args.reconstruction_tolerance,
        )

        reconstruction_rows.append(
            result[
                "reconstruction"
            ]
        )

        d2_pred = (
            result[
                "p_d2"
            ]
            >= THRESHOLD
        ).astype(
            int
        )

        bio_pred = (
            result[
                "p_final"
            ]
            >= THRESHOLD
        ).astype(
            int
        )

        d2_correct = (
            d2_pred
            == y_external
        )

        bio_correct = (
            bio_pred
            == y_external
        )

        pred_df = external_df[
            base_meta_cols
        ].copy()

        pred_df.insert(
            0,
            "seed",
            int(
                seed
            ),
        )

        pred_df[
            "d2deep_logit"
        ] = result[
            "z_d2"
        ]

        pred_df[
            "d2deep_probability"
        ] = result[
            "p_d2"
        ]

        pred_df[
            "d2deep_prediction"
        ] = d2_pred

        pred_df[
            "biod2deep_logit"
        ] = result[
            "z_final"
        ]

        pred_df[
            "biod2deep_probability"
        ] = result[
            "p_final"
        ]

        pred_df[
            "biod2deep_prediction"
        ] = bio_pred

        pred_df[
            "delta_probability"
        ] = (
            result[
                "p_final"
            ]
            - result[
                "p_d2"
            ]
        )

        pred_df[
            "d2deep_correct"
        ] = d2_correct.astype(
            int
        )

        pred_df[
            "biod2deep_correct"
        ] = bio_correct.astype(
            int
        )

        pred_df[
            "rescued"
        ] = (
            ~d2_correct
            & bio_correct
        ).astype(
            int
        )

        pred_df[
            "harmed"
        ] = (
            d2_correct
            & ~bio_correct
        ).astype(
            int
        )

        pred_df[
            "r_phys"
        ] = result[
            "r_phys"
        ]

        pred_df[
            "r_evo"
        ] = result[
            "r_evo"
        ]

        pred_df[
            "r_struct"
        ] = result[
            "r_struct"
        ]

        pred_df[
            "delta_core"
        ] = result[
            "delta_core"
        ]

        pred_df[
            "r_core"
        ] = result[
            "r_core"
        ]

        pred_df[
            "delta_semantic"
        ] = result[
            "delta_semantic"
        ]

        pred_df[
            "gate_evolution_semantics"
        ] = result[
            "gate_evolution"
        ]

        pred_df[
            "gate_regional_context"
        ] = result[
            "gate_region"
        ]

        pred_df[
            "expert_evolution_semantics"
        ] = result[
            "expert_evolution"
        ]

        pred_df[
            "expert_regional_context"
        ] = result[
            "expert_region"
        ]

        prediction_frames.append(
            pred_df
        )

        mr, dr = metric_rows_for_seed(
            seed=int(
                seed
            ),
            y=y_external,
            z_d2=result[
                "z_d2"
            ],
            p_d2=result[
                "p_d2"
            ],
            z_final=result[
                "z_final"
            ],
            p_final=result[
                "p_final"
            ],
            scopes=scopes,
        )

        metric_rows += mr
        delta_rows += dr

        # concise per-seed headline
        all_mask = scopes[
            "all_594"
        ]

        d2_all = compute_metrics(
            y_external[
                all_mask
            ],
            result[
                "p_d2"
            ][
                all_mask
            ],
            z=result[
                "z_d2"
            ][
                all_mask
            ],
        )

        bio_all = compute_metrics(
            y_external[
                all_mask
            ],
            result[
                "p_final"
            ][
                all_mask
            ],
            z=result[
                "z_final"
            ][
                all_mask
            ],
        )

        print(
            f"Reconstruction final max error: "
            f"{result['reconstruction']['final_validation_max_abs_error']:.3e}"
        )

        print(
            "All594 | "
            f"AUROC "
            f"{d2_all['roc_auc']:.6f} -> "
            f"{bio_all['roc_auc']:.6f} "
            f"(Δ {bio_all['roc_auc'] - d2_all['roc_auc']:+.6f}) | "
            f"AUPRC "
            f"{d2_all['pr_auc']:.6f} -> "
            f"{bio_all['pr_auc']:.6f} "
            f"(Δ {bio_all['pr_auc'] - d2_all['pr_auc']:+.6f}) | "
            f"F1 "
            f"{d2_all['f1']:.6f} -> "
            f"{bio_all['f1']:.6f} "
            f"(Δ {bio_all['f1'] - d2_all['f1']:+.6f})"
        )

    # -------------------------------------------------------------------------
    # Aggregate
    # -------------------------------------------------------------------------

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    per_seed_metrics = pd.DataFrame(
        metric_rows
    )

    paired_deltas = pd.DataFrame(
        delta_rows
    )

    reconstruction_qc = pd.DataFrame(
        reconstruction_rows
    )

    aggregate = aggregate_absolute(
        per_seed_metrics
    )

    delta_aggregate = aggregate_deltas(
        paired_deltas
    )

    win_counts = build_win_counts(
        paired_deltas
    )

    generalization_summary = delta_aggregate[
        delta_aggregate[
            "scope"
        ].isin(
            [
                "seen_mutation_133",
                "unseen_mutation_461",
            ]
        )
    ].copy()

    per_gene_summary = delta_aggregate[
        delta_aggregate[
            "scope"
        ].str.startswith(
            "gene_"
        )
    ].copy()

    # -------------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------------

    out_dir = (
        root
        / "outputs/final/five_gene_biod2deep/final_multiseed"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions_path = (
        out_dir
        / "per_seed_predictions.csv"
    )

    per_seed_path = (
        out_dir
        / "per_seed_metrics.csv"
    )

    paired_path = (
        out_dir
        / "paired_deltas.csv"
    )

    aggregate_path = (
        out_dir
        / "aggregate_metrics.csv"
    )

    delta_agg_path = (
        out_dir
        / "paired_delta_aggregate.csv"
    )

    wins_path = (
        out_dir
        / "win_counts.csv"
    )

    gen_path = (
        out_dir
        / "generalization_summary.csv"
    )

    gene_path = (
        out_dir
        / "per_gene_summary.csv"
    )

    reconstruction_path = (
        out_dir
        / "reconstruction_qc.csv"
    )

    summary_path = (
        out_dir
        / "evaluation_summary.json"
    )

    predictions.to_csv(
        predictions_path,
        index=False,
    )

    per_seed_metrics.to_csv(
        per_seed_path,
        index=False,
    )

    paired_deltas.to_csv(
        paired_path,
        index=False,
    )

    aggregate.to_csv(
        aggregate_path,
        index=False,
    )

    delta_aggregate.to_csv(
        delta_agg_path,
        index=False,
    )

    win_counts.to_csv(
        wins_path,
        index=False,
    )

    generalization_summary.to_csv(
        gen_path,
        index=False,
    )

    per_gene_summary.to_csv(
        gene_path,
        index=False,
    )

    reconstruction_qc.to_csv(
        reconstruction_path,
        index=False,
    )

    summary = {
        "experiment": (
            "Stage 40D - Final Five-Gene "
            "Multi-Seed Frozen BioD2Deep Evaluation"
        ),
        "benchmark_role": (
            "development downstream benchmark; "
            "not an untouched external test"
        ),
        "architecture_frozen": True,
        "external_finetuning": False,
        "external_threshold_tuning": False,
        "external_calibration": False,
        "external_checkpoint_selection": False,
        "protocol": PROTOCOL,
        "split_seed": SPLIT_SEED,
        "model_seeds": [
            int(
                x
            )
            for x in args.model_seeds
        ],
        "strength": STRENGTH,
        "threshold": THRESHOLD,
        "n_rows": int(
            len(
                external_df
            )
        ),
        "feature_metadata": str(
            feature_meta_path
        ),
        "context_table": str(
            context_path
        ),
        "generalization_membership": (
            external_df[
                "generalization_membership"
            ]
            .value_counts()
            .to_dict()
        ),
        "reconstruction_qc": (
            reconstruction_qc.to_dict(
                orient="records"
            )
        ),
        "outputs": {
            "predictions": str(
                predictions_path
            ),
            "per_seed_metrics": str(
                per_seed_path
            ),
            "paired_deltas": str(
                paired_path
            ),
            "aggregate_metrics": str(
                aggregate_path
            ),
            "paired_delta_aggregate": str(
                delta_agg_path
            ),
            "win_counts": str(
                wins_path
            ),
            "generalization_summary": str(
                gen_path
            ),
            "per_gene_summary": str(
                gene_path
            ),
            "reconstruction_qc": str(
                reconstruction_path
            ),
        },
    }

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # Console: sections designed for easy copy/paste back into ChatGPT
    # -------------------------------------------------------------------------

    headline_scopes = [
        "all_594",
        "seen_mutation_133",
        "unseen_mutation_461",
    ]

    print()
    print("=" * 180)
    print(
        "AGGREGATE MEAN ± SD — ALL / GENERALIZATION SUBGROUPS"
    )
    print("=" * 180)

    print(
        aggregate[
            aggregate[
                "scope"
            ].isin(
                headline_scopes
            )
        ].to_string(
            index=False
        )
    )

    print()
    print("=" * 180)
    print(
        "PAIRED DELTA AGGREGATE — BIOD2DEEP MINUS D2DEEP"
    )
    print("=" * 180)

    print(
        delta_aggregate[
            delta_aggregate[
                "scope"
            ].isin(
                headline_scopes
            )
        ].to_string(
            index=False
        )
    )

    print()
    print("=" * 180)
    print(
        "PER-GENE PAIRED DELTA AGGREGATE"
    )
    print("=" * 180)

    print(
        per_gene_summary.to_string(
            index=False
        )
    )

    print()
    print("=" * 180)
    print(
        "WIN COUNTS — CORE METRICS"
    )
    print("=" * 180)

    core_metrics = [
        "bce_loss",
        "roc_auc",
        "pr_auc",
        "f1",
        "mcc",
        "recall",
    ]

    print(
        win_counts[
            win_counts[
                "metric"
            ].isin(
                core_metrics
            )
        ].to_string(
            index=False
        )
    )

    print()
    print("=" * 180)
    print(
        "RECONSTRUCTION QC"
    )
    print("=" * 180)

    print(
        reconstruction_qc.to_string(
            index=False
        )
    )

    print()
    print(
        "SAVED FILES"
    )
    print(
        "-" * 180
    )

    for path in [
        predictions_path,
        per_seed_path,
        paired_path,
        aggregate_path,
        delta_agg_path,
        wins_path,
        gen_path,
        gene_path,
        reconstruction_path,
        summary_path,
    ]:
        print(
            path
        )

    print("=" * 180)


if __name__ == "__main__":
    main()
