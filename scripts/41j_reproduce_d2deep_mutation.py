#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41J
Generic D2Deep mutation-specific 2200D feature generator.

Example
-------
python scripts/41j_reproduce_d2deep_mutation.py \
    --uniprot P25445 \
    --mutation I184V

Requirements
------------
Protein-level MSA cache must already exist:

data/features/d2deep/reproduction/<UNIPROT>/
    <UNIPROT>_msa_maxpool20_fp32.npy

Pipeline
--------
mutation
 -> mutant sequence
 -> ProtT5 FP32
 -> (L, 1024)
 -> MaxPool1d(50)
 -> (L, 20)
 -> replace MSA row-0
 -> WT GMM / MUT GMM
 -> WT-MUT difference
 -> L-dimensional D2Deep landscape
 -> zero padding to 2200D

If an official training feature is available, the script also performs
an automatic fidelity test.
"""

# ============================================================
# IMPORTANT:
# Set before importing NumPy/sklearn to avoid Windows MKL
# KMeans threading warning.
# ============================================================

import os

os.environ["OMP_NUM_THREADS"] = "1"


import argparse
import ast
import csv
import gc
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from scipy.stats import spearmanr
from sklearn.mixture import GaussianMixture
from transformers import (
    T5EncoderModel,
    T5Tokenizer,
)


# ============================================================
# Project configuration
# ============================================================

MODEL_NAME = "Rostlab/prot_t5_xl_uniref50"

PAD_LENGTH = 2200
POOLED_DIM = 20
HIDDEN_DIM = 1024

TRAINING_POOL = Path(
    "data/processed/training/d2deep_training_pool_2200.csv"
)

OFFICIAL_NPZ = Path(
    "data/features/d2deep/d2deep_official_2200.npz"
)

OFFICIAL_INDEX = Path(
    "data/features/d2deep/d2deep_official_feature_index.csv"
)

LANDSCAPE_DIR = Path(
    "data/raw/d2deep/features/protein_landscapes"
)

REPRO_ROOT = Path(
    "data/features/d2deep/reproduction"
)


# ============================================================
# Helpers
# ============================================================

def gb(x):
    return x / (1024 ** 3)


def gpu_report(stage):

    if not torch.cuda.is_available():
        return

    print(
        f"[{stage}] "
        f"allocated={gb(torch.cuda.memory_allocated(0)):.3f} GB | "
        f"reserved={gb(torch.cuda.memory_reserved(0)):.3f} GB | "
        f"peak={gb(torch.cuda.max_memory_allocated(0)):.3f} GB"
    )


def parse_mutation(mutation):
    """
    Example:
        I184V
        G33R
        T7S
    """

    match = re.fullmatch(
        r"([A-Za-z])(\d+)([A-Za-z])",
        mutation.strip(),
    )

    if match is None:
        raise ValueError(
            f"Invalid mutation format: {mutation}. "
            f"Expected e.g. I184V."
        )

    aa_orig = match.group(1).upper()
    position = int(
        match.group(2)
    )
    aa_targ = match.group(3).upper()

    return (
        aa_orig,
        position,
        aa_targ,
    )


def build_mutation_key(
    uniprot,
    aa_orig,
    position,
    aa_targ,
):

    return (
        f"{uniprot}_"
        f"{aa_orig}"
        f"{position}"
        f"{aa_targ}"
    )


def ensure_mutation_key_column(df):

    if "mutation_key" in df.columns:
        return df

    required = [
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
    ]

    missing = [
        x
        for x in required
        if x not in df.columns
    ]

    if missing:
        raise RuntimeError(
            f"Cannot construct mutation_key; "
            f"missing columns: {missing}"
        )

    out = df.copy()

    out["mutation_key"] = (
        out["uniprot"].astype(str)
        + "_"
        + out["AA_orig"].astype(str)
        + out["position"].astype(int).astype(str)
        + out["AA_targ"].astype(str)
    )

    return out


def load_mutation_from_training_pool(
    uniprot,
    aa_orig,
    position,
    aa_targ,
):

    df = pd.read_csv(
        TRAINING_POOL
    )

    hits = df[
        df["uniprot"].eq(uniprot)
        & df["AA_orig"].eq(aa_orig)
        & df["position"].eq(position)
        & df["AA_targ"].eq(aa_targ)
    ].copy()

    print(
        "Training mutation hits:",
        len(hits)
    )

    if len(hits) == 0:
        raise RuntimeError(
            "Mutation not found in training pool. "
            "Stage 41J currently uses the training pool "
            "as the mutation sequence source."
        )

    # Duplicate rows are allowed only if their WT and MUT
    # sequences agree.
    if hits["WT_sequence"].nunique() != 1:

        raise RuntimeError(
            "Multiple inconsistent WT sequences "
            "for mutation."
        )

    if hits["mut_sequence"].nunique() != 1:

        raise RuntimeError(
            "Multiple inconsistent mutant sequences "
            "for mutation."
        )

    row = hits.iloc[0]

    wt = str(
        row["WT_sequence"]
    )

    mut = str(
        row["mut_sequence"]
    )

    label = (
        int(row["label"])
        if "label" in hits.columns
        else None
    )

    return (
        wt,
        mut,
        label,
        len(hits),
    )


def validate_mutation_sequence(
    wt,
    mut,
    aa_orig,
    position,
    aa_targ,
):

    if len(wt) != len(mut):
        raise RuntimeError(
            "WT/MUT length mismatch."
        )

    if position < 1 or position > len(wt):
        raise RuntimeError(
            "Mutation position outside sequence."
        )

    actual_wt = wt[
        position - 1
    ]

    actual_mut = mut[
        position - 1
    ]

    if actual_wt != aa_orig:
        raise RuntimeError(
            f"WT mapping error: "
            f"expected {aa_orig}{position}, "
            f"got {actual_wt}"
        )

    if actual_mut != aa_targ:
        raise RuntimeError(
            f"Mutant mapping error: "
            f"expected {aa_targ} at {position}, "
            f"got {actual_mut}"
        )

    differing_positions = [
        i + 1
        for i, (a, b)
        in enumerate(
            zip(wt, mut)
        )
        if a != b
    ]

    if differing_positions != [
        position
    ]:

        raise RuntimeError(
            f"Unexpected WT/MUT differences: "
            f"{differing_positions}"
        )

    return differing_positions


# ============================================================
# ProtT5
# ============================================================

def encode_mutant(
    sequence,
    tokenizer,
    model,
    device,
):

    spaced = " ".join(
        list(sequence)
    )

    encoded = (
        tokenizer.batch_encode_plus(
            [spaced],
            add_special_tokens=True,
            padding="longest",
        )
    )

    input_ids = torch.tensor(
        encoded["input_ids"],
        dtype=torch.long,
        device=device,
    )

    attention_mask = torch.tensor(
        encoded["attention_mask"],
        dtype=torch.long,
        device=device,
    )

    with torch.inference_mode():

        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

    hidden = (
        output
        .last_hidden_state
    )

    seq_len = int(
        attention_mask[
            0
        ]
        .sum()
        .item()
    )

    # Remove EOS exactly as D2Deep does.
    residue_embedding = (
        hidden[
            0,
            :seq_len - 1,
            :
        ]
        .detach()
        .cpu()
        .numpy()
        .astype(
            np.float32,
            copy=False,
        )
    )

    del output
    del hidden
    del input_ids
    del attention_mask

    gc.collect()

    return residue_embedding


# ============================================================
# GMM feature calculation
# ============================================================

def official_differences(
    arr,
):
    """
    Reproduce D2Deep position-wise GMM behavior.

    arr:
        N x L x 20

    For each protein position:
        GaussianMixture(n_components=1)
        score_samples()
        percentile 1%
        densities[0] - percentile
    """

    protein_length = (
        arr.shape[1]
    )

    differences = np.empty(
        protein_length,
        dtype=np.float64,
    )

    for position_idx in range(
        protein_length
    ):

        position_features = (
            arr[
                :,
                position_idx,
                :
            ]
        )

        gmm = GaussianMixture(
            n_components=1
        )

        gmm.fit(
            position_features
        )

        densities = (
            gmm.score_samples(
                position_features
            )
        )

        threshold = np.percentile(
            densities,
            1,
        )

        differences[
            position_idx
        ] = (
            densities[0]
            - threshold
        )

    return differences


def mutation_position_log_prob(
    arr,
    position_1based,
):

    idx = (
        position_1based
        - 1
    )

    values = arr[
        :,
        idx,
        :
    ]

    gmm = GaussianMixture(
        n_components=1
    )

    gmm.fit(
        values
    )

    densities = (
        gmm.score_samples(
            values
        )
    )

    return round(
        float(
            np.mean(
                densities
            )
        ),
        3,
    )


# ============================================================
# Official reference loading
# ============================================================

def load_official_training_feature(
    mutation_key,
):

    if (
        not OFFICIAL_INDEX.exists()
        or not OFFICIAL_NPZ.exists()
    ):

        return (
            None,
            None,
        )

    index = pd.read_csv(
        OFFICIAL_INDEX
    )

    index = (
        ensure_mutation_key_column(
            index
        )
    )

    hits = index[
        index[
            "mutation_key"
        ].eq(
            mutation_key
        )
    ]

    print(
        "Official training-index hits:",
        len(hits)
    )

    if len(hits) == 0:
        return (
            None,
            None,
        )

    if len(hits) > 1:
        raise RuntimeError(
            f"Multiple official feature rows "
            f"for {mutation_key}"
        )

    z = np.load(
        OFFICIAL_NPZ
    )

    if "X" in z.files:

        X = z["X"]

    elif len(z.files) == 1:

        X = z[
            z.files[0]
        ]

    else:

        raise RuntimeError(
            f"Cannot identify feature array "
            f"in NPZ: {z.files}"
        )

    if len(index) != X.shape[0]:

        raise RuntimeError(
            "Official index/NPZ "
            "row count mismatch."
        )

    hit = hits.iloc[0]

    if "feature_row" in hits.columns:

        row_idx = int(
            hit["feature_row"]
        )

    elif (
        "training_feature_row"
        in hits.columns
    ):

        row_idx = int(
            hit[
                "training_feature_row"
            ]
        )

    else:

        row_idx = int(
            hits.index[0]
        )

    vec = np.asarray(
        X[row_idx],
        dtype=np.float64,
    )

    if vec.shape != (
        PAD_LENGTH,
    ):

        raise RuntimeError(
            f"Official feature shape "
            f"{vec.shape}"
        )

    return (
        vec,
        row_idx,
    )


def find_landscape_file(
    uniprot,
):

    if not LANDSCAPE_DIR.exists():
        return None

    matches = sorted(
        LANDSCAPE_DIR.glob(
            f"*{uniprot}*maxpool.csv"
        )
    )

    if len(matches) == 0:
        return None

    if len(matches) > 1:

        print(
            "Landscape candidates:"
        )

        for p in matches:
            print(
                "  ",
                p
            )

    return matches[0]


def load_landscape_feature(
    uniprot,
    mutation_key,
    protein_length,
):

    path = find_landscape_file(
        uniprot
    )

    if path is None:
        return (
            None,
            None,
        )

    print(
        "Official landscape file:",
        path
    )

    with path.open(
        "r",
        encoding="utf-8",
        errors="ignore",
        newline="",
    ) as f:

        reader = csv.reader(
            f
        )

        for row in reader:

            if len(row) < 2:
                continue

            key = str(
                row[0]
            ).strip()

            if key != mutation_key:
                continue

            values = np.asarray(
                ast.literal_eval(
                    row[1]
                ),
                dtype=np.float64,
            )

            if len(values) != (
                protein_length
            ):

                raise RuntimeError(
                    f"Landscape vector length "
                    f"{len(values)} != "
                    f"{protein_length}"
                )

            padded = np.zeros(
                PAD_LENGTH,
                dtype=np.float64,
            )

            padded[
                :protein_length
            ] = values

            return (
                padded,
                path,
            )

    return (
        None,
        path,
    )


# ============================================================
# Fidelity metrics
# ============================================================

def comparison_metrics(
    ours,
    reference,
):

    ours = np.asarray(
        ours,
        dtype=np.float64,
    )

    reference = np.asarray(
        reference,
        dtype=np.float64,
    )

    difference = (
        ours
        - reference
    )

    abs_difference = np.abs(
        difference
    )

    pearson = float(
        np.corrcoef(
            ours,
            reference,
        )[0, 1]
    )

    spearman = float(
        spearmanr(
            ours,
            reference,
        ).statistic
    )

    mae = float(
        abs_difference.mean()
    )

    rmse = float(
        np.sqrt(
            np.mean(
                difference ** 2
            )
        )
    )

    max_abs = float(
        abs_difference.max()
    )

    return {
        "pearson":
            pearson,

        "spearman":
            spearman,

        "mae":
            mae,

        "rmse":
            rmse,

        "max_abs_diff":
            max_abs,

        "exact_equal":
            bool(
                np.array_equal(
                    ours,
                    reference,
                )
            ),

        "allclose_1e-6":
            bool(
                np.allclose(
                    ours,
                    reference,
                    atol=1e-6,
                    rtol=1e-6,
                )
            ),

        "allclose_1e-5":
            bool(
                np.allclose(
                    ours,
                    reference,
                    atol=1e-5,
                    rtol=1e-5,
                )
            ),

        "allclose_1e-4":
            bool(
                np.allclose(
                    ours,
                    reference,
                    atol=1e-4,
                    rtol=1e-4,
                )
            ),
    }


def top_position_overlap(
    ours,
    reference,
    k=10,
):

    ours_top = (
        np.argsort(
            np.abs(
                ours
            )
        )[-k:][::-1]
        + 1
    )

    ref_top = (
        np.argsort(
            np.abs(
                reference
            )
        )[-k:][::-1]
        + 1
    )

    overlap = sorted(
        set(
            ours_top.tolist()
        )
        & set(
            ref_top.tolist()
        )
    )

    return {
        "ours":
            [
                int(x)
                for x in ours_top
            ],

        "official":
            [
                int(x)
                for x in ref_top
            ],

        "overlap":
            [
                int(x)
                for x in overlap
            ],

        "overlap_count":
            len(overlap),
    }


# ============================================================
# Main
# ============================================================

def run(
    uniprot,
    mutation,
):

    (
        aa_orig,
        position,
        aa_targ,
    ) = parse_mutation(
        mutation
    )

    mutation_key = (
        build_mutation_key(
            uniprot,
            aa_orig,
            position,
            aa_targ,
        )
    )

    print("=" * 108)
    print(
        f"STAGE 41J — GENERIC D2DEEP "
        f"MUTATION FEATURE: {mutation_key}"
    )
    print("=" * 108)

    outdir = (
        REPRO_ROOT
        / uniprot
    )

    pooled_file = (
        outdir
        / f"{uniprot}"
        f"_msa_maxpool20_fp32.npy"
    )

    if not pooled_file.exists():

        raise FileNotFoundError(
            f"Protein MSA cache missing:\n"
            f"{pooled_file}\n\n"
            f"Run Stage 41I first."
        )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. Mutation
    # --------------------------------------------------------

    print(
        "\n[1/7] MUTATION QC"
    )

    (
        wt,
        mut,
        label,
        training_hits,
    ) = load_mutation_from_training_pool(
        uniprot,
        aa_orig,
        position,
        aa_targ,
    )

    protein_length = len(
        wt
    )

    differing_positions = (
        validate_mutation_sequence(
            wt,
            mut,
            aa_orig,
            position,
            aa_targ,
        )
    )

    print(
        "Mutation:",
        mutation_key
    )

    print(
        "Protein length:",
        protein_length
    )

    print(
        "Training hits:",
        training_hits
    )

    print(
        "Label:",
        label
    )

    print(
        "WT/MUT differing positions:",
        differing_positions
    )

    # --------------------------------------------------------
    # 2. MSA pooled cache
    # --------------------------------------------------------

    print(
        "\n[2/7] PROTEIN MSA CACHE"
    )

    arr_wt = np.load(
        pooled_file
    )

    print(
        "Shape:",
        arr_wt.shape
    )

    print(
        "dtype:",
        arr_wt.dtype
    )

    if (
        arr_wt.ndim != 3
        or arr_wt.shape[1]
        != protein_length
        or arr_wt.shape[2]
        != POOLED_DIM
    ):

        raise RuntimeError(
            f"Invalid MSA pooled cache: "
            f"{arr_wt.shape}"
        )

    if not np.isfinite(
        arr_wt
    ).all():

        raise RuntimeError(
            "MSA cache contains NaN/Inf."
        )

    effective_n = int(
        arr_wt.shape[0]
    )

    # --------------------------------------------------------
    # 3. Mutant ProtT5
    # --------------------------------------------------------

    print(
        "\n[3/7] MUTANT PROTT5 FP32"
    )

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA unavailable."
        )

    device = torch.device(
        "cuda:0"
    )

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    tokenizer = (
        T5Tokenizer.from_pretrained(
            MODEL_NAME,
            do_lower_case=False,
        )
    )

    model = (
        T5EncoderModel.from_pretrained(
            MODEL_NAME,
            low_cpu_mem_usage=True,
        )
    )

    if (
        next(model.parameters()).dtype
        != torch.float32
    ):

        raise RuntimeError(
            "Expected FP32 ProtT5."
        )

    model = model.to(
        device
    )

    model.eval()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(
        0
    )

    mutant_embedding = encode_mutant(
        mut,
        tokenizer,
        model,
        device,
    )

    print(
        "Mutant ProtT5 shape:",
        mutant_embedding.shape
    )

    if (
        mutant_embedding.shape
        != (
            protein_length,
            HIDDEN_DIM,
        )
    ):

        raise RuntimeError(
            "Mutant ProtT5 shape mismatch."
        )

    gpu_report(
        "after mutant forward"
    )

    mutant_embedding_path = (
        outdir
        / f"{mutation_key}"
        f"_mutant_prott5_fp32.npy"
    )

    np.save(
        mutant_embedding_path,
        mutant_embedding,
        allow_pickle=False,
    )

    # --------------------------------------------------------
    # 4. MaxPool
    # --------------------------------------------------------

    print(
        "\n[4/7] MUTANT MAXPOOL"
    )

    pool = nn.MaxPool1d(
        50
    )

    mutant_pooled = (
        pool(
            torch.from_numpy(
                mutant_embedding
            )
            .unsqueeze(0)
        )
        .numpy()[0]
        .astype(
            np.float32,
            copy=False,
        )
    )

    print(
        "Mutant pooled shape:",
        mutant_pooled.shape
    )

    if (
        mutant_pooled.shape
        != (
            protein_length,
            POOLED_DIM,
        )
    ):

        raise RuntimeError(
            "Mutant MaxPool shape mismatch."
        )

    mutant_pool_path = (
        outdir
        / f"{mutation_key}"
        f"_mutant_maxpool20_fp32.npy"
    )

    np.save(
        mutant_pool_path,
        mutant_pooled,
        allow_pickle=False,
    )

    # GPU no longer needed.
    del model
    del mutant_embedding

    gc.collect()
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # 5. GMM
    # --------------------------------------------------------

    print(
        "\n[5/7] OFFICIAL-STYLE GMM"
    )

    differences_wt = (
        official_differences(
            arr_wt
        )
    )

    log_prob = (
        mutation_position_log_prob(
            arr_wt,
            position,
        )
    )

    arr_mut = (
        arr_wt.copy()
    )

    # Official behavior:
    # replace MSA row-0 with mutant.
    arr_mut[0] = (
        mutant_pooled
    )

    differences_mut = (
        official_differences(
            arr_mut
        )
    )

    feature_active = (
        differences_wt
        - differences_mut
    )

    print(
        "Active feature length:",
        len(feature_active)
    )

    print(
        "Mutation-position Log_prob:",
        log_prob
    )

    if not np.isfinite(
        feature_active
    ).all():

        raise RuntimeError(
            "Feature contains NaN/Inf."
        )

    # --------------------------------------------------------
    # 6. 2200D
    # --------------------------------------------------------

    print(
        "\n[6/7] BUILD 2200D"
    )

    if protein_length > PAD_LENGTH:

        raise RuntimeError(
            f"Protein length "
            f"{protein_length} > "
            f"{PAD_LENGTH}"
        )

    feature_2200 = np.zeros(
        PAD_LENGTH,
        dtype=np.float64,
    )

    feature_2200[
        :protein_length
    ] = feature_active

    print(
        "2200D shape:",
        feature_2200.shape
    )

    print(
        "Padding tail non-zero:",
        int(
            np.count_nonzero(
                feature_2200[
                    protein_length:
                ]
            )
        )
    )

    active_path = (
        outdir
        / f"{mutation_key}"
        f"_reproduced_{protein_length}.npy"
    )

    feature_path = (
        outdir
        / f"{mutation_key}"
        f"_reproduced_2200.npy"
    )

    np.save(
        active_path,
        feature_active,
        allow_pickle=False,
    )

    np.save(
        feature_path,
        feature_2200,
        allow_pickle=False,
    )

    # --------------------------------------------------------
    # 7. Fidelity
    # --------------------------------------------------------

    print()
    print("=" * 108)
    print(
        "[7/7] OFFICIAL FIDELITY TEST"
    )
    print("=" * 108)

    (
        official_feature,
        official_row,
    ) = load_official_training_feature(
        mutation_key
    )

    (
        landscape_feature,
        landscape_path,
    ) = load_landscape_feature(
        uniprot,
        mutation_key,
        protein_length,
    )

    summary = {
        "stage":
            "41J",

        "mutation_key":
            mutation_key,

        "uniprot":
            uniprot,

        "mutation":
            mutation,

        "label":
            label,

        "protein_length":
            protein_length,

        "msa_effective_n":
            effective_n,

        "protT5_dtype":
            "float32",

        "log_prob":
            log_prob,

        "official_training_row":
            official_row,

        "official_landscape_file":
            (
                str(landscape_path)
                if landscape_path
                else None
            ),
    }

    comparison = pd.DataFrame(
        {
            "position":
                np.arange(
                    1,
                    protein_length + 1,
                ),

            "reproduced":
                feature_active,
        }
    )

    # --------------------------------------------------------
    # Training reference
    # --------------------------------------------------------

    if official_feature is not None:

        official_active = (
            official_feature[
                :protein_length
            ]
        )

        metrics = comparison_metrics(
            feature_active,
            official_active,
        )

        top = top_position_overlap(
            feature_active,
            official_active,
            k=10,
        )

        summary[
            "vs_official_training"
        ] = metrics

        summary[
            "top10"
        ] = top

        comparison[
            "official_training"
        ] = official_active

        comparison[
            "difference"
        ] = (
            feature_active
            - official_active
        )

        comparison[
            "abs_difference"
        ] = np.abs(
            feature_active
            - official_active
        )

        print()
        print(
            "-" * 108
        )

        print(
            f"ACTIVE {protein_length}D — "
            f"REPRODUCED VS OFFICIAL TRAINING"
        )

        print(
            "-" * 108
        )

        print(
            "Pearson:       ",
            f"{metrics['pearson']:.12f}"
        )

        print(
            "Spearman:      ",
            f"{metrics['spearman']:.12f}"
        )

        print(
            "MAE:           ",
            f"{metrics['mae']:.12g}"
        )

        print(
            "RMSE:          ",
            f"{metrics['rmse']:.12g}"
        )

        print(
            "Max abs diff:  ",
            f"{metrics['max_abs_diff']:.12g}"
        )

        print(
            "Exact equal:   ",
            metrics[
                "exact_equal"
            ]
        )

        print(
            "Allclose 1e-6: ",
            metrics[
                "allclose_1e-6"
            ]
        )

        print(
            "Allclose 1e-5: ",
            metrics[
                "allclose_1e-5"
            ]
        )

        print(
            "Allclose 1e-4: ",
            metrics[
                "allclose_1e-4"
            ]
        )

        print(
            "Top10 overlap: ",
            f"{top['overlap_count']}/10"
        )

    else:

        print(
            "Official training feature "
            "not available."
        )

    # --------------------------------------------------------
    # Landscape reference
    # --------------------------------------------------------

    if landscape_feature is not None:

        landscape_active = (
            landscape_feature[
                :protein_length
            ]
        )

        comparison[
            "official_landscape"
        ] = (
            landscape_active
        )

        summary[
            "vs_official_landscape"
        ] = comparison_metrics(
            feature_active,
            landscape_active,
        )

        if official_feature is not None:

            summary[
                "official_training_vs_landscape"
            ] = comparison_metrics(
                official_feature[
                    :protein_length
                ],
                landscape_active,
            )

            print()
            print(
                "Official training vs "
                "landscape max abs diff:"
            )

            print(
                summary[
                    "official_training_vs_landscape"
                ][
                    "max_abs_diff"
                ]
            )

    # --------------------------------------------------------
    # Save QC
    # --------------------------------------------------------

    comparison_path = (
        outdir
        / f"{mutation_key}"
        f"_fidelity_by_position.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False,
    )

    summary_path = (
        outdir
        / f"{mutation_key}"
        f"_fidelity_summary.json"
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
        "Saved active feature:",
        active_path
    )

    print(
        "Saved 2200D:",
        feature_path
    )

    print(
        "Saved fidelity CSV:",
        comparison_path
    )

    print(
        "Saved fidelity JSON:",
        summary_path
    )

    print()
    print("=" * 108)
    print(
        f"STAGE 41J COMPLETE: "
        f"{mutation_key}"
    )
    print("=" * 108)


# ============================================================
# CLI
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--uniprot",
        required=True,
        type=str,
    )

    parser.add_argument(
        "--mutation",
        required=True,
        type=str,
        help="Mutation such as I184V",
    )

    return parser.parse_args()


if __name__ == "__main__":

    args = parse_args()

    run(
        uniprot=args.uniprot.strip(),
        mutation=args.mutation.strip(),
    )