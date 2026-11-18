#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41N
Production generation of mutation-specific D2Deep 2200D features
for the 3603 D2Deep-compatible DRGN mutations.

Pipeline
--------
For each protein:

    pooled MSA cache
        -> WT position-wise GMM differences (computed once)

For each mutation:

    mutant sequence
        -> ProtT5 FP32
        -> MaxPool1d(50)
        -> replace MSA row-0 conceptually
        -> position-wise MUT GMM
        -> WT differences - MUT differences
        -> active L-dimensional D2Deep feature
        -> zero-pad to 2200D

Final outputs
-------------
data/features/d2deep/external/drgn_reproduced/

    drgn_d2deep_reproduced_2200.npz
        X       float32 [3603, 2200]
        y       int64   [3603]
        row_ids int64   [3603]

    drgn_d2deep_reproduced_feature_index.csv
    drgn_d2deep_reproduced_official_format.csv
    drgn_d2deep_reproduced_qc.csv
    drgn_d2deep_reproduced_summary.json

Resume files
------------
    drgn_d2deep_reproduced_2200.partial.npy
    drgn_d2deep_reproduced_progress.csv
"""

# ============================================================
# Must be set before sklearn import on Windows
# ============================================================

import os

os.environ["OMP_NUM_THREADS"] = "1"


import argparse
import csv
import gc
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from scipy.stats import pearsonr
from sklearn.mixture import GaussianMixture
from transformers import (
    T5EncoderModel,
    T5Tokenizer,
)


warnings.filterwarnings(
    "ignore",
    message=r"`resume_download` is deprecated.*",
    category=FutureWarning,
)


# ============================================================
# Configuration
# ============================================================

MODEL_NAME = "Rostlab/prot_t5_xl_uniref50"

MAX_LEN = 2200
HIDDEN_DIM = 1024
POOLED_DIM = 20

ELIGIBLE_CSV = Path(
    "data/interim/d2deep_feature_manifest/eligible_mutations.csv"
)

AUDIT_CSV = Path(
    "data/interim/d2deep_feature_manifest/protein_msa_audit.csv"
)

REPRO_ROOT = Path(
    "data/features/d2deep/reproduction"
)

OUTDIR = Path(
    "data/features/d2deep/external/drgn_reproduced"
)


# ============================================================
# GPU helpers
# ============================================================

def gb(x):

    return x / (1024 ** 3)


def gpu_report(stage):

    if not torch.cuda.is_available():
        return

    print(
        f"[{stage}] "
        f"allocated="
        f"{gb(torch.cuda.memory_allocated(0)):.3f} GB | "
        f"reserved="
        f"{gb(torch.cuda.memory_reserved(0)):.3f} GB | "
        f"peak="
        f"{gb(torch.cuda.max_memory_allocated(0)):.3f} GB"
    )


# ============================================================
# Mutation QC
# ============================================================

def validate_mutation_row(row):

    wt = str(
        row["WT_sequence"]
    ).strip()

    mut = str(
        row["mut_sequence"]
    ).strip()

    aa0 = str(
        row["AA_orig"]
    ).strip().upper()

    aa1 = str(
        row["AA_targ"]
    ).strip().upper()

    pos = int(
        row["position"]
    )

    if len(wt) != len(mut):

        raise RuntimeError(
            "WT/MUT length mismatch."
        )

    if len(wt) > MAX_LEN:

        raise RuntimeError(
            f"Protein length "
            f"{len(wt)} > {MAX_LEN}"
        )

    if not (
        1 <= pos <= len(wt)
    ):

        raise RuntimeError(
            "Mutation position invalid."
        )

    if wt[
        pos - 1
    ] != aa0:

        raise RuntimeError(
            f"WT coordinate mismatch: "
            f"{aa0}{pos}, "
            f"actual="
            f"{wt[pos - 1]}"
        )

    if mut[
        pos - 1
    ] != aa1:

        raise RuntimeError(
            f"MUT coordinate mismatch: "
            f"{aa1}{pos}, "
            f"actual="
            f"{mut[pos - 1]}"
        )

    diffs = [
        i + 1
        for i, (a, b)
        in enumerate(
            zip(
                wt,
                mut,
            )
        )
        if a != b
    ]

    if diffs != [
        pos
    ]:

        raise RuntimeError(
            f"Unexpected WT/MUT "
            f"difference positions: "
            f"{diffs}"
        )

    return (
        wt,
        mut,
    )


# ============================================================
# ProtT5 mutant encoding
# ============================================================

def encode_mutant(
    sequence,
    tokenizer,
    model,
    device,
):

    # Same D2Deep-style residue spacing.
    sequence = (
        sequence
        .strip()
        .upper()
    )

    spaced = " ".join(
        list(
            sequence
        )
    )

    spaced = re.sub(
        r"[-.]",
        "X",
        spaced,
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
        encoded[
            "attention_mask"
        ],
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

    token_length = int(
        attention_mask[
            0
        ]
        .sum()
        .item()
    )

    # Remove EOS.
    residue_embedding = (
        hidden[
            0,
            :token_length - 1,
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

    expected = (
        len(sequence),
        HIDDEN_DIM,
    )

    if (
        residue_embedding.shape
        != expected
    ):

        raise RuntimeError(
            f"ProtT5 shape "
            f"{residue_embedding.shape} "
            f"!= {expected}"
        )

    del output
    del hidden
    del input_ids
    del attention_mask

    gc.collect()

    return residue_embedding


def maxpool_mutant(
    embedding,
):

    pool = nn.MaxPool1d(
        50
    )

    pooled = (
        pool(
            torch.from_numpy(
                embedding
            )
            .unsqueeze(0)
        )
        .numpy()[0]
        .astype(
            np.float32,
            copy=False,
        )
    )

    expected = (
        embedding.shape[0],
        POOLED_DIM,
    )

    if pooled.shape != expected:

        raise RuntimeError(
            f"Pooled shape "
            f"{pooled.shape} "
            f"!= {expected}"
        )

    return pooled


# ============================================================
# Official-style GMM
# ============================================================

def single_position_difference(
    values,
):
    """
    values:
        N x 20
    """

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

    threshold = (
        np.percentile(
            densities,
            1,
        )
    )

    return float(
        densities[0]
        - threshold
    )


def calculate_wt_differences(
    arr_wt,
):

    L = int(
        arr_wt.shape[1]
    )

    out = np.empty(
        L,
        dtype=np.float64,
    )

    for pos_idx in range(
        L
    ):

        values = np.asarray(
            arr_wt[
                :,
                pos_idx,
                :
            ],
            dtype=np.float32,
        )

        out[
            pos_idx
        ] = (
            single_position_difference(
                values
            )
        )

    return out


def calculate_mutant_differences(
    arr_wt,
    mutant_pooled,
):
    """
    Memory-efficient equivalent of:

        arr_mut = arr_wt.copy()
        arr_mut[0] = mutant_pooled

    We only construct one N x 20 position matrix at a time.
    """

    L = int(
        arr_wt.shape[1]
    )

    out = np.empty(
        L,
        dtype=np.float64,
    )

    for pos_idx in range(
        L
    ):

        values = np.asarray(
            arr_wt[
                :,
                pos_idx,
                :
            ],
            dtype=np.float32,
        ).copy()

        values[0] = (
            mutant_pooled[
                pos_idx
            ]
        )

        out[
            pos_idx
        ] = (
            single_position_difference(
                values
            )
        )

    return out


def mutation_position_log_prob(
    arr_wt,
    position_1based,
):

    idx = (
        position_1based
        - 1
    )

    values = np.asarray(
        arr_wt[
            :,
            idx,
            :
        ],
        dtype=np.float32,
    )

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

    return float(
        np.mean(
            densities
        )
    )


# ============================================================
# WT difference cache
# ============================================================

def get_wt_differences(
    uniprot,
    arr_wt,
    force=False,
):

    protein_dir = (
        REPRO_ROOT
        / uniprot
    )

    path = (
        protein_dir
        / (
            f"{uniprot}"
            "_wt_gmm_differences.npy"
        )
    )

    L = int(
        arr_wt.shape[1]
    )

    if (
        path.exists()
        and not force
    ):

        x = np.load(
            path
        )

        if (
            x.shape == (L,)
            and np.isfinite(
                x
            ).all()
        ):

            return (
                x.astype(
                    np.float64,
                    copy=False,
                ),
                True,
            )

    print(
        f"    computing WT GMM "
        f"differences ({L} positions)..."
    )

    start = time.time()

    x = (
        calculate_wt_differences(
            arr_wt
        )
    )

    np.save(
        path,
        x,
        allow_pickle=False,
    )

    print(
        f"    WT GMM cache saved "
        f"in "
        f"{time.time() - start:.1f}s"
    )

    return (
        x,
        False,
    )


# ============================================================
# Local Stage41J consistency check
# ============================================================

def local_reference_metrics(
    uniprot,
    mutation_key,
    generated,
):

    path = (
        REPRO_ROOT
        / uniprot
        / (
            f"{mutation_key}"
            "_reproduced_2200.npy"
        )
    )

    if not path.exists():

        return {
            "exists":
                False,

            "path":
                str(path),

            "max_abs_diff":
                np.nan,

            "mae":
                np.nan,

            "pearson":
                np.nan,
        }

    ref = np.load(
        path
    ).astype(
        np.float64
    )

    generated = np.asarray(
        generated,
        dtype=np.float64,
    )

    if ref.shape != (
        MAX_LEN,
    ):

        raise RuntimeError(
            f"Local reference "
            f"shape={ref.shape}"
        )

    diff = (
        generated
        - ref
    )

    max_abs = float(
        np.max(
            np.abs(
                diff
            )
        )
    )

    mae = float(
        np.mean(
            np.abs(
                diff
            )
        )
    )

    # Avoid padded zeros inflating correlation.
    nonzero_region = max(
        np.flatnonzero(
            (
                np.abs(
                    generated
                )
                +
                np.abs(
                    ref
                )
            )
            > 0
        ).max()
        + 1
        if np.any(
            (
                np.abs(
                    generated
                )
                +
                np.abs(
                    ref
                )
            )
            > 0
        )
        else 1,
        2,
    )

    a = generated[
        :nonzero_region
    ]

    b = ref[
        :nonzero_region
    ]

    if (
        np.std(a) > 0
        and np.std(b) > 0
    ):

        pearson = float(
            pearsonr(
                a,
                b,
            ).statistic
        )

    else:

        pearson = np.nan

    return {
        "exists":
            True,

        "path":
            str(path),

        "max_abs_diff":
            max_abs,

        "mae":
            mae,

        "pearson":
            pearson,
    }


# ============================================================
# Progress infrastructure
# ============================================================

def build_progress(
    df,
):

    progress = pd.DataFrame(
        {
            "feature_row":
                np.arange(
                    len(df),
                    dtype=np.int64,
                ),

            "source_row":
                df[
                    "source_row"
                ].to_numpy(
                    dtype=np.int64
                ),

            "mutation_key":
                df[
                    "mutation_key"
                ].astype(
                    str
                ),

            "uniprot":
                df[
                    "uniprot"
                ].astype(
                    str
                ),

            "AA_orig":
                df[
                    "AA_orig"
                ].astype(
                    str
                ),

            "position":
                df[
                    "position"
                ].astype(
                    int
                ),

            "AA_targ":
                df[
                    "AA_targ"
                ].astype(
                    str
                ),

            "label":
                df[
                    "label"
                ].astype(
                    int
                ),

            "protein_length":
                df[
                    "WT_sequence"
                ]
                .astype(
                    str
                )
                .str.len()
                .astype(
                    int
                ),

            "status":
                "PENDING",

            "seconds":
                np.nan,

            "mutation_log_prob":
                np.nan,

            "local_reference_exists":
                False,

            "local_reference_max_abs_diff":
                np.nan,

            "local_reference_mae":
                np.nan,

            "local_reference_pearson":
                np.nan,

            "error":
                "",
        }
    )

    return progress


def validate_progress(
    progress,
    df,
):

    if len(
        progress
    ) != len(
        df
    ):

        raise RuntimeError(
            "Progress row count mismatch."
        )

    expected_rows = np.arange(
        len(df),
        dtype=np.int64,
    )

    if not np.array_equal(
        progress[
            "feature_row"
        ].to_numpy(
            dtype=np.int64
        ),
        expected_rows,
    ):

        raise RuntimeError(
            "Progress feature_row mismatch."
        )

    if not np.array_equal(
        progress[
            "mutation_key"
        ].astype(str)
        .to_numpy(),
        df[
            "mutation_key"
        ].astype(str)
        .to_numpy(),
    ):

        raise RuntimeError(
            "Progress mutation order "
            "does not match eligible CSV."
        )


# ============================================================
# Finalization
# ============================================================

def finalize_outputs(
    df,
    progress,
    partial_matrix_path,
    output_dir,
):

    if not (
        progress[
            "status"
        ].eq(
            "PASS"
        )
        .all()
    ):

        return False

    print()
    print("=" * 110)
    print(
        "ALL MUTATIONS PASS — "
        "FINALIZING DRGN FEATURE SET"
    )
    print("=" * 110)

    X_mm = np.load(
        partial_matrix_path,
        mmap_mode="r",
    )

    if X_mm.shape != (
        len(df),
        MAX_LEN,
    ):

        raise RuntimeError(
            f"Partial matrix shape "
            f"{X_mm.shape}"
        )

    if not np.isfinite(
        X_mm
    ).all():

        raise RuntimeError(
            "Final matrix contains NaN/Inf."
        )

    X = np.asarray(
        X_mm,
        dtype=np.float32,
    )

    y = df[
        "label"
    ].to_numpy(
        dtype=np.int64
    )

    # Preserve original DRGN_testset row position.
    row_ids = df[
        "source_row"
    ].to_numpy(
        dtype=np.int64
    )

    final_npz = (
        output_dir
        / "drgn_d2deep_reproduced_2200.npz"
    )

    np.savez_compressed(
        final_npz,
        X=X,
        y=y,
        row_ids=row_ids,
    )

    # --------------------------------------------------------
    # Feature index
    # --------------------------------------------------------

    index_cols = [
        "feature_row",
        "source_row",
        "mutation_key",
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
        "label",
        "protein_length",
    ]

    feature_index = (
        progress[
            index_cols
        ]
        .copy()
    )

    feature_index_path = (
        output_dir
        / (
            "drgn_d2deep_reproduced_"
            "feature_index.csv"
        )
    )

    feature_index.to_csv(
        feature_index_path,
        index=False,
    )

    # --------------------------------------------------------
    # Official-compatible variable-length CSV
    #
    # mutation_key, "[L-dimensional vector]", label
    # no header
    # --------------------------------------------------------

    official_path = (
        output_dir
        / (
            "drgn_d2deep_reproduced_"
            "official_format.csv"
        )
    )

    with official_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.writer(
            f
        )

        for i, row in (
            progress.iterrows()
        ):

            L = int(
                row[
                    "protein_length"
                ]
            )

            active = (
                np.asarray(
                    X[
                        i,
                        :L
                    ],
                    dtype=np.float32,
                )
                .tolist()
            )

            writer.writerow(
                [
                    str(
                        row[
                            "mutation_key"
                        ]
                    ),
                    str(
                        active
                    ),
                    int(
                        row[
                            "label"
                        ]
                    ),
                ]
            )

    # --------------------------------------------------------
    # QC
    # --------------------------------------------------------

    qc_path = (
        output_dir
        / (
            "drgn_d2deep_reproduced_"
            "qc.csv"
        )
    )

    progress.to_csv(
        qc_path,
        index=False,
    )

    summary = {
        "stage":
            "41N",

        "dataset":
            "DRGN",

        "rows":
            int(
                len(df)
            ),

        "proteins":
            int(
                df[
                    "uniprot"
                ].nunique()
            ),

        "feature_shape":
            [
                int(
                    X.shape[0]
                ),
                int(
                    X.shape[1]
                ),
            ],

        "X_dtype":
            str(
                X.dtype
            ),

        "y_dtype":
            str(
                y.dtype
            ),

        "row_ids_dtype":
            str(
                row_ids.dtype
            ),

        "status_counts":
            progress[
                "status"
            ]
            .value_counts()
            .to_dict(),

        "local_reference_rows":
            int(
                progress[
                    "local_reference_exists"
                ]
                .fillna(
                    False
                )
                .astype(
                    bool
                )
                .sum()
            ),

        "outputs": {
            "npz":
                str(
                    final_npz
                ),

            "feature_index":
                str(
                    feature_index_path
                ),

            "official_format_csv":
                str(
                    official_path
                ),

            "qc_csv":
                str(
                    qc_path
                ),
        },
    }

    summary_path = (
        output_dir
        / (
            "drgn_d2deep_reproduced_"
            "summary.json"
        )
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        "Final NPZ:",
        final_npz
    )

    print(
        "Shape:",
        X.shape
    )

    print(
        "Index:",
        feature_index_path
    )

    print(
        "Official CSV:",
        official_path
    )

    print(
        "QC:",
        qc_path
    )

    print(
        "Summary:",
        summary_path
    )

    return True


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--eligible-csv",
        type=Path,
        default=ELIGIBLE_CSV,
    )

    parser.add_argument(
        "--audit-csv",
        type=Path,
        default=AUDIT_CSV,
    )

    parser.add_argument(
        "--only-mutation",
        type=str,
        default=None,
        help=(
            "Process exactly one mutation key, "
            "e.g. P25445_I184V"
        ),
    )

    parser.add_argument(
        "--only-protein",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Process at most N pending "
            "mutations this run."
        ),
    )

    parser.add_argument(
        "--reference-tol",
        type=float,
        default=None,
        help=(
            "When an existing Stage41J "
            "reference exists, require "
            "max_abs_diff <= this threshold."
        ),
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Delete existing Stage41N "
            "progress and restart."
        ),
    )

    args = parser.parse_args()

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    partial_path = (
        OUTDIR
        / (
            "drgn_d2deep_reproduced_"
            "2200.partial.npy"
        )
    )

    progress_path = (
        OUTDIR
        / (
            "drgn_d2deep_reproduced_"
            "progress.csv"
        )
    )

    # --------------------------------------------------------
    # Input
    # --------------------------------------------------------

    df = pd.read_csv(
        args.eligible_csv
    ).reset_index(
        drop=True
    )

    required = [
        "source_row",
        "mutation_key",
        "uniprot",
        "WT_sequence",
        "mut_sequence",
        "AA_orig",
        "position",
        "AA_targ",
        "label",
    ]

    missing = [
        c
        for c in required
        if c not in df.columns
    ]

    if missing:

        raise RuntimeError(
            f"Eligible CSV missing: "
            f"{missing}"
        )

    n = len(
        df
    )

    if n != 3603:

        raise RuntimeError(
            f"Expected 3603 eligible "
            f"DRGN rows, got {n}."
        )

    if (
        df[
            "mutation_key"
        ]
        .nunique()
        != n
    ):

        raise RuntimeError(
            "Duplicate mutation keys."
        )

    print("=" * 110)
    print(
        "STAGE 41N — DRGN MUTATION-SPECIFIC "
        "D2DEEP 2200D GENERATION"
    )
    print("=" * 110)

    print(
        "Mutations:",
        n
    )

    print(
        "Proteins:",
        df[
            "uniprot"
        ].nunique()
    )

    # --------------------------------------------------------
    # Confirm all Stage41M caches exist
    # --------------------------------------------------------

    print()
    print(
        "[1/5] VERIFYING PROTEIN CACHES"
    )

    audit = pd.read_csv(
        args.audit_csv
    )

    audit = audit[
        audit[
            "status"
        ].eq(
            "PASS"
        )
    ]

    missing_caches = []

    for _, row in (
        audit.iterrows()
    ):

        uid = str(
            row[
                "uniprot"
            ]
        )

        path = (
            REPRO_ROOT
            / uid
            / (
                f"{uid}"
                "_msa_maxpool20_fp32.npy"
            )
        )

        if not path.exists():

            missing_caches.append(
                uid
            )

    if missing_caches:

        raise RuntimeError(
            f"Missing Stage41M caches: "
            f"{missing_caches[:20]}"
        )

    print(
        "Protein caches:",
        f"{len(audit)}/{len(audit)} PASS"
    )

    # --------------------------------------------------------
    # Force restart
    # --------------------------------------------------------

    if args.force:

        for path in [
            partial_path,
            progress_path,
        ]:

            if path.exists():
                path.unlink()

    # --------------------------------------------------------
    # Progress + matrix
    # --------------------------------------------------------

    print()
    print(
        "[2/5] LOADING / CREATING "
        "CHECKPOINT"
    )

    if (
        progress_path.exists()
        and partial_path.exists()
    ):

        progress = pd.read_csv(
            progress_path
        )

        # Restore explicit progress-column dtypes after CSV reload.
        progress["status"] = (
            progress["status"]
            .fillna("PENDING")
            .astype(str)
        )

        progress["error"] = (
            progress["error"]
            .fillna("")
            .astype(str)
        )

        progress["mutation_key"] = (
            progress["mutation_key"]
            .astype(str)
        )

        progress["uniprot"] = (
            progress["uniprot"]
            .astype(str)
        )

        validate_progress(
            progress,
            df,
        )

        X_mm = np.load(
            partial_path,
            mmap_mode="r+",
        )

        if X_mm.shape != (
            n,
            MAX_LEN,
        ):

            raise RuntimeError(
                "Partial matrix "
                "shape mismatch."
            )

        print(
            "Resume checkpoint detected."
        )

        print(
            "Already PASS:",
            int(
                progress[
                    "status"
                ].eq(
                    "PASS"
                )
                .sum()
            )
        )

    elif (
        progress_path.exists()
        != partial_path.exists()
    ):

        raise RuntimeError(
            "Progress/matrix checkpoint "
            "is incomplete. "
            "Inspect before proceeding."
        )

    else:

        progress = (
            build_progress(
                df
            )
        )

        progress.to_csv(
            progress_path,
            index=False,
        )

        X_mm = (
            np.lib.format.open_memmap(
                partial_path,
                mode="w+",
                dtype=np.float32,
                shape=(
                    n,
                    MAX_LEN,
                ),
            )
        )

        X_mm[:] = 0.0

        X_mm.flush()

        print(
            "New checkpoint created."
        )

    # --------------------------------------------------------
    # Select pending rows
    # --------------------------------------------------------

    pending = (
        progress[
            "status"
        ].ne(
            "PASS"
        )
    )

    if args.only_mutation:

        pending &= (
            progress[
                "mutation_key"
            ]
            .eq(
                args.only_mutation
            )
        )

    if args.only_protein:

        pending &= (
            progress[
                "uniprot"
            ]
            .eq(
                args.only_protein
            )
        )

    selected = (
        progress[
            pending
        ]
        .copy()
    )

    if args.limit is not None:

        selected = (
            selected.head(
                args.limit
            )
        )

    print()
    print(
        "Selected pending mutations:",
        len(selected)
    )

    if len(selected) == 0:

        print(
            "Nothing to generate."
        )

        finalized = finalize_outputs(
            df,
            progress,
            partial_path,
            OUTDIR,
        )

        if not finalized:

            print(
                "Dataset is not yet complete."
            )

        return

    # --------------------------------------------------------
    # Load ProtT5 once
    # --------------------------------------------------------

    print()
    print(
        "[3/5] LOADING PROTT5 FP32 ONCE"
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
        torch.cuda.get_device_name(
            0
        )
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
        next(
            model.parameters()
        ).dtype
        != torch.float32
    ):

        raise RuntimeError(
            "Expected ProtT5 FP32."
        )

    model = model.to(
        device
    )

    model.eval()

    torch.cuda.empty_cache()

    gpu_report(
        "model loaded"
    )

    # --------------------------------------------------------
    # Protein-grouped generation
    # --------------------------------------------------------

    print()
    print(
        "[4/5] GENERATING FEATURES"
    )

    global_start = time.time()

    selected_by_protein = (
        selected.groupby(
            "uniprot",
            sort=False,
        )
    )

    total_selected = len(
        selected
    )

    completed_this_run = 0

    for (
        protein_number,
        (
            uniprot,
            protein_selected,
        ),
    ) in enumerate(
        selected_by_protein,
        start=1,
    ):

        uniprot = str(
            uniprot
        )

        cache_path = (
            REPRO_ROOT
            / uniprot
            / (
                f"{uniprot}"
                "_msa_maxpool20_fp32.npy"
            )
        )

        arr_wt = np.load(
            cache_path,
            mmap_mode="r",
        )

        protein_rows = df[
            df[
                "uniprot"
            ].eq(
                uniprot
            )
        ]

        wt_lengths = (
            protein_rows[
                "WT_sequence"
            ]
            .astype(str)
            .str.len()
            .unique()
        )

        if len(
            wt_lengths
        ) != 1:

            raise RuntimeError(
                f"{uniprot}: inconsistent "
                f"WT lengths."
            )

        protein_length = int(
            wt_lengths[0]
        )

        expected_shape_tail = (
            protein_length,
            POOLED_DIM,
        )

        if (
            arr_wt.ndim != 3
            or tuple(
                arr_wt.shape[1:]
            )
            != expected_shape_tail
        ):

            raise RuntimeError(
                f"{uniprot}: cache shape "
                f"{arr_wt.shape}"
            )

        print()
        print(
            "=" * 110
        )

        print(
            f"Protein "
            f"{protein_number}/"
            f"{selected['uniprot'].nunique()} "
            f"| {uniprot} "
            f"| L={protein_length} "
            f"| MSA_N={arr_wt.shape[0]} "
            f"| selected mutations="
            f"{len(protein_selected)}"
        )

        print(
            "=" * 110
        )

        # ----------------------------------------------------
        # WT GMM only once per protein
        # ----------------------------------------------------

        (
            wt_differences,
            wt_cache_existed,
        ) = get_wt_differences(
            uniprot=uniprot,
            arr_wt=arr_wt,
            force=False,
        )

        if wt_cache_existed:

            print(
                "    WT GMM cache: REUSE"
            )

        # ----------------------------------------------------
        # Mutations
        # ----------------------------------------------------

        for _, p_row in (
            protein_selected.iterrows()
        ):

            feature_row = int(
                p_row[
                    "feature_row"
                ]
            )

            source = df.iloc[
                feature_row
            ]

            mutation_key = str(
                source[
                    "mutation_key"
                ]
            )

            start = time.time()

            print()
            print(
                f"  [{completed_this_run + 1}"
                f"/{total_selected}] "
                f"{mutation_key}"
            )

            try:

                (
                    wt,
                    mut,
                ) = validate_mutation_row(
                    source
                )

                if len(
                    wt
                ) != protein_length:

                    raise RuntimeError(
                        "WT/cache length mismatch."
                    )

                # --------------------------------------------
                # Mutant ProtT5
                # --------------------------------------------

                torch.cuda.reset_peak_memory_stats(
                    0
                )

                mutant_embedding = (
                    encode_mutant(
                        sequence=mut,
                        tokenizer=tokenizer,
                        model=model,
                        device=device,
                    )
                )

                mutant_pooled = (
                    maxpool_mutant(
                        mutant_embedding
                    )
                )

                del mutant_embedding

                gc.collect()

                # --------------------------------------------
                # MUT GMM
                # --------------------------------------------

                mut_differences = (
                    calculate_mutant_differences(
                        arr_wt,
                        mutant_pooled,
                    )
                )

                active_feature = (
                    wt_differences
                    - mut_differences
                )

                if (
                    active_feature.shape
                    != (
                        protein_length,
                    )
                ):

                    raise RuntimeError(
                        "Active feature "
                        "shape mismatch."
                    )

                if not np.isfinite(
                    active_feature
                ).all():

                    raise RuntimeError(
                        "Feature contains NaN/Inf."
                    )

                # --------------------------------------------
                # Pad to 2200
                # --------------------------------------------

                feature_2200 = np.zeros(
                    MAX_LEN,
                    dtype=np.float64,
                )

                feature_2200[
                    :protein_length
                ] = active_feature

                # --------------------------------------------
                # Compare previous Stage41J result if present
                # --------------------------------------------

                local = (
                    local_reference_metrics(
                        uniprot=uniprot,
                        mutation_key=mutation_key,
                        generated=feature_2200,
                    )
                )

                if local[
                    "exists"
                ]:

                    print(
                        "    Local Stage41J "
                        "reference:"
                    )

                    print(
                        "      max abs diff =",
                        local[
                            "max_abs_diff"
                        ]
                    )

                    print(
                        "      MAE          =",
                        local[
                            "mae"
                        ]
                    )

                    print(
                        "      Pearson      =",
                        local[
                            "pearson"
                        ]
                    )

                    if (
                        args.reference_tol
                        is not None
                        and local[
                            "max_abs_diff"
                        ]
                        > args.reference_tol
                    ):

                        raise RuntimeError(
                            "Stage41J consistency "
                            "check failed: "
                            f"max_abs_diff="
                            f"{local['max_abs_diff']} "
                            f"> "
                            f"{args.reference_tol}"
                        )

                # --------------------------------------------
                # Log-prob QC
                # --------------------------------------------

                log_prob = (
                    mutation_position_log_prob(
                        arr_wt,
                        int(
                            source[
                                "position"
                            ]
                        ),
                    )
                )

                # --------------------------------------------
                # Persist matrix FIRST
                # --------------------------------------------

                X_mm[
                    feature_row,
                    :
                ] = (
                    feature_2200
                    .astype(
                        np.float32
                    )
                )

                X_mm.flush()

                elapsed = (
                    time.time()
                    - start
                )

                # --------------------------------------------
                # Then mark PASS
                # --------------------------------------------

                progress.loc[
                    feature_row,
                    "status"
                ] = "PASS"

                progress.loc[
                    feature_row,
                    "seconds"
                ] = elapsed

                progress.loc[
                    feature_row,
                    "mutation_log_prob"
                ] = log_prob

                progress.loc[
                    feature_row,
                    "local_reference_exists"
                ] = bool(
                    local[
                        "exists"
                    ]
                )

                progress.loc[
                    feature_row,
                    "local_reference_max_abs_diff"
                ] = local[
                    "max_abs_diff"
                ]

                progress.loc[
                    feature_row,
                    "local_reference_mae"
                ] = local[
                    "mae"
                ]

                progress.loc[
                    feature_row,
                    "local_reference_pearson"
                ] = local[
                    "pearson"
                ]

                progress.loc[
                    feature_row,
                    "error"
                ] = ""

                progress.to_csv(
                    progress_path,
                    index=False,
                )

                print(
                    f"    PASS | "
                    f"{elapsed:.1f}s"
                )

                gpu_report(
                    "mutation"
                )

                del mutant_pooled
                del mut_differences
                del active_feature
                del feature_2200

                gc.collect()
                torch.cuda.empty_cache()

            except Exception as exc:

                elapsed = (
                    time.time()
                    - start
                )

                progress.loc[
                    feature_row,
                    "status"
                ] = "FAIL"

                progress.loc[
                    feature_row,
                    "seconds"
                ] = elapsed

                progress.loc[
                    feature_row,
                    "error"
                ] = (
                    f"{type(exc).__name__}: "
                    f"{exc}"
                )

                progress.to_csv(
                    progress_path,
                    index=False,
                )

                print(
                    "    FAIL:",
                    progress.loc[
                        feature_row,
                        "error"
                    ]
                )

                gc.collect()
                torch.cuda.empty_cache()

            completed_this_run += 1

        del arr_wt
        del wt_differences

        gc.collect()

    # --------------------------------------------------------
    # Final status
    # --------------------------------------------------------

    del model

    gc.collect()
    torch.cuda.empty_cache()

    print()
    print(
        "[5/5] RUN SUMMARY"
    )

    pass_count = int(
        progress[
            "status"
        ].eq(
            "PASS"
        )
        .sum()
    )

    fail_count = int(
        progress[
            "status"
        ].eq(
            "FAIL"
        )
        .sum()
    )

    pending_count = int(
        progress[
            "status"
        ].eq(
            "PENDING"
        )
        .sum()
    )

    print(
        "PASS:",
        pass_count,
        "/",
        n
    )

    print(
        "FAIL:",
        fail_count
    )

    print(
        "PENDING:",
        pending_count
    )

    print(
        "This-run seconds:",
        time.time()
        - global_start
    )

    finalized = finalize_outputs(
        df=df,
        progress=progress,
        partial_matrix_path=partial_path,
        output_dir=OUTDIR,
    )

    print()
    print("=" * 110)

    if finalized:

        print(
            "STAGE 41N: COMPLETE — "
            "FINAL DRGN 2200D DATASET PUBLISHED"
        )

    else:

        print(
            "STAGE 41N: CHECKPOINT SAVED — "
            "RUN AGAIN TO CONTINUE"
        )

    print("=" * 110)


if __name__ == "__main__":

    main()