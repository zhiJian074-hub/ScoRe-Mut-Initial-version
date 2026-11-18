#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41I
Generic official-style D2Deep protein-level MSA embedding generator.

Example
-------
python scripts/41i_generate_d2deep_msa_embeddings.py --uniprot P25445

Pipeline
--------
A3M
 -> official msa_protocol()
 -> filtered MSA
 -> official batching rule
 -> ProtT5 FP32
 -> remove EOS
 -> residue embeddings: N x L x 1024
 -> nn.MaxPool1d(50)
 -> N x L x 20

Important
---------
The original D2Deep implementation uses:

    if L < 501:
        BATCH_FILE_SIZE = 15
    else:
        BATCH_FILE_SIZE = 1

and loops over:

    range(floor(N / BATCH_FILE_SIZE))

Therefore trailing incomplete batches are intentionally discarded here
to reproduce the original behavior.

Outputs
-------
data/features/d2deep/reproduction/<UNIPROT>/

    <UNIPROT>_msa_prott5_fp32.npy
    <UNIPROT>_msa_maxpool20_fp32.npy
    <UNIPROT>_msa_embedding_metadata.json

Intermediate batch checkpoints:
    msa_batches_fp32/
"""

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from transformers import (
    T5EncoderModel,
    T5Tokenizer,
)


# ============================================================
# Fixed project paths
# ============================================================

MODEL_NAME = "Rostlab/prot_t5_xl_uniref50"

TRAINING_POOL = Path(
    "data/processed/training/d2deep_training_pool_2200.csv"
)

D2DEEP_DIR = Path(
    "data/raw/d2deep"
)

MSA_DIR = (
    D2DEEP_DIR
    / "all_msas"
)

REPRO_ROOT = Path(
    "data/features/d2deep/reproduction"
)

HIDDEN_DIM = 1024
POOLED_DIM = 20


# official D2Deep function
sys.path.insert(
    0,
    str(D2DEEP_DIR.resolve())
)

from D2Deep_functions import msa_protocol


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
        f"allocated="
        f"{gb(torch.cuda.memory_allocated(0)):.3f} GB | "
        f"reserved="
        f"{gb(torch.cuda.memory_reserved(0)):.3f} GB | "
        f"peak="
        f"{gb(torch.cuda.max_memory_allocated(0)):.3f} GB"
    )


def load_training_wt(
    uniprot,
):

    df = pd.read_csv(
        TRAINING_POOL
    )

    sub = df[
        df["uniprot"].eq(
            uniprot
        )
    ]

    if len(sub) == 0:
        raise RuntimeError(
            f"{uniprot} not found in training pool."
        )

    n_unique = (
        sub["WT_sequence"]
        .nunique()
    )

    if n_unique != 1:
        raise RuntimeError(
            f"{uniprot} has {n_unique} "
            f"unique WT sequences."
        )

    wt = str(
        sub.iloc[0][
            "WT_sequence"
        ]
    )

    return wt, sub


def alignment_to_sequences(
    aln,
):
    """
    Reproduce D2Deep preprocessing:

        chars -> uppercase
        join using spaces
        '-' and '.' -> X
    """

    sequences = []

    for row_idx in range(
        aln.N
    ):

        chars = (
            aln.matrix[
                row_idx,
                :
            ]
            .tolist()
        )

        chars = [
            str(x).upper()
            for x in chars
        ]

        sequence = " ".join(
            chars
        )

        sequence = re.sub(
            r"[-.]",
            "X",
            sequence,
        )

        sequences.append(
            sequence
        )

    return sequences


def get_row0_sequence(
    aln,
):

    row0 = "".join(
        str(x)
        for x in
        aln.matrix[
            0,
            :
        ].tolist()
    )

    row0_ungapped = (
        row0
        .replace("-", "")
        .replace(".", "")
    )

    return row0, row0_ungapped


def encode_batch(
    model,
    tokenizer,
    sequences,
    device,
    expected_length,
):

    encoded = (
        tokenizer.batch_encode_plus(
            sequences,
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
        .detach()
        .cpu()
        .numpy()
    )

    embeddings = []

    for seq_idx in range(
        hidden.shape[0]
    ):

        seq_len = int(
            attention_mask[
                seq_idx
            ]
            .sum()
            .item()
        )

        residue_embedding = (
            hidden[
                seq_idx,
                :seq_len - 1,
                :
            ]
            .astype(
                np.float32,
                copy=False,
            )
        )

        if (
            residue_embedding.shape
            != (
                expected_length,
                HIDDEN_DIM,
            )
        ):
            raise RuntimeError(
                f"Unexpected embedding shape "
                f"{residue_embedding.shape}"
            )

        embeddings.append(
            residue_embedding
        )

    del output
    del hidden
    del input_ids
    del attention_mask

    gc.collect()

    return np.stack(
        embeddings,
        axis=0,
    )


# ============================================================
# Main generation
# ============================================================

def generate(
    uniprot,
    force=False,
):

    print("=" * 100)
    print(
        f"STAGE 41I — GENERIC D2DEEP "
        f"MSA EMBEDDING GENERATOR: {uniprot}"
    )
    print("=" * 100)

    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------

    msa_file = (
        MSA_DIR
        / f"{uniprot}.a3m"
    )

    outdir = (
        REPRO_ROOT
        / uniprot
    )

    batch_dir = (
        outdir
        / "msa_batches_fp32"
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    batch_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    full_path = (
        outdir
        / f"{uniprot}_msa_prott5_fp32.npy"
    )

    pooled_path = (
        outdir
        / f"{uniprot}_msa_maxpool20_fp32.npy"
    )

    metadata_path = (
        outdir
        / f"{uniprot}_msa_embedding_metadata.json"
    )

    if not msa_file.exists():
        raise FileNotFoundError(
            msa_file
        )

    # --------------------------------------------------------
    # Training WT
    # --------------------------------------------------------

    print("\n[1/7] TRAINING WT")

    wt, training_rows = (
        load_training_wt(
            uniprot
        )
    )

    protein_length = len(
        wt
    )

    print(
        "Training rows:",
        len(training_rows)
    )

    print(
        "WT length:",
        protein_length
    )

    # --------------------------------------------------------
    # Official MSA preprocessing
    # --------------------------------------------------------

    print(
        "\n[2/7] OFFICIAL msa_protocol()"
    )

    aln = msa_protocol(
        str(msa_file)
    )

    print(
        "Filtered MSA N:",
        aln.N
    )

    print(
        "Filtered MSA L:",
        aln.L
    )

    if aln.L != protein_length:
        raise RuntimeError(
            f"MSA L={aln.L}, "
            f"WT L={protein_length}"
        )

    # --------------------------------------------------------
    # Row-0 QC
    # --------------------------------------------------------

    print(
        "\n[3/7] ROW-0 WT QC"
    )

    _, row0 = (
        get_row0_sequence(
            aln
        )
    )

    row0_match = (
        row0 == wt
    )

    print(
        "Row-0 exact WT match:",
        row0_match
    )

    if not row0_match:
        raise RuntimeError(
            "Filtered MSA row-0 "
            "does not match training WT."
        )

    # --------------------------------------------------------
    # Official batching rule
    # --------------------------------------------------------

    print(
        "\n[4/7] OFFICIAL BATCHING"
    )

    if protein_length < 501:

        batch_size = 15

    else:

        batch_size = 1

    effective_n = (
        aln.N
        // batch_size
    ) * batch_size

    omitted_tail = (
        aln.N
        - effective_n
    )

    n_batches = (
        effective_n
        // batch_size
    )

    print(
        "Official batch size:",
        batch_size
    )

    print(
        "Effective MSA N:",
        effective_n
    )

    print(
        "Omitted tail:",
        omitted_tail
    )

    print(
        "Number of batches:",
        n_batches
    )

    if effective_n <= 0:
        raise RuntimeError(
            "No effective MSA sequences."
        )

    sequences = (
        alignment_to_sequences(
            aln
        )
    )

    # Preserve original floor-loop behavior.
    sequences = sequences[
        :effective_n
    ]

    # --------------------------------------------------------
    # Existing finished output
    # --------------------------------------------------------

    expected_full_shape = (
        effective_n,
        protein_length,
        HIDDEN_DIM,
    )

    expected_pooled_shape = (
        effective_n,
        protein_length,
        POOLED_DIM,
    )

    if (
        not force
        and full_path.exists()
        and pooled_path.exists()
    ):

        existing_full = np.load(
            full_path,
            mmap_mode="r",
        )

        existing_pool = np.load(
            pooled_path,
            mmap_mode="r",
        )

        if (
            existing_full.shape
            == expected_full_shape
            and
            existing_pool.shape
            == expected_pooled_shape
        ):

            print()
            print(
                "Existing complete cache detected."
            )

            print(
                "ProtT5:",
                existing_full.shape
            )

            print(
                "MaxPool:",
                existing_pool.shape
            )

            print()
            print("=" * 100)
            print(
                "STAGE 41I: CACHE ALREADY COMPLETE"
            )
            print("=" * 100)

            return

        del existing_full
        del existing_pool

    # --------------------------------------------------------
    # GPU/model
    # --------------------------------------------------------

    print(
        "\n[5/7] PROTT5 FP32"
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

    print(
        "VRAM:",
        f"{gb(torch.cuda.get_device_properties(0).total_memory):.2f} GB"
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
            "Expected ProtT5 FP32."
        )

    model = model.to(
        device
    )

    model.eval()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(
        0
    )

    gpu_report(
        "model loaded"
    )

    # --------------------------------------------------------
    # Generate/checkpoint batches
    # --------------------------------------------------------

    print(
        "\n[6/7] GENERATING BATCHES"
    )

    total_start = time.time()

    batch_paths = []

    for batch_idx in range(
        n_batches
    ):

        start = (
            batch_idx
            * batch_size
        )

        end = (
            start
            + batch_size
        )

        batch_path = (
            batch_dir
            / (
                f"{uniprot}"
                f"_batch_{batch_idx:04d}"
                f"_rows_{start:04d}_{end-1:04d}"
                f".npy"
            )
        )

        batch_paths.append(
            batch_path
        )

        expected_batch_shape = (
            batch_size,
            protein_length,
            HIDDEN_DIM,
        )

        # Resume.
        if (
            not force
            and batch_path.exists()
        ):

            existing = np.load(
                batch_path,
                mmap_mode="r",
            )

            if (
                existing.shape
                == expected_batch_shape
                and
                existing.dtype
                == np.float32
            ):

                print(
                    f"[Batch "
                    f"{batch_idx + 1}/"
                    f"{n_batches}] "
                    f"checkpoint OK — SKIP"
                )

                del existing

                continue

            del existing

        current_sequences = (
            sequences[
                start:end
            ]
        )

        print()
        print(
            f"[Batch "
            f"{batch_idx + 1}/"
            f"{n_batches}] "
            f"rows {start}-{end - 1}"
        )

        batch_start = (
            time.time()
        )

        torch.cuda.reset_peak_memory_stats(
            0
        )

        try:

            arr = encode_batch(
                model=model,
                tokenizer=tokenizer,
                sequences=current_sequences,
                device=device,
                expected_length=protein_length,
            )

        except torch.cuda.OutOfMemoryError:

            gpu_report(
                "CUDA OOM"
            )

            raise RuntimeError(
                f"CUDA OOM for {uniprot}: "
                f"L={protein_length}, "
                f"batch={batch_size}"
            )

        if (
            arr.shape
            != expected_batch_shape
        ):
            raise RuntimeError(
                f"Batch shape mismatch: "
                f"{arr.shape} != "
                f"{expected_batch_shape}"
            )

        if not np.isfinite(
            arr
        ).all():
            raise RuntimeError(
                "Embedding contains "
                "NaN/Inf."
            )

        np.save(
            batch_path,
            arr,
            allow_pickle=False,
        )

        elapsed = (
            time.time()
            - batch_start
        )

        print(
            "Shape:",
            arr.shape
        )

        print(
            "dtype:",
            arr.dtype
        )

        print(
            f"Time: {elapsed:.1f} s"
        )

        gpu_report(
            f"batch {batch_idx + 1}"
        )

        del arr

        gc.collect()
        torch.cuda.empty_cache()

    # --------------------------------------------------------
    # Concatenate
    # --------------------------------------------------------

    print(
        "\n[7/7] CONCATENATE + MAXPOOL"
    )

    arrays = [
        np.load(p)
        for p in batch_paths
    ]

    arr_msa = (
        np.concatenate(
            arrays,
            axis=0,
        )
        .astype(
            np.float32,
            copy=False,
        )
    )

    del arrays

    print(
        "ProtT5 full shape:",
        arr_msa.shape
    )

    if (
        arr_msa.shape
        != expected_full_shape
    ):
        raise RuntimeError(
            f"Full shape mismatch: "
            f"{arr_msa.shape}"
        )

    np.save(
        full_path,
        arr_msa,
        allow_pickle=False,
    )

    # Exact official tensor orientation:
    #
    # N x protein_position x 1024
    #
    # MaxPool1d treats:
    # N = batch
    # C = protein positions
    # L = embedding dimensions
    #
    # 1024 -> floor pooling -> 20
    pool = nn.MaxPool1d(
        50
    )

    pooled = (
        pool(
            torch.from_numpy(
                arr_msa
            )
        )
        .numpy()
        .astype(
            np.float32,
            copy=False,
        )
    )

    print(
        "MaxPool shape:",
        pooled.shape
    )

    if (
        pooled.shape
        != expected_pooled_shape
    ):
        raise RuntimeError(
            f"Pooled shape mismatch: "
            f"{pooled.shape}"
        )

    if not np.isfinite(
        pooled
    ).all():
        raise RuntimeError(
            "Pooled array contains "
            "NaN/Inf."
        )

    np.save(
        pooled_path,
        pooled,
        allow_pickle=False,
    )

    total_seconds = (
        time.time()
        - total_start
    )

    metadata = {
        "stage":
            "41I",

        "uniprot":
            uniprot,

        "protein_length":
            protein_length,

        "training_rows":
            int(
                len(training_rows)
            ),

        "msa_file":
            str(msa_file),

        "filtered_msa_n":
            int(aln.N),

        "filtered_msa_l":
            int(aln.L),

        "row0_exact_wt":
            True,

        "official_batch_size":
            batch_size,

        "official_effective_n":
            effective_n,

        "official_omitted_tail":
            omitted_tail,

        "n_batches":
            n_batches,

        "model":
            MODEL_NAME,

        "protT5_dtype":
            "float32",

        "embedding_shape":
            list(
                arr_msa.shape
            ),

        "pooled_shape":
            list(
                pooled.shape
            ),

        "pooling":
            "torch.nn.MaxPool1d(50)",

        "torch_version":
            torch.__version__,

        "transformers_version":
            __import__(
                "transformers"
            ).__version__,

        "gpu":
            torch.cuda.get_device_name(
                0
            ),

        "total_seconds":
            total_seconds,

        "full_embedding_file":
            str(full_path),

        "pooled_file":
            str(pooled_path),
    }

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print(
        "Saved ProtT5:",
        full_path
    )

    print(
        "Saved MaxPool:",
        pooled_path
    )

    print(
        "Saved metadata:",
        metadata_path
    )

    print()
    print("=" * 100)
    print(
        "STAGE 41I: PASS"
    )

    print(
        "ProtT5:",
        arr_msa.shape
    )

    print(
        "MaxPool:",
        pooled.shape
    )

    print(
        f"Time: "
        f"{total_seconds:.1f} s"
    )

    print("=" * 100)

    del pooled
    del arr_msa
    del model

    gc.collect()
    torch.cuda.empty_cache()


# ============================================================
# CLI
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--uniprot",
        required=True,
        type=str,
        help="UniProt ID, e.g. P25445",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute existing checkpoints/cache.",
    )

    return parser.parse_args()


if __name__ == "__main__":

    args = parse_args()

    generate(
        uniprot=args.uniprot.strip(),
        force=args.force,
    )