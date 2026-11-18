#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41E
Generate official-style ProtT5 MSA embeddings for P10415.

Official D2Deep behavior reproduced:
--------------------------------------
1. msa_protocol()
2. filtered MSA: N=110, L=239
3. because L < 501:
       BATCH_FILE_SIZE = 15
4. official loop uses floor(N / 15):
       effective N = 105
5. ProtT5 encoder FP32
6. batch size = 15
7. remove EOS token
8. obtain:
       (105, 239, 1024)
9. apply:
       nn.MaxPool1d(50)
   exactly on the official tensor orientation
10. obtain:
       (105, 239, 20)

Outputs
-------
data/features/d2deep/reproduction/P10415/

    P10415_msa_prott5_fp32.npy
    P10415_msa_maxpool20_fp32.npy
    P10415_msa_embedding_metadata.json

Batch checkpoints are also saved so interrupted runs
do not require recomputing finished batches.
"""

import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import T5Tokenizer, T5EncoderModel


# ============================================================
# Configuration
# ============================================================

UNIPROT = "P10415"

MODEL_NAME = "Rostlab/prot_t5_xl_uniref50"

D2DEEP_DIR = Path("data/raw/d2deep")

MSA_FILE = (
    D2DEEP_DIR
    / "all_msas"
    / f"{UNIPROT}.a3m"
)

OUTDIR = (
    Path("data/features/d2deep/reproduction")
    / UNIPROT
)

OFFICIAL_BATCH_SIZE = 15

EXPECTED_FILTERED_N = 110
EXPECTED_LENGTH = 239
EXPECTED_EFFECTIVE_N = 105
EXPECTED_HIDDEN = 1024
EXPECTED_POOLED = 20


# Official D2Deep functions
sys.path.insert(
    0,
    str(D2DEEP_DIR.resolve())
)

from D2Deep_functions import msa_protocol


# ============================================================
# Helpers
# ============================================================

def gb(n_bytes):
    return n_bytes / (1024 ** 3)


def gpu_report(stage):

    if not torch.cuda.is_available():
        return

    print(
        f"[{stage}] "
        f"allocated={gb(torch.cuda.memory_allocated(0)):.3f} GB | "
        f"reserved={gb(torch.cuda.memory_reserved(0)):.3f} GB | "
        f"peak={gb(torch.cuda.max_memory_allocated(0)):.3f} GB"
    )


def alignment_to_d2deep_sequences(aln):
    """
    Reproduce official calculation_WT_MUT preprocessing:

        temp = aln_subsection.matrix[line, :].tolist()
        x = [x.upper() for x in temp]
        " ".join(x)
        re.sub(r"[-.]", "X", sequence)
    """

    sequences = []

    for row_idx in range(aln.N):

        chars = aln.matrix[
            row_idx, :
        ].tolist()

        chars = [
            str(x).upper()
            for x in chars
        ]

        spaced = " ".join(chars)

        spaced = re.sub(
            r"[-.]",
            "X",
            spaced
        )

        sequences.append(spaced)

    return sequences


def encode_batch(
    model,
    tokenizer,
    sequences,
    device,
):
    """
    Reproduce D2Deep ProtT5 extraction:
    - batch_encode_plus
    - last_hidden_state
    - remove final EOS token
    """

    ids = tokenizer.batch_encode_plus(
        sequences,
        add_special_tokens=True,
        padding="longest",
    )

    input_ids = torch.tensor(
        ids["input_ids"],
        dtype=torch.long,
        device=device,
    )

    attention_mask = torch.tensor(
        ids["attention_mask"],
        dtype=torch.long,
        device=device,
    )

    with torch.inference_mode():

        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

    embedding = (
        output
        .last_hidden_state
        .detach()
        .cpu()
        .numpy()
    )

    batch_embeddings = []

    for seq_num in range(
        embedding.shape[0]
    ):

        seq_len = int(
            attention_mask[
                seq_num
            ].sum().item()
        )

        # exactly as official D2Deep:
        # remove final special token
        seq_emb = embedding[
            seq_num
        ][:seq_len - 1]

        batch_embeddings.append(
            seq_emb.astype(
                np.float32,
                copy=False
            )
        )

    del output
    del embedding
    del input_ids
    del attention_mask

    gc.collect()

    return batch_embeddings


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 100)
    print(
        "STAGE 41E — GENERATE OFFICIAL-STYLE "
        "P10415 MSA PROTT5 EMBEDDINGS"
    )
    print("=" * 100)

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True
    )

    batch_dir = (
        OUTDIR
        / "msa_batches_fp32"
    )

    batch_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if not MSA_FILE.exists():
        raise FileNotFoundError(
            MSA_FILE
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

    # ----------------------------------------------------------
    # 1. Official MSA preprocessing
    # ----------------------------------------------------------

    print("\n[1/6] Running official msa_protocol()...")

    aln = msa_protocol(
        str(MSA_FILE)
    )

    print(
        "Filtered MSA N:",
        aln.N
    )

    print(
        "Filtered MSA L:",
        aln.L
    )

    if aln.N != EXPECTED_FILTERED_N:
        raise RuntimeError(
            f"Expected N={EXPECTED_FILTERED_N}, "
            f"got {aln.N}"
        )

    if aln.L != EXPECTED_LENGTH:
        raise RuntimeError(
            f"Expected L={EXPECTED_LENGTH}, "
            f"got {aln.L}"
        )

    # ----------------------------------------------------------
    # 2. Convert to D2Deep ProtT5 strings
    # ----------------------------------------------------------

    print(
        "\n[2/6] Converting MSA to D2Deep ProtT5 strings..."
    )

    sequences = (
        alignment_to_d2deep_sequences(
            aln
        )
    )

    effective_n = (
        len(sequences)
        // OFFICIAL_BATCH_SIZE
    ) * OFFICIAL_BATCH_SIZE

    print(
        "Filtered sequences:",
        len(sequences)
    )

    print(
        "Official batch size:",
        OFFICIAL_BATCH_SIZE
    )

    print(
        "Official effective N:",
        effective_n
    )

    print(
        "Official omitted tail:",
        len(sequences) - effective_n
    )

    if (
        effective_n
        != EXPECTED_EFFECTIVE_N
    ):
        raise RuntimeError(
            f"Expected effective N="
            f"{EXPECTED_EFFECTIVE_N}, "
            f"got {effective_n}"
        )

    # Important:
    # reproduce official floor-loop behavior.
    sequences = sequences[
        :effective_n
    ]

    n_batches = (
        effective_n
        // OFFICIAL_BATCH_SIZE
    )

    print(
        "Official batches:",
        n_batches
    )

    # ----------------------------------------------------------
    # 3. Load tokenizer + FP32 model
    # ----------------------------------------------------------

    print(
        "\n[3/6] Loading tokenizer..."
    )

    tokenizer = (
        T5Tokenizer.from_pretrained(
            MODEL_NAME,
            do_lower_case=False,
        )
    )

    print(
        "Loading ProtT5 FP32 encoder..."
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
            "ProtT5 is not FP32."
        )

    model = model.to(device)

    model.eval()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    gpu_report(
        "model loaded"
    )

    # ----------------------------------------------------------
    # 4. Seven official batches
    # ----------------------------------------------------------

    print(
        "\n[4/6] Generating MSA embeddings..."
    )

    print(
        f"Total: {effective_n} sequences "
        f"= {n_batches} x "
        f"{OFFICIAL_BATCH_SIZE}"
    )

    batch_paths = []

    total_start = time.time()

    for batch_idx in range(
        n_batches
    ):

        start = (
            batch_idx
            * OFFICIAL_BATCH_SIZE
        )

        end = (
            start
            + OFFICIAL_BATCH_SIZE
        )

        batch_path = (
            batch_dir
            / (
                f"{UNIPROT}"
                f"_batch_{batch_idx:02d}"
                f"_rows_{start:03d}_{end-1:03d}"
                f".npy"
            )
        )

        batch_paths.append(
            batch_path
        )

        # Resume support
        if batch_path.exists():

            existing = np.load(
                batch_path,
                mmap_mode="r"
            )

            expected_shape = (
                OFFICIAL_BATCH_SIZE,
                EXPECTED_LENGTH,
                EXPECTED_HIDDEN,
            )

            if (
                existing.shape
                == expected_shape
                and existing.dtype
                == np.float32
            ):

                print(
                    f"[Batch {batch_idx+1}/{n_batches}] "
                    f"checkpoint exists — SKIP "
                    f"{existing.shape}"
                )

                del existing

                continue

            else:

                print(
                    f"[Batch {batch_idx+1}] "
                    "invalid checkpoint; recomputing."
                )

                del existing

        current = sequences[
            start:end
        ]

        print()
        print(
            f"[Batch {batch_idx+1}/{n_batches}] "
            f"MSA rows {start}-{end-1}"
        )

        batch_start = time.time()

        torch.cuda.reset_peak_memory_stats(
            0
        )

        embeddings = encode_batch(
            model=model,
            tokenizer=tokenizer,
            sequences=current,
            device=device,
        )

        arr = np.stack(
            embeddings,
            axis=0,
        ).astype(
            np.float32,
            copy=False,
        )

        expected_shape = (
            OFFICIAL_BATCH_SIZE,
            EXPECTED_LENGTH,
            EXPECTED_HIDDEN,
        )

        if (
            arr.shape
            != expected_shape
        ):
            raise RuntimeError(
                f"Batch shape mismatch: "
                f"{arr.shape} vs "
                f"{expected_shape}"
            )

        if not np.isfinite(
            arr
        ).all():
            raise RuntimeError(
                "Non-finite embedding values."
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
            "Saved:",
            batch_path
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
            f"batch {batch_idx+1}"
        )

        del embeddings
        del arr

        gc.collect()
        torch.cuda.empty_cache()

    # ----------------------------------------------------------
    # 5. Concatenate 105 x 239 x 1024
    # ----------------------------------------------------------

    print(
        "\n[5/6] Concatenating official 105 MSA embeddings..."
    )

    arrays = []

    for p in batch_paths:

        x = np.load(
            p
        )

        arrays.append(
            x
        )

    arr_WT = np.concatenate(
        arrays,
        axis=0,
    ).astype(
        np.float32,
        copy=False,
    )

    del arrays

    expected_full_shape = (
        EXPECTED_EFFECTIVE_N,
        EXPECTED_LENGTH,
        EXPECTED_HIDDEN,
    )

    print(
        "Full embedding shape:",
        arr_WT.shape
    )

    print(
        "Full embedding dtype:",
        arr_WT.dtype
    )

    if (
        arr_WT.shape
        != expected_full_shape
    ):
        raise RuntimeError(
            f"Expected "
            f"{expected_full_shape}, "
            f"got {arr_WT.shape}"
        )

    if not np.isfinite(
        arr_WT
    ).all():
        raise RuntimeError(
            "Full embedding contains "
            "NaN/Inf."
        )

    full_path = (
        OUTDIR
        / (
            f"{UNIPROT}"
            "_msa_prott5_fp32.npy"
        )
    )

    np.save(
        full_path,
        arr_WT,
        allow_pickle=False,
    )

    print(
        "Saved:",
        full_path
    )

    # ----------------------------------------------------------
    # 6. Official MaxPool1d(50)
    #
    # IMPORTANT:
    #
    # Input shape:
    #   N = 105
    #   C = 239
    #   L = 1024
    #
    # nn.MaxPool1d(50)
    #
    # Output:
    #   105 x 239 x 20
    #
    # This reproduces the exact tensor orientation used
    # in official D2Deep.
    # ----------------------------------------------------------

    print(
        "\n[6/6] Applying official nn.MaxPool1d(50)..."
    )

    m = nn.MaxPool1d(
        50
    )

    seq_temp = torch.from_numpy(
        arr_WT
    )

    pooled = (
        m(seq_temp)
        .numpy()
        .astype(
            np.float32,
            copy=False,
        )
    )

    expected_pooled_shape = (
        EXPECTED_EFFECTIVE_N,
        EXPECTED_LENGTH,
        EXPECTED_POOLED,
    )

    print(
        "Pooled shape:",
        pooled.shape
    )

    print(
        "Pooled dtype:",
        pooled.dtype
    )

    if (
        pooled.shape
        != expected_pooled_shape
    ):
        raise RuntimeError(
            f"Expected pooled "
            f"{expected_pooled_shape}, "
            f"got {pooled.shape}"
        )

    if not np.isfinite(
        pooled
    ).all():
        raise RuntimeError(
            "Pooled array contains NaN/Inf."
        )

    pooled_path = (
        OUTDIR
        / (
            f"{UNIPROT}"
            "_msa_maxpool20_fp32.npy"
        )
    )

    np.save(
        pooled_path,
        pooled,
        allow_pickle=False,
    )

    print(
        "Saved:",
        pooled_path
    )

    # ----------------------------------------------------------
    # Metadata
    # ----------------------------------------------------------

    total_elapsed = (
        time.time()
        - total_start
    )

    metadata = {

        "stage":
            "41E",

        "uniprot":
            UNIPROT,

        "model":
            MODEL_NAME,

        "dtype":
            "float32",

        "gpu":
            torch.cuda.get_device_name(0),

        "filtered_msa_n":
            int(aln.N),

        "filtered_msa_l":
            int(aln.L),

        "official_batch_size":
            OFFICIAL_BATCH_SIZE,

        "official_effective_n":
            effective_n,

        "official_omitted_tail":
            int(aln.N - effective_n),

        "n_batches":
            n_batches,

        "embedding_shape":
            list(arr_WT.shape),

        "pooled_shape":
            list(pooled.shape),

        "pooling":
            "torch.nn.MaxPool1d(kernel_size=50)",

        "gpu_peak_allocated_gb":
            gb(
                torch.cuda.max_memory_allocated(
                    0
                )
            ),

        "total_seconds":
            total_elapsed,

        "full_embedding_file":
            str(full_path),

        "pooled_embedding_file":
            str(pooled_path),
    }

    metadata_path = (
        OUTDIR
        / (
            f"{UNIPROT}"
            "_msa_embedding_metadata.json"
        )
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        "\nMetadata:",
        metadata_path
    )

    print()
    print("=" * 100)
    print(
        "STAGE 41E: PASS"
    )
    print(
        "ProtT5:",
        arr_WT.shape
    )
    print(
        "MaxPool:",
        pooled.shape
    )
    print(
        f"Total generation time: "
        f"{total_elapsed:.1f} s"
    )
    print("=" * 100)

    # Cleanup
    del pooled
    del arr_WT
    del model

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()