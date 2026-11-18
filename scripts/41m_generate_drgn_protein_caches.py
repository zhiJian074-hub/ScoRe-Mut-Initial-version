#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41M
Production generator for DRGN D2Deep protein-level pooled MSA caches.

Input
-----
data/interim/d2deep_feature_manifest/protein_msa_audit.csv

For every PASS protein without an existing cache:

    official MSA
        ↓
    official batching
        ↓
    ProtT5 FP32
        ↓
    batch x L x 1024
        ↓
    MaxPool1d(50)
        ↓
    batch x L x 20
        ↓
    write directly to disk

The 1024D representation is NOT permanently stored.

Features
--------
- one ProtT5 model load for entire run
- official FP32
- official batch rule
- resume support
- per-protein partial cache
- completed proteins automatically skipped
- failed proteins logged but do not stop full run
- no silent batch-size fallback
"""

# ============================================================
# Environment must be configured before NumPy/sklearn imports
# ============================================================

import os

os.environ["OMP_NUM_THREADS"] = "1"


import argparse
import gc
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from transformers import (
    T5EncoderModel,
    T5Tokenizer,
)


# Suppress only known non-critical HuggingFace warning.
warnings.filterwarnings(
    "ignore",
    message=r"`resume_download` is deprecated.*",
    category=FutureWarning,
)


# ============================================================
# Configuration
# ============================================================

MODEL_NAME = "Rostlab/prot_t5_xl_uniref50"

AUDIT_FILE = Path(
    "data/interim/d2deep_feature_manifest/protein_msa_audit.csv"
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

STATUS_DIR = Path(
    "data/interim/d2deep_feature_manifest"
)

HIDDEN_DIM = 1024
POOLED_DIM = 20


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


def gpu_report():

    return {
        "allocated_gb":
            gb(
                torch.cuda.memory_allocated(0)
            ),

        "reserved_gb":
            gb(
                torch.cuda.memory_reserved(0)
            ),

        "peak_gb":
            gb(
                torch.cuda.max_memory_allocated(0)
            ),
    }


def alignment_to_sequences(aln):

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


def encode_and_pool_batch(
    model,
    tokenizer,
    sequences,
    device,
    protein_length,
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
    )

    batch_embeddings = []

    for i in range(
        hidden.shape[0]
    ):

        seq_len = int(
            attention_mask[
                i
            ]
            .sum()
            .item()
        )

        residue_embedding = (
            hidden[
                i,
                :seq_len - 1,
                :
            ]
            .detach()
            .cpu()
        )

        if residue_embedding.shape != (
            protein_length,
            HIDDEN_DIM,
        ):

            raise RuntimeError(
                f"ProtT5 shape error: "
                f"{tuple(residue_embedding.shape)}"
            )

        batch_embeddings.append(
            residue_embedding
        )

    # Stack CPU FP32 tensors.
    batch_tensor = torch.stack(
        batch_embeddings,
        dim=0,
    )

    # Exact Stage41I / official pooling orientation:
    #
    # batch x protein-position x 1024
    #                      ↓
    # batch x protein-position x 20
    pool = nn.MaxPool1d(
        50
    )

    pooled = (
        pool(
            batch_tensor
        )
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
    del batch_tensor
    del batch_embeddings

    gc.collect()

    return pooled


# ============================================================
# Protein generation
# ============================================================

def process_protein(
    row,
    model,
    tokenizer,
    device,
    force=False,
):

    uniprot = str(
        row["uniprot"]
    )

    protein_length = int(
        row["protein_length"]
    )

    filtered_n = int(
        row["filtered_msa_n"]
    )

    effective_n = int(
        row["effective_msa_n"]
    )

    batch_size = int(
        row["official_batch_size"]
    )

    n_batches = int(
        row["n_batches"]
    )

    outdir = (
        REPRO_ROOT
        / uniprot
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    final_path = (
        outdir
        / (
            f"{uniprot}"
            "_msa_maxpool20_fp32.npy"
        )
    )

    partial_path = (
        outdir
        / (
            f"{uniprot}"
            "_msa_maxpool20_fp32.partial.npy"
        )
    )

    progress_path = (
        outdir
        / (
            f"{uniprot}"
            "_msa_maxpool20_progress.json"
        )
    )

    metadata_path = (
        outdir
        / (
            f"{uniprot}"
            "_msa_embedding_metadata.json"
        )
    )

    expected_shape = (
        effective_n,
        protein_length,
        POOLED_DIM,
    )

    # --------------------------------------------------------
    # Existing completed cache
    # --------------------------------------------------------

    if (
        final_path.exists()
        and not force
    ):

        existing = np.load(
            final_path,
            mmap_mode="r",
        )

        if (
            existing.shape
            == expected_shape
            and
            existing.dtype
            == np.float32
        ):

            del existing

            return {
                "uniprot":
                    uniprot,

                "status":
                    "SKIP_EXISTING",

                "protein_length":
                    protein_length,

                "effective_msa_n":
                    effective_n,

                "batch_size":
                    batch_size,

                "seconds":
                    0.0,

                "peak_gpu_gb":
                    None,

                "error":
                    None,
            }

        del existing

        raise RuntimeError(
            f"Existing final cache has "
            f"incorrect shape: {final_path}"
        )

    # --------------------------------------------------------
    # MSA
    # --------------------------------------------------------

    msa_file = (
        MSA_DIR
        / f"{uniprot}.a3m"
    )

    if not msa_file.exists():

        raise FileNotFoundError(
            msa_file
        )

    aln = msa_protocol(
        str(msa_file)
    )

    if (
        aln.L != protein_length
        or aln.N != filtered_n
    ):

        raise RuntimeError(
            f"Audit drift: "
            f"expected N={filtered_n}, "
            f"L={protein_length}; "
            f"got N={aln.N}, L={aln.L}"
        )

    sequences = (
        alignment_to_sequences(
            aln
        )[
            :effective_n
        ]
    )

    # --------------------------------------------------------
    # Resume state
    # --------------------------------------------------------

    completed_batches = set()

    if (
        progress_path.exists()
        and partial_path.exists()
        and not force
    ):

        progress = json.loads(
            progress_path.read_text(
                encoding="utf-8"
            )
        )

        completed_batches = set(
            int(x)
            for x in progress.get(
                "completed_batches",
                []
            )
        )

        pooled_memmap = np.load(
            partial_path,
            mmap_mode="r+",
        )

        if (
            pooled_memmap.shape
            != expected_shape
        ):

            raise RuntimeError(
                "Partial cache shape mismatch."
            )

        print(
            f"    resume: "
            f"{len(completed_batches)}/"
            f"{n_batches} batches"
        )

    else:

        if force:

            for p in [
                partial_path,
                progress_path,
            ]:

                if p.exists():
                    p.unlink()

        pooled_memmap = (
            np.lib.format.open_memmap(
                partial_path,
                mode="w+",
                dtype=np.float32,
                shape=expected_shape,
            )
        )

        completed_batches = set()

    # --------------------------------------------------------
    # Generate
    # --------------------------------------------------------

    start_time = time.time()

    torch.cuda.reset_peak_memory_stats(
        0
    )

    for batch_idx in range(
        n_batches
    ):

        if batch_idx in (
            completed_batches
        ):

            continue

        start = (
            batch_idx
            * batch_size
        )

        end = (
            start
            + batch_size
        )

        current = sequences[
            start:end
        ]

        batch_start = time.time()

        try:

            pooled = (
                encode_and_pool_batch(
                    model=model,
                    tokenizer=tokenizer,
                    sequences=current,
                    device=device,
                    protein_length=protein_length,
                )
            )

        except torch.cuda.OutOfMemoryError:

            torch.cuda.empty_cache()

            raise RuntimeError(
                f"CUDA OOM: "
                f"{uniprot}, "
                f"L={protein_length}, "
                f"batch={batch_size}"
            )

        expected_batch = (
            batch_size,
            protein_length,
            POOLED_DIM,
        )

        if pooled.shape != (
            expected_batch
        ):

            raise RuntimeError(
                f"Pooled batch shape "
                f"{pooled.shape} != "
                f"{expected_batch}"
            )

        if not np.isfinite(
            pooled
        ).all():

            raise RuntimeError(
                "NaN/Inf detected."
            )

        pooled_memmap[
            start:end
        ] = pooled

        pooled_memmap.flush()

        completed_batches.add(
            batch_idx
        )

        progress = {
            "uniprot":
                uniprot,

            "protein_length":
                protein_length,

            "effective_msa_n":
                effective_n,

            "batch_size":
                batch_size,

            "n_batches":
                n_batches,

            "completed_batches":
                sorted(
                    completed_batches
                ),
        }

        progress_path.write_text(
            json.dumps(
                progress,
                indent=2,
            ),
            encoding="utf-8",
        )

        elapsed = (
            time.time()
            - batch_start
        )

        print(
            f"    batch "
            f"{batch_idx + 1:4d}/"
            f"{n_batches:<4d} "
            f"rows "
            f"{start:4d}-"
            f"{end - 1:<4d} "
            f"{elapsed:6.1f}s"
        )

        del pooled

        gc.collect()
        torch.cuda.empty_cache()

    # --------------------------------------------------------
    # Finalize
    # --------------------------------------------------------

    pooled_memmap.flush()

    del pooled_memmap

    # Verify partial file before rename.
    check = np.load(
        partial_path,
        mmap_mode="r",
    )

    if (
        check.shape != expected_shape
        or check.dtype != np.float32
    ):

        raise RuntimeError(
            "Final partial cache validation failed."
        )

    del check

    # Atomic-ish replace on same filesystem.
    if final_path.exists():
        final_path.unlink()

    partial_path.replace(
        final_path
    )

    if progress_path.exists():
        progress_path.unlink()

    total_seconds = (
        time.time()
        - start_time
    )

    gpu = gpu_report()

    metadata = {
        "stage":
            "41M",

        "mode":
            "production_pooled_only",

        "uniprot":
            uniprot,

        "protein_length":
            protein_length,

        "filtered_msa_n":
            filtered_n,

        "effective_msa_n":
            effective_n,

        "official_batch_size":
            batch_size,

        "n_batches":
            n_batches,

        "model":
            MODEL_NAME,

        "dtype":
            "float32",

        "pooled_shape":
            list(
                expected_shape
            ),

        "pooling":
            "torch.nn.MaxPool1d(50)",

        "gpu":
            torch.cuda.get_device_name(
                0
            ),

        "peak_gpu_gb":
            gpu[
                "peak_gb"
            ],

        "total_seconds":
            total_seconds,

        "output_file":
            str(
                final_path
            ),
    }

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return {
        "uniprot":
            uniprot,

        "status":
            "PASS",

        "protein_length":
            protein_length,

        "effective_msa_n":
            effective_n,

        "batch_size":
            batch_size,

        "seconds":
            total_seconds,

        "peak_gpu_gb":
            gpu["peak_gb"],

        "error":
            None,
    }


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audit-csv",
        type=Path,
        default=AUDIT_FILE,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only first N pending proteins.",
    )

    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Process one UniProt only.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
    )

    parser.add_argument(
        "--sort",
        choices=[
            "easy",
            "uniprot",
        ],
        default="easy",
    )

    args = parser.parse_args()

    print("=" * 110)
    print(
        "STAGE 41M — DRGN PRODUCTION "
        "POOLED MSA CACHE GENERATION"
    )
    print("=" * 110)

    audit = pd.read_csv(
        args.audit_csv
    )

    audit = audit[
        audit[
            "status"
        ].eq(
            "PASS"
        )
    ].copy()

    # Approximate transformer workload.
    #
    # Attention cost grows approximately with L².
    audit[
        "work_score"
    ] = (
        audit[
            "effective_msa_n"
        ]
        *
        (
            audit[
                "protein_length"
            ] ** 2
        )
    )

    if args.only is not None:

        audit = audit[
            audit[
                "uniprot"
            ].eq(
                args.only
            )
        ]

    if args.sort == "easy":

        audit = audit.sort_values(
            [
                "work_score",
                "uniprot",
            ]
        )

    else:

        audit = audit.sort_values(
            "uniprot"
        )

    if args.limit is not None:

        audit = audit.head(
            args.limit
        )

    print(
        "Selected proteins:",
        len(audit)
    )

    print()
    print(
        "Loading ProtT5 once..."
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
            legacy=True,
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
            "Expected FP32 model."
        )

    model = model.to(
        device
    )

    model.eval()

    print(
        "ProtT5 loaded."
    )

    STATUS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    status_path = (
        STATUS_DIR
        / "41m_production_status.csv"
    )

    summary_path = (
        STATUS_DIR
        / "41m_production_summary.json"
    )

    results = []

    total = len(
        audit
    )

    global_start = time.time()

    for i, (
        _,
        row,
    ) in enumerate(
        audit.iterrows(),
        start=1,
    ):

        uniprot = str(
            row["uniprot"]
        )

        print()
        print(
            "=" * 110
        )

        print(
            f"[{i}/{total}] "
            f"{uniprot} | "
            f"L={int(row['protein_length'])} | "
            f"N={int(row['effective_msa_n'])} | "
            f"batch="
            f"{int(row['official_batch_size'])}"
        )

        print(
            "=" * 110
        )

        try:

            result = process_protein(
                row=row,
                model=model,
                tokenizer=tokenizer,
                device=device,
                force=args.force,
            )

        except Exception as e:

            result = {
                "uniprot":
                    uniprot,

                "status":
                    "FAIL",

                "protein_length":
                    int(
                        row[
                            "protein_length"
                        ]
                    ),

                "effective_msa_n":
                    int(
                        row[
                            "effective_msa_n"
                        ]
                    ),

                "batch_size":
                    int(
                        row[
                            "official_batch_size"
                        ]
                    ),

                "seconds":
                    None,

                "peak_gpu_gb":
                    None,

                "error":
                    (
                        f"{type(e).__name__}: "
                        f"{e}"
                    ),
            }

            print(
                "FAIL:",
                result[
                    "error"
                ]
            )

            gc.collect()
            torch.cuda.empty_cache()

        results.append(
            result
        )

        # Save after every protein.
        pd.DataFrame(
            results
        ).to_csv(
            status_path,
            index=False,
        )

        print(
            "Status:",
            result[
                "status"
            ]
        )

    # ========================================================
    # Summary
    # ========================================================

    result_df = pd.DataFrame(
        results
    )

    n_pass = int(
        result_df[
            "status"
        ].eq(
            "PASS"
        ).sum()
    )

    n_skip = int(
        result_df[
            "status"
        ].eq(
            "SKIP_EXISTING"
        ).sum()
    )

    n_fail = int(
        result_df[
            "status"
        ].eq(
            "FAIL"
        ).sum()
    )

    elapsed = (
        time.time()
        - global_start
    )

    summary = {
        "selected_proteins":
            int(
                len(result_df)
            ),

        "generated_pass":
            n_pass,

        "skipped_existing":
            n_skip,

        "failed":
            n_fail,

        "elapsed_seconds":
            elapsed,

        "status_csv":
            str(
                status_path
            ),
    }

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 110)
    print(
        "STAGE 41M SUMMARY"
    )
    print("=" * 110)

    for key, value in (
        summary.items()
    ):

        print(
            f"{key:28s}: {value}"
        )

    print("=" * 110)


if __name__ == "__main__":
    main()