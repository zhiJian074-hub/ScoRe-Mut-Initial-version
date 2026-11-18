#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41D-3
Official-style ProtT5 FP32 batch=15 feasibility test for P10415.

Goals
-----
1. Use the official D2Deep msa_protocol().
2. Verify filtered MSA = 110 x 239.
3. Select the first official batch of 15 sequences.
4. Run ProtT5 encoder in FP32.
5. Measure NVIDIA T1000 8GB memory.
6. Compare row-0 embedding:
      batch=15 vs batch=1
   to verify batch-size numerical consistency.

This step does NOT generate the final D2Deep feature yet.
"""

import gc
import re
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import T5Tokenizer, T5EncoderModel


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(".")
D2DEEP_DIR = PROJECT_ROOT / "data" / "raw" / "d2deep"
MSA_FILE = D2DEEP_DIR / "all_msas" / "P10415.a3m"

sys.path.insert(0, str(D2DEEP_DIR.resolve()))

from D2Deep_functions import msa_protocol


MODEL_NAME = "Rostlab/prot_t5_xl_uniref50"


def gb(x):
    return x / (1024 ** 3)


def gpu_report(stage):
    print(f"\n[{stage}]")

    print(
        f"GPU allocated:      "
        f"{gb(torch.cuda.memory_allocated(0)):.3f} GB"
    )

    print(
        f"GPU reserved:       "
        f"{gb(torch.cuda.memory_reserved(0)):.3f} GB"
    )

    print(
        f"GPU max allocated:  "
        f"{gb(torch.cuda.max_memory_allocated(0)):.3f} GB"
    )


def alignment_to_d2deep_sequences(aln):
    """
    Reproduce official calculation_WT_MUT preprocessing:

        temp = aln_subsection.matrix[line, :].tolist()
        x = [x.upper() for x in temp]
        " ".join(...)
        re.sub(r"[-.]", "X", sequence)

    Returns spaced ProtT5 strings.
    """

    sequences = []

    for row_idx in range(aln.N):

        chars = aln.matrix[row_idx, :].tolist()

        chars = [str(x).upper() for x in chars]

        spaced = " ".join(chars)

        spaced = re.sub(r"[-.]", "X", spaced)

        sequences.append(spaced)

    return sequences


def extract_residue_embeddings(
    model,
    tokenizer,
    sequences,
    device,
):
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

    hidden = output.last_hidden_state

    residue_embeddings = []

    for seq_num in range(hidden.shape[0]):

        seq_len = int(
            attention_mask[seq_num].sum().item()
        )

        # Remove EOS exactly as D2Deep does.
        emb = hidden[
            seq_num,
            :seq_len - 1,
            :
        ]

        residue_embeddings.append(
            emb.detach().cpu().numpy()
        )

    del output
    del hidden
    del input_ids
    del attention_mask

    return residue_embeddings


def main():

    print("=" * 84)
    print("STAGE 41D-3 — OFFICIAL PROTT5 FP32 BATCH=15 TEST")
    print("=" * 84)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")

    device = torch.device("cuda:0")

    print("GPU:", torch.cuda.get_device_name(0))

    print(
        "Total VRAM:",
        f"{gb(torch.cuda.get_device_properties(0).total_memory):.2f} GB"
    )

    # ------------------------------------------------------------------
    # Official MSA preprocessing
    # ------------------------------------------------------------------

    print("\nLoading official P10415 MSA...")

    aln = msa_protocol(str(MSA_FILE))

    print("Filtered MSA N:", aln.N)
    print("Filtered MSA L:", aln.L)

    if aln.N != 110:
        raise RuntimeError(
            f"Expected filtered N=110, got {aln.N}"
        )

    if aln.L != 239:
        raise RuntimeError(
            f"Expected L=239, got {aln.L}"
        )

    sequences = alignment_to_d2deep_sequences(aln)

    # Official P10415 batch size.
    official_batch_size = 15

    effective_n = (
        aln.N // official_batch_size
    ) * official_batch_size

    print("Official batch size:", official_batch_size)
    print("Official effective N:", effective_n)
    print("Official omitted tail:", aln.N - effective_n)

    first_batch = sequences[:15]

    print("\nFirst batch sequence count:", len(first_batch))

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------

    print("\nLoading tokenizer...")

    tokenizer = T5Tokenizer.from_pretrained(
        MODEL_NAME,
        do_lower_case=False,
    )

    tokenized = tokenizer.batch_encode_plus(
        first_batch,
        add_special_tokens=True,
        padding="longest",
    )

    token_lengths = [
        sum(mask)
        for mask in tokenized["attention_mask"]
    ]

    print(
        "Token lengths:",
        sorted(set(token_lengths))
    )

    if any(x != 240 for x in token_lengths):
        raise RuntimeError(
            f"Unexpected token lengths: {token_lengths}"
        )

    # ------------------------------------------------------------------
    # FP32 model
    # ------------------------------------------------------------------

    print("\nLoading ProtT5 FP32 encoder...")

    model = T5EncoderModel.from_pretrained(
        MODEL_NAME,
        low_cpu_mem_usage=True,
    )

    print(
        "CPU dtype:",
        next(model.parameters()).dtype
    )

    try:

        model = model.to(device)

    except torch.cuda.OutOfMemoryError:

        print(
            "\nCUDA OOM while moving model to GPU."
        )

        sys.exit(2)

    model.eval()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    gpu_report("FP32 model loaded")

    # ------------------------------------------------------------------
    # Official batch=15
    # ------------------------------------------------------------------

    print("\nRunning official batch=15 forward...")

    try:

        emb_batch15 = extract_residue_embeddings(
            model=model,
            tokenizer=tokenizer,
            sequences=first_batch,
            device=device,
        )

    except torch.cuda.OutOfMemoryError:

        print("\nCUDA OOM DURING BATCH=15 FORWARD")

        gpu_report("batch15 OOM")

        sys.exit(3)

    gpu_report("after batch=15 forward")

    shapes = [
        tuple(x.shape)
        for x in emb_batch15
    ]

    unique_shapes = sorted(set(shapes))

    print("\nBatch=15 residue embedding shapes:")
    print(unique_shapes)

    expected_shape = (239, 1024)

    shape_pass = (
        len(unique_shapes) == 1
        and unique_shapes[0] == expected_shape
    )

    print("Shape PASS:", shape_pass)

    # ------------------------------------------------------------------
    # Batch-size fidelity check
    #
    # Run the same row-0 alone using the SAME loaded model.
    # ------------------------------------------------------------------

    print("\nRunning row-0 again with batch=1...")

    emb_batch1 = extract_residue_embeddings(
        model=model,
        tokenizer=tokenizer,
        sequences=[first_batch[0]],
        device=device,
    )[0]

    row0_batch15 = emb_batch15[0]

    abs_diff = np.abs(
        row0_batch15.astype(np.float64)
        -
        emb_batch1.astype(np.float64)
    )

    max_abs_diff = float(abs_diff.max())
    mean_abs_diff = float(abs_diff.mean())

    flat_a = row0_batch15.reshape(-1).astype(np.float64)
    flat_b = emb_batch1.reshape(-1).astype(np.float64)

    pearson = float(
        np.corrcoef(flat_a, flat_b)[0, 1]
    )

    allclose_1e6 = bool(
        np.allclose(
            row0_batch15,
            emb_batch1,
            atol=1e-6,
            rtol=1e-6,
        )
    )

    print("\n" + "-" * 84)
    print("BATCH-SIZE NUMERICAL FIDELITY")
    print("-" * 84)

    print(
        f"max_abs_diff:    {max_abs_diff:.12g}"
    )

    print(
        f"mean_abs_diff:   {mean_abs_diff:.12g}"
    )

    print(
        f"Pearson:         {pearson:.12f}"
    )

    print(
        f"allclose 1e-6:   {allclose_1e6}"
    )

    gpu_report("after batch-size comparison")

    # ------------------------------------------------------------------
    # Final
    # ------------------------------------------------------------------

    print("\n" + "=" * 84)

    if shape_pass:

        print(
            "STAGE 41D-3 OFFICIAL BATCH=15 TEST: PASS"
        )

    else:

        print(
            "STAGE 41D-3 OFFICIAL BATCH=15 TEST: FAIL"
        )

    print("=" * 84)

    del model
    del emb_batch15
    del emb_batch1

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()