#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41D
Single-sequence ProtT5 encoder feasibility test for D2Deep reproduction.

Gold-standard protein:
    UniProt: P10415
    Length : 239 aa

Purpose:
1. Load ProtT5 encoder only.
2. Use FP16 on NVIDIA T1000 8GB.
3. Run exactly one P10415 WT sequence.
4. Verify residue embedding shape = (239, 1024).
5. Record GPU memory usage.

This script DOES NOT:
- run the full MSA;
- calculate GMM;
- generate D2Deep 2200D features yet.
"""

from pathlib import Path
import gc
import sys

import pandas as pd
import torch
from transformers import T5Tokenizer, T5EncoderModel


MODEL_NAME = "Rostlab/prot_t5_xl_uniref50"

TRAINING_POOL = Path(
    "data/processed/training/d2deep_training_pool_2200.csv"
)


def gpu_gb(x: int) -> float:
    return x / (1024 ** 3)


def report_gpu_memory(stage: str):
    if not torch.cuda.is_available():
        return

    allocated = torch.cuda.memory_allocated(0)
    reserved = torch.cuda.memory_reserved(0)
    max_allocated = torch.cuda.max_memory_allocated(0)

    print(f"\n[{stage}]")
    print(f"GPU allocated:      {gpu_gb(allocated):.3f} GB")
    print(f"GPU reserved:       {gpu_gb(reserved):.3f} GB")
    print(f"GPU max allocated:  {gpu_gb(max_allocated):.3f} GB")


def main():
    print("=" * 80)
    print("STAGE 41D — PROTT5 SINGLE-SEQUENCE GPU TEST")
    print("=" * 80)

    # ------------------------------------------------------------------
    # Environment
    # ------------------------------------------------------------------
    print("torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda:0")

    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "GPU total VRAM:",
        f"{gpu_gb(torch.cuda.get_device_properties(0).total_memory):.2f} GB"
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    # ------------------------------------------------------------------
    # Load P10415 WT
    # ------------------------------------------------------------------
    df = pd.read_csv(TRAINING_POOL)

    sub = df[df["uniprot"].eq("P10415")]

    if len(sub) == 0:
        raise RuntimeError("P10415 not found in training pool.")

    wt = str(sub.iloc[0]["WT_sequence"])

    print("\nProtein: P10415")
    print("WT length:", len(wt))

    if len(wt) != 239:
        raise RuntimeError(
            f"Unexpected P10415 length: {len(wt)}"
        )

    # D2Deep / ProtT5 style:
    # M A H A G R ...
    seq_spaced = " ".join(list(wt))

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------
    print("\nLoading tokenizer...")

    tokenizer = T5Tokenizer.from_pretrained(
        MODEL_NAME
    )

    ids = tokenizer.batch_encode_plus(
        [seq_spaced],
        add_special_tokens=True,
        padding="longest",
    )

    input_ids = torch.tensor(
        ids["input_ids"],
        dtype=torch.long,
    )

    attention_mask = torch.tensor(
        ids["attention_mask"],
        dtype=torch.long,
    )

    print("Input IDs shape:", tuple(input_ids.shape))
    print("Attention shape:", tuple(attention_mask.shape))

    expected_tokens = len(wt) + 1

    if input_ids.shape[1] != expected_tokens:
        raise RuntimeError(
            f"Token count mismatch: "
            f"{input_ids.shape[1]} vs expected {expected_tokens}"
        )

    # ------------------------------------------------------------------
    # Load encoder directly as FP16
    # ------------------------------------------------------------------
    print("\nLoading ProtT5 encoder in FP16...")
    print("This may take several minutes on first run.")

    try:
        model = T5EncoderModel.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )

    except Exception as e:
        print("\nMODEL LOAD FAILED")
        print(type(e).__name__)
        print(str(e))
        raise

    print("Model loaded on CPU.")

    # Move to GPU
    try:
        model = model.to(device)
    except torch.cuda.OutOfMemoryError:
        print("\nCUDA OOM WHILE MOVING MODEL TO GPU")
        report_gpu_memory("OOM during model.to(cuda)")
        sys.exit(2)

    model.eval()

    report_gpu_memory("model loaded")

    # ------------------------------------------------------------------
    # Single WT forward
    # ------------------------------------------------------------------
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    print("\nRunning one-sequence forward...")

    try:
        with torch.inference_mode():
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

    except torch.cuda.OutOfMemoryError:
        print("\nCUDA OOM DURING FORWARD")
        report_gpu_memory("OOM during forward")
        sys.exit(3)

    embedding = output.last_hidden_state

    print("\nRaw embedding shape:")
    print(tuple(embedding.shape))

    # Shape should be:
    # [batch=1, residues + EOS=240, hidden=1024]
    expected_raw_shape = (1, len(wt) + 1, 1024)

    raw_shape_ok = (
        tuple(embedding.shape) == expected_raw_shape
    )

    print(
        "Expected raw shape:",
        expected_raw_shape
    )
    print(
        "Raw shape PASS:",
        raw_shape_ok
    )

    # Replicate D2Deep behavior:
    # remove final EOS token
    seq_len = int(attention_mask[0].sum().item())

    residue_embedding = embedding[
        0,
        :seq_len - 1,
        :
    ]

    print("\nResidue embedding shape:")
    print(tuple(residue_embedding.shape))

    expected_residue_shape = (
        len(wt),
        1024,
    )

    residue_shape_ok = (
        tuple(residue_embedding.shape)
        == expected_residue_shape
    )

    print(
        "Expected residue shape:",
        expected_residue_shape
    )

    print(
        "Residue shape PASS:",
        residue_shape_ok
    )

    print(
        "Finite values:",
        bool(torch.isfinite(residue_embedding).all())
    )

    report_gpu_memory("after forward")

    # ------------------------------------------------------------------
    # Clean-up
    # ------------------------------------------------------------------
    del output
    del embedding
    del residue_embedding
    del input_ids
    del attention_mask
    del model

    gc.collect()
    torch.cuda.empty_cache()

    report_gpu_memory("after cleanup")

    print("\n" + "=" * 80)

    if raw_shape_ok and residue_shape_ok:
        print("STAGE 41D SINGLE-SEQUENCE TEST: PASS")
    else:
        print("STAGE 41D SINGLE-SEQUENCE TEST: FAIL")

    print("=" * 80)


if __name__ == "__main__":
    main()