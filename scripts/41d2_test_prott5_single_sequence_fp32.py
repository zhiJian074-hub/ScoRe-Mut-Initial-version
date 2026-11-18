#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41D-2
ProtT5 FP32 single-sequence feasibility test.

Goal:
Test whether NVIDIA T1000 8GB can run the same default FP32
T5EncoderModel configuration used by official D2Deep.

Gold-standard:
    UniProt P10415
    WT length = 239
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


def gb(x):
    return x / (1024 ** 3)


def gpu_report(stage):
    print(f"\n[{stage}]")

    print(
        "GPU allocated:     ",
        f"{gb(torch.cuda.memory_allocated(0)):.3f} GB"
    )

    print(
        "GPU reserved:      ",
        f"{gb(torch.cuda.memory_reserved(0)):.3f} GB"
    )

    print(
        "GPU max allocated: ",
        f"{gb(torch.cuda.max_memory_allocated(0)):.3f} GB"
    )


def main():

    print("=" * 80)
    print("STAGE 41D-2 — PROTT5 FP32 SINGLE-SEQUENCE TEST")
    print("=" * 80)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    device = torch.device("cuda:0")

    print("torch:", torch.__version__)
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "Total VRAM:",
        f"{gb(torch.cuda.get_device_properties(0).total_memory):.2f} GB"
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    # --------------------------------------------------------------
    # P10415 WT
    # --------------------------------------------------------------

    df = pd.read_csv(TRAINING_POOL)

    sub = df[df["uniprot"].eq("P10415")]

    if len(sub) == 0:
        raise RuntimeError("P10415 not found")

    wt = str(sub.iloc[0]["WT_sequence"])

    print("\nP10415 WT length:", len(wt))

    if len(wt) != 239:
        raise RuntimeError(
            f"Unexpected WT length: {len(wt)}"
        )

    sequence = " ".join(list(wt))

    # --------------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------------

    print("\nLoading tokenizer...")

    tokenizer = T5Tokenizer.from_pretrained(
        MODEL_NAME,
        do_lower_case=False,
    )

    ids = tokenizer.batch_encode_plus(
        [sequence],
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

    print("Input shape:", tuple(input_ids.shape))

    # --------------------------------------------------------------
    # IMPORTANT:
    # Same default dtype as official D2Deep:
    #
    # model = T5EncoderModel.from_pretrained(...)
    #
    # No torch_dtype=float16.
    # --------------------------------------------------------------

    print("\nLoading ProtT5 encoder in official-style FP32...")

    try:

        model = T5EncoderModel.from_pretrained(
            MODEL_NAME,
            low_cpu_mem_usage=True,
        )

    except Exception as e:

        print("\nMODEL LOAD FAILED")
        print(type(e).__name__)
        print(str(e))
        raise

    first_parameter = next(model.parameters())

    print("CPU model dtype:", first_parameter.dtype)

    if first_parameter.dtype != torch.float32:
        raise RuntimeError(
            f"Expected FP32, got {first_parameter.dtype}"
        )

    # --------------------------------------------------------------
    # GPU
    # --------------------------------------------------------------

    print("\nMoving FP32 model to GPU...")

    try:

        model = model.to(device)

    except torch.cuda.OutOfMemoryError:

        print("\nCUDA OOM WHILE MOVING FP32 MODEL TO GPU")

        gpu_report("model.to(cuda) OOM")

        sys.exit(2)

    model.eval()

    print(
        "GPU model dtype:",
        next(model.parameters()).dtype
    )

    gpu_report("FP32 model loaded")

    # --------------------------------------------------------------
    # Forward
    # --------------------------------------------------------------

    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    print("\nRunning FP32 forward...")

    try:

        with torch.inference_mode():

            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

    except torch.cuda.OutOfMemoryError:

        print("\nCUDA OOM DURING FP32 FORWARD")

        gpu_report("FP32 forward OOM")

        sys.exit(3)

    embedding = output.last_hidden_state

    print("\nRaw embedding shape:")
    print(tuple(embedding.shape))

    print(
        "Embedding dtype:",
        embedding.dtype
    )

    seq_len = int(
        attention_mask[0].sum().item()
    )

    residue_embedding = embedding[
        0,
        :seq_len - 1,
        :
    ]

    print("\nResidue embedding shape:")
    print(tuple(residue_embedding.shape))

    shape_ok = (
        tuple(residue_embedding.shape)
        == (239, 1024)
    )

    finite_ok = bool(
        torch.isfinite(residue_embedding).all()
    )

    print("Expected:", (239, 1024))
    print("Shape PASS:", shape_ok)
    print("Finite values:", finite_ok)

    gpu_report("after FP32 forward")

    # --------------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------------

    del output
    del embedding
    del residue_embedding
    del input_ids
    del attention_mask
    del model

    gc.collect()

    torch.cuda.empty_cache()

    gpu_report("after cleanup")

    print("\n" + "=" * 80)

    if shape_ok and finite_ok:

        print(
            "STAGE 41D-2 FP32 SINGLE-SEQUENCE TEST: PASS"
        )

    else:

        print(
            "STAGE 41D-2 FP32 SINGLE-SEQUENCE TEST: FAIL"
        )

    print("=" * 80)


if __name__ == "__main__":
    main()