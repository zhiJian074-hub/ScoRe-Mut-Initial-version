#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage 41F
Reproduce the D2Deep mutation-specific epistatic feature for:

    P10415_G33R

Pipeline
--------
official P10415 MSA pooled representation:
    (105, 239, 20)

+
G33R mutant:
    ProtT5 FP32
    -> (239, 1024)
    -> MaxPool1d(50)
    -> (239, 20)

Then reproduce official D2Deep GMM calculation:

    Difference_WT(position)
    Difference_MUT(position)

    Log dif =
        Difference_WT - Difference_MUT

Finally:
    239D -> zero pad -> 2200D

And compare with:
1. official D2Deep training 2200D feature
2. official protein_landscape feature, when available
"""

import ast
import csv
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from scipy.stats import spearmanr
from sklearn.mixture import GaussianMixture
from transformers import T5Tokenizer, T5EncoderModel


# ============================================================
# Configuration
# ============================================================

UNIPROT = "P10415"

AA_ORIG = "G"
POSITION = 33
AA_TARG = "R"

MUTATION_KEY = f"{UNIPROT}_{AA_ORIG}{POSITION}{AA_TARG}"

MODEL_NAME = "Rostlab/prot_t5_xl_uniref50"

POOL_CSV = Path(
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

REPRO_DIR = (
    Path("data/features/d2deep/reproduction")
    / UNIPROT
)

MSA_POOLED_FILE = (
    REPRO_DIR
    / f"{UNIPROT}_msa_maxpool20_fp32.npy"
)

EXPECTED_LENGTH = 239
PAD_LENGTH = 2200
EXPECTED_MSA_N = 105
EXPECTED_POOLED_DIM = 20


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


def build_mutation_key_if_needed(df):

    if "mutation_key" in df.columns:
        return df

    required = [
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
    ]

    missing = [
        x for x in required
        if x not in df.columns
    ]

    if missing:
        raise RuntimeError(
            f"Cannot construct mutation_key; missing: {missing}"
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


def load_official_training_feature():

    index = pd.read_csv(
        OFFICIAL_INDEX
    )

    index = build_mutation_key_if_needed(
        index
    )

    hits = index[
        index["mutation_key"].eq(
            MUTATION_KEY
        )
    ]

    print(
        "Official training-index hits:",
        len(hits)
    )

    if len(hits) != 1:
        raise RuntimeError(
            f"Expected exactly 1 official feature for "
            f"{MUTATION_KEY}, got {len(hits)}"
        )

    z = np.load(
        OFFICIAL_NPZ
    )

    if "X" in z.files:
        X = z["X"]
    else:
        if len(z.files) != 1:
            raise RuntimeError(
                f"Cannot determine NPZ feature key: {z.files}"
            )
        X = z[z.files[0]]

    if len(index) != X.shape[0]:
        raise RuntimeError(
            f"Index rows={len(index)} "
            f"but feature rows={X.shape[0]}"
        )

    # Prefer explicit feature_row if available.
    if "feature_row" in hits.columns:

        row_idx = int(
            hits.iloc[0]["feature_row"]
        )

    elif "training_feature_row" in hits.columns:

        row_idx = int(
            hits.iloc[0][
                "training_feature_row"
            ]
        )

    else:
        # dataframe row alignment fallback
        row_idx = int(
            hits.index[0]
        )

    vec = np.asarray(
        X[row_idx],
        dtype=np.float64,
    )

    if vec.shape != (PAD_LENGTH,):
        raise RuntimeError(
            f"Official feature shape={vec.shape}, "
            f"expected {(PAD_LENGTH,)}"
        )

    print(
        "Official training feature row:",
        row_idx
    )

    return vec, row_idx


def find_landscape_file():

    patterns = [
        f"*{UNIPROT}*maxpool.csv",
        f"*{UNIPROT}*confidence*.csv",
    ]

    matches = []

    for pattern in patterns:
        matches.extend(
            LANDSCAPE_DIR.glob(
                pattern
            )
        )

    # unique paths
    matches = sorted(
        set(matches)
    )

    if len(matches) == 0:
        return None

    # Prefer exact maxpool landscape.
    preferred = [
        p for p in matches
        if "maxpool" in p.name.lower()
    ]

    if len(preferred) == 1:
        return preferred[0]

    if len(matches) == 1:
        return matches[0]

    print(
        "Landscape candidates:"
    )

    for p in matches:
        print("  ", p)

    # For P10415 there should normally be one relevant file.
    return preferred[0] if preferred else matches[0]


def load_landscape_feature():

    path = find_landscape_file()

    if path is None:

        print(
            "Official landscape: not found."
        )

        return None, None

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

        reader = csv.reader(f)

        for row in reader:

            if len(row) < 2:
                continue

            key = str(
                row[0]
            ).strip()

            if key != MUTATION_KEY:
                continue

            raw = ast.literal_eval(
                row[1]
            )

            vec239 = np.asarray(
                raw,
                dtype=np.float64,
            )

            print(
                "Landscape raw vector length:",
                len(vec239)
            )

            if len(vec239) != EXPECTED_LENGTH:
                raise RuntimeError(
                    f"Landscape feature length="
                    f"{len(vec239)}, "
                    f"expected={EXPECTED_LENGTH}"
                )

            vec2200 = np.zeros(
                PAD_LENGTH,
                dtype=np.float64,
            )

            vec2200[
                :EXPECTED_LENGTH
            ] = vec239

            return vec2200, path

    raise RuntimeError(
        f"{MUTATION_KEY} not found "
        f"in {path}"
    )


def encode_mutant(
    mut_sequence,
    tokenizer,
    model,
    device,
):

    # Official D2Deep sequence style:
    # "M A H A ..."
    sequence = " ".join(
        list(mut_sequence)
    )

    ids = tokenizer.batch_encode_plus(
        [sequence],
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

    hidden = (
        output
        .last_hidden_state
    )

    seq_len = int(
        attention_mask[0]
        .sum()
        .item()
    )

    # Remove final EOS.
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


def official_differences(arr):

    """
    Reproduce:

        gmm = GaussianMixture(n_components=1).fit(first_col)
        densities = gmm.score_samples(first_col)
        threshold = np.percentile(densities, 1)
        differences.append(densities[0] - threshold)

    arr shape:
        N x L x 20
    """

    differences = []

    for col in range(
        arr.shape[1]
    ):

        first_col = arr[
            :,
            col,
            :
        ]

        # IMPORTANT:
        # no random_state and no custom hyperparameters,
        # matching official call.
        gmm = GaussianMixture(
            n_components=1
        ).fit(
            first_col
        )

        densities = (
            gmm.score_samples(
                first_col
            )
        )

        threshold = (
            np.percentile(
                densities,
                1
            )
        )

        differences.append(
            densities[0]
            - threshold
        )

    return np.asarray(
        differences,
        dtype=np.float64,
    )


def calculate_position_log_prob(
    arr,
    position_1based,
):

    col = position_1based - 1

    first_col = arr[
        :,
        col,
        :
    ]

    gmm = GaussianMixture(
        n_components=1
    ).fit(
        first_col
    )

    densities = (
        gmm.score_samples(
            first_col
        )
    )

    # Same semantic quantity as official code.
    return round(
        float(
            np.mean(
                densities
            )
        ),
        3,
    )


def metric_summary(
    ours,
    official,
    prefix,
):

    ours = np.asarray(
        ours,
        dtype=np.float64,
    )

    official = np.asarray(
        official,
        dtype=np.float64,
    )

    d = ours - official

    mae = float(
        np.mean(
            np.abs(d)
        )
    )

    rmse = float(
        np.sqrt(
            np.mean(
                d ** 2
            )
        )
    )

    max_abs = float(
        np.max(
            np.abs(d)
        )
    )

    pearson = float(
        np.corrcoef(
            ours,
            official,
        )[0, 1]
    )

    spearman = float(
        spearmanr(
            ours,
            official,
        ).statistic
    )

    exact = bool(
        np.array_equal(
            ours,
            official,
        )
    )

    result = {
        f"{prefix}_pearson":
            pearson,

        f"{prefix}_spearman":
            spearman,

        f"{prefix}_mae":
            mae,

        f"{prefix}_rmse":
            rmse,

        f"{prefix}_max_abs_diff":
            max_abs,

        f"{prefix}_exact_equal":
            exact,
    }

    for tol in [
        1e-6,
        1e-5,
        1e-4,
        1e-3,
    ]:

        result[
            f"{prefix}_allclose_{tol:g}"
        ] = bool(
            np.allclose(
                ours,
                official,
                atol=tol,
                rtol=tol,
            )
        )

    return result


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 104)
    print(
        "STAGE 41F — REPRODUCE "
        "P10415_G33R D2DEEP FEATURE"
    )
    print("=" * 104)

    REPRO_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ----------------------------------------------------------
    # 1. Mutation QC
    # ----------------------------------------------------------

    print(
        "\n[1/7] Loading mutation..."
    )

    pool = pd.read_csv(
        POOL_CSV
    )

    hits = pool[
        (pool["uniprot"].eq(UNIPROT))
        & (pool["AA_orig"].eq(AA_ORIG))
        & (pool["position"].eq(POSITION))
        & (pool["AA_targ"].eq(AA_TARG))
    ]

    if len(hits) != 1:
        raise RuntimeError(
            f"Expected exactly one {MUTATION_KEY}, "
            f"got {len(hits)}"
        )

    row = hits.iloc[0]

    wt_sequence = str(
        row["WT_sequence"]
    )

    mut_sequence = str(
        row["mut_sequence"]
    )

    print(
        "Mutation:",
        MUTATION_KEY
    )

    print(
        "WT length:",
        len(wt_sequence)
    )

    print(
        "MUT length:",
        len(mut_sequence)
    )

    if (
        len(wt_sequence) != EXPECTED_LENGTH
        or len(mut_sequence) != EXPECTED_LENGTH
    ):
        raise RuntimeError(
            "WT/MUT sequence length mismatch."
        )

    if (
        wt_sequence[
            POSITION - 1
        ]
        != AA_ORIG
    ):
        raise RuntimeError(
            "WT residue mapping error."
        )

    if (
        mut_sequence[
            POSITION - 1
        ]
        != AA_TARG
    ):
        raise RuntimeError(
            "Mutant residue mapping error."
        )

    diff_positions = [
        i + 1
        for i, (a, b)
        in enumerate(
            zip(
                wt_sequence,
                mut_sequence,
            )
        )
        if a != b
    ]

    print(
        "WT/MUT differing positions:",
        diff_positions
    )

    if diff_positions != [POSITION]:
        raise RuntimeError(
            "Mutant sequence contains "
            "unexpected substitutions."
        )

    # ----------------------------------------------------------
    # 2. Load cached official-style MSA representation
    # ----------------------------------------------------------

    print(
        "\n[2/7] Loading cached MSA pooled representation..."
    )

    arr_WT = np.load(
        MSA_POOLED_FILE
    )

    print(
        "MSA pooled shape:",
        arr_WT.shape
    )

    print(
        "MSA pooled dtype:",
        arr_WT.dtype
    )

    expected_shape = (
        EXPECTED_MSA_N,
        EXPECTED_LENGTH,
        EXPECTED_POOLED_DIM,
    )

    if (
        arr_WT.shape
        != expected_shape
    ):
        raise RuntimeError(
            f"Expected {expected_shape}, "
            f"got {arr_WT.shape}"
        )

    if not np.isfinite(
        arr_WT
    ).all():
        raise RuntimeError(
            "MSA pooled data contains NaN/Inf."
        )

    # ----------------------------------------------------------
    # 3. Generate G33R mutant ProtT5
    # ----------------------------------------------------------

    print(
        "\n[3/7] Generating G33R ProtT5 FP32 embedding..."
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable."
        )

    device = torch.device(
        "cuda:0"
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
        mut_sequence=mut_sequence,
        tokenizer=tokenizer,
        model=model,
        device=device,
    )

    print(
        "Mutant ProtT5 shape:",
        mutant_embedding.shape
    )

    if (
        mutant_embedding.shape
        != (
            EXPECTED_LENGTH,
            1024,
        )
    ):
        raise RuntimeError(
            "Mutant ProtT5 shape error."
        )

    gpu_report(
        "after mutant forward"
    )

    mutant_embedding_path = (
        REPRO_DIR
        / f"{MUTATION_KEY}_mutant_prott5_fp32.npy"
    )

    np.save(
        mutant_embedding_path,
        mutant_embedding,
        allow_pickle=False,
    )

    # ----------------------------------------------------------
    # 4. Official MaxPool1d(50)
    # ----------------------------------------------------------

    print(
        "\n[4/7] Applying official MaxPool1d(50) to mutant..."
    )

    m = nn.MaxPool1d(
        50
    )

    mutant_tensor = (
        torch.from_numpy(
            mutant_embedding
        )
        .unsqueeze(0)
    )

    mutant_pooled = (
        m(
            mutant_tensor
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
            EXPECTED_LENGTH,
            EXPECTED_POOLED_DIM,
        )
    ):
        raise RuntimeError(
            "Mutant pooled shape error."
        )

    mutant_pooled_path = (
        REPRO_DIR
        / f"{MUTATION_KEY}_mutant_maxpool20_fp32.npy"
    )

    np.save(
        mutant_pooled_path,
        mutant_pooled,
        allow_pickle=False,
    )

    # ProtT5 no longer needed.
    del model
    del mutant_tensor

    gc.collect()
    torch.cuda.empty_cache()

    # ----------------------------------------------------------
    # 5. Reproduce D2Deep GMM
    # ----------------------------------------------------------

    print(
        "\n[5/7] Calculating official-style WT and MUT GMM differences..."
    )

    # WT
    differences_WT = (
        official_differences(
            arr_WT
        )
    )

    # Mutation-position confidence/log-prob quantity
    log_prob = (
        calculate_position_log_prob(
            arr_WT,
            POSITION,
        )
    )

    # MUT:
    # exact official behavior:
    # deep copy of WT array then replace row 0.
    arr_WT_MUT = (
        arr_WT.copy()
    )

    arr_WT_MUT[0] = (
        mutant_pooled
    )

    differences_MUT = (
        official_differences(
            arr_WT_MUT
        )
    )

    reproduced_239 = (
        differences_WT
        - differences_MUT
    )

    print(
        "Reproduced feature length:",
        len(reproduced_239)
    )

    print(
        "Official-style mutation-position Log_prob:",
        log_prob
    )

    if (
        reproduced_239.shape
        != (
            EXPECTED_LENGTH,
        )
    ):
        raise RuntimeError(
            "Reproduced 239D shape error."
        )

    if not np.isfinite(
        reproduced_239
    ).all():
        raise RuntimeError(
            "Reproduced feature contains NaN/Inf."
        )

    # ----------------------------------------------------------
    # 6. Pad to 2200D
    # ----------------------------------------------------------

    print(
        "\n[6/7] Padding 239D -> 2200D..."
    )

    reproduced_2200 = np.zeros(
        PAD_LENGTH,
        dtype=np.float64,
    )

    reproduced_2200[
        :EXPECTED_LENGTH
    ] = reproduced_239

    print(
        "2200D shape:",
        reproduced_2200.shape
    )

    print(
        "Padding tail non-zero count:",
        int(
            np.count_nonzero(
                reproduced_2200[
                    EXPECTED_LENGTH:
                ]
            )
        )
    )

    reproduced_239_path = (
        REPRO_DIR
        / f"{MUTATION_KEY}_reproduced_239.npy"
    )

    reproduced_2200_path = (
        REPRO_DIR
        / f"{MUTATION_KEY}_reproduced_2200.npy"
    )

    np.save(
        reproduced_239_path,
        reproduced_239,
        allow_pickle=False,
    )

    np.save(
        reproduced_2200_path,
        reproduced_2200,
        allow_pickle=False,
    )

    # ----------------------------------------------------------
    # 7. OFFICIAL FIDELITY TEST
    # ----------------------------------------------------------

    print()
    print("=" * 104)
    print(
        "[7/7] OFFICIAL FEATURE FIDELITY TEST"
    )
    print("=" * 104)

    official_train, official_row = (
        load_official_training_feature()
    )

    official_landscape, landscape_path = (
        load_landscape_feature()
    )

    # Important:
    # active protein region only.
    ours_active = (
        reproduced_2200[
            :EXPECTED_LENGTH
        ]
    )

    train_active = (
        official_train[
            :EXPECTED_LENGTH
        ]
    )

    results = {}

    results.update(
        metric_summary(
            ours_active,
            train_active,
            "active239_vs_training",
        )
    )

    results.update(
        metric_summary(
            reproduced_2200,
            official_train,
            "full2200_vs_training",
        )
    )

    # Official training tail should be zero.
    results[
        "official_training_tail_nonzero"
    ] = int(
        np.count_nonzero(
            official_train[
                EXPECTED_LENGTH:
            ]
        )
    )

    # Cross-check official training vs landscape.
    if (
        official_landscape
        is not None
    ):

        landscape_active = (
            official_landscape[
                :EXPECTED_LENGTH
            ]
        )

        results.update(
            metric_summary(
                ours_active,
                landscape_active,
                "active239_vs_landscape",
            )
        )

        results.update(
            metric_summary(
                train_active,
                landscape_active,
                "training_vs_landscape",
            )
        )

    # Top-|feature| positions.
    top_k = 10

    ours_top = (
        np.argsort(
            np.abs(
                ours_active
            )
        )[-top_k:][::-1]
        + 1
    )

    official_top = (
        np.argsort(
            np.abs(
                train_active
            )
        )[-top_k:][::-1]
        + 1
    )

    top_overlap = sorted(
        set(
            ours_top.tolist()
        )
        & set(
            official_top.tolist()
        )
    )

    results[
        "top10_ours_positions"
    ] = [
        int(x)
        for x in ours_top
    ]

    results[
        "top10_official_positions"
    ] = [
        int(x)
        for x in official_top
    ]

    results[
        "top10_overlap_count"
    ] = len(
        top_overlap
    )

    results[
        "top10_overlap_positions"
    ] = [
        int(x)
        for x in top_overlap
    ]

    results[
        "mutation_key"
    ] = MUTATION_KEY

    results[
        "protein_length"
    ] = EXPECTED_LENGTH

    results[
        "msa_effective_n"
    ] = EXPECTED_MSA_N

    results[
        "protT5_dtype"
    ] = "float32"

    results[
        "sklearn_version"
    ] = __import__(
        "sklearn"
    ).__version__

    results[
        "torch_version"
    ] = torch.__version__

    results[
        "transformers_version"
    ] = __import__(
        "transformers"
    ).__version__

    results[
        "official_training_row"
    ] = int(
        official_row
    )

    results[
        "official_landscape_file"
    ] = (
        str(
            landscape_path
        )
        if landscape_path
        else None
    )

    results[
        "official_log_prob_reproduced"
    ] = log_prob

    # ----------------------------------------------------------
    # Comparison table
    # ----------------------------------------------------------

    comparison = pd.DataFrame(
        {
            "position":
                np.arange(
                    1,
                    EXPECTED_LENGTH + 1,
                ),

            "reproduced":
                ours_active,

            "official_training":
                train_active,

            "difference":
                ours_active
                - train_active,

            "abs_difference":
                np.abs(
                    ours_active
                    - train_active
                ),
        }
    )

    if (
        official_landscape
        is not None
    ):

        comparison[
            "official_landscape"
        ] = (
            official_landscape[
                :EXPECTED_LENGTH
            ]
        )

    comparison_path = (
        REPRO_DIR
        / f"{MUTATION_KEY}_fidelity_by_position.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False,
    )

    summary_path = (
        REPRO_DIR
        / f"{MUTATION_KEY}_fidelity_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ----------------------------------------------------------
    # Print important results
    # ----------------------------------------------------------

    print()
    print("-" * 104)
    print(
        "ACTIVE 239D — REPRODUCED VS OFFICIAL TRAINING"
    )
    print("-" * 104)

    print(
        "Pearson:       ",
        f"{results['active239_vs_training_pearson']:.12f}"
    )

    print(
        "Spearman:      ",
        f"{results['active239_vs_training_spearman']:.12f}"
    )

    print(
        "MAE:           ",
        f"{results['active239_vs_training_mae']:.12g}"
    )

    print(
        "RMSE:          ",
        f"{results['active239_vs_training_rmse']:.12g}"
    )

    print(
        "Max abs diff:  ",
        f"{results['active239_vs_training_max_abs_diff']:.12g}"
    )

    print(
        "Exact equal:   ",
        results[
            "active239_vs_training_exact_equal"
        ]
    )

    print(
        "Allclose 1e-6: ",
        results[
            "active239_vs_training_allclose_1e-06"
        ]
    )

    print(
        "Allclose 1e-5: ",
        results[
            "active239_vs_training_allclose_1e-05"
        ]
    )

    print(
        "Allclose 1e-4: ",
        results[
            "active239_vs_training_allclose_0.0001"
        ]
    )

    print(
        "Top10 overlap: ",
        f"{results['top10_overlap_count']}/10"
    )

    if (
        official_landscape
        is not None
    ):

        print()
        print(
            "Official training vs landscape "
            "max abs diff:"
        )

        print(
            results[
                "training_vs_landscape_max_abs_diff"
            ]
        )

    print()
    print(
        "Saved reproduced 239D:",
        reproduced_239_path
    )

    print(
        "Saved reproduced 2200D:",
        reproduced_2200_path
    )

    print(
        "Saved positional comparison:",
        comparison_path
    )

    print(
        "Saved fidelity summary:",
        summary_path
    )

    print()
    print("=" * 104)
    print(
        "STAGE 41F FEATURE GENERATION: COMPLETE"
    )
    print(
        "Scientific PASS/FAIL depends on the "
        "official fidelity metrics above."
    )
    print("=" * 104)


if __name__ == "__main__":
    main()