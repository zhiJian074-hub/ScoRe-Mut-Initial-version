#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
=====================================================================
Stage 41Y — Frozen D2Deep vs BioD2Deep on DRGN
=====================================================================

目的
----
正式比较：

    D2Deep
        vs
    Compact Two-Expert Adaptive BioD2Deep

使用冻结配置：

    protocol    = mutation_grouped
    split_seed  = 42
    model_seed  = 45
    refiner_seed = 45
    semantic_seed = 45
    strength    = checkpoint frozen value (expected 0.2)

本脚本：
    ① 不训练模型
    ② 不在 DRGN 上 fit scaler
    ③ 不在 DRGN 上学习 categorical vocabulary
    ④ 所有 preprocessing 仅使用训练 checkpoint 当时的冻结 split indices
    ⑤ 一次性预测 2578 条 strict context-ready DRGN
    ⑥ 自动分析：
          - Context-Ready Full       N=2578
          - Mutation-Unseen          N=1662
          - Exact-Mutation-Seen      N=916

BioD2Deep 最终公式
-----------------
    r_core =
        r_phys
        + r_evo
        + r_struct
        + delta_core

    z_biod2deep =
        z_d2deep
        + strength * tanh(
            r_core + delta_semantic
        )

其中：

    delta_core
        = NoPairwiseCoreRefiner(...)

    delta_semantic
        = Compact Two-Expert Adaptive Semantic Fusion(
              Evolution Semantics,
              Regional Context
          )

输出
----
data/results/drgn_frozen_seed45/

    drgn_frozen_predictions_seed45.csv
    drgn_metrics_seed45.csv
    drgn_rescue_summary_seed45.csv
    drgn_rescue_cases_seed45.csv
    drgn_preprocessing_contract_seed45.json
    stage41y_summary.json
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


# =====================================================================
# 0. 基础配置
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROTOCOL = "mutation_grouped"

SPLIT_SEED = 42
MODEL_SEED = 45
REFINER_SEED = 45
SEMANTIC_SEED = 45

EXPECTED_TRAIN_ROWS = 6608
EXPECTED_TRAIN_SPLIT = 5946
EXPECTED_VAL_SPLIT = 662

EXPECTED_DRGN = 3603
EXPECTED_STRICT = 2578
EXPECTED_UNSEEN = 1662
EXPECTED_SEEN = 916


# =====================================================================
# 1. 输入路径
# =====================================================================

# =====================================================================
# 冻结 D2Deep 训练行集合
# =====================================================================

TRAINING_POOL = (
    PROJECT_ROOT
    / "data/processed/training"
    / "d2deep_training_pool_2200.csv"
)

# =====================================================================
# 冻结训练/验证划分 —— 唯一可信来源
#
# Step 08 已经生成了可复现的 split artifact；
# Step 17A 训练 Original D2Deep 时也是直接读取这个 NPZ，
# 而不是运行 sklearn GroupShuffleSplit。
# 因此 external inference 必须复用完全相同的 indices。
# =====================================================================

SPLIT_INDICES_NPZ = (
    PROJECT_ROOT
    / "data/processed/splits"
    / f"d2deep_split_indices_seed{SPLIT_SEED}.npz"
)

SPLIT_ASSIGNMENT_CSV = (
    PROJECT_ROOT
    / "data/processed/splits"
    / f"split_mutation_grouped_seed{SPLIT_SEED}.csv"
)

# =====================================================================
# BioD2Deep 扩展 master
#
# 注意：
# 此表可以比 6608 行更多。
# 不能直接拿它作为冻结模型 training pool。
# 必须严格对齐到 TRAINING_POOL。
# =====================================================================

TRAIN_MASTER_ALL = (
    PROJECT_ROOT
    / "data/processed/master"
    / "d2deep_plus_master.csv"
)

STRICT_MASTER = (
    PROJECT_ROOT
    / "data/features/biod2deep/external/drgn"
    / "drgn_biod2deep_strict_master.csv"
)

BENCHMARK_MANIFEST = (
    PROJECT_ROOT
    / "data/interim/drgn_strict_benchmark_audit"
    / "drgn_strict_benchmark_manifest.csv"
)

D2DEEP_EXTERNAL_NPZ = (
    PROJECT_ROOT
    / "data/features/d2deep/external/drgn_reproduced"
    / "drgn_d2deep_reproduced_2200.npz"
)

PHYSCHEM_EXTERNAL_NPZ = (
    PROJECT_ROOT
    / "data/features/biod2deep/external/drgn"
    / "drgn_physchem15_raw.npz"
)


# =====================================================================
# 2. 模型源码
# =====================================================================

SEMANTIC_SOURCE = (
    PROJECT_ROOT
    / "scripts/37a_validate_compact_semantic_architecture.py"
)


# =====================================================================
# 3. 冻结 checkpoint
# =====================================================================

TAG = (
    f"{PROTOCOL}_"
    f"split{SPLIT_SEED}_"
    f"model{MODEL_SEED}"
)

D2_DIR = (
    PROJECT_ROOT
    / "outputs/training_v2/original_d2deep"
    / TAG
)

PHYS_DIR = (
    PROJECT_ROOT
    / "outputs/training_v3/physchem_linear_residual"
    / TAG
)

EVO_DIR = (
    PROJECT_ROOT
    / "outputs/final"
    / f"seed{MODEL_SEED}"
    / "proteocast_local_evolution"
    / TAG
)

STRUCT_DIR = (
    PROJECT_ROOT
    / "outputs/final"
    / f"seed{MODEL_SEED}"
    / "proteocast_structure_v2"
    / TAG
)

CORE_DIR = (
    PROJECT_ROOT
    / "outputs/final"
    / f"seed{MODEL_SEED}"
    / "fusion_architecture_multiseed"
    / f"{PROTOCOL}_split{SPLIT_SEED}"
    / "no_pairwise"
    / f"refiner_seed{REFINER_SEED}"
)

SEMANTIC_DIR = (
    PROJECT_ROOT
    / "outputs/final"
    / f"seed{MODEL_SEED}"
    / "compact_semantic_architecture"
    / TAG
    / "compact_two_expert_adaptive"
    / f"seed{SEMANTIC_SEED}"
)


D2_CKPT = D2_DIR / "best_model.pt"

PHYS_CKPT = PHYS_DIR / "best_model.pt"

EVO_CKPT = (
    EVO_DIR
    / "best_evolution_conditioner.pt"
)

STRUCT_CKPT = (
    STRUCT_DIR
    / "best_structure_reliability_conditioner.pt"
)

CORE_CKPT = (
    CORE_DIR
    / "best_model.pt"
)

SEMANTIC_CKPT = (
    SEMANTIC_DIR
    / "best_model.pt"
)


# =====================================================================
# 4. 输出
# =====================================================================

OUTDIR = (
    PROJECT_ROOT
    / "data/results/drgn_frozen_seed45"
)


# =====================================================================
# 5. PhysChem冻结顺序
# =====================================================================

PROPS = [
    "steric_parameter",
    "polarizability",
    "volume",
    "hydrophobicity",
    "isoelectric_pt",
]

PHYS_COLS = []

for prop in PROPS:

    PHYS_COLS += [
        f"WT_{prop}",
        f"MUT_{prop}",
        f"DELTA_{prop}",
    ]


# =====================================================================
# 6. 工具函数
# =====================================================================

def import_semantic_module():

    """
    直接导入训练阶段37a源码。

    核心原则：
    不重新实现模型类，
    最大程度复用训练阶段定义。
    """

    if not SEMANTIC_SOURCE.exists():

        raise FileNotFoundError(
            SEMANTIC_SOURCE
        )

    spec = importlib.util.spec_from_file_location(
        "stage41y_semantic_source",
        SEMANTIC_SOURCE,
    )

    if (
        spec is None
        or spec.loader is None
    ):

        raise RuntimeError(
            f"Cannot import {SEMANTIC_SOURCE}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    required = [
        "OriginalD2Deep",
        "EvolutionConditioner",
        "StructureReliabilityConditioner",
        "NoPairwiseCoreRefiner",
        "ConfigurableSemanticFusion",
        "infer_logits",
        "extract_physchem_state",
        "build_evolution_features",
        "build_group_matrices",
        "normalize_01",
    ]

    missing = [
        name
        for name in required
        if not hasattr(
            module,
            name,
        )
    ]

    if missing:

        raise RuntimeError(
            "37a source interface mismatch. "
            f"Missing: {missing}"
        )

    return module


def load_torch(
    path,
    device="cpu",
):

    if not path.exists():

        raise FileNotFoundError(
            path
        )

    return torch.load(
        path,
        map_location=device,
        weights_only=False,
    )


def bool_series(
    s,
):

    if pd.api.types.is_bool_dtype(
        s
    ):

        return (
            s.astype(bool)
        )

    return (
        s.astype(str)
        .str.strip()
        .str.lower()
        .isin(
            [
                "true",
                "1",
                "yes",
                "y",
            ]
        )
    )


def sigmoid_np(
    x,
):

    x = np.asarray(
        x,
        dtype=np.float64,
    )

    out = np.empty_like(
        x
    )

    pos = (
        x >= 0
    )

    out[
        pos
    ] = (
        1.0
        /
        (
            1.0
            +
            np.exp(
                -x[
                    pos
                ]
            )
        )
    )

    expx = np.exp(
        x[
            ~pos
        ]
    )

    out[
        ~pos
    ] = (
        expx
        /
        (
            1.0
            +
            expx
        )
    )

    return out


def bce_probability(
    y,
    p,
):

    y = np.asarray(
        y,
        dtype=np.float64,
    )

    p = np.asarray(
        p,
        dtype=np.float64,
    )

    eps = 1e-12

    p = np.clip(
        p,
        eps,
        1.0 - eps,
    )

    return float(
        -np.mean(
            y
            * np.log(
                p
            )
            +
            (
                1.0 - y
            )
            * np.log(
                1.0 - p
            )
        )
    )


def compute_metrics(
    y,
    p,
    threshold=0.5,
):

    """
    统一计算论文需要的分类指标。
    """

    y = np.asarray(
        y,
        dtype=np.int64,
    )

    p = np.asarray(
        p,
        dtype=np.float64,
    )

    pred = (
        p >= threshold
    ).astype(
        np.int64
    )

    cm = confusion_matrix(
        y,
        pred,
        labels=[
            0,
            1,
        ],
    )

    tn, fp, fn, tp = (
        cm.ravel()
    )

    specificity = (
        tn
        /
        (
            tn + fp
        )
        if (
            tn + fp
        )
        > 0
        else np.nan
    )

    return {
        "n":
            int(
                len(
                    y
                )
            ),

        "bce":
            bce_probability(
                y,
                p,
            ),

        "auroc":
            float(
                roc_auc_score(
                    y,
                    p,
                )
            ),

        "auprc":
            float(
                average_precision_score(
                    y,
                    p,
                )
            ),

        "accuracy":
            float(
                accuracy_score(
                    y,
                    pred,
                )
            ),

        "balanced_accuracy":
            float(
                balanced_accuracy_score(
                    y,
                    pred,
                )
            ),

        "f1":
            float(
                f1_score(
                    y,
                    pred,
                    zero_division=0,
                )
            ),

        "mcc":
            float(
                matthews_corrcoef(
                    y,
                    pred,
                )
            ),

        "precision":
            float(
                precision_score(
                    y,
                    pred,
                    zero_division=0,
                )
            ),

        "recall":
            float(
                recall_score(
                    y,
                    pred,
                    zero_division=0,
                )
            ),

        "specificity":
            float(
                specificity
            ),

        "tn":
            int(
                tn
            ),

        "fp":
            int(
                fp
            ),

        "fn":
            int(
                fn
            ),

        "tp":
            int(
                tp
            ),
    }


def find_json_with_keys(
    folder,
    required_keys,
):

    """
    Structure preprocessing文件名如果历史版本不同，
    则通过内部字段严格定位。
    """

    candidates = sorted(
        folder.glob(
            "*.json"
        )
    )

    matches = []

    for path in candidates:

        try:

            obj = json.loads(
                path.read_text(
                    encoding="utf-8"
                )
            )

        except Exception:

            continue

        if all(
            key in obj
            for key in required_keys
        ):

            matches.append(
                (
                    path,
                    obj,
                )
            )

    if len(
        matches
    ) == 0:

        raise FileNotFoundError(
            f"No JSON in {folder} contains "
            f"{required_keys}"
        )

    if len(
        matches
    ) > 1:

        print(
            "[WARN] Multiple preprocessing JSONs:"
        )

        for path, _ in matches:

            print(
                "   ",
                path
            )

        print(
            "[INFO] Using:",
            matches[
                0
            ][
                0
            ]
        )

    return matches[
        0
    ]


def choose_physchem_matrix(
    strict_master,
    feature_rows,
):

    """
    优先直接使用strict master中的15D raw PhysChem。

    如果master不包含，则回退到Stage41P NPZ。
    """

    if all(
        col
        in strict_master.columns
        for col in PHYS_COLS
    ):

        print(
            "[INFO] PhysChem source:"
            " strict master"
        )

        return (
            strict_master[
                PHYS_COLS
            ]
            .apply(
                pd.to_numeric,
                errors="raise",
            )
            .to_numpy(
                dtype=np.float64
            )
        )

    if not PHYSCHEM_EXTERNAL_NPZ.exists():

        raise FileNotFoundError(
            PHYSCHEM_EXTERNAL_NPZ
        )

    obj = np.load(
        PHYSCHEM_EXTERNAL_NPZ,
        allow_pickle=False,
    )

    print(
        "[INFO] PhysChem NPZ keys:",
        obj.files
    )

    candidate_keys = [
        "X_phys_raw",
        "X_physchem_raw",
        "X",
        "physchem15",
    ]

    matrix = None

    for key in candidate_keys:

        if key not in obj.files:
            continue

        x = obj[
            key
        ]

        if (
            x.ndim == 2
            and
            x.shape[
                1
            ] == 15
        ):

            matrix = x
            break

    if matrix is None:

        raise RuntimeError(
            "Could not identify 15D "
            "PhysChem matrix in NPZ."
        )

    if matrix.shape[
        0
    ] == EXPECTED_DRGN:

        matrix = matrix[
            feature_rows
        ]

    elif matrix.shape[
        0
    ] != EXPECTED_STRICT:

        raise RuntimeError(
            f"Unexpected PhysChem rows: "
            f"{matrix.shape}"
        )

    print(
        "[INFO] PhysChem source:",
        PHYSCHEM_EXTERNAL_NPZ
    )

    return matrix.astype(
        np.float64
    )


def load_frozen_protocol_indices(
    frozen_pool,
):

    """
    读取训练阶段真正使用的冻结 split indices。

    重要：
    --------------------------------------------------------------
    这里绝不重新生成 mutation_grouped split。

    Step 08:
        data/processed/splits/d2deep_split_indices_seed42.npz

    Step 17A:
        直接读取 mutation_train_idx / mutation_val_idx 训练 checkpoint。

    因此该 NPZ 才是本次 external inference 的唯一 source of truth。
    """

    if len(
        frozen_pool
    ) != EXPECTED_TRAIN_ROWS:

        raise RuntimeError(
            "Frozen training pool row count "
            f"expected {EXPECTED_TRAIN_ROWS}, "
            f"got {len(frozen_pool)}"
        )

    if not SPLIT_INDICES_NPZ.exists():

        raise FileNotFoundError(
            "Frozen split artifact is missing: "
            f"{SPLIT_INDICES_NPZ}"
        )

    split_npz = np.load(
        SPLIT_INDICES_NPZ,
        allow_pickle=False,
    )

    prefix_map = {
        "row_stratified": "row",
        "mutation_grouped": "mutation",
        "canonical_grouped": "canonical",
    }

    if PROTOCOL not in prefix_map:

        raise RuntimeError(
            f"Unsupported frozen protocol: {PROTOCOL}"
        )

    prefix = prefix_map[
        PROTOCOL
    ]

    train_key = (
        f"{prefix}_train_idx"
    )

    val_key = (
        f"{prefix}_val_idx"
    )

    for key in [
        train_key,
        val_key,
    ]:

        if key not in split_npz.files:

            raise RuntimeError(
                f"Frozen split NPZ missing key: {key}. "
                f"Available={split_npz.files}"
            )

    # 不重新排序、不重新采样；直接采用训练时保存的 indices。
    train_idx = np.asarray(
        split_npz[
            train_key
        ],
        dtype=np.int64,
    )

    val_idx = np.asarray(
        split_npz[
            val_key
        ],
        dtype=np.int64,
    )

    # =================================================================
    # Strict row-level invariants
    # =================================================================

    if train_idx.ndim != 1 \
            or val_idx.ndim != 1:

        raise RuntimeError(
            "Frozen split indices must be one-dimensional."
        )

    if len(
        train_idx
    ) != EXPECTED_TRAIN_SPLIT:

        raise RuntimeError(
            f"Frozen train rows expected "
            f"{EXPECTED_TRAIN_SPLIT}, "
            f"got {len(train_idx)}"
        )

    if len(
        val_idx
    ) != EXPECTED_VAL_SPLIT:

        raise RuntimeError(
            f"Frozen val rows expected "
            f"{EXPECTED_VAL_SPLIT}, "
            f"got {len(val_idx)}"
        )

    if len(
        np.unique(
            train_idx
        )
    ) != len(
        train_idx
    ):

        raise RuntimeError(
            "Duplicate row indices inside frozen training split."
        )

    if len(
        np.unique(
            val_idx
        )
    ) != len(
        val_idx
    ):

        raise RuntimeError(
            "Duplicate row indices inside frozen validation split."
        )

    if (
        train_idx.min() < 0
        or val_idx.min() < 0
        or train_idx.max() >= EXPECTED_TRAIN_ROWS
        or val_idx.max() >= EXPECTED_TRAIN_ROWS
    ):

        raise RuntimeError(
            "Frozen split contains out-of-range row indices."
        )

    row_overlap = np.intersect1d(
        train_idx,
        val_idx,
    )

    if len(
        row_overlap
    ) != 0:

        raise RuntimeError(
            "Frozen train/validation row overlap detected."
        )

    covered = np.sort(
        np.concatenate(
            [
                train_idx,
                val_idx,
            ]
        )
    )

    if not np.array_equal(
        covered,
        np.arange(
            EXPECTED_TRAIN_ROWS,
            dtype=np.int64,
        ),
    ):

        raise RuntimeError(
            "Frozen split does not cover exactly all 6608 rows."
        )

    # =================================================================
    # Optional but strongly preferred assignment-CSV cross-check.
    #
    # 这个 CSV 由 Step 08 与 NPZ 同时保存，其中 mutation_key 使用的是
    # Step 08 的真实 feature_key，因此它比在当前 master 中重新拼 key 更可信。
    # =================================================================

    mutation_overlap = None

    if SPLIT_ASSIGNMENT_CSV.exists():

        split_df = pd.read_csv(
            SPLIT_ASSIGNMENT_CSV
        ).reset_index(
            drop=True
        )

        if len(
            split_df
        ) != EXPECTED_TRAIN_ROWS:

            raise RuntimeError(
                "Frozen split assignment CSV row count mismatch: "
                f"{len(split_df)}"
            )

        if "training_row_index" in split_df.columns:

            assignment_rows = pd.to_numeric(
                split_df[
                    "training_row_index"
                ],
                errors="raise",
            ).to_numpy(
                dtype=np.int64
            )

            if not np.array_equal(
                assignment_rows,
                np.arange(
                    EXPECTED_TRAIN_ROWS,
                    dtype=np.int64,
                ),
            ):

                raise RuntimeError(
                    "split_mutation_grouped CSV row ordering mismatch."
                )

        if (
            "d2deep_row_id" in split_df.columns
            and
            "d2deep_row_id" in frozen_pool.columns
        ):

            split_ids = pd.to_numeric(
                split_df[
                    "d2deep_row_id"
                ],
                errors="raise",
            ).to_numpy(
                dtype=np.int64
            )

            pool_ids = pd.to_numeric(
                frozen_pool[
                    "d2deep_row_id"
                ],
                errors="raise",
            ).to_numpy(
                dtype=np.int64
            )

            if not np.array_equal(
                split_ids,
                pool_ids,
            ):

                raise RuntimeError(
                    "Frozen split CSV d2deep_row_id ordering "
                    "does not match training pool."
                )

        if "split" not in split_df.columns:

            raise RuntimeError(
                "Frozen split assignment CSV missing 'split' column."
            )

        expected_assignment = np.full(
            EXPECTED_TRAIN_ROWS,
            "",
            dtype=object,
        )

        expected_assignment[
            train_idx
        ] = "train"

        expected_assignment[
            val_idx
        ] = "val"

        actual_assignment = (
            split_df[
                "split"
            ]
            .astype(str)
            .str.strip()
            .str.lower()
            .to_numpy()
        )

        if not np.array_equal(
            expected_assignment,
            actual_assignment,
        ):

            raise RuntimeError(
                "Frozen NPZ indices disagree with "
                "split_mutation_grouped assignment CSV."
            )

        if "mutation_key" in split_df.columns:

            train_mutations = set(
                split_df.loc[
                    actual_assignment == "train",
                    "mutation_key",
                ]
                .astype(str)
                .tolist()
            )

            val_mutations = set(
                split_df.loc[
                    actual_assignment == "val",
                    "mutation_key",
                ]
                .astype(str)
                .tolist()
            )

            mutation_overlap = len(
                train_mutations
                &
                val_mutations
            )

            if mutation_overlap != 0:

                raise RuntimeError(
                    "Frozen mutation_grouped split contains "
                    f"{mutation_overlap} overlapping mutation keys."
                )

    print(
        "Frozen training split:"
    )

    print(
        "  source:",
        SPLIT_INDICES_NPZ
    )

    print(
        "  protocol:",
        PROTOCOL
    )

    print(
        "  train:",
        len(
            train_idx
        )
    )

    print(
        "  val:",
        len(
            val_idx
        )
    )

    print(
        "  row overlap:",
        len(
            row_overlap
        )
    )

    print(
        "  row coverage:",
        f"{len(covered)}/{EXPECTED_TRAIN_ROWS}"
    )

    if mutation_overlap is not None:

        print(
            "  mutation overlap:",
            mutation_overlap
        )

    else:

        print(
            "  mutation overlap: not re-derived "
            "(assignment CSV unavailable)"
        )

    return (
        train_idx,
        val_idx,
    )

def infer_scalar_model(
    model,
    args,
    *,
    expected_rows=None,
    name="scalar_model",
):

    """
    对返回“每个样本一个标量残差”的冻结模块执行推理。

    重要：
    不再无条件 `.reshape(-1)`。
    如果某个输入发生广播并意外产生 [N, N]，这里必须立即停止，
    防止把错误矩阵静默展平成 N^2 个元素后继续向下游传播。
    """

    model.eval()

    with torch.no_grad():

        output = model(
            *args
        )

    if isinstance(
        output,
        (
            tuple,
            list,
        ),
    ):

        output = output[
            0
        ]

    arr = (
        output.detach()
        .cpu()
        .numpy()
    )

    # 合法标量输出只允许：
    #   [N]
    #   [N, 1]
    if arr.ndim == 1:
        out = arr

    elif (
        arr.ndim == 2
        and
        arr.shape[1] == 1
    ):
        out = arr[:, 0]

    else:
        raise RuntimeError(
            f"{name}: expected scalar output [N] or [N,1], "
            f"got {arr.shape}. This usually indicates unintended "
            "broadcasting in a mask/availability tensor."
        )

    if (
        expected_rows is not None
        and
        len(out) != int(expected_rows)
    ):
        raise RuntimeError(
            f"{name}: expected {expected_rows} rows, "
            f"got {len(out)}"
        )

    if not np.isfinite(out).all():
        raise RuntimeError(
            f"{name}: non-finite scalar outputs detected."
        )

    return out.astype(
        np.float64
    )


# =====================================================================
# 7. 主程序
# =====================================================================

def main():

    print(
        "=" * 120
    )

    print(
        "STAGE 41Y — FROZEN "
        "D2DEEP VS BIOD2DEEP ON DRGN"
    )

    print(
        "=" * 120
    )

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------------------------
    # Step 1
    # 加载37a冻结实现
    # -----------------------------------------------------------------

    print()
    print(
        "[1/12] IMPORT FROZEN MODEL DEFINITIONS"
    )

    mod = import_semantic_module()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device
    )

    # -----------------------------------------------------------------
    # Step 2
    # 加载训练/DRGN表
    # -----------------------------------------------------------------

    print()
    print(
        "[2/12] LOAD TRAINING + DRGN TABLES"
    )

    for path in [
        TRAINING_POOL,
        SPLIT_INDICES_NPZ,
        TRAIN_MASTER_ALL,
        STRICT_MASTER,
        BENCHMARK_MANIFEST,
        D2DEEP_EXTERNAL_NPZ,
        D2_CKPT,
        PHYS_CKPT,
        EVO_CKPT,
        STRUCT_CKPT,
        CORE_CKPT,
        SEMANTIC_CKPT,
    ]:

        if not path.exists():
            raise FileNotFoundError(
                path
            )

    # -----------------------------------------------------------------
    # 读取冻结的6608训练行
    # -----------------------------------------------------------------

    frozen_training_pool = (
        pd.read_csv(
            TRAINING_POOL
        )
        .reset_index(
            drop=True
        )
    )

    # -----------------------------------------------------------------
    # 读取7510-row BioD2Deep enriched master
    # -----------------------------------------------------------------

    enriched_training_master = (
        pd.read_csv(
            TRAIN_MASTER_ALL
        )
        .reset_index(
            drop=True
        )
    )

    if len(
            frozen_training_pool
    ) != EXPECTED_TRAIN_ROWS:
        raise RuntimeError(
            "Frozen D2Deep training pool "
            f"expected {EXPECTED_TRAIN_ROWS}, "
            f"got {len(frozen_training_pool)}"
        )

    print(
        "Frozen training rows:",
        len(
            frozen_training_pool
        )
    )

    print(
        "Enriched master rows:",
        len(
            enriched_training_master
        )
    )

    # -----------------------------------------------------------------
    # 核心：
    #
    # 将7510扩展master严格投影回
    # 冻结的6608训练行集合。
    #
    # 从这里开始 train_pool 才是
    # external inference preprocessing 应使用的训练数据。
    # -----------------------------------------------------------------

    train_pool = (
        align_enriched_training_master(
            frozen_training_pool,
            enriched_training_master,
        )
    )

    if len(
            train_pool
    ) != EXPECTED_TRAIN_ROWS:
        raise RuntimeError(
            "Aligned training rows "
            f"expected {EXPECTED_TRAIN_ROWS}, "
            f"got {len(train_pool)}"
        )

    strict = pd.read_csv(
        STRICT_MASTER
    ).reset_index(
        drop=True
    )

    benchmark = pd.read_csv(
        BENCHMARK_MANIFEST
    ).reset_index(
        drop=True
    )

    if len(
        train_pool
    ) != EXPECTED_TRAIN_ROWS:

        raise RuntimeError(
            f"Training rows expected "
            f"{EXPECTED_TRAIN_ROWS}, "
            f"got {len(train_pool)}"
        )

    if len(
        strict
    ) != EXPECTED_STRICT:

        raise RuntimeError(
            f"Strict rows expected "
            f"{EXPECTED_STRICT}, "
            f"got {len(strict)}"
        )

    if len(
        benchmark
    ) != EXPECTED_DRGN:

        raise RuntimeError(
            f"Benchmark rows expected "
            f"{EXPECTED_DRGN}, "
            f"got {len(benchmark)}"
        )

    feature_rows = (
        strict[
            "feature_row"
        ]
        .astype(
            np.int64
        )
        .to_numpy()
    )

    if len(
        np.unique(
            feature_rows
        )
    ) != EXPECTED_STRICT:

        raise RuntimeError(
            "Duplicate feature_row "
            "in strict master."
        )

    # -----------------------------------------------------------------
    # Step 3
    # 读取训练 checkpoint 真正使用的冻结 split
    # -----------------------------------------------------------------

    print()
    print(
        "[3/12] LOAD FROZEN TRAINING SPLIT"
    )

    # =====================================================================
    # 唯一可信 split 来源：
    # data/processed/splits/d2deep_split_indices_seed42.npz
    #
    # Step 17A 冻结 D2Deep checkpoint 当时就是直接读取该文件。
    # 因此此处绝不重新运行 sklearn / 随机 grouped split。
    # =====================================================================

    (
        train_idx,
        val_idx,
    ) = load_frozen_protocol_indices(
        frozen_training_pool
    )

    # =====================================================================
    # Frozen pool ↔ aligned enriched master row identity QC
    # =====================================================================

    if "d2deep_row_id" in frozen_training_pool.columns \
            and "d2deep_row_id" in train_pool.columns:

        frozen_ids = (
            frozen_training_pool[
                "d2deep_row_id"
            ]
            .to_numpy()
        )

        aligned_ids = (
            train_pool[
                "d2deep_row_id"
            ]
            .to_numpy()
        )

        if not np.array_equal(
                frozen_ids,
                aligned_ids,
        ):
            raise RuntimeError(
                "STOP: frozen training pool and "
                "aligned enriched master have different "
                "d2deep_row_id ordering."
            )

        print(
            "Frozen/aligned d2deep_row_id: "
            "6608/6608 EXACT"
        )

    # -----------------------------------------------------------------
    # Step 4
    # D2Deep 2200D
    # -----------------------------------------------------------------

    print()
    print(
        "[4/12] D2DEEP BACKBONE"
    )

    d2_npz = np.load(
        D2DEEP_EXTERNAL_NPZ,
        allow_pickle=False,
    )

    print(
        "D2Deep NPZ keys:",
        d2_npz.files
    )

    if "X" not in d2_npz.files:

        raise RuntimeError(
            "D2Deep NPZ missing X."
        )

    X_d2_all = (
        d2_npz[
            "X"
        ]
        .astype(
            np.float32
        )
    )

    if X_d2_all.shape != (
        EXPECTED_DRGN,
        2200,
    ):

        raise RuntimeError(
            f"D2Deep shape mismatch: "
            f"{X_d2_all.shape}"
        )

    X_d2 = (
        X_d2_all[
            feature_rows
        ]
    )

    d2_model = (
        mod.OriginalD2Deep()
        .to(
            device
        )
    )

    d2_obj = load_torch(
        D2_CKPT,
        device,
    )

    d2_model.load_state_dict(
        d2_obj[
            "model_state_dict"
        ]
    )

    z_d2 = mod.infer_logits(
        d2_model,
        X_d2,
        device,
    ).reshape(
        -1
    )

    p_d2 = sigmoid_np(
        z_d2
    )

    print(
        "D2Deep logits:",
        z_d2.shape
    )

    # -----------------------------------------------------------------
    # Step 5
    # PhysChem
    # -----------------------------------------------------------------

    print()
    print(
        "[5/12] PHYSCHEM RESIDUAL"
    )

    X_phys_train = (
        train_pool[
            PHYS_COLS
        ]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .to_numpy(
            dtype=np.float64
        )
    )

    X_phys_external = (
        choose_physchem_matrix(
            strict,
            feature_rows,
        )
    )

    if X_phys_external.shape != (
        EXPECTED_STRICT,
        15,
    ):

        raise RuntimeError(
            f"External PhysChem shape: "
            f"{X_phys_external.shape}"
        )

    # 核心：
    # 只在training split上fit
    phys_scaler = (
        StandardScaler()
        .fit(
            X_phys_train[
                train_idx
            ]
        )
    )

    X_phys = (
        phys_scaler.transform(
            X_phys_external
        )
    )

    wp, bp = (
        mod.extract_physchem_state(
            PHYS_CKPT
        )
    )

    wp = np.asarray(
        wp,
        dtype=np.float64,
    ).reshape(
        -1
    )

    bp = float(
        np.asarray(
            bp
        ).reshape(
            -1
        )[0]
    )

    if wp.shape[
        0
    ] != 15:

        raise RuntimeError(
            f"PhysChem weight dim="
            f"{wp.shape}"
        )

    r_phys = (
        X_phys
        @ wp
        + bp
    ).reshape(
        -1
    )

    print(
        "r_phys:",
        r_phys.shape
    )

    # -----------------------------------------------------------------
    # Step 6
    # 构造combined pool
    #
    # 训练数据放前6608行，
    # DRGN放后2578行。
    #
    # train_idx仍然只指向原训练数据。
    # -----------------------------------------------------------------

    print()
    print(
        "[6/12] BUILD TRANSFORM-ONLY "
        "COMBINED POOL"
    )

    combined = pd.concat(
        [
            train_pool,
            strict,
        ],
        ignore_index=True,
        sort=False,
    )

    ext_start = len(
        train_pool
    )

    ext_idx = np.arange(
        ext_start,
        ext_start
        + EXPECTED_STRICT,
        dtype=np.int64,
    )

    # -----------------------------------------------------------------
    # Step 7
    # Local Evolution
    # -----------------------------------------------------------------

    print()
    print(
        "[7/12] LOCAL EVOLUTION"
    )

    evo_prep_path = (
        EVO_DIR
        / "evolution_preprocessing.json"
    )

    if not evo_prep_path.exists():

        raise FileNotFoundError(
            evo_prep_path
        )

    (
        X_evo_all,
        evo_available_all,
    ) = mod.build_evolution_features(
        combined,
        evo_prep_path,
    )

    X_evo = (
        X_evo_all[
            ext_idx
        ]
        .astype(
            np.float32
        )
    )

    evo_available = (
        evo_available_all[
            ext_idx
        ]
        .astype(
            np.float32
        )
    )

    evo_model = (
        mod.EvolutionConditioner()
        .to(
            device
        )
    )

    evo_obj = load_torch(
        EVO_CKPT,
        device,
    )

    evo_model.load_state_dict(
        evo_obj[
            "model_state_dict"
        ]
    )

    # EvolutionConditioner 的 residual 输出为 [N,1]。
    # availability 也必须显式保持 [N,1]。
    #
    # 若把 availability 以 [N] 传入，PyTorch 会将
    # [N,1] * [N] 广播成 [N,N]；对 N=2578 来说恰好会产生
    # 2578^2 = 6,646,084 个元素。
    evo_available_col = (
        evo_available
        .reshape(
            -1,
            1,
        )
        .astype(
            np.float32
        )
    )

    if evo_available_col.shape != (
        EXPECTED_STRICT,
        1,
    ):
        raise RuntimeError(
            "Evolution availability shape mismatch: "
            f"{evo_available_col.shape}"
        )

    r_evo = infer_scalar_model(
        evo_model,
        [
            torch.from_numpy(
                X_evo
            ).to(
                device
            ),
            torch.from_numpy(
                evo_available_col
            ).to(
                device
            ),
        ],
        expected_rows=EXPECTED_STRICT,
        name="EvolutionConditioner",
    )

    print(
        "Evolution input:",
        X_evo.shape
    )

    print(
        "Evolution available:",
        int(
            np.sum(
                evo_available
                > 0
            )
        ),
        "/",
        EXPECTED_STRICT
    )

    print(
        "r_evo:",
        r_evo.shape
    )

    # -----------------------------------------------------------------
    # Step 8
    # Structure
    # -----------------------------------------------------------------

    print()
    print(
        "[8/12] STRUCTURE RELIABILITY"
    )

    (
        struct_prep_path,
        struct_prep,
    ) = find_json_with_keys(
        STRUCT_DIR,
        [
            "burial_training_median",
            "burial_training_mean",
            "burial_training_std",
        ],
    )

    print(
        "Structure preprocessing:",
        struct_prep_path
    )

    burial_raw = (
        pd.to_numeric(
            strict[
                "burial_weight"
            ],
            errors="coerce",
        )
        .to_numpy(
            dtype=np.float64
        )
    )

    plddt_raw = (
        pd.to_numeric(
            strict[
                "plddt"
            ],
            errors="coerce",
        )
        .to_numpy(
            dtype=np.float64
        )
    )

    plddt = mod.normalize_01(
        plddt_raw,
        "plddt",
    )

    struct_available = (
        np.isfinite(
            burial_raw
        )
        &
        np.isfinite(
            plddt
        )
    ).astype(
        np.float32
    )

    burial_median = float(
        struct_prep[
            "burial_training_median"
        ]
    )

    burial_mean = float(
        struct_prep[
            "burial_training_mean"
        ]
    )

    burial_std = max(
        float(
            struct_prep[
                "burial_training_std"
            ]
        ),
        1e-12,
    )

    burial = (
        burial_raw.copy()
    )

    burial[
        ~np.isfinite(
            burial
        )
    ] = burial_median

    burial_z = (
        (
            burial
            - burial_mean
        )
        /
        burial_std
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

    plddt = (
        plddt.astype(
            np.float32
        )
        .reshape(
            -1,
            1,
        )
    )

    struct_model = (
        mod.StructureReliabilityConditioner()
        .to(
            device
        )
    )

    struct_obj = load_torch(
        STRUCT_CKPT,
        device,
    )

    struct_model.load_state_dict(
        struct_obj[
            "model_state_dict"
        ]
    )

    r_struct = infer_scalar_model(
        struct_model,
        [
            torch.from_numpy(
                burial_z
            ).to(
                device
            ),
            torch.from_numpy(
                plddt
            ).to(
                device
            ),
            torch.from_numpy(
                struct_available
                .reshape(
                    -1,
                    1,
                )
            ).to(
                device
            ),
        ],
        expected_rows=EXPECTED_STRICT,
        name="StructureReliabilityConditioner",
    )

    print(
        "Structure available:",
        int(
            struct_available.sum()
        ),
        "/",
        EXPECTED_STRICT
    )

    print(
        "r_struct:",
        r_struct.shape
    )

    # -----------------------------------------------------------------
    # Step 9
    # No-Pairwise Core
    # -----------------------------------------------------------------

    print()
    print(
        "[9/12] NO-PAIRWISE CORE"
    )

    core_obj = load_torch(
        CORE_CKPT,
        device,
    )

    strength = float(
        core_obj.get(
            "strength",
            0.2,
        )
    )

    print(
        "Frozen strength:",
        strength
    )

    if abs(
        strength - 0.2
    ) > 1e-8:

        print(
            "[WARN] strength != 0.2; "
            "using checkpoint value."
        )

    core_model = (
        mod.NoPairwiseCoreRefiner()
        .to(
            device
        )
    )

    core_model.load_state_dict(
        core_obj[
            "model_state_dict"
        ]
    )

    rp_t = (
        torch.from_numpy(
            r_phys.astype(
                np.float32
            )
        )
        .reshape(
            -1,
            1,
        )
        .to(
            device
        )
    )

    re_t = (
        torch.from_numpy(
            r_evo.astype(
                np.float32
            )
        )
        .reshape(
            -1,
            1,
        )
        .to(
            device
        )
    )

    rs_t = (
        torch.from_numpy(
            r_struct.astype(
                np.float32
            )
        )
        .reshape(
            -1,
            1,
        )
        .to(
            device
        )
    )

    delta_core = infer_scalar_model(
        core_model,
        [
            rp_t,
            re_t,
            rs_t,
        ],
        expected_rows=EXPECTED_STRICT,
        name="NoPairwiseCoreRefiner",
    )

    r_core = (
        r_phys
        +
        r_evo
        +
        r_struct
        +
        delta_core
    )

    print(
        "delta_core:",
        delta_core.shape
    )

    # -----------------------------------------------------------------
    # Step 10
    # Semantic + Regional experts
    # -----------------------------------------------------------------

    print()
    print(
        "[10/12] COMPACT TWO-EXPERT "
        "SEMANTIC FUSION"
    )

    (
        group_mats_all,
        feature_names,
    ) = mod.build_group_matrices(
        combined,
        train_idx,
    )

    group_dims = {
        g:
            int(
                x.shape[
                    1
                ]
            )
        for g, x
        in group_mats_all.items()
    }

    print(
        "Group dimensions:",
        group_dims
    )

    # 训练checkpoint已经证明：
    # Evolution Semantics = 13D
    # Regional Context    = 18D

    if group_dims.get(
        "evolution_semantics"
    ) != 13:

        raise RuntimeError(
            "Evolution semantic dimension "
            f"expected 13, got "
            f"{group_dims.get('evolution_semantics')}"
        )

    if group_dims.get(
        "regional_context"
    ) != 18:

        raise RuntimeError(
            "Regional dimension "
            f"expected 18, got "
            f"{group_dims.get('regional_context')}"
        )

    semantic_obj = load_torch(
        SEMANTIC_CKPT,
        device,
    )

    config = semantic_obj[
        "configuration"
    ]

    expert_names = list(
        config[
            "experts"
        ]
    )

    adaptive_gate = bool(
        config[
            "adaptive_gate"
        ]
    )

    print(
        "Semantic experts:",
        expert_names
    )

    print(
        "Adaptive gate:",
        adaptive_gate
    )

    if expert_names != [
        "evolution_semantics",
        "regional_context",
    ]:

        raise RuntimeError(
            "Unexpected frozen expert configuration: "
            f"{expert_names}"
        )

    semantic_model = (
        mod.ConfigurableSemanticFusion(
            group_dims=group_dims,
            expert_names=expert_names,
            adaptive_gate=adaptive_gate,
        )
        .to(
            device
        )
    )

    semantic_model.load_state_dict(
        semantic_obj[
            "model_state_dict"
        ]
    )

    core_anchor_np = (
        np.column_stack(
            [
                r_phys,
                r_evo,
                r_struct,
                delta_core,
            ]
        )
        .astype(
            np.float32
        )
    )

    group_inputs = {}

    for group_name in (
        expert_names
    ):

        x = (
            group_mats_all[
                group_name
            ][
                ext_idx
            ]
            .astype(
                np.float32
            )
        )

        group_inputs[
            group_name
        ] = (
            torch.from_numpy(
                x
            ).to(
                device
            )
        )

        print(
            f"{group_name}:",
            x.shape
        )

    semantic_model.eval()

    with torch.no_grad():

        semantic_output = (
            semantic_model(
                torch.from_numpy(
                    core_anchor_np
                ).to(
                    device
                ),
                group_inputs,
                return_details=False,
            )
        )

    if isinstance(
        semantic_output,
        (
            tuple,
            list,
        ),
    ):

        semantic_output = (
            semantic_output[
                0
            ]
        )

    semantic_arr = (
        semantic_output.detach()
        .cpu()
        .numpy()
    )

    if semantic_arr.ndim == 1:
        delta_semantic = semantic_arr

    elif (
        semantic_arr.ndim == 2
        and
        semantic_arr.shape[1] == 1
    ):
        delta_semantic = semantic_arr[:, 0]

    else:
        raise RuntimeError(
            "ConfigurableSemanticFusion: expected scalar output "
            f"[N] or [N,1], got {semantic_arr.shape}"
        )

    delta_semantic = delta_semantic.astype(
        np.float64
    )

    if delta_semantic.shape != (
        EXPECTED_STRICT,
    ):
        raise RuntimeError(
            "Semantic residual row mismatch: "
            f"{delta_semantic.shape}"
        )

    if not np.isfinite(
        delta_semantic
    ).all():
        raise RuntimeError(
            "Non-finite semantic residuals detected."
        )

    print(
        "delta_semantic:",
        delta_semantic.shape
    )

    # -----------------------------------------------------------------
    # Step 11
    # 最终 BioD2Deep logit
    # -----------------------------------------------------------------

    print()
    print(
        "[11/12] FINAL BIOD2DEEP LOGITS"
    )

    correction = (
        r_core
        +
        delta_semantic
    )

    z_bio = (
        z_d2
        +
        strength
        * np.tanh(
            correction
        )
    )

    p_bio = sigmoid_np(
        z_bio
    )

    if not np.isfinite(
        z_bio
    ).all():

        raise RuntimeError(
            "Non-finite BioD2Deep logits."
        )

    print(
        "BioD2Deep logits:",
        z_bio.shape
    )

    print(
        "Mean |delta logit|:",
        float(
            np.mean(
                np.abs(
                    z_bio
                    -
                    z_d2
                )
            )
        )
    )

    # -----------------------------------------------------------------
    # Step 12
    # 保存 + 指标分析
    # -----------------------------------------------------------------

    print()
    print(
        "[12/12] PAIRED DRGN EVALUATION"
    )

    bench_index = (
        benchmark.set_index(
            "feature_row",
            drop=False,
        )
    )

    selected_bench = (
        bench_index.loc[
            feature_rows
        ]
        .reset_index(
            drop=True
        )
    )

    if len(
        selected_bench
    ) != EXPECTED_STRICT:

        raise RuntimeError(
            "Benchmark alignment failed."
        )

    y = (
        strict[
            "label"
        ]
        .astype(
            np.int64
        )
        .to_numpy()
    )

    bench_y = (
        selected_bench[
            "label"
        ]
        .astype(
            np.int64
        )
        .to_numpy()
    )

    if not np.array_equal(
        y,
        bench_y,
    ):

        raise RuntimeError(
            "Label mismatch between "
            "strict master and benchmark."
        )

    pred_d2 = (
        p_d2 >= 0.5
    ).astype(
        np.int64
    )

    pred_bio = (
        p_bio >= 0.5
    ).astype(
        np.int64
    )

    predictions = pd.DataFrame(
        {
            "feature_row":
                feature_rows,

            "source_row":
                strict[
                    "source_row"
                ].astype(
                    np.int64
                ).to_numpy(),

            "mutation_key":
                strict[
                    "mutation_key"
                ].astype(str).to_numpy(),

            "uniprot":
                strict[
                    "uniprot"
                ].astype(str).to_numpy(),

            "label":
                y,

            "exact_mutation_overlap":
                bool_series(
                    selected_bench[
                        "exact_mutation_overlap"
                    ]
                ).to_numpy(),

            "strict_eval_group":
                selected_bench[
                    "strict_eval_group"
                ].astype(str).to_numpy(),

            "d2deep_logit":
                z_d2,

            "d2deep_probability":
                p_d2,

            "d2deep_prediction":
                pred_d2,

            "biod2deep_logit":
                z_bio,

            "biod2deep_probability":
                p_bio,

            "biod2deep_prediction":
                pred_bio,

            "delta_logit":
                (
                    z_bio
                    -
                    z_d2
                ),

            "delta_probability":
                (
                    p_bio
                    -
                    p_d2
                ),

            "r_phys":
                r_phys,

            "r_evo":
                r_evo,

            "r_struct":
                r_struct,

            "delta_core":
                delta_core,

            "delta_semantic":
                delta_semantic,

            "r_total":
                correction,
        }
    )

    predictions[
        "d2deep_correct"
    ] = (
        predictions[
            "d2deep_prediction"
        ]
        ==
        predictions[
            "label"
        ]
    )

    predictions[
        "biod2deep_correct"
    ] = (
        predictions[
            "biod2deep_prediction"
        ]
        ==
        predictions[
            "label"
        ]
    )

    predictions[
        "rescued"
    ] = (
        ~predictions[
            "d2deep_correct"
        ]
        &
        predictions[
            "biod2deep_correct"
        ]
    )

    predictions[
        "harmed"
    ] = (
        predictions[
            "d2deep_correct"
        ]
        &
        ~predictions[
            "biod2deep_correct"
        ]
    )

    pred_path = (
        OUTDIR
        / "drgn_frozen_predictions_seed45.csv"
    )

    predictions.to_csv(
        pred_path,
        index=False,
    )

    # ================================================================
    # Evaluation subsets
    # ================================================================

    overlap_mask = (
        predictions[
            "exact_mutation_overlap"
        ].astype(
            bool
        )
    )

    subset_masks = {
        "context_ready_full":
            np.ones(
                len(
                    predictions
                ),
                dtype=bool,
            ),

        "mutation_unseen":
            (
                ~overlap_mask
            ).to_numpy(),

        "exact_mutation_seen":
            overlap_mask.to_numpy(),
    }

    expected_subset_counts = {
        "context_ready_full":
            EXPECTED_STRICT,

        "mutation_unseen":
            EXPECTED_UNSEEN,

        "exact_mutation_seen":
            EXPECTED_SEEN,
    }

    metric_rows = []
    rescue_rows = []

    rescue_cases = []

    metrics_to_delta = [
        "bce",
        "auroc",
        "auprc",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "mcc",
        "precision",
        "recall",
        "specificity",
    ]

    for subset_name, mask in (
        subset_masks.items()
    ):

        n = int(
            np.sum(
                mask
            )
        )

        expected = (
            expected_subset_counts[
                subset_name
            ]
        )

        if n != expected:

            raise RuntimeError(
                f"{subset_name}: expected "
                f"{expected}, got {n}"
            )

        yy = y[
            mask
        ]

        pd2 = p_d2[
            mask
        ]

        pbio = p_bio[
            mask
        ]

        md2 = compute_metrics(
            yy,
            pd2,
        )

        mbio = compute_metrics(
            yy,
            pbio,
        )

        row = {
            "subset":
                subset_name,

            "n":
                n,
        }

        for metric in (
            metrics_to_delta
        ):

            row[
                f"d2deep_{metric}"
            ] = md2[
                metric
            ]

            row[
                f"biod2deep_{metric}"
            ] = mbio[
                metric
            ]

            # BCE越低越好。
            # 这里仍记录 Bio-D2，
            # 因此负数代表改善。
            row[
                f"delta_{metric}"
            ] = (
                mbio[
                    metric
                ]
                -
                md2[
                    metric
                ]
            )

        metric_rows.append(
            row
        )

        sub = (
            predictions.loc[
                mask
            ]
            .copy()
        )

        rescued = (
            ~sub[
                "d2deep_correct"
            ]
            &
            sub[
                "biod2deep_correct"
            ]
        )

        harmed = (
            sub[
                "d2deep_correct"
            ]
            &
            ~sub[
                "biod2deep_correct"
            ]
        )

        fn_to_tp = (
            (
                sub[
                    "label"
                ]
                == 1
            )
            &
            (
                sub[
                    "d2deep_prediction"
                ]
                == 0
            )
            &
            (
                sub[
                    "biod2deep_prediction"
                ]
                == 1
            )
        )

        fp_to_tn = (
            (
                sub[
                    "label"
                ]
                == 0
            )
            &
            (
                sub[
                    "d2deep_prediction"
                ]
                == 1
            )
            &
            (
                sub[
                    "biod2deep_prediction"
                ]
                == 0
            )
        )

        tp_to_fn = (
            (
                sub[
                    "label"
                ]
                == 1
            )
            &
            (
                sub[
                    "d2deep_prediction"
                ]
                == 1
            )
            &
            (
                sub[
                    "biod2deep_prediction"
                ]
                == 0
            )
        )

        tn_to_fp = (
            (
                sub[
                    "label"
                ]
                == 0
            )
            &
            (
                sub[
                    "d2deep_prediction"
                ]
                == 0
            )
            &
            (
                sub[
                    "biod2deep_prediction"
                ]
                == 1
            )
        )

        rescue_rows.append(
            {
                "subset":
                    subset_name,

                "n":
                    n,

                "rescued":
                    int(
                        rescued.sum()
                    ),

                "harmed":
                    int(
                        harmed.sum()
                    ),

                "net_rescue":
                    int(
                        rescued.sum()
                        -
                        harmed.sum()
                    ),

                "fn_to_tp":
                    int(
                        fn_to_tp.sum()
                    ),

                "fp_to_tn":
                    int(
                        fp_to_tn.sum()
                    ),

                "tp_to_fn":
                    int(
                        tp_to_fn.sum()
                    ),

                "tn_to_fp":
                    int(
                        tn_to_fp.sum()
                    ),
            }
        )

        changed = (
            sub[
                rescued
                |
                harmed
            ]
            .copy()
        )

        changed[
            "subset"
        ] = subset_name

        rescue_cases.append(
            changed
        )

    metrics_df = pd.DataFrame(
        metric_rows
    )

    rescue_df = pd.DataFrame(
        rescue_rows
    )

    rescue_cases_df = pd.concat(
        rescue_cases,
        ignore_index=True,
    )

    metrics_path = (
        OUTDIR
        / "drgn_metrics_seed45.csv"
    )

    rescue_path = (
        OUTDIR
        / "drgn_rescue_summary_seed45.csv"
    )

    rescue_cases_path = (
        OUTDIR
        / "drgn_rescue_cases_seed45.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False,
    )

    rescue_df.to_csv(
        rescue_path,
        index=False,
    )

    rescue_cases_df.to_csv(
        rescue_cases_path,
        index=False,
    )

    # ================================================================
    # 保存 preprocessing contract
    # ================================================================

    semantic_unknown = {}

    for group_name in (
        expert_names
    ):

        names = (
            feature_names[
                group_name
            ]
        )

        x = (
            group_mats_all[
                group_name
            ][
                ext_idx
            ]
        )

        unknown_cols = [
            i
            for i, name
            in enumerate(
                names
            )
            if name.endswith(
                "=__UNK__"
            )
        ]

        if unknown_cols:

            unknown_rows = (
                x[
                    :,
                    unknown_cols,
                ]
                .sum(
                    axis=1
                )
                > 0
            )

            n_unknown = int(
                unknown_rows.sum()
            )

        else:

            n_unknown = 0

        semantic_unknown[
            group_name
        ] = {
            "dimension":
                int(
                    x.shape[
                        1
                    ]
                ),

            "feature_names":
                names,

            "rows_with_unknown_category":
                n_unknown,
        }

    contract = {
        "stage":
            "41Y",

        "model": {
            "protocol":
                PROTOCOL,

            "split_seed":
                SPLIT_SEED,

            "model_seed":
                MODEL_SEED,

            "refiner_seed":
                REFINER_SEED,

            "semantic_seed":
                SEMANTIC_SEED,

            "strength":
                strength,
        },

        "training_split": {
            "train_rows":
                int(
                    len(
                        train_idx
                    )
                ),

            "val_rows":
                int(
                    len(
                        val_idx
                    )
                ),

            "split_source":
                str(
                    SPLIT_INDICES_NPZ
                ),

            "split_logic":
                (
                    "Frozen mutation_train_idx / mutation_val_idx "
                    "generated by Step08 grouped_candidate_split; "
                    "reused exactly by Step17A training"
                ),
        },

        "preprocessing": {
            "physchem":
                (
                    "StandardScaler fit on "
                    "training split only"
                ),

            "local_evolution":
                str(
                    evo_prep_path
                ),

            "structure":
                str(
                    struct_prep_path
                ),

            "semantic":
                (
                    "build_group_matrices("
                    "combined_pool, train_idx); "
                    "DRGN transform-only"
                ),
        },

        "semantic_groups":
            semantic_unknown,
    }

    contract_path = (
        OUTDIR
        / "drgn_preprocessing_contract_seed45.json"
    )

    contract_path.write_text(
        json.dumps(
            contract,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ================================================================
    # JSON summary
    # ================================================================

    summary = {
        "stage":
            "41Y",

        "status":
            "COMPLETE",

        "strict_mutations":
            EXPECTED_STRICT,

        "mutation_unseen":
            EXPECTED_UNSEEN,

        "exact_mutation_seen":
            EXPECTED_SEEN,

        "model_seed":
            MODEL_SEED,

        "strength":
            strength,

        "outputs": {
            "predictions":
                str(
                    pred_path
                ),

            "metrics":
                str(
                    metrics_path
                ),

            "rescue_summary":
                str(
                    rescue_path
                ),

            "rescue_cases":
                str(
                    rescue_cases_path
                ),

            "preprocessing_contract":
                str(
                    contract_path
                ),
        },
    }

    summary_path = (
        OUTDIR
        / "stage41y_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ================================================================
    # 打印最终结果
    # ================================================================

    print()
    print(
        "=" * 150
    )

    print(
        "STAGE 41Y — DRGN "
        "D2DEEP VS BIOD2DEEP RESULTS"
    )

    print(
        "=" * 150
    )

    display_cols = [
        "subset",
        "n",

        "d2deep_bce",
        "biod2deep_bce",
        "delta_bce",

        "d2deep_auroc",
        "biod2deep_auroc",
        "delta_auroc",

        "d2deep_auprc",
        "biod2deep_auprc",
        "delta_auprc",

        "d2deep_f1",
        "biod2deep_f1",
        "delta_f1",

        "d2deep_mcc",
        "biod2deep_mcc",
        "delta_mcc",

        "d2deep_recall",
        "biod2deep_recall",
        "delta_recall",

        "d2deep_precision",
        "biod2deep_precision",
        "delta_precision",

        "d2deep_specificity",
        "biod2deep_specificity",
        "delta_specificity",
    ]

    with pd.option_context(
        "display.max_columns",
        None,
        "display.width",
        240,
        "display.precision",
        6,
    ):

        print(
            metrics_df[
                display_cols
            ].to_string(
                index=False
            )
        )

    print()
    print(
        "-" * 150
    )

    print(
        "RESCUE ANALYSIS"
    )

    print(
        "-" * 150
    )

    print(
        rescue_df.to_string(
            index=False
        )
    )

    print()
    print(
        "-" * 150
    )

    print(
        "SEMANTIC / REGIONAL UNKNOWN CATEGORY QC"
    )

    print(
        "-" * 150
    )

    for group, info in (
        semantic_unknown.items()
    ):

        print(
            f"{group:<25} "
            f"dim={info['dimension']:<3} "
            f"unknown_rows="
            f"{info['rows_with_unknown_category']}"
        )

    print()
    print(
        "Predictions:",
        pred_path
    )

    print(
        "Metrics:",
        metrics_path
    )

    print(
        "Rescue summary:",
        rescue_path
    )

    print(
        "Summary:",
        summary_path
    )

    print()
    print(
        "STAGE 41Y: COMPLETE"
    )

    print(
        "=" * 150
    )

def normalize_identity_text(
    value,
):

    if pd.isna(value):
        return ""

    return (
        str(value)
        .strip()
        .upper()
    )


def normalize_identity_position(
    value,
):

    return int(
        float(value)
    )


def build_training_signature(
    df,
):

    """
    构建冻结训练行的严格生物学身份。

    优先使用：
        uniprot
        AA_orig
        position
        AA_targ
        label

    若存在 WT_sequence / mut_sequence，
    也加入 signature，以进一步防止错误匹配。

    注意：
    mutation_key 不能作为唯一依据，
    因为我们前面已经发现历史脚本之间
    mutation_key 格式存在差异。
    """

    required = [
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
        "label",
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:

        raise RuntimeError(
            "Cannot build training signature. "
            f"Missing columns: {missing}"
        )

    signatures = []

    has_wt_seq = (
        "WT_sequence"
        in df.columns
    )

    has_mut_seq = (
        "mut_sequence"
        in df.columns
    )

    for row in (
        df.itertuples(
            index=False
        )
    ):

        parts = [
            normalize_identity_text(
                getattr(
                    row,
                    "uniprot",
                )
            ),

            normalize_identity_text(
                getattr(
                    row,
                    "AA_orig",
                )
            ),

            str(
                normalize_identity_position(
                    getattr(
                        row,
                        "position",
                    )
                )
            ),

            normalize_identity_text(
                getattr(
                    row,
                    "AA_targ",
                )
            ),

            str(
                int(
                    float(
                        getattr(
                            row,
                            "label",
                        )
                    )
                )
            ),
        ]

        if has_wt_seq:

            parts.append(
                normalize_identity_text(
                    getattr(
                        row,
                        "WT_sequence",
                    )
                )
            )

        if has_mut_seq:

            parts.append(
                normalize_identity_text(
                    getattr(
                        row,
                        "mut_sequence",
                    )
                )
            )

        signatures.append(
            "|".join(
                parts
            )
        )

    return pd.Series(
        signatures,
        index=df.index,
        dtype=str,
    )


def align_enriched_training_master(
    frozen_pool,
    enriched_master,
):

    """
    将 7510-row BioD2Deep enriched master
    严格对齐到冻结的 6608-row D2Deep training pool。

    对齐优先级：
    ----------------------------------------------------------
    1. 共同且唯一的稳定 row ID
    2. 生物学 signature + duplicate occurrence index

    输出顺序严格等于 frozen_pool。
    """

    print()
    print(
        "=" * 100
    )
    print(
        "ALIGN BIO-D2DEEP MASTER TO "
        "FROZEN 6608 TRAINING ROWS"
    )
    print(
        "=" * 100
    )

    print(
        "Frozen training pool:",
        len(
            frozen_pool
        )
    )

    print(
        "Enriched BioD2Deep master:",
        len(
            enriched_master
        )
    )

    # =========================================================
    # 方法1：
    # 如果两张表拥有稳定、唯一的 row identifier，
    # 优先直接使用。
    # =========================================================

    candidate_id_cols = [
        "row_id",
        "source_row",
        "original_row_id",
        "original_row",
        "d2deep_row_id",
        "training_row_id",
        "row_index",
    ]

    for col in candidate_id_cols:

        if (
            col not in frozen_pool.columns
            or
            col not in enriched_master.columns
        ):

            continue

        frozen_values = (
            frozen_pool[
                col
            ]
        )

        master_values = (
            enriched_master[
                col
            ]
        )

        if (
            frozen_values.isna().any()
            or
            master_values.isna().any()
        ):

            continue

        if not frozen_values.is_unique:

            continue

        if not master_values.is_unique:

            continue

        frozen_set = set(
            frozen_values.tolist()
        )

        master_set = set(
            master_values.tolist()
        )

        if not frozen_set.issubset(
            master_set
        ):

            continue

        print(
            "Alignment method:",
            f"stable row ID [{col}]"
        )

        indexed = (
            enriched_master
            .set_index(
                col,
                drop=False,
            )
        )

        aligned = (
            indexed.loc[
                frozen_values.tolist()
            ]
            .reset_index(
                drop=True
            )
        )

        return validate_aligned_training_master(
            frozen_pool,
            aligned,
            method=(
                f"stable_id:{col}"
            ),
        )

    # =========================================================
    # 方法2：
    # biological signature + occurrence index
    #
    # 这是为了正确处理：
    # 同一个 mutation 在训练池里重复出现的情况。
    # =========================================================

    print(
        "No usable stable unique row ID."
    )

    print(
        "Fallback alignment:"
        " biological signature "
        "+ duplicate occurrence index"
    )

    frozen = (
        frozen_pool.copy()
    )

    master = (
        enriched_master.copy()
    )

    frozen[
        "_align_signature"
    ] = build_training_signature(
        frozen
    )

    master[
        "_align_signature"
    ] = build_training_signature(
        master
    )

    frozen[
        "_align_occurrence"
    ] = (
        frozen.groupby(
            "_align_signature",
            sort=False,
        )
        .cumcount()
    )

    master[
        "_align_occurrence"
    ] = (
        master.groupby(
            "_align_signature",
            sort=False,
        )
        .cumcount()
    )

    master_index = (
        master.set_index(
            [
                "_align_signature",
                "_align_occurrence",
            ],
            drop=False,
        )
    )

    lookup_keys = list(
        zip(
            frozen[
                "_align_signature"
            ],
            frozen[
                "_align_occurrence"
            ],
        )
    )

    master_keys = set(
        master_index.index.tolist()
    )

    missing_keys = [
        key
        for key in lookup_keys
        if key not in master_keys
    ]

    if missing_keys:

        print(
            "Missing aligned training rows:",
            len(
                missing_keys
            )
        )

        print(
            "Examples:"
        )

        for key in missing_keys[
            :10
        ]:

            print(
                "  ",
                key[
                    0
                ][
                    :120
                ],
                "occ=",
                key[
                    1
                ],
            )

        raise RuntimeError(
            "STOP: enriched BioD2Deep master "
            "cannot reproduce frozen 6608 "
            "training rows."
        )

    aligned = (
        master_index.loc[
            lookup_keys
        ]
        .reset_index(
            drop=True
        )
    )

    aligned = aligned.drop(
        columns=[
            "_align_signature",
            "_align_occurrence",
        ],
        errors="ignore",
    )

    return validate_aligned_training_master(
        frozen_pool,
        aligned,
        method=(
            "biological_signature"
            "+occurrence"
        ),
    )


def validate_aligned_training_master(
    frozen_pool,
    aligned,
    method,
):

    """
    强 QC：
    对齐后的 BioD2Deep master 必须与
    frozen 6608 pool 逐行完全一致。
    """

    if len(
        aligned
    ) != EXPECTED_TRAIN_ROWS:

        raise RuntimeError(
            "Aligned training master row count "
            f"expected {EXPECTED_TRAIN_ROWS}, "
            f"got {len(aligned)}"
        )

    identity_cols = [
        "uniprot",
        "AA_orig",
        "position",
        "AA_targ",
        "label",
    ]

    mismatch_counts = {}

    for col in identity_cols:

        if (
            col not in frozen_pool.columns
            or
            col not in aligned.columns
        ):

            raise RuntimeError(
                f"Identity column missing: {col}"
            )

        if col == "position":

            a = pd.to_numeric(
                frozen_pool[
                    col
                ],
                errors="raise",
            ).astype(
                int
            )

            b = pd.to_numeric(
                aligned[
                    col
                ],
                errors="raise",
            ).astype(
                int
            )

        elif col == "label":

            a = pd.to_numeric(
                frozen_pool[
                    col
                ],
                errors="raise",
            ).astype(
                int
            )

            b = pd.to_numeric(
                aligned[
                    col
                ],
                errors="raise",
            ).astype(
                int
            )

        else:

            a = (
                frozen_pool[
                    col
                ]
                .astype(str)
                .str.strip()
                .str.upper()
            )

            b = (
                aligned[
                    col
                ]
                .astype(str)
                .str.strip()
                .str.upper()
            )

        mismatch_counts[
            col
        ] = int(
            (
                a.to_numpy()
                !=
                b.to_numpy()
            ).sum()
        )

    total_mismatch = sum(
        mismatch_counts.values()
    )

    print(
        "Alignment method:",
        method
    )

    print(
        "Aligned rows:",
        len(
            aligned
        )
    )

    print(
        "Identity mismatches:"
    )

    for col, count in (
        mismatch_counts.items()
    ):

        print(
            f"  {col:<12}: {count}"
        )

    if total_mismatch != 0:

        raise RuntimeError(
            "STOP: aligned BioD2Deep master "
            "does not exactly match frozen "
            "training pool."
        )

    # =========================================================
    # 确认 BioD2Deep 必需字段存在
    # =========================================================

    required_context_cols = (
        PHYS_COLS
        +
        [
            "gemme_variant_score",
            "gemme_mean",
            "local_confidence",

            "variant_class",
            "residue_class",

            "burial_weight",
            "plddt",

            "gemme_segment_mean",
            "gemme_segment_state",

            "plddt_segment_mean",
            "plddt_segment_state",
        ]
    )

    missing_context = [
        col
        for col in required_context_cols
        if col not in aligned.columns
    ]

    if missing_context:

        raise RuntimeError(
            "Aligned master missing BioD2Deep "
            "feature columns: "
            f"{missing_context}"
        )

    print(
        "BioD2Deep feature columns: PASS"
    )

    print(
        "=" * 100
    )

    return (
        aligned
        .reset_index(
            drop=True
        )
    )

if __name__ == "__main__":

    main()