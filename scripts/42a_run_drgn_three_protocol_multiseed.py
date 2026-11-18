#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
Stage 42A — DRGN 三训练拆分 × 五随机种子 × 三评测子集
================================================================================

目标
----
在完全相同的 DRGN context-ready 数据上，严格复用已经验证通过的：

    Stage 40D frozen BioD2Deep pipeline
    + Stage 41Y DRGN loader / paired evaluation logic

只改变“训练拆分协议”：

    1. row_stratified
    2. mutation_grouped
    3. canonical_grouped

每种协议均使用匹配的冻结 checkpoint，并在 DRGN 上进行 transform-only 推理。

每种协议均评估：

    A. context_ready_full_2578
    B. mutation_unseen_1662
    C. exact_mutation_seen_916

默认模型随机种子：42, 43, 44, 45, 46。

重要原则
--------
① 不在 DRGN 上训练。
② 不在 DRGN 上重新拟合 scaler / semantic vocabulary。
③ 不在 DRGN 上调 threshold / strength。
④ 不跨 protocol 混用 checkpoint。
⑤ 每个 protocol 都先做 frozen-validation reconstruction QC，再接受 DRGN 结果。
⑥ 模型实现不重新编写，直接复用 Stage40D；DRGN 数据逻辑复用 Stage41Y。

输出
----
outputs/final/drgn_biod2deep/three_protocol_multiseed/

    row_stratified/
    mutation_grouped/
    canonical_grouped/

以及顶层汇总：

    all_protocol_aggregate_metrics.csv
    all_protocol_paired_delta_aggregate.csv
    all_protocol_win_counts.csv
    all_protocol_reconstruction_qc.csv
    all_protocol_semantic_contract.csv
    headline_mutation_unseen_summary.csv
    three_protocol_scope_delta_matrix.csv
    evaluation_summary.json

================================================================================
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch


# =============================================================================
# 0. 冻结实验配置
# =============================================================================

SPLIT_SEED = 42
DEFAULT_SEEDS = [42, 43, 44, 45, 46]

ALL_PROTOCOLS = [
    "row_stratified",
    "mutation_grouped",
    "canonical_grouped",
]

# 与 Stage37A 的 get_indices() 完全一致。
PROTOCOL_PREFIX = {
    "row_stratified": "row",
    "mutation_grouped": "mutation",
    "canonical_grouped": "canonical",
}

EXPECTED_TRAINING_ROWS = 6608
EXPECTED_DRGN_READY = 2578
EXPECTED_DRGN_UNSEEN = 1662
EXPECTED_DRGN_SEEN = 916

SCOPE_FULL = "context_ready_full_2578"
SCOPE_UNSEEN = "mutation_unseen_1662"
SCOPE_SEEN = "exact_mutation_seen_916"

HEADLINE_SCOPES = [
    SCOPE_FULL,
    SCOPE_UNSEEN,
    SCOPE_SEEN,
]

CORE_METRICS = [
    "bce_loss",
    "roc_auc",
    "pr_auc",
    "f1",
    "mcc",
    "recall",
]


# =============================================================================
# 1. CLI
# =============================================================================

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )

    ap.add_argument(
        "--protocols",
        nargs="+",
        choices=ALL_PROTOCOLS,
        default=ALL_PROTOCOLS,
        help=(
            "要运行的训练拆分协议。默认全部运行："
            "row_stratified mutation_grouped canonical_grouped"
        ),
    )

    ap.add_argument(
        "--model-seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
    )

    ap.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    ap.add_argument(
        "--reconstruction-tolerance",
        type=float,
        default=3e-5,
    )

    return ap.parse_args()


# =============================================================================
# 2. 导入 Stage41Y helper
# =============================================================================

def import_stage41y(root: Path):
    """
    复用已经跑通的 Stage41Y：
        - DRGN external loader
        - evaluation scopes
        - paired metric helper
        - rescue helper
        - semantic contract QC

    不调用 Stage41Y.main()。
    """

    source = (
        root
        / "scripts"
        / "41y_run_drgn_final_multiseed.py"
    )

    if not source.exists():
        raise FileNotFoundError(
            f"Stage41Y helper not found: {source}"
        )

    spec = importlib.util.spec_from_file_location(
        "stage41y_drgn_reference",
        source,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import Stage41Y: {source}"
        )

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    required = [
        "import_stage40d",
        "load_drgn_inputs",
        "evaluation_scopes",
        "metric_rows_for_seed",
        "rescue_rows_for_seed",
        "aggregate_rescue",
        "validate_semantic_contract",
        "require_columns",
    ]

    missing = [
        name
        for name in required
        if not hasattr(mod, name)
    ]

    if missing:
        raise RuntimeError(
            "Stage41Y helper interface changed. "
            f"Missing: {missing}"
        )

    return mod, source


# =============================================================================
# 3. protocol-specific frozen split
# =============================================================================

def get_protocol_indices(
    splits,
    protocol: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    与 Stage37A 原始 get_indices() 保持完全一致：

        row_stratified   -> row_train_idx / row_val_idx
        mutation_grouped -> mutation_train_idx / mutation_val_idx
        canonical_grouped-> canonical_train_idx / canonical_val_idx
    """

    if protocol not in PROTOCOL_PREFIX:
        raise ValueError(
            f"Unsupported protocol: {protocol}"
        )

    prefix = PROTOCOL_PREFIX[protocol]

    train_key = f"{prefix}_train_idx"
    val_key = f"{prefix}_val_idx"

    missing = [
        key
        for key in [train_key, val_key]
        if key not in splits.files
    ]

    if missing:
        raise RuntimeError(
            f"Split NPZ missing protocol keys for {protocol}: "
            f"{missing}; available={splits.files}"
        )

    train_idx = splits[train_key].astype(np.int64)
    val_idx = splits[val_key].astype(np.int64)

    # ---------------------------------------------------------
    # 强 QC：训练 / 验证不能重复，且完整覆盖6608行。
    # ---------------------------------------------------------

    if train_idx.ndim != 1 or val_idx.ndim != 1:
        raise RuntimeError(
            f"{protocol}: train/val indices must be 1D."
        )

    train_set = set(train_idx.tolist())
    val_set = set(val_idx.tolist())

    overlap = train_set & val_set

    if overlap:
        raise RuntimeError(
            f"{protocol}: train/val row overlap={len(overlap)}"
        )

    union = train_set | val_set

    if len(union) != EXPECTED_TRAINING_ROWS:
        raise RuntimeError(
            f"{protocol}: train+val unique coverage expected "
            f"{EXPECTED_TRAINING_ROWS}, got {len(union)}"
        )

    if min(union) < 0 or max(union) >= EXPECTED_TRAINING_ROWS:
        raise RuntimeError(
            f"{protocol}: split index out of range."
        )

    return train_idx, val_idx


# =============================================================================
# 4. 每个 protocol 的单独运行
# =============================================================================

def run_one_protocol(
    *,
    protocol: str,
    seeds: List[int],
    root: Path,
    reference,
    helper,
    training_pool: pd.DataFrame,
    X_training: np.ndarray,
    y_training: np.ndarray,
    splits,
    X_external: np.ndarray,
    external_df: pd.DataFrame,
    external_phys_raw: np.ndarray,
    y_external: np.ndarray,
    scopes: Dict[str, np.ndarray],
    device,
    batch_size: int,
    tolerance: float,
    out_root: Path,
):
    """
    对一个训练拆分协议完成：

        5 seeds × 3 DRGN scopes × D2Deep/BioD2Deep

    关键：reference.PROTOCOL 会切换到当前 protocol，
    因此 Stage40D checkpoint_paths() 会自动加载匹配的冻结 checkpoint。
    """

    # -------------------------------------------------------------------------
    # 这是三协议实现最关键的一行：
    # Stage40D 的 checkpoint_paths() 使用模块全局 PROTOCOL 组织路径。
    # 所以每个 protocol 开始前必须显式切换。
    # -------------------------------------------------------------------------
    reference.PROTOCOL = protocol

    train_idx, val_idx = get_protocol_indices(
        splits,
        protocol,
    )

    print()
    print("=" * 190)
    print(
        f"PROTOCOL — {protocol} | "
        f"TRAIN / VAL = {len(train_idx)} / {len(val_idx)}"
    )
    print("=" * 190)

    # ---------------------------------------------------------
    # 在真正推理前先检查所有 seed 的 checkpoint 是否存在。
    # checkpoint_paths 内部也会逐文件检查。
    # ---------------------------------------------------------
    for seed in seeds:
        reference.checkpoint_paths(
            root,
            int(seed),
        )

    prediction_frames = []
    metric_rows = []
    delta_rows = []
    rescue_rows = []
    reconstruction_rows = []
    semantic_contract_rows = []

    base_meta_cols = [
        col
        for col in [
            "feature_row",
            "source_row",
            "mutation_key",
            "uniprot",
            "AA_orig",
            "position",
            "AA_targ",
            "binary_label",
            "exact_mutation_overlap",
            "strict_eval_group",
            "generalization_membership",
        ]
        if col in external_df.columns
    ]

    for seed in seeds:
        seed = int(seed)

        print()
        print("#" * 190)
        print(
            f"{protocol} | FROZEN SEED {seed}"
        )
        print("#" * 190)

        # =====================================================================
        # 核心：完全调用 Stage40D 已验证 frozen pipeline。
        # =====================================================================
        result = reference.compute_frozen_pipeline(
            seed=seed,
            root=root,
            training_pool=training_pool,
            X_training=X_training,
            y_training=y_training,
            train_idx=train_idx,
            val_idx=val_idx,
            X_external=X_external,
            external_df=external_df,
            external_phys_raw=external_phys_raw,
            device=device,
            batch_size=batch_size,
            tolerance=tolerance,
        )

        # ---------------------------------------------------------
        # Frozen validation reconstruction QC
        # ---------------------------------------------------------
        reconstruction = dict(
            result["reconstruction"]
        )
        reconstruction["protocol"] = protocol
        reconstruction_rows.append(
            reconstruction
        )

        # ---------------------------------------------------------
        # Semantic 9+4=13 / 14+4=18 contract QC
        # ---------------------------------------------------------
        semantic_contract = helper.validate_semantic_contract(
            reference=reference,
            root=root,
            seed=seed,
            result=result,
            device=device,
        )
        semantic_contract["protocol"] = protocol
        semantic_contract_rows.append(
            semantic_contract
        )

        print(
            "Semantic contract: "
            f"evolution {semantic_contract['evolution_group_dim']}D "
            f"+ core {semantic_contract['core_anchor_dim']}D "
            f"= {semantic_contract['evolution_checkpoint_input_dim']}D; "
            f"regional {semantic_contract['regional_group_dim']}D "
            f"+ core {semantic_contract['core_anchor_dim']}D "
            f"= {semantic_contract['regional_checkpoint_input_dim']}D"
        )

        # ---------------------------------------------------------
        # External predictions
        # ---------------------------------------------------------
        d2_pred = (
            result["p_d2"]
            >= reference.THRESHOLD
        ).astype(int)

        bio_pred = (
            result["p_final"]
            >= reference.THRESHOLD
        ).astype(int)

        d2_correct = (
            d2_pred == y_external
        )

        bio_correct = (
            bio_pred == y_external
        )

        pred_df = external_df[
            base_meta_cols
        ].copy()

        pred_df.insert(
            0,
            "protocol",
            protocol,
        )

        pred_df.insert(
            1,
            "seed",
            seed,
        )

        pred_df["d2deep_logit"] = result["z_d2"]
        pred_df["d2deep_probability"] = result["p_d2"]
        pred_df["d2deep_prediction"] = d2_pred

        pred_df["biod2deep_logit"] = result["z_final"]
        pred_df["biod2deep_probability"] = result["p_final"]
        pred_df["biod2deep_prediction"] = bio_pred

        pred_df["delta_probability"] = (
            result["p_final"]
            - result["p_d2"]
        )

        pred_df["d2deep_correct"] = (
            d2_correct.astype(int)
        )
        pred_df["biod2deep_correct"] = (
            bio_correct.astype(int)
        )
        pred_df["rescued"] = (
            (~d2_correct & bio_correct)
            .astype(int)
        )
        pred_df["harmed"] = (
            (d2_correct & ~bio_correct)
            .astype(int)
        )

        # Context traceability
        pred_df["r_phys"] = result["r_phys"]
        pred_df["r_evo"] = result["r_evo"]
        pred_df["r_struct"] = result["r_struct"]
        pred_df["delta_core"] = result["delta_core"]
        pred_df["r_core"] = result["r_core"]
        pred_df["delta_semantic"] = result["delta_semantic"]
        pred_df["gate_evolution_semantics"] = result[
            "gate_evolution"
        ]
        pred_df["gate_regional_context"] = result[
            "gate_region"
        ]
        pred_df["expert_evolution_semantics"] = result[
            "expert_evolution"
        ]
        pred_df["expert_regional_context"] = result[
            "expert_region"
        ]

        prediction_frames.append(
            pred_df
        )

        # ---------------------------------------------------------
        # Paired metrics
        # ---------------------------------------------------------
        mr, dr = helper.metric_rows_for_seed(
            reference=reference,
            seed=seed,
            y=y_external,
            z_d2=result["z_d2"],
            p_d2=result["p_d2"],
            z_final=result["z_final"],
            p_final=result["p_final"],
            scopes=scopes,
        )

        for row in mr:
            row["protocol"] = protocol

        for row in dr:
            row["protocol"] = protocol

        metric_rows += mr
        delta_rows += dr

        rr = helper.rescue_rows_for_seed(
            seed=seed,
            y=y_external,
            p_d2=result["p_d2"],
            p_bio=result["p_final"],
            scopes=scopes,
            threshold=float(reference.THRESHOLD),
        )

        for row in rr:
            row["protocol"] = protocol

        rescue_rows += rr

        # ---------------------------------------------------------
        # 控制台重点：mutation-unseen
        # ---------------------------------------------------------
        unseen_mask = scopes[SCOPE_UNSEEN]

        d2_main = reference.compute_metrics(
            y_external[unseen_mask],
            result["p_d2"][unseen_mask],
            z=result["z_d2"][unseen_mask],
        )

        bio_main = reference.compute_metrics(
            y_external[unseen_mask],
            result["p_final"][unseen_mask],
            z=result["z_final"][unseen_mask],
        )

        print(
            f"{protocol} | seed {seed} | unseen N={EXPECTED_DRGN_UNSEEN} | "
            f"AUROC {d2_main['roc_auc']:.6f} -> "
            f"{bio_main['roc_auc']:.6f} "
            f"(Δ {bio_main['roc_auc'] - d2_main['roc_auc']:+.6f}) | "
            f"AUPRC {d2_main['pr_auc']:.6f} -> "
            f"{bio_main['pr_auc']:.6f} "
            f"(Δ {bio_main['pr_auc'] - d2_main['pr_auc']:+.6f}) | "
            f"F1 {d2_main['f1']:.6f} -> "
            f"{bio_main['f1']:.6f} "
            f"(Δ {bio_main['f1'] - d2_main['f1']:+.6f}) | "
            f"MCC {d2_main['mcc']:.6f} -> "
            f"{bio_main['mcc']:.6f} "
            f"(Δ {bio_main['mcc'] - d2_main['mcc']:+.6f})"
        )

    # =========================================================================
    # Protocol-level aggregation
    # =========================================================================

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    per_seed_metrics = pd.DataFrame(
        metric_rows
    )

    paired_deltas = pd.DataFrame(
        delta_rows
    )

    rescue_df = pd.DataFrame(
        rescue_rows
    )

    reconstruction_qc = pd.DataFrame(
        reconstruction_rows
    )

    semantic_contract_df = pd.DataFrame([
        {
            k: v
            for k, v in row.items()
            if k not in {
                "evolution_feature_names",
                "regional_feature_names",
            }
        }
        for row in semantic_contract_rows
    ])

    # Stage40D 聚合函数内部按 scope/model 聚合；
    # 因为这里是“单 protocol”调用，所以完全安全。
    aggregate = reference.aggregate_absolute(
        per_seed_metrics.drop(
            columns=["protocol"]
        )
    )
    aggregate.insert(
        0,
        "protocol",
        protocol,
    )

    delta_aggregate = reference.aggregate_deltas(
        paired_deltas.drop(
            columns=["protocol"]
        )
    )
    delta_aggregate.insert(
        0,
        "protocol",
        protocol,
    )

    win_counts = reference.build_win_counts(
        paired_deltas.drop(
            columns=["protocol"]
        )
    )
    win_counts.insert(
        0,
        "protocol",
        protocol,
    )

    rescue_aggregate = helper.aggregate_rescue(
        rescue_df.drop(
            columns=["protocol"]
        )
    )
    rescue_aggregate.insert(
        0,
        "protocol",
        protocol,
    )

    # =========================================================================
    # Save protocol-specific outputs
    # =========================================================================

    out_dir = out_root / protocol
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_paths = {
        "predictions": out_dir / "per_seed_predictions.csv",
        "per_seed_metrics": out_dir / "per_seed_metrics.csv",
        "paired_deltas": out_dir / "paired_deltas.csv",
        "aggregate_metrics": out_dir / "aggregate_metrics.csv",
        "paired_delta_aggregate": out_dir / "paired_delta_aggregate.csv",
        "win_counts": out_dir / "win_counts.csv",
        "rescue_per_seed": out_dir / "rescue_per_seed.csv",
        "rescue_aggregate": out_dir / "rescue_aggregate.csv",
        "reconstruction_qc": out_dir / "reconstruction_qc.csv",
        "semantic_contract": out_dir / "semantic_contract.csv",
    }

    predictions.to_csv(
        output_paths["predictions"],
        index=False,
    )
    per_seed_metrics.to_csv(
        output_paths["per_seed_metrics"],
        index=False,
    )
    paired_deltas.to_csv(
        output_paths["paired_deltas"],
        index=False,
    )
    aggregate.to_csv(
        output_paths["aggregate_metrics"],
        index=False,
    )
    delta_aggregate.to_csv(
        output_paths["paired_delta_aggregate"],
        index=False,
    )
    win_counts.to_csv(
        output_paths["win_counts"],
        index=False,
    )
    rescue_df.to_csv(
        output_paths["rescue_per_seed"],
        index=False,
    )
    rescue_aggregate.to_csv(
        output_paths["rescue_aggregate"],
        index=False,
    )
    reconstruction_qc.to_csv(
        output_paths["reconstruction_qc"],
        index=False,
    )
    semantic_contract_df.to_csv(
        output_paths["semantic_contract"],
        index=False,
    )

    print()
    print("-" * 190)
    print(
        f"{protocol} — PAIRED DELTA AGGREGATE"
    )
    print("-" * 190)
    print(
        delta_aggregate[
            delta_aggregate["scope"].isin(
                HEADLINE_SCOPES
            )
        ].to_string(index=False)
    )

    return {
        "protocol": protocol,
        "train_rows": int(len(train_idx)),
        "val_rows": int(len(val_idx)),
        "predictions": predictions,
        "per_seed_metrics": per_seed_metrics,
        "paired_deltas": paired_deltas,
        "aggregate": aggregate,
        "delta_aggregate": delta_aggregate,
        "win_counts": win_counts,
        "rescue": rescue_df,
        "rescue_aggregate": rescue_aggregate,
        "reconstruction_qc": reconstruction_qc,
        "semantic_contract": semantic_contract_df,
        "output_paths": output_paths,
    }


# =============================================================================
# 5. Main
# =============================================================================

def main():
    args = parse_args()
    root = args.project_root.resolve()

    helper, helper_source = import_stage41y(
        root
    )

    # Stage41Y内部继续导入已经验证过的 Stage40D。
    reference, reference_source = helper.import_stage40d(
        root
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print()
    print("=" * 190)
    print(
        "STAGE 42A — DRGN THREE TRAINING PROTOCOLS × "
        "MULTI-SEED D2DEEP VS BIOD2DEEP"
    )
    print("=" * 190)
    print(f"Device:             {device}")
    print(f"Stage41Y helper:    {helper_source}")
    print(f"Stage40D pipeline:  {reference_source}")
    print(f"Protocols:          {args.protocols}")
    print(f"Split seed:         {SPLIT_SEED}")
    print(f"Model seeds:        {args.model_seeds}")
    print(f"Strength:           {reference.STRENGTH}")
    print(f"Threshold:          {reference.THRESHOLD}")
    print(
        "Policy: exact frozen checkpoint per protocol/seed; "
        "DRGN transform-only; no external tuning."
    )

    # =========================================================================
    # Frozen training inputs
    # =========================================================================

    training_pool_path = (
        root
        / "data/processed/training"
        / "d2deep_training_pool_2200.csv"
    )

    training_feature_path = (
        root
        / "data/features/d2deep"
        / "d2deep_official_2200.npz"
    )

    split_path = (
        root
        / "data/processed/splits"
        / f"d2deep_split_indices_seed{SPLIT_SEED}.npz"
    )

    for path in [
        training_pool_path,
        training_feature_path,
        split_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    training_pool = (
        pd.read_csv(
            training_pool_path
        )
        .reset_index(drop=True)
    )

    if len(training_pool) != EXPECTED_TRAINING_ROWS:
        raise RuntimeError(
            f"Training pool expected {EXPECTED_TRAINING_ROWS}, "
            f"got {len(training_pool)}"
        )

    # 与 Stage40D / Stage37A 相同的 BioD2Deep 训练字段。
    helper.require_columns(
        training_pool,
        [
            *reference.PHYS_COLS,
            "gemme_variant_score",
            "gemme_mean",
            "local_confidence",
            "burial_weight",
            "plddt",
            "variant_class",
            "residue_class",
            "gemme_segment_mean",
            "gemme_segment_state",
            "plddt_segment_mean",
            "plddt_segment_state",
        ],
        "Frozen 6608 training pool",
    )

    train_npz = np.load(
        training_feature_path,
        allow_pickle=False,
    )

    X_training = train_npz["X"].astype(
        np.float32
    )
    y_training = train_npz["y"].astype(
        np.int64
    )

    if X_training.shape != (
        EXPECTED_TRAINING_ROWS,
        2200,
    ):
        raise RuntimeError(
            f"Training feature shape mismatch: {X_training.shape}"
        )

    if len(y_training) != EXPECTED_TRAINING_ROWS:
        raise RuntimeError(
            "Training label length mismatch."
        )

    splits = np.load(
        split_path,
        allow_pickle=False,
    )

    print()
    print("FROZEN SPLIT CONTRACT")
    print("-" * 190)

    for protocol in args.protocols:
        tr, va = get_protocol_indices(
            splits,
            protocol,
        )
        print(
            f"{protocol:<20} train={len(tr):<5} val={len(va):<5} "
            f"coverage={len(set(tr.tolist()) | set(va.tolist()))}"
        )

    # =========================================================================
    # DRGN external dataset — load once; all protocols use exactly same rows.
    # =========================================================================

    drgn = helper.load_drgn_inputs(
        root,
        reference,
    )

    X_external = drgn["X_external"]
    external_df = drgn["external_df"]
    external_phys_raw = drgn["external_phys_raw"]

    y_external = pd.to_numeric(
        external_df["binary_label"],
        errors="raise",
    ).to_numpy(np.int64)

    scopes = helper.evaluation_scopes(
        external_df
    )

    if len(external_df) != EXPECTED_DRGN_READY:
        raise RuntimeError(
            f"DRGN context-ready expected {EXPECTED_DRGN_READY}, "
            f"got {len(external_df)}"
        )

    print()
    print("DRGN FIXED EVALUATION CONTRACT")
    print("-" * 190)
    print(f"Context-ready:      {int(scopes[SCOPE_FULL].sum())}")
    print(f"Mutation-unseen:    {int(scopes[SCOPE_UNSEEN].sum())}")
    print(f"Exact-seen:         {int(scopes[SCOPE_SEEN].sum())}")
    print(
        "All three protocols evaluate the SAME DRGN rows; "
        "only frozen training/checkpoint protocol changes."
    )

    # =========================================================================
    # Run protocols
    # =========================================================================

    out_root = (
        root
        / "outputs/final/drgn_biod2deep/three_protocol_multiseed"
    )
    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    protocol_results = []

    for protocol in args.protocols:
        protocol_results.append(
            run_one_protocol(
                protocol=protocol,
                seeds=[
                    int(x)
                    for x in args.model_seeds
                ],
                root=root,
                reference=reference,
                helper=helper,
                training_pool=training_pool,
                X_training=X_training,
                y_training=y_training,
                splits=splits,
                X_external=X_external,
                external_df=external_df,
                external_phys_raw=external_phys_raw,
                y_external=y_external,
                scopes=scopes,
                device=device,
                batch_size=args.batch_size,
                tolerance=args.reconstruction_tolerance,
                out_root=out_root,
            )
        )

    # =========================================================================
    # Combined three-protocol tables
    # =========================================================================

    combined_aggregate = pd.concat(
        [
            r["aggregate"]
            for r in protocol_results
        ],
        ignore_index=True,
    )

    combined_delta = pd.concat(
        [
            r["delta_aggregate"]
            for r in protocol_results
        ],
        ignore_index=True,
    )

    combined_win = pd.concat(
        [
            r["win_counts"]
            for r in protocol_results
        ],
        ignore_index=True,
    )

    combined_reconstruction = pd.concat(
        [
            r["reconstruction_qc"]
            for r in protocol_results
        ],
        ignore_index=True,
    )

    combined_semantic = pd.concat(
        [
            r["semantic_contract"]
            for r in protocol_results
        ],
        ignore_index=True,
    )

    combined_rescue = pd.concat(
        [
            r["rescue_aggregate"]
            for r in protocol_results
        ],
        ignore_index=True,
    )

    # -------------------------------------------------------------------------
    # Mutation-unseen headline summary
    # -------------------------------------------------------------------------

    headline = combined_delta[
        combined_delta["scope"]
        == SCOPE_UNSEEN
    ].copy()

    preferred_cols = [
        "protocol",
        "n_seeds",
        "n",
        "delta_bce_loss_mean",
        "delta_roc_auc_mean",
        "delta_pr_auc_mean",
        "delta_f1_mean",
        "delta_mcc_mean",
        "delta_accuracy_mean",
        "delta_precision_mean",
        "delta_recall_mean",
        "delta_specificity_mean",
    ]

    headline = headline[
        [
            c
            for c in preferred_cols
            if c in headline.columns
        ]
    ]

    # -------------------------------------------------------------------------
    # 3 protocols × 3 scopes delta matrix
    # 每行一个 protocol/scope，每列关键delta。
    # -------------------------------------------------------------------------

    matrix_cols = [
        "protocol",
        "scope",
        "n_seeds",
        "n",
        "delta_bce_loss_mean",
        "delta_roc_auc_mean",
        "delta_pr_auc_mean",
        "delta_f1_mean",
        "delta_mcc_mean",
        "delta_recall_mean",
        "delta_specificity_mean",
    ]

    delta_matrix = combined_delta[
        [
            c
            for c in matrix_cols
            if c in combined_delta.columns
        ]
    ].copy()

    # =========================================================================
    # Save combined outputs
    # =========================================================================

    combined_paths = {
        "aggregate": (
            out_root
            / "all_protocol_aggregate_metrics.csv"
        ),
        "delta": (
            out_root
            / "all_protocol_paired_delta_aggregate.csv"
        ),
        "win_counts": (
            out_root
            / "all_protocol_win_counts.csv"
        ),
        "reconstruction": (
            out_root
            / "all_protocol_reconstruction_qc.csv"
        ),
        "semantic": (
            out_root
            / "all_protocol_semantic_contract.csv"
        ),
        "rescue": (
            out_root
            / "all_protocol_rescue_aggregate.csv"
        ),
        "headline": (
            out_root
            / "headline_mutation_unseen_summary.csv"
        ),
        "matrix": (
            out_root
            / "three_protocol_scope_delta_matrix.csv"
        ),
        "summary": (
            out_root
            / "evaluation_summary.json"
        ),
    }

    combined_aggregate.to_csv(
        combined_paths["aggregate"],
        index=False,
    )
    combined_delta.to_csv(
        combined_paths["delta"],
        index=False,
    )
    combined_win.to_csv(
        combined_paths["win_counts"],
        index=False,
    )
    combined_reconstruction.to_csv(
        combined_paths["reconstruction"],
        index=False,
    )
    combined_semantic.to_csv(
        combined_paths["semantic"],
        index=False,
    )
    combined_rescue.to_csv(
        combined_paths["rescue"],
        index=False,
    )
    headline.to_csv(
        combined_paths["headline"],
        index=False,
    )
    delta_matrix.to_csv(
        combined_paths["matrix"],
        index=False,
    )

    summary = {
        "experiment": (
            "Stage42A DRGN three training protocols x multi-seed "
            "frozen D2Deep vs BioD2Deep"
        ),
        "protocols": list(args.protocols),
        "split_seed": SPLIT_SEED,
        "model_seeds": [
            int(x)
            for x in args.model_seeds
        ],
        "training_rows": EXPECTED_TRAINING_ROWS,
        "drgn_context_ready": EXPECTED_DRGN_READY,
        "drgn_mutation_unseen": EXPECTED_DRGN_UNSEEN,
        "drgn_exact_seen": EXPECTED_DRGN_SEEN,
        "external_finetuning": False,
        "external_threshold_tuning": False,
        "external_calibration": False,
        "strength": float(reference.STRENGTH),
        "threshold": float(reference.THRESHOLD),
        "reference_stage40d": str(reference_source),
        "reference_stage41y": str(helper_source),
        "protocol_split_sizes": {
            r["protocol"]: {
                "train": r["train_rows"],
                "val": r["val_rows"],
            }
            for r in protocol_results
        },
        "outputs": {
            k: str(v)
            for k, v in combined_paths.items()
            if k != "summary"
        },
    }

    combined_paths["summary"].write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # =========================================================================
    # Console summary
    # =========================================================================

    print()
    print("=" * 190)
    print(
        "STAGE 42A — MUTATION-UNSEEN HEADLINE "
        "(BIOD2DEEP MINUS D2DEEP)"
    )
    print("=" * 190)
    print(
        headline.to_string(
            index=False
        )
    )

    print()
    print("=" * 190)
    print(
        "STAGE 42A — THREE PROTOCOLS × THREE DRGN SCOPES"
    )
    print("=" * 190)
    print(
        delta_matrix.to_string(
            index=False
        )
    )

    print()
    print("=" * 190)
    print("WIN COUNTS — CORE METRICS")
    print("=" * 190)
    print(
        combined_win[
            combined_win["metric"].isin(
                CORE_METRICS
            )
            & combined_win["scope"].isin(
                HEADLINE_SCOPES
            )
        ].to_string(
            index=False
        )
    )

    print()
    print("=" * 190)
    print("RECONSTRUCTION QC — ALL PROTOCOLS")
    print("=" * 190)
    print(
        combined_reconstruction.to_string(
            index=False
        )
    )

    print()
    print("SAVED COMBINED FILES")
    print("-" * 190)
    for path in combined_paths.values():
        print(path)

    print()
    print("=" * 190)
    print("STAGE 42A: COMPLETE")
    print("=" * 190)


if __name__ == "__main__":
    main()
