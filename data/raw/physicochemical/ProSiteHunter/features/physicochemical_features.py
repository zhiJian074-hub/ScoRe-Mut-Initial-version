#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
physicochemical_features.py
======================================================================
在 training_physicochemical_v2.csv（由 physicochemical.py +
feature_engineering.py 生成）基础上，完全参考 ProSiteHunter 源码中
"残基级特征张量构建"（predict.py 第 223~235 行 `_prop` 的构造方式）
的特征提取（feature extraction）方法，将表格中的理化性质/替换特征
转换为一个**标准化、可直接与其他模型输出（如序列嵌入、结构特征等）
做特征融合**的数值特征矩阵，并将特征矩阵与配套的预处理对象
（标准化器 / 编码器）一并保存，供后续任意下游模型复用。

----------------------------------------------------------------------
一、本脚本对 ProSiteHunter 特征提取方法的复现
----------------------------------------------------------------------
ProSiteHunter 在 predict.py 中，对序列里的每一个残基构造了一个拼接
多种特征来源的向量（第 224 行 `_prop = np.zeros((24+1+7+11, len(aas)))`），
其关键组成为：

    _prop[0:24, i]  = blosummap[aanamemap[aa]]          # (a) BLOSUM62 整行向量
    _prop[24,   i]  = min(i, L-i) / L * 2                # (b) 位置编码
    _prop[25:32,i]  = meiler_features[aa] / 5             # (c) 理化性质(缩放后)

其中 (a) 的关键设计在 dataProcessingUtils_new.py 中：
    blosummap = { 残基: BLOSUM62矩阵中对应整行(24个整数) / 10.0 }
即 ProSiteHunter **并不是**只用一个标量替换得分来表示"这个残基"，而是用
该残基与全部 24 个符号（20种标准氨基酸 + B/Z/X/终止符）的完整替换倾向
"行向量"来表示，这个行向量本身就蕴含了该残基的进化/理化簇信息，是一种
比单一标量丰富得多的残基表征方式；(c) 则是把 7 维理化性质统一按比例
(除以5)缩放后，作为张量的另一部分通道，与 (a)(b) 拼接融合，一起送入
下游的 BiLSTM / 多尺度 CNN 网络。

本脚本针对"单点突变"这一任务特点，忠实复现上述两个设计要点：

    ★ 复现 (a)：不再只用一个 BLOSUM62_score 标量刻画突变替换，而是分别
      抽取 AA_orig、AA_targ 各自完整的 24 维 BLOSUM62 行向量
      （数值处理方式与 ProSiteHunter 完全一致：整数矩阵 / 10.0），
      并计算二者差值向量，得到 24×3 = 72 维的"替换事件行向量表征"，
      是本脚本相对 v2 数据集中单一 `BLOSUM62_score` 标量的重要增强。

    ★ 复现 (c)：对 WT_ / MUT_ 两侧各 7 个理化性质，按 ProSiteHunter
      `meiler_features[aa] / 5` 的缩放约定生成对应的
      "meiler_scaled" 版本（14 维），与 physicochemical.py 中
      `--scale_by_5` 选项一致，确保若下游模型希望与 ProSiteHunter
      原始输入尺度对齐，可以直接使用这部分特征。

    ★ (b) 位置编码在 feature_engineering.py 中已按相同公式实现为
      `terminal_distance` 字段，本脚本直接复用，不重复构造。

在此基础上，本脚本进一步执行 ProSiteHunter 之外、但对"表格型突变特征"
进入下游模型融合前必要的标准数据预处理步骤：

    ★ 对所有连续数值特征做 Z-score 标准化（sklearn StandardScaler），
      并保存拟合好的 scaler，保证训练集与未来验证/测试集使用同一套
      均值/方差进行变换，避免数据泄漏；

    ★ 对化学分组类别特征（电荷/极性/体积等级）做 One-Hot 编码
      （sklearn OneHotEncoder, handle_unknown="ignore"），并保存拟合好
      的 encoder，保证未来遇到训练集中未出现的类别时不会报错。

----------------------------------------------------------------------
二、输入
----------------------------------------------------------------------
training_physicochemical_v2.csv （由 physicochemical.py 与
feature_engineering.py 依次生成，共 57 列，详见此前的
"理化性质增强特征_论文方法部分.md" 说明）

----------------------------------------------------------------------
三、输出（全部保存到 --outdir 指定目录，默认为当前目录）
----------------------------------------------------------------------
1. training_physicochemical_features.csv
     人类可读的最终特征表：保留 uniprot/position/AA_orig/AA_targ/label
     等追溯字段，附加标准化后的连续特征、One-Hot 类别特征、
     BLOSUM62 行向量特征、meiler 缩放特征。

2. physicochemical_feature_matrix.npy
     纯数值特征矩阵 X（不含 ID/label 列），形状为
     (样本数, 特征维度)，可直接作为一个"特征分支"与其他模型的输出
     （如序列嵌入、结构特征等）在下游模型中做拼接融合。

3. physicochemical_labels.npy
     与 X 行对齐的标签数组 y（取自 label 列）。

4. physicochemical_feature_names.json
     与 X 的每一列一一对应的特征名称列表，便于后续按名称索引/解释。

5. physicochemical_scaler.pkl
     拟合好的 StandardScaler（针对连续数值特征），可直接
     `scaler.transform(new_df[continuous_cols])` 应用到新数据。

6. physicochemical_onehot_encoder.pkl
     拟合好的 OneHotEncoder（针对化学分组类别特征），用法同上。

7. physicochemical_meta.json
     记录本次特征提取所用的列名分组（连续/类别/二值/BLOSUM62/meiler），
     便于日后复现或调试。

----------------------------------------------------------------------
四、用法
----------------------------------------------------------------------
    python physicochemical_features.py \
        --input training_physicochemical_v2.csv \
        --outdir ./physicochemical_features_output
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ======================================================================
# 第一部分：BLOSUM62 完整矩阵（与 physicochemical.py / feature_engineering.py
# 中使用的矩阵一致），并按 ProSiteHunter dataProcessingUtils_new.py 中
# `blosummap = ... / 10.0` 的做法，提供"整行向量、除以10"的取值函数
# ======================================================================
_BLOSUM62_ORDER = list("ARNDCQEGHILKMFPSTWYVBZX*")  # 24 个符号，顺序与
                                                      # ProSiteHunter data/blosum62.txt 表头一致
_BLOSUM62_RAW = [
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0,-2,-1, 0,-4],
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3,-1, 0,-1,-4],
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3, 3, 0,-1,-4],
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3, 4, 1,-1,-4],
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1,-3,-3,-2,-4],
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2, 0, 3,-1,-4],
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2, 1, 4,-1,-4],
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3,-1,-2,-1,-4],
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3, 0, 0,-1,-4],
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3,-3,-3,-1,-4],
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1,-4,-3,-1,-4],
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2, 0, 1,-1,-4],
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1,-3,-1,-1,-4],
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1,-3,-3,-1,-4],
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2,-2,-1,-2,-4],
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2, 0, 0, 0,-4],
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0,-1,-1, 0,-4],
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3,-4,-3,-2,-4],
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1,-3,-2,-1,-4],
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4,-3,-2,-1,-4],
    [-2,-1, 3, 4,-3, 0, 1,-1, 0,-3,-4, 0,-3,-3,-2, 0,-1,-4,-3,-3, 4, 1,-1,-4],
    [-1, 0, 0, 1,-3, 3, 4,-2, 0,-3,-3, 1,-1,-3,-1, 0,-1,-3,-2,-2, 1, 4,-1,-4],
    [ 0,-1,-1,-1,-2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-2, 0, 0,-2,-1,-1,-1,-1,-1,-4],
    [-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4, 1],
]
_BLOSUM62_INDEX = {aa: i for i, aa in enumerate(_BLOSUM62_ORDER)}

# 与 ProSiteHunter dataProcessingUtils_new.py 中
# `blosummap = dict([(l[0], np.array(...)/10.0) for l in blosum])`
# 完全一致的缩放常数
_BLOSUM_SCALE = 10.0


def blosum62_row_vector(aa: str) -> np.ndarray:
    """
    返回某个氨基酸在 BLOSUM62 矩阵中的完整行向量（24维），并按
    ProSiteHunter 的做法整体除以 10。未知符号按 'X' 处理。
    """
    idx = _BLOSUM62_INDEX.get(str(aa).strip().upper(), _BLOSUM62_INDEX["X"])
    row = np.array(_BLOSUM62_RAW[idx], dtype=float)
    return row / _BLOSUM_SCALE


# ======================================================================
# 第二部分：Meiler 理化性质的 ProSiteHunter 式缩放（除以 5）
#   与 physicochemical.py 中 --scale_by_5 选项对应，
#   此处对 v2 数据集中已经存在的 WT_ / MUT_ 原始理化性质列直接除以 5，
#   生成额外的 "meiler_scaled" 特征通道。
# ======================================================================
_MEILER_PROPERTY_NAMES = [
    "steric_parameter",
    "polarizability",
    "volume",
    "hydrophobicity",
    "isoelectric_pt",
    "epitope",
    "epitope_noep",
]
_MEILER_SCALE = 5.0


def build_blosum_and_meiler_blocks(df: pd.DataFrame):
    """
    构造两个 ProSiteHunter 风格的特征块：
      1) BLOSUM62 行向量块：WT(24) + MUT(24) + DELTA(24) = 72 维
      2) Meiler 缩放特征块：WT_meiler_scaled(7) + MUT_meiler_scaled(7) = 14 维
    返回 (blosum_df, meiler_scaled_df)，二者行索引均与 df 对齐。
    """
    n = len(df)

    # ---- 1) BLOSUM62 行向量 ----
    wt_blosum = np.zeros((n, 24))
    mut_blosum = np.zeros((n, 24))
    for i, (aa_o, aa_t) in enumerate(zip(df["AA_orig"], df["AA_targ"])):
        wt_blosum[i] = blosum62_row_vector(aa_o)
        mut_blosum[i] = blosum62_row_vector(aa_t)
    delta_blosum = mut_blosum - wt_blosum

    blosum_cols = {}
    for j, sym in enumerate(_BLOSUM62_ORDER):
        blosum_cols[f"BLOSUM62_WT_{sym}"] = wt_blosum[:, j]
        blosum_cols[f"BLOSUM62_MUT_{sym}"] = mut_blosum[:, j]
        blosum_cols[f"BLOSUM62_DELTA_{sym}"] = delta_blosum[:, j]
    blosum_df = pd.DataFrame(blosum_cols, index=df.index)

    # ---- 2) Meiler 缩放特征（复用 v2 数据集中已有的 WT_/MUT_ 原始理化性质列）----
    meiler_scaled_cols = {}
    for prop in _MEILER_PROPERTY_NAMES:
        wt_col, mut_col = f"WT_{prop}", f"MUT_{prop}"
        if wt_col in df.columns and mut_col in df.columns:
            meiler_scaled_cols[f"WT_meiler_scaled_{prop}"] = df[wt_col] / _MEILER_SCALE
            meiler_scaled_cols[f"MUT_meiler_scaled_{prop}"] = df[mut_col] / _MEILER_SCALE
    meiler_scaled_df = pd.DataFrame(meiler_scaled_cols, index=df.index)

    return blosum_df, meiler_scaled_df


# ======================================================================
# 第三部分：整合已有 v2 字段 + 新增特征块，做标准化 / One-Hot 编码，
# 输出最终可用于模型特征融合的数值特征矩阵
# ======================================================================

# v2 数据集中原有的、需要参与标准化的连续数值列
_V2_CONTINUOUS_COLS = (
    [f"WT_{p}" for p in _MEILER_PROPERTY_NAMES]
    + [f"MUT_{p}" for p in _MEILER_PROPERTY_NAMES]
    + [f"DELTA_{p}" for p in _MEILER_PROPERTY_NAMES]
    + [f"ABS_DELTA_{p}" for p in _MEILER_PROPERTY_NAMES]
    + ["BLOSUM62_score", "PHYSCHEM_EUCLIDEAN_DIST"]
    + ["relative_position", "terminal_distance"]
    + [f"WINDOW_mean_{p}" for p in
       ["steric_parameter", "polarizability", "volume", "hydrophobicity", "isoelectric_pt"]]
)

# v2 数据集中已是二值(0/1)的标志列，无需标准化/编码，直接原样保留
_V2_BINARY_COLS = [
    "WT_is_aromatic", "MUT_is_aromatic", "aromaticity_changed",
    "charge_group_changed", "polarity_group_changed", "size_group_changed",
]

# v2 数据集中的化学分组类别列，需要 One-Hot 编码
_V2_CATEGORICAL_COLS = [
    "WT_charge_group", "MUT_charge_group",
    "WT_polarity_group", "MUT_polarity_group",
    "WT_size_group", "MUT_size_group",
]

# 追溯/标识列：不参与特征矩阵计算，但保留在最终可读 CSV 中
_ID_COLS = ["uniprot", "uni_canonical", "position", "AA_orig", "AA_targ", "label"]


def extract_features(df: pd.DataFrame):
    """
    对 training_physicochemical_v2.csv 读入的 df，执行完整的特征提取流程：
      1. 校验并抽取连续数值列 / 二值列 / 类别列
      2. 构造 ProSiteHunter 风格的 BLOSUM62 行向量块 与 Meiler 缩放块
      3. 对全部连续数值特征做 StandardScaler 标准化
      4. 对化学分组类别特征做 OneHotEncoder 编码
      5. 拼接得到最终数值特征矩阵 X，以及对应的特征名列表、标签 y

    返回一个字典，包含：
      X (np.ndarray), y (np.ndarray), feature_names (list[str]),
      readable_df (pd.DataFrame, 含 ID 列的可读版本),
      scaler (StandardScaler), onehot_encoder (OneHotEncoder)
    """
    missing = [c for c in _V2_CONTINUOUS_COLS + _V2_BINARY_COLS
               + _V2_CATEGORICAL_COLS + _ID_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"输入数据缺少必需字段：{missing}\n"
            f"请确认输入文件是 physicochemical.py + feature_engineering.py "
            f"生成的 training_physicochemical_v2.csv。"
        )

    # ---- 2. 新增 ProSiteHunter 风格特征块 ----
    print("正在构造 BLOSUM62 行向量特征块（参考 predict.py 中 "
          "`_prop[0:24,i]=blosummap[aanamemap[aa]]`）...")
    blosum_df, meiler_scaled_df = build_blosum_and_meiler_blocks(df)

    # ---- 3. 连续特征标准化 ----
    print("正在对连续数值特征做 Z-score 标准化 (StandardScaler)...")
    continuous_all_cols = (
        _V2_CONTINUOUS_COLS + list(blosum_df.columns) + list(meiler_scaled_df.columns)
    )
    continuous_matrix_raw = pd.concat(
        [df[_V2_CONTINUOUS_COLS], blosum_df, meiler_scaled_df], axis=1
    )
    scaler = StandardScaler()
    continuous_matrix_scaled = scaler.fit_transform(continuous_matrix_raw.values)
    continuous_scaled_df = pd.DataFrame(
        continuous_matrix_scaled,
        columns=[f"{c}__zscore" for c in continuous_all_cols],
        index=df.index,
    )

    # ---- 4. 类别特征 One-Hot 编码 ----
    print("正在对化学分组类别特征做 One-Hot 编码 (OneHotEncoder)...")
    onehot_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    categorical_matrix = onehot_encoder.fit_transform(df[_V2_CATEGORICAL_COLS])
    categorical_feature_names = onehot_encoder.get_feature_names_out(_V2_CATEGORICAL_COLS)
    categorical_df = pd.DataFrame(
        categorical_matrix, columns=categorical_feature_names, index=df.index
    )

    # ---- 5. 二值标志列（原样保留）----
    binary_df = df[_V2_BINARY_COLS].astype(float)

    # ---- 拼接最终数值特征矩阵 ----
    feature_df = pd.concat(
        [continuous_scaled_df, categorical_df, binary_df], axis=1
    )
    feature_names = list(feature_df.columns)
    X = feature_df.values.astype(float)
    y = df["label"].values

    # ---- 可读版本（含 ID 列，供人工查看/追溯）----
    readable_df = pd.concat([df[_ID_COLS], feature_df], axis=1)

    return {
        "X": X,
        "y": y,
        "feature_names": feature_names,
        "readable_df": readable_df,
        "scaler": scaler,
        "onehot_encoder": onehot_encoder,
        "continuous_cols": continuous_all_cols,
        "categorical_cols": _V2_CATEGORICAL_COLS,
        "binary_cols": _V2_BINARY_COLS,
    }


def main():
    parser = argparse.ArgumentParser(
        description="参考 ProSiteHunter 的特征提取方法(BLOSUM62行向量、"
        "meiler缩放)，将 training_physicochemical_v2.csv 转换为可直接用于"
        "模型特征融合的标准化数值特征矩阵，并保存配套的预处理对象。"
    )
    parser.add_argument(
        "--input", type=str, default="training_physicochemical_v2.csv",
        help="输入文件（feature_engineering.py 的输出）",
    )
    parser.add_argument(
        "--outdir", type=str, default="./physicochemical_features_output",
        help="输出目录",
    )
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print(f"正在读取输入文件：{args.input}")
    df = pd.read_csv(args.input)
    print(f"共读取 {len(df)} 条记录")

    result = extract_features(df)
    X, y = result["X"], result["y"]
    print(f"最终特征矩阵维度：X.shape = {X.shape}, y.shape = {y.shape}")

    # ---- 保存 1：人类可读 CSV ----
    csv_path = os.path.join(args.outdir, "training_physicochemical_features.csv")
    result["readable_df"].to_csv(csv_path, index=False)
    print(f"[已保存] 人类可读特征表 -> {csv_path}")

    # ---- 保存 2：纯数值特征矩阵 (.npy) ----
    x_path = os.path.join(args.outdir, "physicochemical_feature_matrix.npy")
    np.save(x_path, X)
    print(f"[已保存] 数值特征矩阵 X -> {x_path}")

    # ---- 保存 3：标签数组 (.npy) ----
    y_path = os.path.join(args.outdir, "physicochemical_labels.npy")
    np.save(y_path, y)
    print(f"[已保存] 标签数组 y -> {y_path}")

    # ---- 保存 4：特征名列表 (.json) ----
    names_path = os.path.join(args.outdir, "physicochemical_feature_names.json")
    with open(names_path, "w", encoding="utf-8") as f:
        json.dump(result["feature_names"], f, ensure_ascii=False, indent=2)
    print(f"[已保存] 特征名列表 -> {names_path}")

    # ---- 保存 5：StandardScaler (.pkl) ----
    scaler_path = os.path.join(args.outdir, "physicochemical_scaler.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump(result["scaler"], f)
    print(f"[已保存] StandardScaler -> {scaler_path}")

    # ---- 保存 6：OneHotEncoder (.pkl) ----
    encoder_path = os.path.join(args.outdir, "physicochemical_onehot_encoder.pkl")
    with open(encoder_path, "wb") as f:
        pickle.dump(result["onehot_encoder"], f)
    print(f"[已保存] OneHotEncoder -> {encoder_path}")

    # ---- 保存 7：元信息 (.json)，记录本次特征提取所用的列名分组 ----
    meta_path = os.path.join(args.outdir, "physicochemical_meta.json")
    meta = {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "continuous_cols_before_scaling": result["continuous_cols"],
        "categorical_cols_before_onehot": result["categorical_cols"],
        "binary_cols": result["binary_cols"],
        "blosum62_scale": _BLOSUM_SCALE,
        "meiler_scale": _MEILER_SCALE,
        "note": "特征提取方法参考 ProSiteHunter predict.py 中 _prop 张量的构造"
                "方式：BLOSUM62 整行向量(/10)、理化性质缩放(/5)、以及"
                "Z-score标准化与One-Hot编码等下游模型融合前的标准预处理。",
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[已保存] 元信息 -> {meta_path}")

    print("\n全部完成。该目录下的 physicochemical_feature_matrix.npy 与 "
          "physicochemical_labels.npy 可直接读入，与其他模型的特征/嵌入"
          "做 np.concatenate 拼接，用于后续的特征融合建模。")


if __name__ == "__main__":
    main()
