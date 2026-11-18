#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
feature_engineering.py
======================================================================
在 physicochemical.py 生成的 training_physicochemical.csv 基础上，
借鉴 ProSiteHunter 中"多源特征融合"的思路，进一步构造面向突变效应分析
的综合特征集 training_features.csv。

----------------------------------------------------------------------
一、为什么要在理化性质之外再做一层特征工程（借鉴 ProSiteHunter 的启示）
----------------------------------------------------------------------
ProSiteHunter 在其"统计学特征"分支中，并不是只用理化性质单一来源，而是
将理化性质、BLOSUM62 替换矩阵、氨基酸倾向性三类特征叠加使用，并在此
基础上进一步与进化特征（蛋白语言模型）、几何特征（RSA / 二级结构 /
位置编码）融合，再交给 BiLSTM + 多尺度 CNN 网络学习。这一设计带来两点
可直接借鉴到"突变效应分析"任务上的启发：

  (1) 理化性质是"点特征"（描述单个氨基酸的物理化学属性），但突变是一个
      "替换事件"（A -> B），因此除了理化性质的差值之外，还应当引入直接
      刻画"替换本身"的特征——BLOSUM62 替换矩阵正是为此设计的，它给出了
      基于大量同源序列比对统计得到的、A 被 B 替换在进化上的可接受程度，
      是与理化性质互补而非重复的信息来源。

  (2) ProSiteHunter 在构造残基级输入张量时加入了归一化的"位置编码"
      （predict.py 第228行：`_prop[24, i] = min(i, len(aas)-i)/len(aas)*2`，
      即该残基到蛋白质两端中较近一端的归一化距离）。这提示我们，突变
      位点在蛋白质序列中的相对位置（是否靠近末端、是否位于蛋白核心区域）
      本身就是与理化性质正交的一类背景信息，值得单独建模。

因此，本脚本在 physicochemical.py 已生成的 28 个理化性质增强字段基础上，
补充构造以下三组新特征：

  A. BLOSUM62_score
        直接借用 ProSiteHunter data/blosum62.txt 中的 BLOSUM62 矩阵，
        查询 (AA_orig, AA_targ) 对应的替换得分。得分越低（越负），代表
        该替换在进化上越不容易被接受，往往对应更"激进"的突变。

  B. PHYSCHEM_EUCLIDEAN_DIST
        将 5 个通用理化性质（steric_parameter, polarizability, volume,
        hydrophobicity, isoelectric_pt；不含仅用于抗体-抗原任务的
        epitope / epitope_noep）的 DELTA 值合并为一个欧氏距离标量，
        整体刻画该突变引起的理化环境扰动幅度，便于作为单一特征输入
        树模型或用于样本排序/筛选。

  C. 化学类别突变标志（借鉴经典的"保守替换 / 激进替换"划分）
        按照通用的氨基酸分类体系，把 20 种氨基酸划分为：
            电荷类别    charge_group   ∈ {positive, negative, neutral}
            极性类别    polarity_group ∈ {polar, nonpolar}
            芳香性      is_aromatic    ∈ {0, 1}
            体积等级    size_group     ∈ {small, medium, large}
        对每条突变记录分别给出 WT / MUT 两侧的分组标签，并给出对应的
        `*_changed` 二值标志（1 表示该突变跨越了类别边界，通常认为是
        "激进替换"；0 表示未跨越类别边界，通常认为是"保守替换"）。

  D. 位置上下文特征（借鉴 ProSiteHunter 的位置编码设计）
        relative_position   = position / len(WT_sequence)
                               突变位点在序列中的相对位置（0~1）
        terminal_distance   = min(position-1, L-position) / L * 2
                               突变位点到最近一端（N端或C端）的归一化
                               距离，与 ProSiteHunter predict.py 中
                               `_prop[24,i]` 的定义完全一致

  E. 局部序列窗口理化背景（借鉴 ProSiteHunter 用 BiLSTM/CNN 建模
     "局部上下文"而非孤立单残基的设计思路）
        以突变位点为中心，取 WT_sequence 中 ±WINDOW 个残基（默认
        WINDOW=5，不含突变位点本身）组成局部窗口，计算窗口内各理化性质
        的平均值 WINDOW_mean_<property>，代表突变发生的"局部化学背景"。
        若窗口平均疏水性很高、而 DELTA_hydrophobicity 又很大，往往意味着
        突变把一个疏水核心中的疏水残基替换成了亲水残基，破坏程度可能
        更大——这正是"孤立看理化性质差值"无法刻画、但 ProSiteHunter 式
        的序列上下文建模能够捕捉到的信息。

----------------------------------------------------------------------
二、输入 / 输出
----------------------------------------------------------------------
输入： training_physicochemical.csv（由 physicochemical.py 生成）
输出： training_features.csv
     = training_physicochemical.csv 全部字段
     + BLOSUM62_score (1)
     + PHYSCHEM_EUCLIDEAN_DIST (1)
     + WT_charge_group / MUT_charge_group / charge_group_changed (3)
     + WT_polarity_group / MUT_polarity_group / polarity_group_changed (3)
     + WT_is_aromatic / MUT_is_aromatic / aromaticity_changed (3)
     + WT_size_group / MUT_size_group / size_group_changed (3)
     + relative_position / terminal_distance (2)
     + WINDOW_mean_<5个核心理化性质> (5)
     共新增 20 个字段。

----------------------------------------------------------------------
三、用法
----------------------------------------------------------------------
    python feature_engineering.py \
        --input training_physicochemical.csv \
        --output training_features.csv \
        [--window 5]
"""

import argparse
import sys

import numpy as np
import pandas as pd


# ======================================================================
# A. BLOSUM62 替换矩阵
#    数值照抄 ProSiteHunter-main/data/blosum62.txt
# ======================================================================
_BLOSUM62_ORDER = list("ARNDCQEGHILKMFPSTWYVBZX*")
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


def blosum62_score(aa1: str, aa2: str) -> float:
    """查询 BLOSUM62 矩阵中 (aa1, aa2) 的替换得分；未知字符按 'X' 处理。"""
    i = _BLOSUM62_INDEX.get(str(aa1).strip().upper(), _BLOSUM62_INDEX["X"])
    j = _BLOSUM62_INDEX.get(str(aa2).strip().upper(), _BLOSUM62_INDEX["X"])
    return float(_BLOSUM62_RAW[i][j])


# ======================================================================
# C. 氨基酸化学分组表（用于"保守替换 / 激进替换"判定）
#    分组标准为生物化学教材通用划分，与 ProSiteHunter 无直接关联，
#    在此作为对理化性质数值特征的补充类别特征。
# ======================================================================
CHARGE_GROUP = {
    **{aa: "positive" for aa in "RKH"},
    **{aa: "negative" for aa in "DE"},
    **{aa: "neutral" for aa in "ACFGILMNPQSTVWY"},
}
POLARITY_GROUP = {
    **{aa: "polar" for aa in "RKHDENQSTCY"},
    **{aa: "nonpolar" for aa in "AGILMFPWV"},
}
AROMATIC_SET = set("FWYH")  # 组氨酸咪唑环常也计入弱芳香性，视具体标准可调整
SIZE_GROUP = {
    **{aa: "small" for aa in "GASCT"},
    **{aa: "medium" for aa in "PNDQEHVKM"},
    **{aa: "large" for aa in "ILFWYR"},
}

# 5 个通用理化性质（不含 epitope / epitope_noep，避免其抗体-抗原任务
# 特异性经验值干扰"通用"突变扰动强度的度量）
_CORE_PROPERTIES = [
    "steric_parameter",
    "polarizability",
    "volume",
    "hydrophobicity",
    "isoelectric_pt",
]


def add_blosum_and_distance_features(df: pd.DataFrame) -> pd.DataFrame:
    """新增 A. BLOSUM62_score 与 B. PHYSCHEM_EUCLIDEAN_DIST 两个字段。"""
    df = df.copy()
    df["BLOSUM62_score"] = [
        blosum62_score(o, t) for o, t in zip(df["AA_orig"], df["AA_targ"])
    ]
    delta_cols = [f"DELTA_{p}" for p in _CORE_PROPERTIES]
    missing = [c for c in delta_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"缺少计算综合理化距离所需的字段：{missing}，"
            f"请确认输入文件是 physicochemical.py 的输出。"
        )
    df["PHYSCHEM_EUCLIDEAN_DIST"] = np.sqrt(
        (df[delta_cols].values ** 2).sum(axis=1)
    )
    return df


def add_chemical_group_features(df: pd.DataFrame) -> pd.DataFrame:
    """新增 C. 电荷 / 极性 / 芳香性 / 体积 四组类别特征及其变化标志。"""
    df = df.copy()

    def _map(series, table, default="unknown"):
        return series.astype(str).str.upper().map(table).fillna(default)

    df["WT_charge_group"] = _map(df["AA_orig"], CHARGE_GROUP)
    df["MUT_charge_group"] = _map(df["AA_targ"], CHARGE_GROUP)
    df["charge_group_changed"] = (
        df["WT_charge_group"] != df["MUT_charge_group"]
    ).astype(int)

    df["WT_polarity_group"] = _map(df["AA_orig"], POLARITY_GROUP)
    df["MUT_polarity_group"] = _map(df["AA_targ"], POLARITY_GROUP)
    df["polarity_group_changed"] = (
        df["WT_polarity_group"] != df["MUT_polarity_group"]
    ).astype(int)

    df["WT_is_aromatic"] = (
        df["AA_orig"].astype(str).str.upper().isin(AROMATIC_SET)
    ).astype(int)
    df["MUT_is_aromatic"] = (
        df["AA_targ"].astype(str).str.upper().isin(AROMATIC_SET)
    ).astype(int)
    df["aromaticity_changed"] = (
        df["WT_is_aromatic"] != df["MUT_is_aromatic"]
    ).astype(int)

    df["WT_size_group"] = _map(df["AA_orig"], SIZE_GROUP)
    df["MUT_size_group"] = _map(df["AA_targ"], SIZE_GROUP)
    df["size_group_changed"] = (
        df["WT_size_group"] != df["MUT_size_group"]
    ).astype(int)

    return df


def add_position_context_features(df: pd.DataFrame) -> pd.DataFrame:
    """新增 D. relative_position 与 terminal_distance 两个位置上下文字段。"""
    df = df.copy()
    seq_len = df["WT_sequence"].astype(str).str.len()
    pos = df["position"].astype(float)

    df["relative_position"] = pos / seq_len

    # 与 ProSiteHunter predict.py 第228行
    # `_prop[24, i] = min(i, len(aas)-i)/len(aas)*2` 定义一致
    # （position 为 1-based，故换算为 0-based 索引 i = position-1）
    i0 = pos - 1
    df["terminal_distance"] = (
        np.minimum(i0, seq_len - i0) / seq_len * 2.0
    )
    return df


def add_local_window_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """
    新增 E. 局部序列窗口理化背景特征。

    对每条记录，以 position 为中心，从 WT_sequence 中取左右各 `window`
    个残基（不含突变位点本身），计算窗口内 5 个核心理化性质的平均值，
    代表该突变发生位置的"局部化学背景"。若窗口越过序列边界，则只统计
    序列范围内实际存在的残基。
    """
    df = df.copy()
    n = len(df)
    n_prop = len(_CORE_PROPERTIES)
    window_means = np.full((n, n_prop), np.nan, dtype=float)

    # 复用 physicochemical.py 中的查询表；此处按需从其模块导入，
    # 若无法导入（例如独立运行本脚本），退化为在本文件内重新定义一份
    # 精简版查询表，数值与 physicochemical.py 保持完全一致。
    try:
        from physicochemical import get_physchem_vector, PROPERTY_NAMES

        prop_index = [PROPERTY_NAMES.index(p) for p in _CORE_PROPERTIES]

        def _get_core_vec(aa):
            full_vec = get_physchem_vector(aa)
            return full_vec[prop_index]

    except ImportError:
        print(
            "[提示] 未找到 physicochemical.py，使用内置精简理化性质表计算"
            "局部窗口特征。",
            file=sys.stderr,
        )
        _FALLBACK_TABLE = {
            "A": (1.28, 0.05, 1.00, -0.5, 6.11), "G": (0.00, 0.00, 0.00, 0.0, 6.07),
            "V": (3.67, 0.14, 3.00, -1.5, 6.02), "L": (2.59, 0.19, 4.00, -1.8, 6.04),
            "I": (4.19, 0.19, 4.00, -1.8, 6.04), "F": (2.94, 0.29, 5.89, -2.5, 5.67),
            "Y": (2.94, 0.30, 6.47, -2.3, 5.66), "W": (3.21, 0.41, 8.08, -3.4, 5.94),
            "T": (3.03, 0.11, 2.60, -0.4, 5.60), "S": (1.31, 0.06, 1.60, 0.3, 5.70),
            "R": (2.34, 0.29, 6.13, 3.0, 10.74), "K": (1.89, 0.22, 4.77, 3.0, 9.99),
            "H": (2.99, 0.23, 4.66, -0.5, 7.69), "D": (1.60, 0.11, 2.78, 3.0, 2.95),
            "E": (1.56, 0.15, 3.78, 3.0, 3.09), "N": (1.60, 0.13, 2.95, 0.2, 6.52),
            "Q": (1.56, 0.18, 3.95, 0.2, 5.65), "M": (2.35, 0.22, 4.43, -1.3, 5.71),
            "P": (2.67, 0.00, 2.72, 0.0, 6.80), "C": (1.77, 0.13, 2.43, -1.0, 6.35),
            "X": (0.00, 0.00, 0.00, 0.0, 0.00),
        }

        def _get_core_vec(aa):
            return np.array(
                _FALLBACK_TABLE.get(str(aa).strip().upper(), _FALLBACK_TABLE["X"]),
                dtype=float,
            )

    for row_i in range(n):
        seq = df["WT_sequence"].iat[row_i]
        pos = int(df["position"].iat[row_i])  # 1-based
        idx0 = pos - 1  # 0-based 突变位点索引

        left = max(0, idx0 - window)
        right = min(len(seq), idx0 + window + 1)
        window_residues = seq[left:idx0] + seq[idx0 + 1 : right]  # 排除突变位点本身

        if len(window_residues) == 0:
            continue

        vecs = np.array([_get_core_vec(aa) for aa in window_residues])
        window_means[row_i] = vecs.mean(axis=0)

    for j, prop in enumerate(_CORE_PROPERTIES):
        df[f"WINDOW_mean_{prop}"] = window_means[:, j]

    return df


def main():
    parser = argparse.ArgumentParser(
        description="在 physicochemical.py 生成的理化性质增强数据集基础上，"
        "借鉴 ProSiteHunter 的 BLOSUM62 与位置编码思路，构造面向突变分析的"
        "综合特征集。"
    )
    parser.add_argument(
        "--input", type=str, default="training_physicochemical.csv",
        help="输入文件（physicochemical.py 的输出）",
    )
    parser.add_argument(
        "--output", type=str, default="training_features.csv",
        help="输出文件路径",
    )
    parser.add_argument(
        "--window", type=int, default=5,
        help="局部序列窗口大小（单侧残基数，默认5，即左右各取5个残基）",
    )
    args = parser.parse_args()

    print(f"正在读取输入文件：{args.input}")
    df = pd.read_csv(args.input)
    print(f"共读取 {len(df)} 条记录")

    print("[A/B] 正在计算 BLOSUM62 替换得分 与 理化性质综合欧氏距离 ...")
    df = add_blosum_and_distance_features(df)

    print("[C] 正在计算 电荷/极性/芳香性/体积 分组及突变前后类别变化标志 ...")
    df = add_chemical_group_features(df)

    print("[D] 正在计算 相对位置 与 末端归一化距离 ...")
    df = add_position_context_features(df)

    print(f"[E] 正在计算 局部序列窗口(±{args.window}残基)理化背景均值 ...")
    df = add_local_window_features(df, window=args.window)

    print(f"正在写出综合特征数据集：{args.output}")
    df.to_csv(args.output, index=False)
    print("完成。")


if __name__ == "__main__":
    main()
