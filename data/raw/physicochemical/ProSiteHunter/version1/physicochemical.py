#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
physicochemical.py
======================================================================
基于 ProSiteHunter (Hou et al., 2025, bioRxiv, doi:10.1101/2025.10.22.683834)
官方代码仓库中的氨基酸理化性质查询表，为"单点突变数据集"生成理化性质
增强特征：突变前(WT)理化性质、突变后(MUT)理化性质、以及二者的差值(DELTA)。

----------------------------------------------------------------------
一、方法学来源（学习自 ProSiteHunter 源码）
----------------------------------------------------------------------
ProSiteHunter 是浙江工业大学 iobio-zjut 实验室提出的蛋白质结合位点预测
统一框架。其官方仓库地址为：
    https://github.com/iobio-zjut/ProSiteHunter

在其特征构建流程中，ProSiteHunter 使用三类"统计学特征"来刻画残基级别
属性（论文 Methods 部分 "Sequence feature" 小节）：
    (1) BLOSUM62 矩阵特征
    (2) 理化性质特征 (physicochemical properties)   <── 本脚本复现的部分
    (3) 氨基酸倾向性特征 (amino acid propensity)

其中"理化性质特征"在源码中的具体实现路径为：
    ProSiteHunter-main/data/labeled_features_meiler2001new.csv
        —— 20 种标准氨基酸(以 UNK 表示未知残基)的理化性质原始查询表，
           每个残基包含 7 个数值型描述符：
               steric_parameter   立体参数 / 侧链空间位阻 (Charton, 1981)
               polarizability     极化率   (Charton & Charton, 1982)
               volume             范德华体积
               hydrophobicity     疏水性
               isoelectric_pt     等电点 (pI)
               epitope            表位倾向性得分（抗体-抗原任务用经验倾向值）
               epitope_noep       非表位倾向性得分（与 epitope 相对的背景值）

    ProSiteHunter-main/dataProcessingUtils_new.py (第 46~51 行)
        —— 将上表读入为字典 `meiler_features`，key 为三字母残基名，
           value 为上述 7 个数值组成的向量。

    ProSiteHunter-main/predict.py (第 229 行)
        —— 在构建残基级输入张量时调用：
               `_prop[25:32, i] = meiler_features[aa] / 5`
           即 ProSiteHunter 在把该 7 维理化性质向量送入网络前，统一
           除以 5 做尺度缩放，作为张量中第 25~31 通道（共 7 个通道）。

本脚本忠实复刻了上述 20 种氨基酸 × 7 个理化性质的数值表（与
labeled_features_meiler2001new.csv 逐值一致，未做任何改动），并保留
了 ProSiteHunter "除以 5" 的缩放约定作为可选项（--scale_by_5），以便
需要严格复现 ProSiteHunter 输入尺度的下游实验直接调用。

----------------------------------------------------------------------
二、面向突变数据集的扩展设计（本脚本的增量工作）
----------------------------------------------------------------------
ProSiteHunter 面向的是"整条序列 -> 逐残基结合位点预测"任务，其理化性质
特征是对序列中每一个残基分别取值。而本项目的 Balanced_training_set.csv
是一个"单点突变数据集"：每一条样本描述的是野生型蛋白在某个位置上发生了
一次氨基酸替换（AA_orig -> AA_targ），因此单纯"查表取一个残基的理化性质"
并不能刻画"突变"这个事件本身——真正决定突变是否会扰动蛋白结构/功能/
结合界面的，往往是理化性质在突变前后的"变化量"，而不是绝对值本身。

因此，我们在 ProSiteHunter 原始 7 维理化性质表的基础上，针对每一条突变
记录构造以下四组、共 28 个增强字段：

    WT_<property>         突变前（wild type，取自 AA_orig）氨基酸的理化性质
    MUT_<property>        突变后（mutant，取自 AA_targ）氨基酸的理化性质
    DELTA_<property>      = MUT_<property> - WT_<property>
                           突变引起的理化性质"净变化量"（保留方向信息，
                           例如疏水性由正变负 / 由负变正在符号上不同）
    ABS_DELTA_<property>  = |DELTA_<property>|
                           突变引起的理化性质"变化幅度"（不关心方向，
                           适合对方向不敏感的模型，如随机森林、GBDT，
                           也便于做特征重要性分析时与 DELTA 版本对照）

其中 <property> ∈ {steric_parameter, polarizability, volume,
hydrophobicity, isoelectric_pt, epitope, epitope_noep}，与 ProSiteHunter
原始 7 个理化性质完全一致，因此本脚本新增字段总数 = 7 × 4 = 28 个。

这种"前 / 后 / 差值"的特征构造范式，是蛋白质突变效应预测（如 ΔΔG 预测、
致病性预测、稳定性预测等）文献中被广泛采用的做法，既保留了 ProSiteHunter
原始理化性质定义的可解释性，也补充了刻画"突变扰动强度"所必需的差分信息。

----------------------------------------------------------------------
三、输入 / 输出
----------------------------------------------------------------------
输入： Balanced_training_set.csv，需包含以下字段（与用户提供文件一致）：
    uniprot, WT_sequence, mut_sequence, AA_orig, position,
    AA_targ, label, uni_canonical

输出： training_physicochemical.csv
    = 原始 8 列 + 28 个理化性质增强列

----------------------------------------------------------------------
四、用法
----------------------------------------------------------------------
    python physicochemical.py \
        --input Balanced_training_set.csv \
        --output training_physicochemical.csv \
        [--scale_by_5]

    --scale_by_5 : 可选参数。若开启，则 WT / MUT / DELTA / ABS_DELTA
                   四组数值均按 ProSiteHunter predict.py 中的做法整体
                   除以 5，与其网络输入尺度保持严格一致；默认不开启，
                   即输出与 ProSiteHunter 原始查询表完全一致的原始数值，
                   便于直接阅读和后续自定义归一化。
"""

import argparse
import sys

import numpy as np
import pandas as pd


# ======================================================================
# 第一步：复刻 ProSiteHunter 的理化性质查询表
#         （来源：ProSiteHunter-main/data/labeled_features_meiler2001new.csv）
# ======================================================================

# 三字母 -> 一字母 氨基酸代码映射。
# 与 ProSiteHunter dataProcessingUtils_new.py 中的
# `residues` / `oneletter` / `aanamemap` 三个列表完全一致。
_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "UNK": "X",
}

# 7 个理化性质的名称与顺序，与 labeled_features_meiler2001new.csv 表头一致
PROPERTY_NAMES = [
    "steric_parameter",
    "polarizability",
    "volume",
    "hydrophobicity",
    "isoelectric_pt",
    "epitope",
    "epitope_noep",
]

# ProSiteHunter 原始理化性质表，逐值照抄
# labeled_features_meiler2001new.csv（未做任何数值修改）。
# 每个残基对应一个 7 维元组，顺序与 PROPERTY_NAMES 一致。
_MEILER_TABLE_3LETTER = {
    "ALA": (1.28, 0.05, 1.00, -0.5, 6.11, 0.95300, 0.755),
    "GLY": (0.00, 0.00, 0.00,  0.0, 6.07, 1.39390, 1.068),
    "VAL": (3.67, 0.14, 3.00, -1.5, 6.02, 0.93852, 0.636),
    "LEU": (2.59, 0.19, 4.00, -1.8, 6.04, 1.27140, 0.693),
    "ILE": (4.19, 0.19, 4.00, -1.8, 6.04, 0.88667, 0.706),
    "PHE": (2.94, 0.29, 5.89, -2.5, 5.67, 0.75760, 0.852),
    "TYR": (2.94, 0.30, 6.47, -2.3, 5.66, 0.97610, 1.264),
    "TRP": (3.21, 0.41, 8.08, -3.4, 5.94, 0.31330, 1.009),
    "THR": (3.03, 0.11, 2.60, -0.4, 5.60, 1.35440, 0.986),
    "SER": (1.31, 0.06, 1.60,  0.3, 5.70, 1.34300, 0.961),
    "ARG": (2.34, 0.29, 6.13,  3.0, 10.74, 1.26723, 1.549),
    "LYS": (1.89, 0.22, 4.77,  3.0, 9.99, 1.34710, 1.294),
    "HIS": (2.99, 0.23, 4.66, -0.5, 7.69, 0.48270, 1.249),
    "ASP": (1.60, 0.11, 2.78,  3.0, 2.95, 1.26870, 1.381),
    "GLU": (1.56, 0.15, 3.78,  3.0, 3.09, 1.37240, 1.383),
    "ASN": (1.60, 0.13, 2.95,  0.2, 6.52, 1.43619, 1.220),
    "GLN": (1.56, 0.18, 3.95,  0.2, 5.65, 0.96847, 1.220),
    "MET": (2.35, 0.22, 4.43, -1.3, 5.71, 0.29683, 0.851),
    "PRO": (2.67, 0.00, 2.72,  0.0, 6.80, 1.01801, 1.074),
    "CYS": (1.77, 0.13, 2.43, -1.0, 6.35, 0.35367, 0.612),
    "UNK": (0.00, 0.00, 0.00,  0.0, 0.00, 0.00000, 0.000),
}

# 一字母版查询表，供按 AA_orig / AA_targ（数据集中均为单字母代码）直接查询
MEILER_TABLE_1LETTER = {
    _THREE_TO_ONE[res3]: np.array(values, dtype=float)
    for res3, values in _MEILER_TABLE_3LETTER.items()
}


def get_physchem_vector(aa: str, scale_by_5: bool = False) -> np.ndarray:
    """
    查询单个氨基酸（1 字母代码）对应的 7 维 ProSiteHunter 理化性质向量。

    若该字符不属于 20 种标准氨基酸（例如测序不确定符号 X / B / Z / U 等），
    按 ProSiteHunter 原始表的做法，统一退化为 UNK 对应的全零向量，
    并在调用处汇总告警，不中断整体流程。
    """
    aa = str(aa).strip().upper()
    vec = MEILER_TABLE_1LETTER.get(aa, MEILER_TABLE_1LETTER["X"]).copy()
    if scale_by_5:
        # 与 ProSiteHunter predict.py 中
        # `_prop[25:32, i] = meiler_features[aa] / 5` 的缩放约定保持一致
        vec = vec / 5.0
    return vec


def build_physicochemical_features(
    df: pd.DataFrame, scale_by_5: bool = False
) -> pd.DataFrame:
    """
    对突变数据集 df 中的每一条记录，基于 AA_orig（突变前）与
    AA_targ（突变后）两列，计算 ProSiteHunter 定义的 7 个理化性质的：
        WT_<property>        突变前理化性质
        MUT_<property>       突变后理化性质
        DELTA_<property>     突变引起的净变化量 (MUT - WT)
        ABS_DELTA_<property> 突变引起的变化幅度 (|MUT - WT|)

    返回：在原始 df 基础上拼接 28 个新增列后的新 DataFrame。
    """
    for col in ("AA_orig", "AA_targ"):
        if col not in df.columns:
            raise ValueError(f"输入数据缺少必需字段：{col}")

    n = len(df)
    n_prop = len(PROPERTY_NAMES)

    wt_matrix = np.zeros((n, n_prop), dtype=float)
    mut_matrix = np.zeros((n, n_prop), dtype=float)

    unknown_orig, unknown_targ = 0, 0
    aa_orig_series = df["AA_orig"].astype(str)
    aa_targ_series = df["AA_targ"].astype(str)

    for i, (aa_o, aa_t) in enumerate(zip(aa_orig_series, aa_targ_series)):
        if aa_o.strip().upper() not in MEILER_TABLE_1LETTER:
            unknown_orig += 1
        if aa_t.strip().upper() not in MEILER_TABLE_1LETTER:
            unknown_targ += 1
        wt_matrix[i] = get_physchem_vector(aa_o, scale_by_5=scale_by_5)
        mut_matrix[i] = get_physchem_vector(aa_t, scale_by_5=scale_by_5)

    if unknown_orig or unknown_targ:
        print(
            f"[警告] 发现无法识别的氨基酸符号："
            f"AA_orig 中 {unknown_orig} 处，AA_targ 中 {unknown_targ} 处，"
            f"已按 ProSiteHunter 的 UNK（全零向量）规则处理。",
            file=sys.stderr,
        )

    delta_matrix = mut_matrix - wt_matrix
    abs_delta_matrix = np.abs(delta_matrix)

    wt_cols = pd.DataFrame(
        wt_matrix, columns=[f"WT_{p}" for p in PROPERTY_NAMES], index=df.index
    )
    mut_cols = pd.DataFrame(
        mut_matrix, columns=[f"MUT_{p}" for p in PROPERTY_NAMES], index=df.index
    )
    delta_cols = pd.DataFrame(
        delta_matrix, columns=[f"DELTA_{p}" for p in PROPERTY_NAMES], index=df.index
    )
    abs_delta_cols = pd.DataFrame(
        abs_delta_matrix,
        columns=[f"ABS_DELTA_{p}" for p in PROPERTY_NAMES],
        index=df.index,
    )

    result = pd.concat(
        [df, wt_cols, mut_cols, delta_cols, abs_delta_cols], axis=1
    )
    return result


def _sanity_check(df: pd.DataFrame) -> None:
    """
    可选的一致性检查：若数据集包含 WT_sequence 与 position 列，
    校验 WT_sequence[position-1] 是否与 AA_orig 一致（1-based 位点约定），
    若发现不一致的样本数超过阈值则给出提醒，帮助尽早发现坐标错位等问题。
    """
    if not {"WT_sequence", "position", "AA_orig"}.issubset(df.columns):
        return
    mismatches = 0
    sample_n = min(len(df), 2000)
    for i in range(sample_n):
        seq = df["WT_sequence"].iat[i]
        pos = df["position"].iat[i]
        aa_o = df["AA_orig"].iat[i]
        if isinstance(seq, str) and 1 <= pos <= len(seq):
            if seq[pos - 1] != aa_o:
                mismatches += 1
    if mismatches:
        print(
            f"[提示] 在抽样的 {sample_n} 条记录中，有 {mismatches} 条 "
            f"WT_sequence[position-1] 与 AA_orig 不一致，请检查 position "
            f"是否为 1-based 坐标。",
            file=sys.stderr,
        )


def main():
    parser = argparse.ArgumentParser(
        description="基于 ProSiteHunter 理化性质查询表，为单点突变数据集"
        "生成突变前/突变后/差值理化性质增强特征。"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="Balanced_training_set.csv",
        help="输入的突变数据集 CSV 文件路径",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="training_physicochemical.csv",
        help="输出的理化性质增强数据集 CSV 文件路径",
    )
    parser.add_argument(
        "--scale_by_5",
        action="store_true",
        help="是否按 ProSiteHunter predict.py 的原始做法，将理化性质数值"
        "整体除以 5（与其网络输入尺度保持一致）；默认不开启。",
    )
    args = parser.parse_args()

    print(f"正在读取输入文件：{args.input}")
    df = pd.read_csv(args.input)
    print(f"共读取 {len(df)} 条突变记录，字段：{list(df.columns)}")

    _sanity_check(df)

    print("开始基于 ProSiteHunter 理化性质表生成增强特征 ...")
    result = build_physicochemical_features(df, scale_by_5=args.scale_by_5)

    new_cols = [c for c in result.columns if c not in df.columns]
    print(f"新增字段共 {len(new_cols)} 个：")
    print(new_cols)

    print(f"正在写出增强数据集：{args.output}")
    result.to_csv(args.output, index=False)
    print("完成。")


if __name__ == "__main__":
    main()
