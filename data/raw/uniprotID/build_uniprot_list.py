#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_uniprot_list.py
======================================================================
从 Balanced_training_set.csv 中提取用于批量查询 ProteoCast 的唯一
UniProt 编号清单，产出 uniprot_list.txt（每行一个编号），供
run_proteocast_batch.ps1 / run_proteocast_batch.sh 直接读取使用。

----------------------------------------------------------------------
为什么优先用 uni_canonical 而不是 uniprot 列
----------------------------------------------------------------------
数据集中的 `uniprot` 列可能带有同工型（isoform）后缀（如
"P04637-2"），而 AlphaFoldDB / ProteoCast 的 UniProt 模式是按**标准型
（canonical）**收录结构与MSA的，isoform 后缀反而可能查不到对应条目。
`uni_canonical` 列是去掉了这类后缀的标准编号，因此本脚本默认按
`uni_canonical` 去重生成查询清单，可以把需要查询的蛋白数量从
1213个（按uniprot去重）降到1088个（按uni_canonical去重），同时避免
isoform编号在ProteoCast端查不到的问题。

如果确实需要保留 isoform 粒度（例如后续分析要严格区分不同isoform的
MSA），可以通过 --column uniprot 参数切换。

----------------------------------------------------------------------
用法
----------------------------------------------------------------------
    python build_uniprot_list.py \
        --input Balanced_training_set.csv \
        --output uniprot_list.txt \
        [--column uni_canonical]   # 默认值，可选 uniprot
"""

import argparse
import sys

import pandas as pd


def build_uniprot_list(df: pd.DataFrame, column: str) -> list:
    """
    从 df 中抽取指定列的唯一值，去除空值/空白，按字母序排序后返回列表。
    排序是为了让每次生成的清单顺序稳定，便于断点续跑时人工比对进度。
    """
    if column not in df.columns:
        raise ValueError(f"输入数据缺少字段：{column}")

    ids = (
        df[column]
        .astype(str)
        .str.strip()
        .replace({"nan": None, "": None})
        .dropna()
        .unique()
    )
    ids = sorted(ids)
    return ids


def main():
    parser = argparse.ArgumentParser(
        description="从 Balanced_training_set.csv 提取唯一UniProt编号清单，"
        "用于批量查询 ProteoCast。"
    )
    parser.add_argument("--input", type=str, default="Balanced_training_set.csv",
                         help="输入的突变数据集CSV")
    parser.add_argument("--output", type=str, default="uniprot_list.txt",
                         help="输出的uniprot清单文件（每行一个编号）")
    parser.add_argument("--column", type=str, default="uni_canonical",
                         choices=["uni_canonical", "uniprot"],
                         help="按哪一列去重生成清单，默认uni_canonical"
                         "（推荐，与AlphaFoldDB/ProteoCast的收录粒度一致）")
    args = parser.parse_args()

    print(f"正在读取输入文件：{args.input}")
    df = pd.read_csv(args.input)
    print(f"共读取 {len(df)} 条突变记录")

    ids = build_uniprot_list(df, args.column)
    print(f"按 '{args.column}' 列去重后，共 {len(ids)} 个唯一UniProt编号")

    with open(args.output, "w", encoding="utf-8") as f:
        for uid in ids:
            f.write(uid + "\n")
    print(f"[已保存] uniprot清单 -> {args.output}")

    # 额外给出两列都去重后的数量对比，帮助判断要不要切换 --column
    if args.column == "uni_canonical" and "uniprot" in df.columns:
        n_uniprot = df["uniprot"].astype(str).str.strip().nunique()
        print(f"（提示：若改用 --column uniprot，将得到 {n_uniprot} 个编号，"
              f"其中含isoform后缀的编号在ProteoCast端可能查询失败）")


if __name__ == "__main__":
    main()
