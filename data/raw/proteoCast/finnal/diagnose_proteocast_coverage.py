#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
diagnose_proteocast_coverage.py
======================================================================
诊断 success_list_all.txt + failed_list_all.txt 与原始 uniprot_list.txt
之间的覆盖差异：
  1. "多余条目"：出现在成功/失败清单里，但不在原始uniprot_list.txt中
     （常见原因：手动单独测试过的蛋白，比如调试时用过的示例蛋白，被
     顺带记入了清单）
  2. "遗漏条目"：出现在原始uniprot_list.txt中，但既没被记为成功、
     也没被记为失败（说明这个蛋白从未被实际处理过，需要补跑）

----------------------------------------------------------------------
用法
----------------------------------------------------------------------
    python diagnose_proteocast_coverage.py \
        --uniprot_list uniprot_list.txt \
        --success success_list_all.txt \
        --failed failed_list_all.txt
"""

import argparse
import os


def read_id_list(path: str) -> set:
    if not path or not os.path.isfile(path):
        return set()
    # 用 utf-8-sig 而不是 utf-8：Windows PowerShell 的 -Encoding utf8 会在
    # 文件开头写入一个不可见的 UTF-8 BOM 字符(\ufeff)，utf-8-sig 会自动
    # 识别并去除这个BOM；若文件本身没有BOM，utf-8-sig 的行为与utf-8完全
    # 一致，不会有副作用。
    with open(path, "r", encoding="utf-8-sig", errors="ignore") as f:
        return {line.strip() for line in f if line.strip() != ""}


def main():
    parser = argparse.ArgumentParser(
        description="诊断ProteoCast批处理清单与原始uniprot_list.txt之间的覆盖差异。"
    )
    parser.add_argument("--uniprot_list", type=str, default="uniprot_list.txt")
    parser.add_argument("--success", type=str, default="success_list_all.txt")
    parser.add_argument("--failed", type=str, default="failed_list_all.txt")
    args = parser.parse_args()

    original = read_id_list(args.uniprot_list)
    success = read_id_list(args.success)
    failed = read_id_list(args.failed)
    merged = success | failed

    extra_in_success = success - original
    extra_in_failed = failed - original
    missing = original - merged

    # 同时出现在成功和失败清单里的（理论上不应该出现，出现则说明合并逻辑
    # 之外还有别的数据来源污染了清单）
    overlap = success & failed

    print(f"原始 uniprot_list.txt        : {len(original)} 条")
    print(f"成功清单 success_list_all.txt: {len(success)} 条")
    print(f"失败清单 failed_list_all.txt : {len(failed)} 条")
    print(f"成功+失败去重后合计          : {len(merged)} 条")
    print()

    print(f"【多余条目】成功清单中不属于原始uniprot_list的: {len(extra_in_success)} 条")
    if extra_in_success:
        print(f"  {sorted(extra_in_success)}")

    print(f"【多余条目】失败清单中不属于原始uniprot_list的: {len(extra_in_failed)} 条")
    if extra_in_failed:
        print(f"  {sorted(extra_in_failed)}")

    print()
    print(f"【遗漏条目】原始uniprot_list中既未成功也未失败的: {len(missing)} 条")
    if missing:
        print(f"  {sorted(missing)}")

    print()
    if overlap:
        print(f"【异常】同时出现在成功和失败清单中的: {len(overlap)} 条")
        print(f"  {sorted(overlap)}")
    else:
        print("未发现同时存在于成功和失败清单中的条目（正常）。")

    print()
    print(f"核对：{len(original)} (原始) = {len(merged) - len(extra_in_success) - len(extra_in_failed)} "
          f"(合并清单中真正属于原始列表的) + {len(missing)} (遗漏)")


if __name__ == "__main__":
    main()
