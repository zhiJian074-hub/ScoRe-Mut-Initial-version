#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
merge_proteocast_lists.py
======================================================================
合并两轮 ProteoCast 批处理产生的成功/失败清单文件：
    success_list.txt + success_list2.txt  -> 合并去重
    failed_list.txt  + failed_list2.txt   -> 合并去重

若某个蛋白同时出现在"合并后的成功清单"与"合并后的失败清单"中（例如
第一轮失败、第二轮重跑成功），会从失败清单中剔除该蛋白，避免出现
"既成功又失败"的矛盾状态。

----------------------------------------------------------------------
用法
----------------------------------------------------------------------
方式一：只传 --jobs_root，按标准目录结构自动定位四个输入文件
    python merge_proteocast_lists.py --jobs_root proteocast_jobs

方式二：显式指定每一个文件路径
    python merge_proteocast_lists.py \
        --success1 proteocast_jobs/success_list.txt \
        --success2 proteocast_jobs/success_list2.txt \
        --failed1  proteocast_jobs/failed_list.txt \
        --failed2  proteocast_jobs/failed_list2.txt \
        --out_success proteocast_jobs/success_list_all.txt \
        --out_failed  proteocast_jobs/failed_list_all.txt
"""

import argparse
import os
import sys


def read_id_list(path: str) -> list:
    """读取一个每行一个ID的文本文件，返回去除空白行后的ID列表；文件不存在则返回空列表。"""
    if not path or not os.path.isfile(path):
        return []
    # 用 utf-8-sig 而不是 utf-8：Windows PowerShell 的 -Encoding utf8 会在
    # 文件开头写入一个不可见的 UTF-8 BOM 字符(\ufeff)，utf-8-sig 会自动
    # 识别并去除这个BOM；若文件本身没有BOM，utf-8-sig 的行为与utf-8完全
    # 一致，不会有副作用。
    with open(path, "r", encoding="utf-8-sig", errors="ignore") as f:
        return [line.strip() for line in f if line.strip() != ""]


def write_id_list(path: str, ids: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for uid in ids:
            f.write(uid + "\n")


def merge_lists(success1, success2, failed1, failed2):
    """
    合并成功/失败清单，返回 (merged_success, merged_failed, dropped_from_failed)。
    merged_success: 去重排序后的成功ID列表
    merged_failed : 去重排序后、且已剔除"其实已经成功"的ID的失败ID列表
    dropped_from_failed: 因为已经成功而从失败清单中剔除的数量
    """
    merged_success = sorted(set(success1) | set(success2))

    merged_failed_raw = sorted(set(failed1) | set(failed2))
    success_set = set(merged_success)
    merged_failed = [uid for uid in merged_failed_raw if uid not in success_set]
    dropped = len(merged_failed_raw) - len(merged_failed)

    return merged_success, merged_failed, dropped


def main():
    parser = argparse.ArgumentParser(
        description="合并两轮ProteoCast批处理产生的success/failed清单文件。"
    )
    parser.add_argument("--jobs_root", type=str, default=".",
                         help="四个清单文件所在目录路径；默认当前目录（即代码与"
                         "success_list.txt/success_list2.txt/failed_list.txt/"
                         "failed_list2.txt同目录的情况，可以不传此参数直接运行）")
    parser.add_argument("--success1", type=str, default=None)
    parser.add_argument("--success2", type=str, default=None)
    parser.add_argument("--failed1", type=str, default=None)
    parser.add_argument("--failed2", type=str, default=None)
    parser.add_argument("--out_success", type=str, default=None)
    parser.add_argument("--out_failed", type=str, default=None)
    args = parser.parse_args()

    if args.jobs_root:
        if not os.path.isdir(args.jobs_root):
            print(f"[错误] jobs_root 目录不存在: {args.jobs_root}", file=sys.stderr)
            sys.exit(1)
        args.success1 = args.success1 or os.path.join(args.jobs_root, "success_list.txt")
        args.success2 = args.success2 or os.path.join(args.jobs_root, "success_list2.txt")
        args.failed1 = args.failed1 or os.path.join(args.jobs_root, "failed_list.txt")
        args.failed2 = args.failed2 or os.path.join(args.jobs_root, "failed_list2.txt")
        args.out_success = args.out_success or os.path.join(args.jobs_root, "success_list_all.txt")
        args.out_failed = args.out_failed or os.path.join(args.jobs_root, "failed_list_all.txt")

    missing = [name for name in
               ["success1", "success2", "failed1", "failed2", "out_success", "out_failed"]
               if getattr(args, name) is None]
    if missing:
        print(f"[错误] 缺少参数：{missing}。请提供 --jobs_root，或显式指定全部六个文件路径。",
              file=sys.stderr)
        sys.exit(1)

    print("正在读取输入清单 ...")
    s1 = read_id_list(args.success1)
    s2 = read_id_list(args.success2)
    f1 = read_id_list(args.failed1)
    f2 = read_id_list(args.failed2)

    print(f"  {args.success1} : {len(s1)} 条")
    print(f"  {args.success2} : {len(s2)} 条")
    print(f"  {args.failed1} : {len(f1)} 条")
    print(f"  {args.failed2} : {len(f2)} 条")
    print()

    merged_success, merged_failed, dropped = merge_lists(s1, s2, f1, f2)

    write_id_list(args.out_success, merged_success)
    write_id_list(args.out_failed, merged_failed)

    print(f"合并后成功清单共 {len(merged_success)} 条 -> {args.out_success}")
    print(f"合并后失败清单共 {len(merged_failed)} 条 -> {args.out_failed}")
    if dropped > 0:
        print(f"  （其中 {dropped} 条因为已在成功清单中出现，已从失败清单中剔除）")

    total = len(merged_success) + len(merged_failed)
    print()
    print(f"成功 + 失败 = {total}（可与完整的 uniprot_list.txt 总数对比，"
          f"核对是否有蛋白既未成功也未记录失败）")


if __name__ == "__main__":
    main()
