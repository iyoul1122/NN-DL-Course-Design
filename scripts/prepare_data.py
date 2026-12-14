# -*- coding: utf-8 -*-
"""把 Food-500 Cap 官方标注转换为框架统一的 annotations.json（含防泄漏划分）。

功能（即 data/datasets.py 顶部"预处理格式契约"的产出方）：
  1. 读取官方 finetune_data.json（19,880 条）与 evaluation_data.json（4,940 条）；
  2. 按 filename 去重；剔除"同时出现在训练/测试集"的图片，
     严格执行课程"禁止测试集泄漏"要求；
  3. 从训练集中按 --val-ratio（默认 2%）随机划出验证集；
  4. 输出框架统一格式（JSON 列表）：
        [{"id": 0,
          "file_name": "Abalone/Abalone_0002.jpg",   # 相对 <data_root>/images/ 的路径
          "split": "train",                          # train | val | test
          "captions": ["An unshelled abalone ..."]}, ...]

图片请放到 <data_root>/images/ 下，使路径形如 data/images/Abalone/Abalone_0002.jpg。

用法（在 code/ 目录下执行）：
    python scripts/prepare_data.py                       # 默认 data/official -> data/annotations.json
    python scripts/prepare_data.py --val-ratio 0.02 --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Food-500 Cap 官方标注 -> annotations.json")
    parser.add_argument("--ann-dir", default="data/official",
                        help="官方标注 json 所在目录（含 finetune_data.json / evaluation_data.json）")
    parser.add_argument("--out", default="data/annotations.json",
                        help="输出路径（框架数据契约：annotations.json 与 images/ 同级）")
    parser.add_argument("--val-ratio", type=float, default=0.02,
                        help="从训练集中划出的验证集比例")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    ann_dir, out_path = Path(args.ann_dir), Path(args.out)

    train_path = ann_dir / "finetune_data.json"
    test_path = ann_dir / "evaluation_data.json"
    assert train_path.exists(), f"缺少 {train_path}（请先下载官方标注放入 {ann_dir}/）"
    assert test_path.exists(), f"缺少 {test_path}"

    finetune = load_json(train_path)
    evaluation = load_json(test_path)

    # 1) 去重：同一图片出现多次时只保留第一条标注
    def dedupe(entries):
        seen, out = set(), []
        for e in entries:
            if e["filename"] in seen:
                continue
            seen.add(e["filename"])
            out.append(e)
        return out

    finetune = dedupe(finetune)
    evaluation = dedupe(evaluation)

    # 2) 防泄漏：训练集中出现过的测试图片一律剔除
    test_files = {e["filename"] for e in evaluation}
    n_before = len(finetune)
    finetune = [e for e in finetune if e["filename"] not in test_files]
    n_leaked = n_before - len(finetune)

    # 3) 划分验证集：与训练集同分布随机抽样
    random.shuffle(finetune)
    n_val = max(1, int(len(finetune) * args.val_ratio))
    val, train = finetune[:n_val], finetune[n_val:]

    # 4) 写框架统一格式
    records = []
    for i, (split_name, entries) in enumerate(
            [("train", train), ("val", val), ("test", evaluation)]):
        for e in entries:
            records.append({
                "id": len(records),
                "file_name": e["filename"],
                "split": split_name,
                "captions": [e["caption"]],
            })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)

    print(f"[完成] 训练 {len(train)} / 验证 {len(val)} / 测试 {len(evaluation)}，"
          f"合计独立图片 {len(records)}")
    print(f"[防泄漏] 训练/测试重叠图片剔除 {n_leaked} 张，条目级重复已去重")
    print(f"[输出] {out_path}")
    print(f"[提醒] 请把 ISIA Food-500 图片放到 {out_path.parent / 'images'}/ 下"
          f"（保持 官方类别文件夹/图片.jpg 结构）")


if __name__ == "__main__":
    main()
