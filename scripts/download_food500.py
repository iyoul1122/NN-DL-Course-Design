# -*- coding: utf-8 -*-
"""任务一：下载 Food-500 Cap 数据集（图片）并生成框架统一的 annotations.json。

数据源：HuggingFace `advancedcv/Food500Cap`（parquet，字段 image/cat/caption）。
国内环境通过 HF_ENDPOINT=https://hf-mirror.com 镜像下载。

输出（默认 data_root=code/，即本脚本所在目录的上一级）：
    images/<cat>/<cat>_XXXXX.jpg     # 按类别归文件夹的图片
    annotations.json                 # 任务一 caption 标注（框架契约）

图片文件名用自定编号（<cat>_%05d.jpg），caption 直接用 HF 数据，保证图-文一一对应，
不依赖外部 filename 映射（HF 数据集本身不含原始文件名）。

用法（在 code/ 目录下执行，云端首次运行会下载约 3GB 并缓存）：
    python scripts/download_food500.py
    python scripts/download_food500.py --val-ratio 0.02 --seed 42 --max-train 0
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

# 国内镜像优先，云端/本地均可用；直连 hf 失败时 datasets 库也会自动重试
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

HF_TRAIN = "advancedcv/Food500Cap"
HF_TEST = "advancedcv/Food500Cap_test"


def load_hf(split: str):
    """惰性导入 datasets，避免未安装时 import 即报错。"""
    from datasets import load_dataset
    if split == "test":
        return load_dataset(HF_TEST, split="test")
    return load_dataset(HF_TRAIN, split="train")


def sanitize(cat: str) -> str:
    """类别名做文件系统安全化处理（HF 里类别名可能含空格/特殊字符）。"""
    return "".join(c if (c.isalnum() or c in "-_") else "_" for c in cat)


def main() -> None:
    parser = argparse.ArgumentParser(description="下载 Food-500 Cap 并生成 annotations.json")
    parser.add_argument("--data-root", default=".",
                        help="数据根目录（默认 code/，含 images/ 与 annotations.json）")
    parser.add_argument("--val-ratio", type=float, default=0.02,
                        help="从训练集划出的验证集比例")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train", type=int, default=0,
                        help="调试用：>0 时只下载前 N 张训练图（0=全部）")
    args = parser.parse_args()

    random.seed(args.seed)
    root = Path(args.data_root)
    image_root = root / "images"
    image_root.mkdir(parents=True, exist_ok=True)

    print("[1/3] 下载训练集（advancedcv/Food500Cap / train）...")
    train_ds = load_hf("train")
    print(f"      训练集 {len(train_ds)} 条")
    print("[2/3] 下载测试集（advancedcv/Food500Cap_test / test）...")
    test_ds = load_hf("test")
    print(f"      测试集 {len(test_ds)} 条")

    # 收集记录：{(cat, caption) 唯一键}
    def save_rows(ds, split_name: str, records: list, max_n: int = 0):
        counter: dict[str, int] = {}
        for i, row in enumerate(ds):
            if max_n and i >= max_n:
                break
            cat = sanitize(row["cat"])
            img = row["image"]                      # PIL.Image
            cap = row["caption"]
            if img is None or not cap:
                continue
            # 自定编号：同类下从 0 递增
            idx = counter.get(cat, 0)
            counter[cat] = idx + 1
            fname = f"{cat}_{idx:05d}.jpg"
            rel = f"{cat}/{fname}"
            # 存图
            img.convert("RGB").save(image_root / rel)
            records.append({
                "id": len(records),
                "file_name": rel,
                "split": split_name,
                "captions": [cap],
            })
        return records

    records: list[dict] = []
    save_rows(train_ds, "train", records, args.max_train)
    n_test_start = len(records)
    save_rows(test_ds, "test", records)

    # 划分验证集：从 train 中按比例随机划出（与 prepare_data.py 口径一致）
    train_records = [r for r in records if r["split"] == "train"]
    test_records = [r for r in records if r["split"] == "test"]
    random.shuffle(train_records)
    n_val = max(1, int(len(train_records) * args.val_ratio))
    val_records = train_records[:n_val]
    train_records = train_records[n_val:]

    final = []
    for r in train_records:
        r["split"] = "train"
        r["id"] = len(final)
        final.append(r)
    for r in val_records:
        r["split"] = "val"
        r["id"] = len(final)
        final.append(r)
    for r in test_records:
        r["split"] = "test"
        r["id"] = len(final)
        final.append(r)

    out = root / "annotations.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=1)

    n_train = sum(1 for r in final if r["split"] == "train")
    n_val2 = sum(1 for r in final if r["split"] == "val")
    n_test = sum(1 for r in final if r["split"] == "test")
    print("[3/3] 完成")
    print(f"      训练 {n_train} / 验证 {n_val2} / 测试 {n_test}，合计 {len(final)}")
    print(f"      图片目录: {image_root}")
    print(f"      标注文件: {out}")


if __name__ == "__main__":
    main()
