# -*- coding: utf-8 -*-
"""任务一：下载 Food-500 Cap 图片并生成框架统一的 annotations.json。

数据源：HuggingFace 上的两个仓库（parquet 格式，字段 image/cat/caption）。
  训练集  advancedcv/Food500Cap        data/train-0000{0..6}-of-00007-*.parquet
  测试集  advancedcv/Food500Cap_test   test-0000{0,1}-of-00002-*.parquet

实现方式：直接用 hf-mirror 直链下载 parquet，再用 pyarrow 解析出图片字节，
按 image.path（原始文件名）还原成 images/<cat>/<path>，caption 直接取自 parquet。
不依赖 datasets 库（避免其 API 429 限流与 httpx2 兼容问题）。

输出（默认 data_root=code/）：
    images/<cat>/<原文件名>.jpg
    annotations.json   # 任务一 caption 标注（框架契约：id/file_name/split/captions）

用法（在 code/ 目录下执行）：
    python scripts/download_food500.py                 # 全量
    python scripts/download_food500.py --max-train 20  # 调试：只下前 20 张训练图
"""
from __future__ import annotations

import argparse
import io
import json
import random
import urllib.request
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq

HF_MIRROR = "https://hf-mirror.com"

# (仓库, 相对路径, split 名)
PARQUETS = [
    # 训练集：Food500Cap 的 train（7 个）
    ("advancedcv/Food500Cap",
     "data/train-00000-of-00007-9de56bcdafdee2d8.parquet", "train"),
    ("advancedcv/Food500Cap",
     "data/train-00001-of-00007-d4acaf169b202bde.parquet", "train"),
    ("advancedcv/Food500Cap",
     "data/train-00002-of-00007-3eeb547f5ee2bc77.parquet", "train"),
    ("advancedcv/Food500Cap",
     "data/train-00003-of-00007-db06d49ad5d281c2.parquet", "train"),
    ("advancedcv/Food500Cap",
     "data/train-00004-of-00007-34cdb0916951598d.parquet", "train"),
    ("advancedcv/Food500Cap",
     "data/train-00005-of-00007-25f227541c143e60.parquet", "train"),
    ("advancedcv/Food500Cap",
     "data/train-00006-of-00007-84404baa7f02576e.parquet", "train"),
    # 测试集：Food500Cap_test 的 test（2 个）
    ("advancedcv/Food500Cap_test",
     "test-00000-of-00002-032e07b311d1db77.parquet", "test"),
    ("advancedcv/Food500Cap_test",
     "test-00001-of-00002-d55c6542fe70f451.parquet", "test"),
]


def sanitize(s: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_") else "_" for c in s)


def download(url: str, dst: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
        while True:
            chunk = r.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)


def main() -> None:
    parser = argparse.ArgumentParser(description="下载 Food-500 Cap 并生成 annotations.json")
    parser.add_argument("--data-root", default=".", help="数据根目录（默认 code/）")
    parser.add_argument("--val-ratio", type=float, default=0.02, help="验证集比例")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train", type=int, default=0, help="调试：限制训练图数量")
    parser.add_argument("--cache", default="_food500_parquet", help="parquet 缓存目录")
    args = parser.parse_args()

    random.seed(args.seed)
    root = Path(args.data_root)
    image_root = root / "images"
    image_root.mkdir(parents=True, exist_ok=True)
    cache_dir = root / args.cache
    cache_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    n_train_saved = 0

    for repo, rel, split in PARQUETS:
        local = cache_dir / rel.split("/")[-1]
        url = f"{HF_MIRROR}/datasets/{repo}/resolve/main/{rel}"
        if not local.exists():
            print(f"[下载] {repo} / {rel.split('/')[-1]} ...", flush=True)
            download(url, local)
        else:
            print(f"[缓存] {local.name} 已存在，跳过下载", flush=True)

        print(f"[解析] {local.name} ...", flush=True)
        tbl = pq.read_table(local)
        d = tbl.to_pydict()
        for i in range(tbl.num_rows):
            img_struct = d["image"][i]
            cat = d["cat"][i]
            caption = d["caption"][i]
            if img_struct is None or cat is None or caption is None:
                continue
            raw = img_struct.get("bytes")
            fname = img_struct.get("path") or f"{sanitize(cat)}_{i:05d}.jpg"
            fname = fname.lower()  # 统一小写文件名，规避数据源 image.path 大小写不一致
            if raw is None:
                continue
            if split == "train" and args.max_train and n_train_saved >= args.max_train:
                continue
            cat_s = sanitize(cat).lower()  # 统一小写目录名，规避数据源 cat 大小写不一致
            rel_path = f"{cat_s}/{fname}"
            try:
                (image_root / cat_s).mkdir(parents=True, exist_ok=True)
                Image.open(io.BytesIO(raw)).convert("RGB").save(image_root / rel_path)
            except Exception:
                continue
            if split == "train":
                n_train_saved += 1
            records.append({
                "id": len(records),
                "file_name": rel_path,
                "split": split,
                "captions": [caption],
            })

    # 去重：数据源 train/test 存在重叠图（同一 file_name 同时出现在 train 与 test），
    # 以及 image.path 大小写不一致导致的重复记录。按 file_name 去重，train 优先保留，
    # 从 test/val 中剔除与 train 重叠的条目，杜绝测试集数据泄漏。
    seen: set[str] = set()
    dedup: list[dict] = []
    for r in records:
        key = r["file_name"]
        if key in seen:
            continue
        seen.add(key)
        dedup.append(r)
    records = dedup

    # 划分验证集（从 train 划出）
    train_records = [r for r in records if r["split"] == "train"]
    test_records = [r for r in records if r["split"] == "test"]
    random.shuffle(train_records)
    n_val = max(1, int(len(train_records) * args.val_ratio))
    val_records = train_records[:n_val]
    for r in val_records:
        r["split"] = "val"
    train_records = train_records[n_val:]

    final: list[dict] = []
    for r in train_records + val_records + test_records:
        r["id"] = len(final)
        final.append(r)

    out = root / "annotations.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=1)

    n_train = sum(1 for r in final if r["split"] == "train")
    n_val2 = sum(1 for r in final if r["split"] == "val")
    n_test = sum(1 for r in final if r["split"] == "test")
    print(f"[完成] 训练 {n_train} / 验证 {n_val2} / 测试 {n_test}，合计 {len(final)}")
    print(f"       图片目录: {image_root}")
    print(f"       标注文件: {out}")


if __name__ == "__main__":
    main()
