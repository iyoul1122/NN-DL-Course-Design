#!/usr/bin/env python3
"""Nutrition5k 标注 jsonl → LLaMA-Factory ShareGPT 数据集。

将课程提供的 annotations/{train,val,test}.jsonl 转换为 LLaMA-Factory
所需的 ShareGPT 格式（messages + images），并生成 dataset_info.json。

用法（在 NN-DL-Course-Design/ 目录下运行）：
    python scripts/build_lora_dataset.py --ann_root ../annotations --out_dir ./.cache/llamafactory

输入：<ann_root>/{train,val,test}.jsonl，每行字段为
    image / target / target_text / ...

输出：<out_dir>/nutrition5k_{train,val,test}.json + dataset_info.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

PROMPT = "<image>请识别图中食物，输出其总重量、热量及各项营养成分的JSON。"


def convert(ann_root: Path, out_dir: Path, image_root: Path) -> tuple[int, int]:
    """转换三个 split，返回 (总样本数, 缺图跳过数)。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    total_samples = 0
    total_miss = 0

    for split, out_name in [("train", "nutrition5k_train"),
                            ("val", "nutrition5k_val"),
                            ("test", "nutrition5k_test")]:
        src = ann_root / f"{split}.jsonl"
        if not src.exists():
            raise FileNotFoundError(f"缺少标注文件: {src}")

        samples = []
        miss = 0
        with open(src, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                img_rel = rec.get("image", "")
                img_abs = image_root / img_rel
                if not img_abs.exists():
                    miss += 1
                    continue

                # 答案优先用 target_text（现成 JSON 字符串），回退到 target
                ans = rec.get("target_text")
                if not ans:
                    ans = json.dumps(rec.get("target", {}), ensure_ascii=False)

                samples.append({
                    "messages": [
                        {"role": "user", "content": PROMPT},
                        {"role": "assistant", "content": ans},
                    ],
                    "images": [str(img_abs)],
                })

        out_file = out_dir / f"{out_name}.json"
        with open(out_file, "w", encoding="utf-8") as fp:
            json.dump(samples, fp, ensure_ascii=False, indent=2)
        print(f"[{split}] 生成 {len(samples)} 条 -> {out_file}  (缺图跳过 {miss})")
        total_samples += len(samples)
        total_miss += miss

    # 生成 dataset_info.json（LLaMA-Factory 数据集注册文件）
    info = {}
    for name in ("nutrition5k_train", "nutrition5k_val", "nutrition5k_test"):
        info[name] = {
            "file_name": f"{name}.json",
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {"role_tag": "role", "content_tag": "content",
                     "user_tag": "user", "assistant_tag": "assistant"},
        }
    info_file = out_dir / "dataset_info.json"
    with open(info_file, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"dataset_info.json -> {info_file}")

    return total_samples, total_miss


def main() -> None:
    p = argparse.ArgumentParser(description="转换 Nutrition5k 标注为 LLaMA-Factory ShareGPT 数据集")
    p.add_argument("--ann_root", default="../annotations",
                   help="课程 jsonl 标注目录（默认 ../annotations，相对项目根目录）")
    p.add_argument("--out_dir", default="./.cache/llamafactory",
                   help="LLaMA-Factory 数据集输出目录（默认 ./.cache/llamafactory）")
    p.add_argument("--image_root", default="../images",
                   help="图像根目录（默认 ../images，相对项目根目录）")
    args = p.parse_args()

    code_root = Path(__file__).resolve().parent.parent
    ann_root = Path(args.ann_root)
    if not ann_root.is_absolute():
        ann_root = code_root.parent / ann_root
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = code_root / out_dir
    image_root = Path(args.image_root)
    if not image_root.is_absolute():
        image_root = code_root.parent / image_root

    total, miss = convert(ann_root, out_dir, image_root)
    print(f"\n总计: {total} 条样本, 缺图跳过 {miss} 条")


if __name__ == "__main__":
    main()