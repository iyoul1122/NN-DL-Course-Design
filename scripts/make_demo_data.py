# -*- coding: utf-8 -*-
"""生成合成迷你数据集（不下载真实图片即可跑通全流程）。

用途：在下载 ISIA Food-500 图片之前，先用几百张合成图验证
"训练 -> 生成 -> 评测" 全链路可运行。图片与描述严格对应：
背景颜色、盘子形状、食物名称、配菜均反映在图里，模型能真正学到
"图 -> 描述" 的对应关系，指标会有真实意义。

输出（遵循框架数据契约，data_root=demo_data/）：
    demo_data/images/<编号>.jpg
    demo_data/annotations.json      [{"id","file_name","split","captions":[...]}]

用法（在 code/ 目录下执行）：
    python scripts/make_demo_data.py --num 240
    python scripts/train_task1.py --config configs/task1_cnn_gru_demo.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw

# "语义"随机素材：食物 -> 食物颜色；桌面颜色；盘子形状；配菜
FOODS = {
    "pizza": (210, 90, 40),
    "cake": (245, 190, 205),
    "salad": (110, 170, 70),
    "soup": (190, 140, 60),
    "dumplings": (235, 220, 180),
    "bread": (180, 120, 60),
}
TABLE_COLORS = {"red": (200, 80, 80), "green": (90, 150, 90), "blue": (90, 110, 170),
                "yellow": (210, 190, 90), "white": (225, 225, 225), "black": (45, 45, 45)}
SHAPES = ["round", "square", "oval"]
GARNISH = {"sesame seeds": (70, 50, 30), "green onions": (40, 130, 50),
           "red peppers": (190, 40, 40), "cheese": (240, 200, 90)}


def draw_image(table, shape, food, garnish):
    """画一张合成食物图：桌面色 + 盘子形状 + 食物色块 + 配菜点。"""
    img = Image.new("RGB", (256, 256), TABLE_COLORS[table])
    d = ImageDraw.Draw(img)
    # 桌面纹理（细微噪点，模拟真实感）
    rng = random.Random(0)
    for _ in range(120):
        x, y = rng.randint(0, 255), rng.randint(0, 255)
        d.point((x, y), fill=tuple(min(255, c + rng.randint(-15, 15))
                                   for c in TABLE_COLORS[table]))
    # 盘子（浅灰白色，形状可辨）
    plate = (238, 238, 235)
    if shape == "round":
        d.ellipse([28, 28, 228, 228], fill=plate)
    elif shape == "square":
        d.rectangle([28, 28, 228, 228], fill=plate)
    else:
        d.ellipse([10, 40, 246, 216], fill=plate)
    # 食物：中央一大簇圆形色块 + 环绕小块，颜色来自食物映射
    fr = FOODS[food]
    cx, cy = 128, 128
    d.ellipse([cx - 52, cy - 52, cx + 52, cy + 52], fill=fr)
    for i in range(6):
        ang = i * math.pi / 3 + 0.3
        ox, oy = int(62 * math.cos(ang)), int(62 * math.sin(ang))
        d.ellipse([cx + ox - 16, cy + oy - 16, cx + ox + 16, cy + oy + 16], fill=fr)
    # 配菜：盘子边缘一圈小点
    gr = GARNISH[garnish]
    for i in range(14):
        ang = i * 2 * math.pi / 14
        x = int(cx + 72 * math.cos(ang))
        y = int(cy + 72 * math.sin(ang))
        d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=gr)
    return img


def make_caption(table, shape, food, garnish):
    """与图像严格一致的英文描述。"""
    templates = [
        f"a {shape} plate of {food} on a {table} table, garnished with {garnish}",
        f"{food} served on a {shape} plate over a {table} table with {garnish}",
        f"a {table} table with a {shape} plate holding {food} and {garnish}",
    ]
    return templates[hash((table, shape, food)) % 3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num", type=int, default=240, help="生成图片总数")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)

    root = Path(__file__).resolve().parent.parent
    img_dir = root / "demo_data" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # 组合所有 (食物, 桌色, 盘形, 配菜) 并打乱，保证词表覆盖所有词
    combos = [(t, s, f, g) for f in FOODS for t in TABLE_COLORS
              for s in SHAPES for g in GARNISH]
    random.shuffle(combos)
    combos = (combos * (args.num // len(combos) + 1))[:args.num]

    # 划分 84% / 8% / 8%
    random.shuffle(combos)
    n = len(combos)
    n_test, n_val = n * 8 // 100, n * 8 // 100
    splits = {"test": combos[:n_test],
              "val": combos[n_test:n_test + n_val],
              "train": combos[n_test + n_val:]}

    records = []
    for split_name, entries in splits.items():
        for t, s, f, g in entries:
            idx = len(records)
            draw_image(t, s, f, g).save(img_dir / f"{idx:05d}.jpg", quality=88)
            records.append({
                "id": idx,
                "file_name": f"{idx:05d}.jpg",
                "split": split_name,
                "captions": [make_caption(t, s, f, g)],
            })

    out = root / "demo_data" / "annotations.json"
    with open(out, "w", encoding="utf-8") as fp:
        json.dump(records, fp, ensure_ascii=False, indent=1)

    counts = {k: sum(1 for r in records if r["split"] == k) for k in splits}
    print(f"[demo] 生成 {len(records)} 张合成图 -> {img_dir}")
    print(f"[demo] 划分 train {counts['train']} / val {counts['val']} "
          f"/ test {counts['test']} -> {out}")
    print(f"[demo] 示例描述：{records[0]['captions'][0]}")


if __name__ == "__main__":
    main()
