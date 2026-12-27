"""生成任务二演示数据：合成食物图像 + 结构化膳食标注（MealRecord 契约）。

用途：在未上传 Nutrition5K 全量数据时，跑通任务二"训练 -> 评测"全链路
（冒烟测试 / 联调）。合成规则保证"图像内容 -> 膳食字段"可学习：
  - 每道菜由若干食物原料组成，每种原料有固定的颜色与营养成分（每 100g）；
  - 图像 = 盘子 + 每种原料对应的色块（位置随机、面积与重量成正比）；
  - 数值字段 = 各原料重量按营养成分加权求和（与真实数据同量纲）。

用法（在 code/ 目录下运行）：
    python scripts/make_meal_demo_data.py --out demo_data_task2 --num 240

产物（与 data/meal_dataset.py 契约一致）：
    demo_data_task2/meal_annotations.json
    demo_data_task2/images/{train,val,test}/dish_xxxx.png
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

# 每种原料：颜色（RGB）+ 每 100g 营养成分（热量 kcal / 蛋白质 g / 脂肪 g / 碳水 g）
ITEMS = {
    "bacon":       ((178, 96, 80),   541.0, 37.0, 42.0, 1.4),
    "lettuce":     ((106, 168, 79),  15.0,  1.4,  0.2,  2.9),
    "tomato":      ((214, 69, 53),   18.0,  0.9,  0.2,  3.9),
    "cheese":      ((240, 202, 104), 402.0, 25.0, 33.0, 1.3),
    "rice":        ((236, 230, 210), 130.0, 2.7,  0.3, 28.0),
    "chicken":     ((222, 182, 143), 239.0, 27.0, 14.0, 0.0),
    "beef":        ((142, 74, 60),   250.0, 26.0, 15.0, 0.0),
    "salmon":      ((233, 130, 108), 208.0, 20.0, 13.0, 0.0),
    "egg":         ((247, 236, 190), 155.0, 13.0, 11.0, 1.1),
    "noodles":     ((233, 213, 160), 138.0, 4.5,  0.6, 25.0),
    "bread":       ((205, 150, 96),  265.0, 9.0,  3.2, 49.0),
    "butter":      ((252, 244, 168), 717.0, 0.9, 81.0, 0.1),
    "onion":       ((214, 204, 214), 40.0,  1.1,  0.1,  9.3),
    "mushroom":    ((196, 178, 152), 22.0,  3.1,  0.3,  3.3),
    "broccoli":    ((83, 135, 62),   34.0,  2.8,  0.4,  6.6),
    "carrot":      ((236, 144, 44),  41.0,  0.9,  0.2,  9.6),
    "potato":      ((224, 198, 138), 77.0,  2.0,  0.1, 17.0),
    "shrimp":      ((238, 160, 133), 99.0,  24.0, 0.3,  0.2),
    "tofu":        ((240, 234, 216), 76.0,  8.0,  4.8, 1.9),
    "corn":        ((250, 220, 90),  86.0,  3.3,  1.4, 19.0),
}
ITEM_NAMES = sorted(ITEMS)
SPLIT_RATIO = {"train": 0.7, "val": 0.1, "test": 0.2}


def make_dish(rng: random.Random, idx: int, out_dir: Path, split: str) -> dict:
    """生成一张合成图像与其膳食标注。"""
    n_items = rng.randint(1, 4)
    names = rng.sample(ITEM_NAMES, n_items)
    weights = [rng.randint(20, 150) for _ in names]  # 每种原料 20~150g

    total_w = sum(weights)
    kcal = sum(w * ITEMS[n][1] / 100 for w, n in zip(weights, names))
    protein = sum(w * ITEMS[n][2] / 100 for w, n in zip(weights, names))
    fat = sum(w * ITEMS[n][3] / 100 for w, n in zip(weights, names))
    carb = sum(w * ITEMS[n][4] / 100 for w, n in zip(weights, names))

    # ---- 合成图像：盘子 + 原料色块（面积正比重量）----
    img = Image.new("RGB", (224, 224), (247, 243, 234))
    d = ImageDraw.Draw(img)
    d.ellipse((14, 14, 210, 210), fill=(252, 250, 244), outline=(210, 204, 190), width=3)
    for name, w in zip(names, weights):
        r = max(10, min(40, int(w / 4)))  # 20g->10px, 150g->37px
        cx, cy = rng.randint(45, 179), rng.randint(45, 179)
        color = ITEMS[name][0]
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)
    dish_id = f"dish_{idx:04d}"
    img_path = out_dir / "images" / split / f"{dish_id}.png"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(img_path)

    return {
        "id": dish_id,
        "file_name": f"{split}/{dish_id}.png",
        "split": split,
        "record": {
            "items": names,
            "total_weight_g": round(total_w, 1),
            "total_calories_kcal": round(kcal, 1),
            "protein_g": round(protein, 1),
            "fat_g": round(fat, 1),
            "carbohydrate_g": round(carb, 1),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="生成任务二演示数据")
    ap.add_argument("--out", default="demo_data_task2", help="输出目录")
    ap.add_argument("--num", type=int, default=240, help="菜品总数")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out)
    if out_dir.exists():
        for p in sorted(out_dir.rglob("*"), reverse=True):
            p.unlink() if p.is_file() else p.rmdir()

    records = []
    n_train = int(args.num * SPLIT_RATIO["train"])
    n_val = int(args.num * SPLIT_RATIO["val"])
    for i in range(args.num):
        split = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
        records.append(make_dish(rng, i, out_dir, split))

    ann_file = out_dir / "meal_annotations.json"
    with open(ann_file, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)
    print(f"生成完成: {ann_file}（{len(records)} 条，"
          f"train={n_train} val={n_val} test={args.num - n_train - n_val}）")


if __name__ == "__main__":
    main()
