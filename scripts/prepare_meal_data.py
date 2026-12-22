"""把课程提供的 nutrition5k-student-v1 标注转换为任务二统一契约。

用法（在 code/ 目录下运行）：
    python scripts/prepare_meal_data.py

输入：<课设根目录>/annotations/{train,val,test}.jsonl，每行字段为
    schema_version / dish_id / image / split / target / target_text / metadata
其中 target = {items: [{name, weight_g}, ...], total_weight_g,
               total_calories_kcal, protein_g, fat_g, carbohydrate_g}

输出：<data_root>/meal_annotations.json（单文件，含 split 字段），每条记录：
    {"id": ..., "file_name": "train/<dish_id>.png", "split": "train",
     "record": {"items": ["bacon", ...], "total_weight_g": ..., ...}}

图片位于 <data_root>/images/<file_name>，与 data/meal_dataset.py 的契约一致。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.task2.schema import NUMERIC_FIELDS

SPLITS = ("train", "val", "test")


def convert(ann_root: Path, out_file: Path, image_root: Path | None = None) -> dict:
    records = []
    seen_ids = set()
    for split in SPLITS:
        src = ann_root / f"{split}.jsonl"
        if not src.exists():
            raise FileNotFoundError(f"缺少标注文件: {src}")
        with open(src, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("split") != split:
                    raise ValueError(f"split 不一致: {row.get('dish_id')} 在 {split}.jsonl 中")
                dish_id = row["dish_id"]
                if dish_id in seen_ids:
                    raise ValueError(f"重复 dish_id: {dish_id}")
                seen_ids.add(dish_id)

                # 课程标注的 image 相对课设根目录（images/<split>/<dish>.png），
                # 而 meal_dataset 以 data_root/images 为根，故 file_name 取 <split>/<文件名>
                rel = Path(row["image"])
                file_name = f"{split}/{rel.name}"
                if image_root is not None and not (image_root / file_name).exists():
                    raise FileNotFoundError(f"图像不存在: {image_root / file_name}")

                target = row["target"]
                record = {
                    "items": [it["name"] for it in target.get("items", [])],
                    **{f: float(target[f]) for f in NUMERIC_FIELDS},
                }
                records.append({
                    "id": dish_id,
                    "file_name": file_name,
                    "split": split,
                    "record": record,
                })

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)

    summary = {s: sum(r["split"] == s for r in records) for s in SPLITS}
    return {"total": len(records), **summary}


def main() -> None:
    p = argparse.ArgumentParser(description="转换课程膳食标注为任务二统一契约")
    p.add_argument("--ann_root", default="../annotations", help="课程 jsonl 目录（相对 code/）")
    p.add_argument("--out", default="meal_annotations.json", help="输出 json（相对 code/）")
    p.add_argument("--image_root", default="images", help="图像根目录（相对 code/），用于校验路径")
    args = p.parse_args()

    code_root = Path(__file__).resolve().parent.parent
    ann_root = Path(args.ann_root)
    if not ann_root.is_absolute():
        ann_root = code_root / ann_root
    out_file = Path(args.out)
    if not out_file.is_absolute():
        out_file = code_root / out_file
    image_root = Path(args.image_root)
    if not image_root.is_absolute():
        image_root = code_root / image_root

    stats = convert(ann_root, out_file, image_root)
    print(f"已生成 {out_file}: {stats}")


if __name__ == "__main__":
    main()
