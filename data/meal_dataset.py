"""任务二结构化膳食数据集。

======== 预处理格式契约（已定稿）========
课程提供 nutrition5k-student-v1 标注（annotations/{train,val,test}.jsonl），
由 scripts/prepare_meal_data.py 转换为 data_root 下的 meal_annotations.json
（单文件，含 split 字段），每条记录：
    {
      "id": "dish_1559149615",
      "file_name": "train/dish_1559149615.png",
      "split": "train",
      "record": {
          "items": ["bacon"],
          "total_weight_g": 23.0,
          "total_calories_kcal": 124.4,
          "protein_g": 8.5,
          "fat_g": 9.7,
          "carbohydrate_g": 0.3
      }
    }
图像在 data_root/images/ 下（与 file_name 拼接，即 images/<split>/<dish>.png）。
对外返回的 dict 结构（训练 / 评测）保持不动，与课程原始标注解耦。
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

from models.base import CaptioningDataset
from models.task2.schema import MealRecord, meal_numeric_to_tensor, normalize_numeric
from data.transforms import get_image_transform
from data.vocab import Vocabulary, build_vocab, tokenize


class MealRecordDataset(CaptioningDataset):
    """任务二数据集：返回视觉输入 + 结构化目标（训练）/ 参考记录（评测）。"""

    def __init__(self, image_root, ann_file, item_vocab: Vocabulary, split: str = "train",
                 transform=None, max_item_len: int = 40):
        self.image_root = Path(image_root)
        self.item_vocab = item_vocab
        self.split = split
        self.transform = transform or get_image_transform(train=(split == "train"))
        self.max_item_len = max_item_len
        with open(ann_file, "r", encoding="utf-8") as f:
            records = json.load(f)
        self.records = [r for r in records if r.get("split", split) == split]

    def __len__(self) -> int:
        return len(self.records)

    def _load_image(self, rel_path: str):
        img = Image.open(self.image_root / rel_path).convert("RGB")
        return self.transform(img)

    def _item_tokens(self, items: list[str]) -> list[int]:
        """把多条食物名编码为 token 序列：<bos> item1 <eos> item2 <eos> ... <eos>

        末尾多补一个 <eos>（空 item）作为"终止"信号：模型学会在最后一个 item
        之后输出 <eos><eos>，推理端据此停止生成，避免一直生成到 max_item_len
        （过度生成会拉低 items 精确率）。
        """
        toks = [self.item_vocab.bos_idx]
        for name in items:
            toks += self.item_vocab.encode(tokenize(name))
            toks.append(self.item_vocab.eos_idx)
        toks.append(self.item_vocab.eos_idx)  # 终止标记（空 item）
        return toks[: self.max_item_len]

    def __getitem__(self, idx):
        rec = self.records[idx]
        image = self._load_image(rec["file_name"])
        record = MealRecord.from_dict(rec["record"])
        if self.split == "train":
            item_toks = self._item_tokens(record.items)
            return {
                "image": image,
                # 数据层标准化：训练损失在标准化空间计算，评测仍用原始量纲的 MealRecord
                "nums": normalize_numeric(meal_numeric_to_tensor(record)),  # (5,)
                "item_tokens": torch.tensor(item_toks, dtype=torch.long),
            }
        else:
            # 评测：返回参考 MealRecord，供 F1 + MSE 计算
            return {"image": image, "record": record}


def meal_collate_fn(batch: list[dict]) -> dict:
    """训练：pad item_tokens 并 stack nums；评测：保留 record 列表。"""
    images = torch.stack([b["image"] for b in batch], dim=0)
    if "nums" in batch[0]:
        nums = torch.stack([b["nums"] for b in batch], dim=0)     # (B, 5)
        lengths = torch.tensor([len(b["item_tokens"]) for b in batch], dtype=torch.long)
        max_len = int(lengths.max())
        padded = torch.zeros(len(batch), max_len, dtype=torch.long)
        for i, b in enumerate(batch):
            padded[i, : len(b["item_tokens"])] = b["item_tokens"]
        return {"image": images, "nums": nums, "item_tokens": padded, "length": lengths}
    else:
        return {"image": images, "record": [b["record"] for b in batch]}


def build_meal_vocab(ann_file: str | Path, min_freq: int = 1) -> Vocabulary:
    """从所有膳食记录聚合食物名构建 item 词表。"""
    with open(ann_file, "r", encoding="utf-8") as f:
        records = json.load(f)
    names = [name for r in records for name in r.get("record", {}).get("items", [])]
    return build_vocab(names, min_freq)
