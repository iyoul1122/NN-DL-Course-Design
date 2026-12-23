"""数据集：Food-500 Cap 加载（模板）+ 统一 collate。

======== 预处理格式契约（王语晨需产出此格式）========
ann_file 为 JSON 列表，每条记录：
    {
      "id": 123,                         # 图像唯一 id
      "file_name": "train/123.jpg",       # 相对 image_root 的路径
      "split": "train",                   # train | val | test
      "captions": ["a bowl of ...", ...]  # 英文描述，至少 1 句（Food-500 Cap 通常多句）
    }
图像放在 image_root 下（与 file_name 拼接）。此格式未定死字段名前可在此处调整，
但 __getitem__ 返回的统一 dict 结构（见下）不要改，训练/评测都依赖它。
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image, ImageFile

# 容忍截断的 jpg 图片（部分图片在打包/上传过程中可能被截断几字节），
# 避免训练因个别损坏图片而中断。
ImageFile.LOAD_TRUNCATED_IMAGES = True

from models.base import CaptioningDataset
from data.transforms import get_image_transform
from data.vocab import Vocabulary, tokenize


class Food500CapDataset(CaptioningDataset):
    """Food-500 Cap 数据集。遵循预处理格式契约，返回统一 dict。

    caption_mode: 返回哪种格式。None（默认）时按 split 自动判断：
      train -> 训练格式（image + caption）；val/test -> 评测格式（reference 全部参考句）。
    显式传 True 时即使 split="val" 也返回训练格式 —— 用于验证集损失监控
    （调度器 / 早停 / best 模型选择需要 caption，指标评测则用评测格式的 loader）。
    """

    def __init__(self, image_root, ann_file, vocab: Vocabulary, split: str = "train",
                 transform=None, max_len: int = 32, caption_mode: bool | None = None):
        self.image_root = Path(image_root)
        self.vocab = vocab
        self.split = split
        self.caption_mode = (split == "train") if caption_mode is None else bool(caption_mode)
        self.transform = transform or get_image_transform(train=self.caption_mode)
        self.max_len = max_len
        with open(ann_file, "r", encoding="utf-8") as f:
            records = json.load(f)
        # 按 split 过滤；记录无 split 字段时全部纳入
        self.records = [r for r in records if r.get("split", split) == split]

    def __len__(self) -> int:
        return len(self.records)

    def _load_image(self, rel_path: str):
        img = Image.open(self.image_root / rel_path).convert("RGB")
        return self.transform(img)

    def __getitem__(self, idx):
        rec = self.records[idx]
        image = self._load_image(rec["file_name"])
        captions = rec["captions"]
        if self.caption_mode:
            # 训练：随机抽一句做 Teacher Forcing，首尾加 <bos>/<eos>
            cap = captions[torch.randint(len(captions), ()).item()]
            toks = [self.vocab.bos_idx] + self.vocab.encode(tokenize(cap))
            toks = toks[: self.max_len - 2] + [self.vocab.eos_idx]
            return {
                "image": image,
                "caption": torch.tensor(toks, dtype=torch.long),
                "caption_str": cap,
            }
        else:
            # 评测：返回全部参考句，供 BLEU/ROUGE-L/CIDEr-D 计算
            return {
                "image_id": rec["id"],
                "image": image,
                "reference": captions,
            }


def collate_fn(batch: list[dict]) -> dict:
    """pad 变长 caption 并 stack 图像。

    返回统一 dict：
      训练: {'image':(B,3,224,224), 'caption':(B,L) 已 pad, 'length':(B,)}
      评测: {'image':(B,3,224,224), 'image_id':[B], 'reference':[[...]]}
    pad 值固定为 0（即 <pad> 索引，由词表构建顺序保证）。
    """
    images = torch.stack([b["image"] for b in batch], dim=0)
    if "caption" in batch[0]:
        lengths = torch.tensor([len(b["caption"]) for b in batch], dtype=torch.long)
        max_len = int(lengths.max())
        padded = torch.zeros(len(batch), max_len, dtype=torch.long)
        for i, b in enumerate(batch):
            padded[i, : len(b["caption"])] = b["caption"]
        return {"image": images, "caption": padded, "length": lengths}
    else:
        return {
            "image": images,
            "image_id": [b["image_id"] for b in batch],
            "reference": [b["reference"] for b in batch],
        }
