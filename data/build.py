"""数据工厂：构建词表与 DataLoader。

所有训练/评测脚本通过 build_dataloaders(cfg) 拿到统一的数据入口，
不关心 Food-500 Cap 的具体文件布局（布局由 cfg.data_root 约定）。
"""
from __future__ import annotations

import json
from pathlib import Path

from torch.utils.data import DataLoader

from utils.config import Config
from data.datasets import Food500CapDataset, collate_fn
from data.meal_dataset import MealRecordDataset, meal_collate_fn, build_meal_vocab
from data.vocab import Vocabulary, build_vocab


def build_vocab_from_ann(ann_file: str | Path, min_freq: int = 5) -> Vocabulary:
    """从标注文件聚合所有 caption 构建词表。"""
    ann_file = Path(ann_file)
    with open(ann_file, "r", encoding="utf-8") as f:
        records = json.load(f)
    captions = [c for r in records for c in r.get("captions", [])]
    return build_vocab(captions, min_freq)


def build_dataloaders(cfg: Config, vocab: Vocabulary | None = None):
    """根据 cfg 构建 train/val/test 三个 DataLoader，并返回 vocab。

    约定 cfg.data_root 下含：
      annotations.json  统一格式（由 scripts/prepare_data.py 产出，见 datasets.py 契约）
      images/           图像根目录
    词表优先加载 <data_root>/vocab.json；不存在则用标注构建并落盘。
    词频阈值取 cfg.min_freq（Food-500 Cap 建议 2；合成演示数据用 1）。
    """
    data_root = Path(cfg.data_root)
    ann_file = data_root / "annotations.json"
    image_root = data_root / "images"
    min_freq = int(getattr(cfg, "min_freq", 5))

    vocab_path = data_root / "vocab.json"
    if vocab is None:
        if vocab_path.exists():
            vocab = Vocabulary.load(vocab_path)
        else:
            vocab = build_vocab_from_ann(ann_file, min_freq=min_freq)
            vocab.save(vocab_path)

    loaders: dict = {}
    for split in ("train", "val", "test"):
        ds = Food500CapDataset(
            image_root, ann_file, vocab, split=split, max_len=cfg.max_caption_len
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=cfg.batch_size if split == "train" else max(cfg.batch_size // 2, 1),
            shuffle=(split == "train"),
            num_workers=cfg.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
        )

    # 额外提供"带 caption 的验证集"（训练格式），供验证损失监控：
    # ReduceLROnPlateau / 早停 / best.pt 选择需要每轮验证损失，而指标评测
    # 需要评测格式（全部参考句），两者分别用不同的 loader。
    val_loss_ds = Food500CapDataset(
        image_root, ann_file, vocab, split="val",
        max_len=cfg.max_caption_len, caption_mode=True,
    )
    loaders["val_loss"] = DataLoader(
        val_loss_ds,
        batch_size=max(cfg.batch_size // 2, 1),
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    return loaders, vocab


def build_meal_dataloaders(cfg: Config, item_vocab: Vocabulary | None = None):
    """构建任务二 train/val/test DataLoader，并返回 item 词表。

    约定 cfg.data_root 下含 meal_annotations.json 与 images/。
    """
    data_root = Path(cfg.data_root)
    ann_file = data_root / "meal_annotations.json"
    image_root = data_root / "images"
    if item_vocab is None:
        item_vocab = build_meal_vocab(ann_file, min_freq=1)
    loaders: dict = {}
    item_max_len = getattr(cfg, "max_item_len", 40)
    for split in ("train", "val", "test"):
        ds = MealRecordDataset(
            image_root, ann_file, item_vocab, split=split, max_item_len=item_max_len
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=cfg.batch_size if split == "train" else max(cfg.batch_size // 2, 1),
            shuffle=(split == "train"),
            num_workers=cfg.num_workers,
            collate_fn=meal_collate_fn,
            pin_memory=True,
        )
    return loaders, item_vocab
