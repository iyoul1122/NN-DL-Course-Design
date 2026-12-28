"""任务二模型构造器（骨架）：复用任务一编码器 + MealHead。

路线 A（任务一 caption 模型 + 头）的参考实现；路线 B（微调 VLM）由 VLMAdapter 接口覆盖。
"""
from __future__ import annotations

from utils.config import Config
from models.encoders.global_encoder import GlobalEncoder
from models.encoders.sequence_encoder import SequenceEncoder
from models.task2.json_head import MealHead, Task2CaptionModel


def build_task2_model(cfg: Config, item_vocab_size: int, mode: str | None = None) -> Task2CaptionModel:
    """按 cfg.model_type 选编码器（cnn_gru->global, grid_transformer->grid），接 MealHead。

    骨干参数与任务一共用同一套配置（arch / pretrained / finetune_backbone）：
    finetune_backbone=true 时端到端微调骨干，训练器会给骨干单独使用
    cfg.backbone_lr 的较小学习率（与任务一训练策略一致）。
    """
    if mode is None:
        mode = "grid" if cfg.model_type == "grid_transformer" else "global"
    enc_kwargs = dict(
        d_model=cfg.embed_dim,
        arch=getattr(cfg, "arch", "resnet50"),
        pretrained=bool(getattr(cfg, "pretrained", True)),
        finetune_backbone=bool(getattr(cfg, "finetune_backbone", False)),
    )
    if mode == "grid":
        encoder = SequenceEncoder(**enc_kwargs)
    else:
        encoder = GlobalEncoder(
            embed_dim=enc_kwargs.pop("d_model"), **enc_kwargs
        )
    meal_head = MealHead(
        context_dim=cfg.embed_dim,
        item_vocab_size=item_vocab_size,
        max_item_len=getattr(cfg, "max_item_len", 40),
    )
    return Task2CaptionModel(encoder, meal_head, mode=mode)
