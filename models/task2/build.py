"""任务二模型构造器（骨架）：复用任务一编码器 + MealHead。

路线 A（任务一 caption 模型 + 头）的参考实现；路线 B（微调 VLM）由 VLMAdapter 接口覆盖。
"""
from __future__ import annotations

from utils.config import Config
from models.encoders.global_encoder import GlobalEncoder
from models.encoders.sequence_encoder import SequenceEncoder
from models.task2.json_head import MealHead, Task2CaptionModel


def build_task2_model(cfg: Config, item_vocab_size: int, mode: str | None = None) -> Task2CaptionModel:
    """按 cfg.model_type 选编码器（cnn_gru->global, grid_transformer->grid），接 MealHead。"""
    if mode is None:
        mode = "grid" if cfg.model_type == "grid_transformer" else "global"
    if mode == "grid":
        encoder = SequenceEncoder(d_model=cfg.embed_dim)
    else:
        encoder = GlobalEncoder(embed_dim=cfg.embed_dim)
    meal_head = MealHead(
        context_dim=cfg.embed_dim,
        item_vocab_size=item_vocab_size,
        max_item_len=getattr(cfg, "max_item_len", 40),
    )
    return Task2CaptionModel(encoder, meal_head, mode=mode)
