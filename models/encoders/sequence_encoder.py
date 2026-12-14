# -*- coding: utf-8 -*-
"""网格序列编码器：模型3（网格表示 + Transformer 编码器）使用。

CNNBackbone 取网格特征 (B, N, D) -> 线性投影 + 可学习网格位置编码 ->
Pre-LN TransformerEncoder -> memory。memory 作为 TransformerDecoder 的
cross-attention 源。

本次融合（对照实验用到的两处结构改进）：
  * 位置编码由正弦改为**可学习 2D 网格位置编码**（网格 token 数固定为
    7×7=49，可学习参数能学到空间排布，比通用正弦编码更贴合本任务）；
  * TransformerEncoderLayer 使用 norm_first=True（Pre-LN），训练更稳定，
    对学习率不敏感，是当前 Vision Transformer 类模型的主流做法。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from models.backbones.cnn_backbone import CNNBackbone
from models.base import ImageEncoder


class SequenceEncoder(ImageEncoder):
    def __init__(self, backbone=None, d_model: int = 512, num_layers: int = 3,
                 nhead: int = 8, dim_feedforward: int = 2048, dropout: float = 0.1,
                 arch: str = "resnet50", pretrained: bool = True,
                 finetune_backbone: bool = False, grid_size: int = 7):
        super().__init__()
        if backbone is None:
            backbone = CNNBackbone(
                arch=arch, pretrained=pretrained,
                freeze_stages=0 if finetune_backbone else CNNBackbone.FREEZE_ALL,
            )
        self.backbone = backbone
        self.input_proj = nn.Linear(self.backbone.out_dim, d_model)
        # 可学习网格位置编码 (1, 49, d_model)，trunc_normal 初始化（ViT 做法）
        self.grid_pos = nn.Parameter(torch.zeros(1, grid_size * grid_size, d_model))
        nn.init.trunc_normal_(self.grid_pos, std=0.02)
        self.pre_norm = nn.LayerNorm(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout,
            batch_first=True, norm_first=True,  # Pre-LN
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.d_model = d_model

    def forward(self, images: torch.Tensor, mode: str = "grid") -> dict:
        feat = self.backbone.extract(images, mode="grid")  # (B, N, D)
        x = self.pre_norm(self.input_proj(feat) + self.grid_pos)  # (B, N, d_model)
        memory = self.encoder(x)  # (B, N, d_model)
        return {"context": memory, "memory": memory}
