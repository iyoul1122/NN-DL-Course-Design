# -*- coding: utf-8 -*-
"""整体表示编码器：模型1（CNN 整体表示 + GRU）使用。

把 CNNBackbone 的全局向量投影到 embed_dim，作为 GRU 解码器的上下文。

本次融合：
  * 新增 finetune_backbone 开关 —— False 时整条骨干冻结为固定特征提取器
    （freeze_stages=FREEZE_ALL，BN 恒 eval）；True 时端到端微调，
    建议在训练器里给骨干单独配更小的学习率（cfg.backbone_lr）。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from models.backbones.cnn_backbone import CNNBackbone
from models.base import ImageEncoder


class GlobalEncoder(ImageEncoder):
    def __init__(self, backbone=None, embed_dim: int = 512, arch: str = "resnet50",
                 pretrained: bool = True, finetune_backbone: bool = False):
        super().__init__()
        if backbone is None:
            backbone = CNNBackbone(
                arch=arch, pretrained=pretrained,
                freeze_stages=0 if finetune_backbone else CNNBackbone.FREEZE_ALL,
            )
        self.backbone = backbone
        self.proj = nn.Linear(self.backbone.out_dim, embed_dim)

    def forward(self, images: torch.Tensor, mode: str = "global") -> dict:
        feat = self.backbone.extract(images, mode="global")  # (B, D)
        return {"context": self.proj(feat)}  # (B, embed_dim)
