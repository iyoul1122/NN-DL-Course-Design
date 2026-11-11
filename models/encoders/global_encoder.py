"""整体表示编码器：模型1（CNN 整体表示 + GRU）使用。

把 CNNBackbone 的全局向量投影到 embed_dim，作为 GRU 解码器的上下文。
"""
from __future__ import annotations

import torch.nn as nn

from models.backbones.cnn_backbone import CNNBackbone
from models.base import ImageEncoder


class GlobalEncoder(ImageEncoder):
    def __init__(self, backbone=None, embed_dim: int = 512, arch: str = "resnet101",
                 pretrained: bool = True):
        super().__init__()
        self.backbone = backbone or CNNBackbone(arch=arch, pretrained=pretrained)
        self.proj = nn.Linear(self.backbone.out_dim, embed_dim)

    def forward(self, images: torch.Tensor, mode: str = "global") -> dict:
        feat = self.backbone.extract(images, mode="global")  # (B, D)
        return {"context": self.proj(feat)}  # (B, embed_dim)
