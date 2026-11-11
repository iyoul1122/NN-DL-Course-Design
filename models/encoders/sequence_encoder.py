"""网格序列编码器：模型3（网格表示 + Transformer 编码器）使用。

CNNBackbone 取网格特征 (B, N, D) -> 投影 + 位置编码 -> TransformerEncoder -> memory。
memory 作为 TransformerDecoder 的 cross-attention 源。
"""
from __future__ import annotations

import torch.nn as nn

from models.backbones.cnn_backbone import CNNBackbone
from models.base import ImageEncoder
from models.modules import PositionalEncoding


class SequenceEncoder(ImageEncoder):
    def __init__(self, backbone=None, d_model: int = 512, num_layers: int = 3,
                 nhead: int = 8, dim_feedforward: int = 2048, dropout: float = 0.1,
                 arch: str = "resnet101", pretrained: bool = True):
        super().__init__()
        self.backbone = backbone or CNNBackbone(arch=arch, pretrained=pretrained)
        self.input_proj = nn.Linear(self.backbone.out_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.d_model = d_model

    def forward(self, images: torch.Tensor, mode: str = "grid") -> dict:
        feat = self.backbone.extract(images, mode="grid")  # (B, N, D)
        x = self.pos_enc(self.input_proj(feat))            # (B, N, d_model)
        memory = self.encoder(x)                           # (B, N, d_model)
        return {"context": memory, "memory": memory}
