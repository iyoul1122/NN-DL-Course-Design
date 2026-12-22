# -*- coding: utf-8 -*-
"""端到端图文描述模型组合 + 构造器。

ImageCaptionModel 把 encoder + decoder 组合起来，统一 forward/generate；
generate 借助 Vocabulary 把 token id 解码成字符串（满足 CaptionModel 契约）。
build_model(cfg, vocab) 按 cfg.model_type 产出两套作业要求的模型之一：
- 'cnn_gru'           -> GlobalEncoder + GRUDecoder（模型1）
- 'grid_transformer'  -> SequenceEncoder + TransformerDecoder（模型3）

本次融合：build_model 从 Config 读取骨干与结构超参（arch / pretrained /
finetune_backbone / 层数 / dropout 等），全部带默认值，旧 yaml 无需改动即可加载。
"""
from __future__ import annotations

import torch

from models.base import CaptionModel
from models.decoders.gru_decoder import GRUDecoder
from models.decoders.transformer_decoder import TransformerDecoder
from models.encoders.global_encoder import GlobalEncoder
from models.encoders.sequence_encoder import SequenceEncoder
from utils.config import Config
from data.vocab import Vocabulary


class ImageCaptionModel(CaptionModel):
    def __init__(self, encoder, decoder, vocab: Vocabulary, mode: str = "global"):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.vocab = vocab
        self.mode = mode

    def forward(self, images: torch.Tensor, captions=None) -> torch.Tensor:
        enc_out = self.encoder(images, mode=self.mode)
        return self.decoder(enc_out, captions)

    def generate(self, images: torch.Tensor, **kwargs) -> list[str]:
        enc_out = self.encoder(images, mode=self.mode)
        kwargs.setdefault("bos_idx", self.vocab.bos_idx)
        kwargs.setdefault("eos_idx", self.vocab.eos_idx)
        kwargs.setdefault("pad_idx", self.vocab.pad_idx)
        ids = self.decoder.generate(enc_out, **kwargs)  # (B, L)
        return [" ".join(self.vocab.decode(row.tolist())) for row in ids]


def build_model(cfg: Config, vocab: Vocabulary) -> ImageCaptionModel:
    """按 cfg.model_type 构造模型。vocab 提供词表大小与解码。

    骨干：cfg.finetune_backbone=False（默认）时 ResNet 整体冻结为固定特征
    提取器（BN 恒 eval），只训练编码投影与解码器；True 时端到端微调，
    训练器会给骨干参数单独使用 cfg.backbone_lr 的较小学习率。
    """
    d = cfg.embed_dim
    common = dict(
        arch=getattr(cfg, "arch", "resnet50"),
        pretrained=bool(getattr(cfg, "pretrained", True)),
        finetune_backbone=bool(getattr(cfg, "finetune_backbone", False)),
    )
    dropout = float(getattr(cfg, "dropout", 0.1))

    if cfg.model_type == "cnn_gru":
        encoder = GlobalEncoder(embed_dim=d, **common)
        decoder = GRUDecoder(
            vocab_size=len(vocab), embed_dim=d, hidden_dim=d, context_dim=d,
            num_layers=int(getattr(cfg, "gru_layers", 1)), dropout=dropout,
        )
        mode = "global"
    elif cfg.model_type == "grid_transformer":
        encoder = SequenceEncoder(
            d_model=d, num_layers=int(getattr(cfg, "enc_layers", 3)),
            nhead=int(getattr(cfg, "nhead", 8)),
            dim_feedforward=int(getattr(cfg, "ff_dim", 2048)),
            dropout=dropout, **common,
        )
        decoder = TransformerDecoder(
            vocab_size=len(vocab), d_model=d,
            num_layers=int(getattr(cfg, "dec_layers", 3)),
            nhead=int(getattr(cfg, "nhead", 8)),
            dim_feedforward=int(getattr(cfg, "ff_dim", 2048)),
            dropout=dropout, max_len=int(getattr(cfg, "max_caption_len", 32)),
        )
        mode = "grid"
    else:
        raise ValueError(f"未知的 model_type: {cfg.model_type}")
    return ImageCaptionModel(encoder, decoder, vocab, mode=mode)
