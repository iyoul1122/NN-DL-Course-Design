"""Transformer 解码器：模型3（网格表示 + Transformer 编码器 + 解码器）使用。

masked self-attention + 对 SequenceEncoder.memory 的 cross-attention；
词嵌入与输出投影在本类内完成，Transformer 主干在 models.modules。
训练 Teacher Forcing；推理贪心解码（beam 搜索在 training/decode 步补充）。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from models.base import CaptionDecoder
from models.modules import PositionalEncoding
from models.modules import TransformerDecoder as TransformerDecoderCore


class TransformerDecoder(CaptionDecoder):
    def __init__(self, vocab_size: int, d_model: int = 512, num_layers: int = 3,
                 nhead: int = 8, dim_feedforward: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)
        # 解码器主干（别名导入，避免与本文件的 TransformerDecoder 类同名）
        self.decoder = TransformerDecoderCore(
            d_model, nhead, num_layers, dim_feedforward, dropout
        )
        self.fc = nn.Linear(d_model, vocab_size)
        self.d_model = d_model

    @staticmethod
    def _causal_mask(L: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=1)

    def forward(self, context: dict, captions: torch.Tensor) -> torch.Tensor:
        memory = context["context"]  # (B, N, E)
        tgt = self.pos_enc(self.embedding(captions))  # (B, L, E)
        tgt_mask = self._causal_mask(tgt.size(1), tgt.device)
        out = self.decoder(tgt, memory, tgt_mask=tgt_mask)  # (B, L, E)
        return self.fc(out)  # (B, L, V)

    def generate(self, context: dict, max_len: int = 30, beam_size: int = 1,
                 bos_idx: int = 1, eos_idx: int = 2, **kwargs) -> torch.Tensor:
        memory = context["context"]
        B, device = memory.size(0), memory.device
        tokens = torch.full((B, 1), bos_idx, dtype=torch.long, device=device)
        for _ in range(max_len):
            tgt = self.pos_enc(self.embedding(tokens))
            tgt_mask = self._causal_mask(tokens.size(1), device)
            out = self.decoder(tgt, memory, tgt_mask=tgt_mask)
            nxt = self.fc(out[:, -1]).argmax(dim=-1, keepdim=True)
            tokens = torch.cat([tokens, nxt], dim=1)
            if (nxt.squeeze(-1) == eos_idx).all():
                break
        return tokens[:, 1:]  # (B, L) 不含 <bos>
