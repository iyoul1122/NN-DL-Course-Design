# -*- coding: utf-8 -*-
"""Transformer 解码器：模型3（网格表示 + Transformer 编码器 + 解码器）使用。

masked self-attention（因果掩码）+ 对 SequenceEncoder.memory 的 cross-attention。

本次融合（相对骨架版的改进）：
  * TransformerDecoderLayer 使用 norm_first=True（Pre-LN），训练更稳定；
  * Teacher Forcing 增加 tgt_key_padding_mask（屏蔽 <pad>），序列内
    padding 位置不再干扰注意力；
  * 词嵌入乘 sqrt(d_model) 后再加正弦位置编码（原论文标准做法）；
  * 贪心生成增加"已结束序列填 <pad> + 首个 <eos> 截断"，修复骨架版在
    <eos> 之后继续生成、多余词混入句子的 bug。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from models.base import CaptionDecoder
from models.modules import PositionalEncoding


def _ctx_tensor(context) -> torch.Tensor:
    """兼容 dict（契约格式）与裸张量两种上下文传入方式。"""
    return context["context"] if isinstance(context, dict) else context


class TransformerDecoder(CaptionDecoder):
    def __init__(self, vocab_size: int, d_model: int = 512, num_layers: int = 3,
                 nhead: int = 8, dim_feedforward: int = 2048, dropout: float = 0.1,
                 max_len: int = 64, pad_idx: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        layer = nn.TransformerDecoderLayer(
            d_model, nhead, dim_feedforward, dropout,
            batch_first=True, norm_first=True,  # Pre-LN
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers)
        self.fc = nn.Linear(d_model, vocab_size)
        self.d_model = d_model
        self.pad_idx = pad_idx

    @staticmethod
    def _causal_mask(L: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=1)

    def _decode_prefix(self, memory: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """对整个前缀解码，返回每步 logits (B, t, V)。"""
        tgt = self.pos_enc(self.embedding(ids) * math.sqrt(self.d_model))
        tgt_mask = self._causal_mask(ids.size(1), ids.device)
        tgt_pad_mask = ids == self.pad_idx                   # <pad> 不参与注意力
        out = self.decoder(tgt, memory, tgt_mask=tgt_mask,
                           tgt_key_padding_mask=tgt_pad_mask)
        return self.fc(out)

    def forward(self, context, captions: torch.Tensor) -> torch.Tensor:
        """Teacher Forcing：captions 为解码输入（含 <bos>）。

        context: dict 或 (B, N, E) 张量；captions: (B, L_in)。
        返回 (B, L_in, V)。
        """
        memory = _ctx_tensor(context)
        return self._decode_prefix(memory, captions)

    @torch.no_grad()
    def generate(self, context, max_len: int = 30, beam_size: int = 1,
                 bos_idx: int = 1, eos_idx: int = 2, pad_idx: int = 0,
                 **kwargs) -> torch.Tensor:
        """贪心自回归生成，返回 (B, L) token id（不含 <bos>，首个 <eos> 处截断）。

        注：beam_size>1 的束搜索由 training/decode.beam_search 统一实现
        （复用本类的 forward 逐步扩展前缀），此处只负责贪心。
        """
        memory = _ctx_tensor(context)
        B, device = memory.size(0), memory.device
        tokens = torch.full((B, 1), bos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        for _ in range(max_len):
            logits = self._decode_prefix(memory, tokens)     # (B, t, V)
            nxt = logits[:, -1].argmax(dim=-1, keepdim=True)  # (B, 1)
            nxt = nxt.masked_fill(finished.unsqueeze(-1), pad_idx)
            tokens = torch.cat([tokens, nxt], dim=1)
            finished |= nxt.squeeze(-1) == eos_idx
            if bool(finished.all()):
                break
        seq = tokens[:, 1:]                                  # 去掉 <bos>
        for b in range(B):                                   # 首 <eos> 截断
            eos_pos = (seq[b] == eos_idx).nonzero(as_tuple=False)
            if eos_pos.numel() > 0:
                seq[b, eos_pos[0, 0] + 1:] = pad_idx
        return seq
