# -*- coding: utf-8 -*-
"""GRU 解码器：模型1（CNN 整体表示 + GRU）使用。

结构（Show and Tell 风格）：
  图像整体特征 --Linear+tanh--> 各层 GRU 的初始隐状态 h0
  训练：一次 GRU 前向跑完整个输入序列（Teacher Forcing，无 Python 逐步循环）
  推理：逐步自回归，每步输入上一步的预测词，句子在首个 <eos> 处截断

本次融合（相对骨架版的改进）：
  * 初始隐状态由图像特征生成（替代全零初始化），图像信息直接注入语言模型，
    是 Show-and-Tell / NIC 的经典做法；
  * Teacher Forcing 改为单次序列 GRU 调用，替代逐时间步 Python 循环（快约 L 倍）；
  * 贪心生成增加"已结束序列填 <pad> + 首个 <eos> 截断"，修复骨架版在
    <eos> 之后继续生成、多余词混入句子的 bug。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from models.base import CaptionDecoder


def _ctx_tensor(context) -> torch.Tensor:
    """兼容 dict（契约格式）与裸张量两种上下文传入方式。"""
    return context["context"] if isinstance(context, dict) else context


class GRUDecoder(CaptionDecoder):
    def __init__(self, vocab_size: int, embed_dim: int = 512, hidden_dim: int = 512,
                 context_dim: int = 512, num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers=num_layers,
                          batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        # 上下文向量 -> 各层 GRU 初始隐状态（Show and Tell 的做法）
        self.img2hidden = nn.Linear(context_dim, num_layers * hidden_dim)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

    def _init_hidden(self, context: torch.Tensor) -> torch.Tensor:
        """context: (B, D) -> (num_layers, B, H)。"""
        h = torch.tanh(self.img2hidden(context))            # (B, layers*H)
        return (h.view(-1, self.num_layers, self.hidden_dim)
                 .permute(1, 0, 2).contiguous())

    def forward(self, context, captions: torch.Tensor) -> torch.Tensor:
        """Teacher Forcing：captions 为解码输入（含 <bos>，不含末位目标）。

        context: dict 或 (B, D) 张量；captions: (B, L_in)。
        返回 (B, L_in, V)，第 i 步 logits 对应目标 captions[i+1]。
        """
        ctx = _ctx_tensor(context)
        hidden = self._init_hidden(ctx)
        emb = self.dropout(self.embedding(captions))        # (B, L, E)
        out, _ = self.gru(emb, hidden)                      # (B, L, H)
        return self.fc(out)                                 # (B, L, V)

    @torch.no_grad()
    def generate(self, context, max_len: int = 30, beam_size: int = 1,
                 bos_idx: int = 1, eos_idx: int = 2, pad_idx: int = 0,
                 **kwargs) -> torch.Tensor:
        """贪心自回归生成，返回 (B, L) token id（不含 <bos>，首个 <eos> 处截断）。"""
        ctx = _ctx_tensor(context)
        B, device = ctx.size(0), ctx.device
        hidden = self._init_hidden(ctx)
        tokens = torch.full((B, 1), bos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        for _ in range(max_len):
            emb = self.dropout(self.embedding(tokens[:, -1:]))       # (B, 1, E)
            out, hidden = self.gru(emb, hidden)                      # (B, 1, H)
            nxt = self.fc(out.squeeze(1)).argmax(dim=-1, keepdim=True)  # (B, 1)
            nxt = nxt.masked_fill(finished.unsqueeze(-1), pad_idx)   # 已结束填 <pad>
            tokens = torch.cat([tokens, nxt], dim=1)
            finished |= nxt.squeeze(-1) == eos_idx
            if bool(finished.all()):
                break
        seq = tokens[:, 1:]                                          # 去掉 <bos>
        # 首 <eos> 截断（<eos> 之后即使有词也不计入句子）
        for b in range(B):
            eos_pos = (seq[b] == eos_idx).nonzero(as_tuple=False)
            if eos_pos.numel() > 0:
                seq[b, eos_pos[0, 0] + 1:] = pad_idx
        return seq
