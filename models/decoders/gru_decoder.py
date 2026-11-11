"""GRU 解码器：模型1（CNN 整体表示 + GRU）使用。

对编码上下文做注意力（整体表示为单向量，退化为向量注意力），逐时间步 GRU 生成。
训练用 Teacher Forcing；推理用贪心解码（beam 搜索在 training/decode 步补充）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base import CaptionDecoder


class GRUDecoder(CaptionDecoder):
    def __init__(self, vocab_size: int, embed_dim: int = 512, hidden_dim: int = 512,
                 context_dim: int = 512, num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.attn = nn.Linear(context_dim + hidden_dim, 1)
        self.gru = nn.GRU(embed_dim + context_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def _attend(self, hidden: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        # hidden: (B, H) ; context: (B, N, D)
        hidden_exp = hidden.unsqueeze(1).expand(-1, context.size(1), -1)
        energy = self.attn(torch.cat([context, hidden_exp], dim=-1)).squeeze(-1)  # (B, N)
        attn = F.softmax(energy, dim=-1).unsqueeze(-1)
        return (attn * context).sum(dim=1)  # (B, D)

    def forward(self, context: dict, captions: torch.Tensor) -> torch.Tensor:
        ctx = context["context"]
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(1)  # (B,1,D) 单向量注意力
        B = ctx.size(0)
        emb = self.embedding(captions)  # (B, L, E)
        outputs, hidden = [], None
        for t in range(emb.size(1)):
            if hidden is None:
                hidden = torch.zeros(self.gru.num_layers, B, self.gru.hidden_size,
                                     device=ctx.device)
            attn_ctx = self._attend(hidden[-1], ctx)
            gru_in = torch.cat([emb[:, t], attn_ctx], dim=-1).unsqueeze(1)
            out, hidden = self.gru(gru_in, hidden)
            outputs.append(self.fc(self.dropout(out.squeeze(1))).unsqueeze(1))
        return torch.cat(outputs, dim=1)  # (B, L, V)

    def generate(self, context: dict, max_len: int = 30, beam_size: int = 1,
                 bos_idx: int = 1, eos_idx: int = 2, **kwargs) -> torch.Tensor:
        ctx = context["context"]
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(1)
        B, device = ctx.size(0), ctx.device
        hidden = torch.zeros(self.gru.num_layers, B, self.gru.hidden_size, device=device)
        tokens = torch.full((B, 1), bos_idx, dtype=torch.long, device=device)
        ended = torch.zeros(B, dtype=torch.bool, device=device)
        for _ in range(max_len):
            attn_ctx = self._attend(hidden[-1], ctx)
            gru_in = torch.cat([self.embedding(tokens[:, -1:]).squeeze(1), attn_ctx], dim=-1).unsqueeze(1)
            out, hidden = self.gru(gru_in, hidden)
            nxt = self.fc(self.dropout(out.squeeze(1))).argmax(dim=-1, keepdim=True)
            tokens = torch.cat([tokens, nxt], dim=1)
            ended |= (nxt.squeeze(-1) == eos_idx)
            if ended.all():
                break
        return tokens[:, 1:]  # (B, L) 不含 <bos>
