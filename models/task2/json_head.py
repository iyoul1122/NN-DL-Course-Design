"""任务二结构化头（参考实现）：视觉上下文 -> MealRecord。

对应"任务一 caption 模型 + adapter"路线（路线 A）：复用任务一图像编码器得到
context，再接本头预测结构化字段。
  - 数值字段：回归 MLP（对应 MSE 评测）
  - items：轻量 GRU 生成食物名 token 序列，按 <eos> 切成多条（对应 F1 评测）

机制由任务二负责人在接口下实现/替换；本文件给出可跑通参考。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from models.base import ImageEncoder
from models.task2.schema import (
    MealRecord, NUMERIC_FIELDS, denormalize_numeric, tensor_to_meal_numeric,
)


class MealHead(nn.Module):
    """把池化后的视觉向量映射为 MealRecord 的张量形式。"""

    def __init__(self, context_dim: int, item_vocab_size: int,
                 item_embed_dim: int = 256, hidden_dim: int = 256,
                 max_item_len: int = 40, bos_idx: int = 1, eos_idx: int = 2):
        super().__init__()
        self.num_head = nn.Sequential(
            nn.Linear(context_dim, 256), nn.ReLU(), nn.Linear(256, len(NUMERIC_FIELDS))
        )
        self.item_embed = nn.Embedding(item_vocab_size, item_embed_dim)
        self.item_gru = nn.GRU(item_embed_dim + context_dim, hidden_dim, batch_first=True)
        self.item_fc = nn.Linear(hidden_dim, item_vocab_size)
        self.max_item_len = max_item_len
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx

    @staticmethod
    def pool_context(context: dict) -> torch.Tensor:
        ctx = context["context"]  # (B, D) 或 (B, N, D)
        if ctx.dim() == 3:
            ctx = ctx.mean(dim=1)
        return ctx

    def forward(self, context_vec: torch.Tensor, item_tokens: torch.Tensor | None = None):
        nums = self.num_head(context_vec)  # (B, 5)
        if item_tokens is None:
            return {"nums": nums}
        emb = self.item_embed(item_tokens)  # (B, L, E)
        ctx_exp = context_vec.unsqueeze(1).expand(-1, emb.size(1), -1)
        out, _ = self.item_gru(torch.cat([emb, ctx_exp], dim=-1))
        return {"nums": nums, "item_logits": self.item_fc(out)}  # (B, L, V)

    def generate_items(self, context_vec: torch.Tensor) -> torch.Tensor:
        B, device = context_vec.size(0), context_vec.device
        tokens = torch.full((B, 1), self.bos_idx, dtype=torch.long, device=device)
        hidden = None
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        prev_eos = torch.zeros(B, dtype=torch.bool, device=device)
        for _ in range(self.max_item_len):
            emb = self.item_embed(tokens[:, -1:].squeeze(1))
            gru_in = torch.cat([emb, context_vec], dim=-1).unsqueeze(1)
            out, hidden = self.item_gru(gru_in, hidden)
            nxt = self.item_fc(out.squeeze(1)).argmax(dim=-1, keepdim=True)
            # 连续两个 <eos>（空 item）视为清单结束：已结束的行恒输出 <eos>
            cur_eos = nxt.squeeze(1) == self.eos_idx
            finished = finished | (prev_eos & cur_eos)
            nxt = torch.where(finished.unsqueeze(1),
                              torch.full_like(nxt, self.eos_idx), nxt)
            prev_eos = nxt.squeeze(1) == self.eos_idx
            tokens = torch.cat([tokens, nxt], dim=1)
        return tokens[:, 1:]  # (B, L) 含 <eos> 分隔

    def predict(self, context_vec: torch.Tensor, vocab_decode=None) -> list[MealRecord]:
        # 数值头输出在标准化空间，还原到原始量纲后再构造 MealRecord 供评测与汇报
        nums = denormalize_numeric(self.num_head(context_vec))
        ids = self.generate_items(context_vec)
        records = []
        for b in range(nums.size(0)):
            rec = MealRecord(**tensor_to_meal_numeric(nums[b]))
            items, cur = [], []
            for tid in ids[b].tolist():
                if tid == self.eos_idx:
                    if cur and vocab_decode is not None:
                        items.append(" ".join(vocab_decode(cur)))
                    cur = []
                else:
                    cur.append(tid)
            if cur and vocab_decode is not None:
                items.append(" ".join(vocab_decode(cur)))
            rec.items = items
            records.append(rec.clamp_nonneg())
        return records


class Task2CaptionModel(nn.Module):
    """任务二路线 A：任务一 caption 模型（编码器）+ MealHead。"""

    def __init__(self, encoder: ImageEncoder, meal_head: MealHead, mode: str = "global"):
        super().__init__()
        self.encoder = encoder
        self.meal_head = meal_head
        self.mode = mode

    def forward(self, images: torch.Tensor, item_tokens: torch.Tensor | None = None):
        vec = MealHead.pool_context(self.encoder(images, mode=self.mode))
        return self.meal_head(vec, item_tokens)

    def predict_meal(self, images: torch.Tensor, vocab_decode=None) -> list[MealRecord]:
        vec = MealHead.pool_context(self.encoder(images, mode=self.mode))
        return self.meal_head.predict(vec, vocab_decode)
