"""通用小模块：正弦位置编码与 Transformer 组件（编码器/解码器共用）。"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """标准正弦位置编码，加到 (B, L, d_model) 上。"""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)].to(x.device)
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """多头注意力（Scaled Dot-Product Attention）。

    输入/输出均为 (B, L, d_model)；mask 为 bool 张量，True 表示该位置
    禁止参与注意力；need_weights=True 时额外返回注意力权重 (B, H, Lq, Lk)。
    """

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % nhead == 0, "d_model 必须能被 nhead 整除"
        self.d_model = d_model
        self.nhead = nhead
        self.d_k = d_model // nhead
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None, need_weights: bool = False):
        B, Lq, _ = q.shape
        # 线性投影并按多头切分：(B, L, d) -> (B, H, L, d_k)
        qh = self.w_q(q).view(B, Lq, self.nhead, self.d_k).transpose(1, 2)
        kh = self.w_k(k).view(B, k.size(1), self.nhead, self.d_k).transpose(1, 2)
        vh = self.w_v(v).view(B, v.size(1), self.nhead, self.d_k).transpose(1, 2)
        # 缩放点积注意力：softmax(QK^T / sqrt(d_k)) V
        scores = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))
        attn = self.attn_drop(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, vh)  # (B, H, Lq, d_k)
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        out = self.w_o(out)  # 拼回多头并做输出投影
        return (out, attn) if need_weights else out


class FeedForward(nn.Module):
    """位置前馈网络：Linear -> ReLU -> Dropout -> Linear。"""

    def __init__(self, d_model: int, dim_feedforward: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, dim_feedforward)
        self.fc2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.dropout(torch.relu(self.fc1(x))))


class TransformerEncoderLayer(nn.Module):
    """Transformer 编码器层：自注意力 + 前馈网络，各带残差连接与 LayerNorm（post-LN）。"""

    def __init__(self, d_model: int, nhead: int,
                 dim_feedforward: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ffn = FeedForward(d_model, dim_feedforward, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        x = self.norm1(x + self.drop1(self.self_attn(x, x, x, mask=src_mask)))
        x = self.norm2(x + self.drop2(self.ffn(x)))
        return x


class TransformerDecoderLayer(nn.Module):
    """Transformer 解码器层：masked 自注意力 + 对编码器输出的 cross-attention
    + 前馈网络，三个子层各带残差连接与 LayerNorm。"""

    def __init__(self, d_model: int, nhead: int,
                 dim_feedforward: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.cross_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ffn = FeedForward(d_model, dim_feedforward, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.drop3 = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
        x = self.norm1(x + self.drop1(self.self_attn(x, x, x, mask=tgt_mask)))
        x = self.norm2(x + self.drop2(self.cross_attn(x, memory, memory, mask=memory_mask)))
        x = self.norm3(x + self.drop3(self.ffn(x)))
        return x


class TransformerEncoder(nn.Module):
    """Transformer 编码器：N 层编码器层堆叠。"""

    def __init__(self, d_model: int, nhead: int, num_layers: int = 3,
                 dim_feedforward: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, src_mask=None):
        for layer in self.layers:
            x = layer(x, src_mask)
        return x


class TransformerDecoder(nn.Module):
    """Transformer 解码器主干：N 层解码器层堆叠（不含词嵌入与输出投影）。"""

    def __init__(self, d_model: int, nhead: int, num_layers: int = 3,
                 dim_feedforward: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
        for layer in self.layers:
            x = layer(x, memory, tgt_mask, memory_mask)
        return x
