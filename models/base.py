"""模型与数据的接口契约（架构骨架核心）。

本文件定义所有模块必须遵循的接口。王语晨、严宇豪在此契约下各自实现
自己的编码器 / 解码器；罗伊负责的训练 / 评测 / 联调只依赖这些接口，
不依赖具体实现 —— 这是把"联调痛苦"前置消解的关键。

契约一览：
  VisionBackbone : 图像骨干（同一 ResNet，global/grid 两种表示）
  ImageEncoder   : 把骨干输出转成解码器上下文（抽象基类）
  CaptionDecoder : 文本解码器（抽象基类）
  CaptionModel   : 端到端图文描述模型（抽象基类）
  CaptioningDataset : 标准化数据集（统一返回 dict）
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

import torch
import torch.nn as nn
from torch.utils.data import Dataset


@runtime_checkable
class VisionBackbone(Protocol):
    """图像骨干网络契约。

    两套模型共用同一个 ResNet，仅取层不同：
      - mode='global' -> 整体表示 (B, D)，供模型1（CNN 整体表示 + GRU）
      - mode='grid'   -> 网格/局部表示 (B, N, D)，供模型3（网格 + Transformer）
    """

    def extract(self, images: torch.Tensor, mode: str = "global") -> torch.Tensor:
        """images: (B,3,H,W) -> (B,D) 或 (B,N,D)。"""
        ...


class ImageEncoder(nn.Module, ABC):
    """把骨干输出转换为解码器上下文。子类实现具体映射。"""

    @abstractmethod
    def forward(self, images: torch.Tensor, mode: str = "global") -> dict:
        """返回 dict，至少含 'context'（解码器输入）。

        - 模型1: context 为 (B, D) 向量
        - 模型3: context 为 (B, N, D) 序列（可额外含 'memory' 供 cross-attn）
        """
        raise NotImplementedError


class CaptionDecoder(nn.Module, ABC):
    """文本解码器基类。子类实现 forward / generate。"""

    @abstractmethod
    def forward(
        self, context: torch.Tensor, captions: torch.Tensor | None = None
    ) -> torch.Tensor:
        """context: 编码器输出；captions: (B, L) 词索引（Teacher Forcing）。

        返回词表 logits，形状 (B, L, V) 或 (B, L-1, V)。
        """
        raise NotImplementedError

    @abstractmethod
    def generate(
        self, context: torch.Tensor, max_len: int = 30, beam_size: int = 1, **kwargs
    ) -> torch.Tensor:
        """自回归生成描述，返回 (B, L) 的 token id 张量（不含 <bos>，至 <eos> 或 max_len）。

        字符串解码由上层（ImageCaptionModel）借助 Vocabulary 完成。
        """
        raise NotImplementedError


class CaptionModel(nn.Module, ABC):
    """端到端图文描述模型基类。组合 backbone + encoder + decoder。"""

    @abstractmethod
    def forward(
        self, images: torch.Tensor, captions: torch.Tensor | None = None
    ) -> torch.Tensor:
        """训练时用：返回 logits。"""
        raise NotImplementedError

    @abstractmethod
    def generate(self, images: torch.Tensor, **kwargs) -> list[str]:
        """推理时用：返回句子列表。"""
        raise NotImplementedError


class CaptioningDataset(Dataset):
    """标准化数据集接口（继承 torch Dataset）。

    要求子类 __getitem__ 返回统一 dict：
      训练样本: {'image': Tensor(3,H,W) 已归一化, 'caption': str 或 LongTensor(L)}
      评测样本: {'image_id': int, 'image': Tensor, 'reference': list[str] (>=1 句)}
    __len__ 返回样本数。
    """

    def __getitem__(self, idx):  # noqa: D401
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError
