"""VLM→JSON 适配器接口（任务二路线 B，由严宇豪负责微调的多模态预训练模型）。

契约：任何微调后的 VLM 实现 VLMAdapter.predict_meal(images) -> list[MealRecord]。
具体模型（BLIP / OFA / GIT / Qwen-VL 等）与结构化生成方式由负责人决定，
只要返回 MealRecord，就与路线 A（caption 模型 + 头）统一评测。
DummyVLMAdapter 供无 VLM 时跑通流水线自测。
"""
from __future__ import annotations

import abc

import torch

from models.task2.schema import MealRecord


class VLMAdapter(abc.ABC):
    @abc.abstractmethod
    def predict_meal(self, images: torch.Tensor) -> list[MealRecord]:
        """输入批图像 (B, 3, H, W)，输出每条记录的 MealRecord 列表。"""
        raise NotImplementedError


class DummyVLMAdapter(VLMAdapter):
    """占位实现：返回全零、空 items 的记录，供无 VLM 时跑通流水线。"""

    def predict_meal(self, images: torch.Tensor) -> list[MealRecord]:
        return [MealRecord() for _ in range(images.size(0))]
