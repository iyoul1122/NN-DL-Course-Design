# -*- coding: utf-8 -*-
"""图像骨干：CNNBackbone（同一 ResNet，global/grid 双模式）。

模型1 用 mode='global' 取整体表示；模型3 用 mode='grid' 取空间网格表示。
这是"整体 vs 局部表示"对照实验统一落点。

本次融合的修复：
  * freeze_stages>0 时，被冻结阶段（尤其 BatchNorm）恒保持 eval 态。
    BN 的 running statistics 在 train() 前向中会被更新，若冻结的 BN 仍处于
    train 态，特征会随训练漂移，破坏 ImageNet 预训练分布 —— 固定特征提取器
    的标准做法是"参数 requires_grad=False + BN 恒 eval"。
  * 覆盖 train() 实现上述行为；注意不能在其中调用 self.eval()（会递归）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision

from models.base import VisionBackbone

_OUT_DIM = {
    "resnet18": 512, "resnet34": 512,
    "resnet50": 2048, "resnet101": 2048, "resnet152": 2048,
}

_STAGES = ("stem", "layer1", "layer2", "layer3", "layer4")


def _load_resnet(arch: str, pretrained: bool) -> nn.Module:
    """兼容新旧 torchvision 权重 API。"""
    try:
        weights = (
            getattr(torchvision.models, f"{arch}_Weights").IMAGENET1K_V1
            if pretrained else None
        )
        return getattr(torchvision.models, arch)(weights=weights)
    except Exception:
        return getattr(torchvision.models, arch)(pretrained=pretrained)


class CNNBackbone(nn.Module):
    """ResNet 骨干，剥离分类头，保留到 layer4 的特征提取。"""

    FREEZE_ALL = len(_STAGES)  # 冻结全部阶段（=固定特征提取器）

    def __init__(self, arch: str = "resnet50", pretrained: bool = True,
                 freeze_stages: int = 0):
        super().__init__()
        base = _load_resnet(arch, pretrained)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.out_dim = _OUT_DIM.get(arch, 2048)
        self.freeze_stages = int(freeze_stages)
        self.freeze(self.freeze_stages)

    def freeze(self, stages: int) -> None:
        """冻结前 stages 个阶段（stem..layer4 共 5 个，全部冻结传 FREEZE_ALL）。"""
        self.freeze_stages = int(stages)
        for name in _STAGES[: min(self.freeze_stages, len(_STAGES))]:
            for p in getattr(self, name).parameters():
                p.requires_grad = False

    def train(self, mode: bool = True) -> "CNNBackbone":
        """被冻结的阶段恒保持 eval（防止 BN 统计量漂移）。"""
        super().train(mode)
        if mode:
            for name in _STAGES[: min(self.freeze_stages, len(_STAGES))]:
                getattr(self, name).eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.stem(images)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)  # (B, D, h, w)
        return x

    def extract(self, images: torch.Tensor, mode: str = "global") -> torch.Tensor:
        feat = self.forward(images)
        if mode == "global":
            return torch.nn.functional.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)  # (B, D)
        # grid: (B, D, h, w) -> (B, h*w, D)
        B, D, h, w = feat.shape
        return feat.flatten(2).transpose(1, 2)
