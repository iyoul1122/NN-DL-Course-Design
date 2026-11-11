"""设备工具：统一解析运行设备。"""
from __future__ import annotations

import torch


def get_device(prefer_cuda: bool = True) -> torch.device:
    """返回运行设备。prefer_cuda=False 时强制 CPU。"""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def auto_device() -> torch.device:
    """根据 Config.device 字段（'auto'/'cuda'/'cpu'）解析设备。"""
    return get_device()
