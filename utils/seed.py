"""随机种子工具：保证实验可复现。"""
from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """固定 Python / numpy / torch 的随机种子。

    deterministic=True 时进一步开启 CUDA 确定性算法（会拖慢训练，
    仅在需要严格可复现的消融实验时打开）。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True
