"""配置工具：用 dataclass 定义统一配置 schema，并从 yaml 加载/保存。

每个实验一份 yaml 放在 configs/ 下；训练脚本用 load_config 读入。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class Config:
    # ---- 实验 ----
    exp_name: str = "exp"
    seed: int = 42
    device: str = "auto"  # 'auto' | 'cuda' | 'cpu'

    # ---- 数据 ----
    data_root: str = ""          # 数据集根目录（Food-500 Cap / 教学云平台）
    batch_size: int = 64
    num_workers: int = 4
    max_caption_len: int = 32    # Caption 截断/填充长度
    max_item_len: int = 40       # 任务二膳食清单 token 上限（与 MealHead 生成上限对齐）

    # ---- 模型 ----
    model_type: str = "cnn_gru"  # 'cnn_gru' | 'grid_transformer'
    embed_dim: int = 512         # 词/特征嵌入维度
    vocab_size: int = 0          # 由 vocab 构建时回填

    # ---- 训练 ----
    lr: float = 1e-4
    epochs: int = 30
    teacher_forcing_ratio: float = 1.0  # 1.0=纯 TF，<1 混合自回归
    weight_decay: float = 0.0

    # ---- 生成 ----
    max_len: int = 30            # 生成最大长度
    beam_size: int = 3

    # ---- 评测（作业要求至少 3 个，采用列表前三个）----
    metrics: list = field(default_factory=lambda: ["BLEU", "METEOR", "ROUGE-L"])

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str | Path) -> Config:
    """从 yaml 加载配置，未出现的字段用 Config 默认值。"""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return Config(**data)


def save_config(cfg: Config, path: str | Path) -> None:
    """把当前配置写回 yaml（用于记录实验超参）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, allow_unicode=True, sort_keys=False)
