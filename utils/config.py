# -*- coding: utf-8 -*-
"""配置工具：用 dataclass 定义统一配置 schema，并从 yaml 加载/保存。

每个实验一份 yaml 放在 configs/ 下；训练脚本用 load_config 读入。

本次融合新增字段（全部带默认值，旧 yaml 无需改动）：
  骨干    arch / pretrained / finetune_backbone / backbone_lr
  结构    dropout / gru_layers / enc_layers / dec_layers / nhead / ff_dim
  训练    label_smoothing / grad_clip / use_amp / scheduler /
          early_stop_patience / eval_every / min_freq
  生成    length_penalty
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
    data_root: str = ""          # 数据集根目录（含 annotations.json 与 images/）
    batch_size: int = 64
    num_workers: int = 4
    max_caption_len: int = 32    # Caption 截断/填充长度
    max_item_len: int = 40       # 任务二膳食清单 token 上限（与 MealHead 生成上限对齐）
    min_freq: int = 5            # 词表最小词频（Food-500 Cap 建议 2，演示数据 1）

    # ---- 模型 ----
    model_type: str = "cnn_gru"  # 'cnn_gru' | 'grid_transformer'
    embed_dim: int = 512         # 词/特征嵌入维度
    vocab_size: int = 0          # 由 vocab 构建时回填
    arch: str = "resnet50"       # ResNet 骨干结构
    pretrained: bool = True      # 是否加载 ImageNet 预训练权重
    finetune_backbone: bool = False  # False=冻结骨干只训解码器；True=端到端微调
    backbone_lr: float = 1e-5    # 微调时骨干的独立学习率
    dropout: float = 0.1
    gru_layers: int = 1          # 模型1 GRU 层数
    enc_layers: int = 3          # 模型3 Transformer 编码器层数
    dec_layers: int = 3          # 模型3 Transformer 解码器层数
    nhead: int = 8
    ff_dim: int = 2048

    # ---- 训练 ----
    lr: float = 3e-4             # 解码器/编码投影学习率
    epochs: int = 30
    teacher_forcing_ratio: float = 1.0  # 1.0=纯 TF，<1 混合自回归
    weight_decay: float = 0.0
    label_smoothing: float = 0.1     # 词级交叉熵标签平滑
    grad_clip: float = 5.0           # 梯度范数裁剪
    use_amp: bool = True             # GPU 上自动混合精度（CPU 自动关闭）
    scheduler: str = "plateau"       # 'plateau'=ReduceLROnPlateau | 'none'
    early_stop_patience: int = 6     # 验证损失连续 N 轮不下降则早停（0=关闭）
    eval_every: int = 5              # 每多少轮在验证集上跑一次指标评测

    # ---- 生成 ----
    max_len: int = 30            # 生成最大长度
    beam_size: int = 3           # 1=贪心，>1=束搜索
    length_penalty: float = 1.0  # GNMT 式长度惩罚指数（1.0=不惩罚，0.7 常用）

    # ---- 评测（作业要求至少 3 个；CIDEr-D 为加项，无 Java 依赖）----
    metrics: list = field(default_factory=lambda: ["BLEU", "ROUGE-L", "CIDEr-D"])

    # ---- 路线 B（VLM 微调）----
    vlm_base_model: str = ""           # Qwen2.5-VL 基座模型路径
    vlm_adapter: str = ""              # LoRA adapter checkpoint 路径
    vlm_batch_size: int = 32           # VLM 推理批大小
    vlm_max_new_tokens: int = 192      # VLM 生成最大 token 数

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str | Path) -> Config:
    """从 yaml 加载配置。

    未出现的字段用 Config 默认值；yaml 里出现 schema 外的键时打印警告并忽略
    （避免有人改了 yaml 字段名导致整组人训练脚本崩溃，联调更稳）。
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    valid = set(Config.__dataclass_fields__)
    unknown = [k for k in data if k not in valid]
    if unknown:
        print(f"[load_config] 警告：{path} 含未知配置项，已忽略：{unknown}")
    return Config(**{k: v for k, v in data.items() if k in valid})


def save_config(cfg: Config, path: str | Path) -> None:
    """把当前配置写回 yaml（用于记录实验超参）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, allow_unicode=True, sort_keys=False)
