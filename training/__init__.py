"""训练包：解码工具 + 训练器 + RL 训练器。"""
from training.decode import beam_search, generate_captions, greedy_decode, sample_decode
from training.rl_trainer import RLTrainer, composite_reward
from training.trainer import CaptionTrainer

__all__ = [
    "beam_search", "generate_captions", "greedy_decode", "sample_decode",
    "CaptionTrainer", "RLTrainer", "composite_reward",
]
