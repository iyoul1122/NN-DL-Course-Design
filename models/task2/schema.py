"""任务二固定输出契约：结构化膳食记录 MealRecord。

字段（作业规定，顺序固定）：
  items: list[str]              食物原料名称（可空）
  total_weight_g: float         总重量 (g)
  total_calories_kcal: float    总热量 (kcal)
  protein_g / fat_g / carbohydrate_g: float   三大营养素 (g)

这是任务二两条对比路线（任务一 caption 模型 + 头 / 微调 VLM）的统一输出，
评测（F1 + MSE）只认 MealRecord。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import torch

NUMERIC_FIELDS = [
    "total_weight_g", "total_calories_kcal", "protein_g", "fat_g", "carbohydrate_g",
]

# 数值标准化参数：仅由 train split (2338 条 nutrition5k 样本) 统计得到，
# 避免量纲差异（热量 ~248 vs 脂肪 ~12）使 MSE 被热量单一字段主导。
# 训练损失在标准化空间计算，评测与汇报时由 denormalize_numeric 还原到原始量纲。
NUMERIC_MEAN = (213.596236, 247.671600, 17.202438, 12.316168, 19.443413)
NUMERIC_STD = (163.831110, 223.079889, 20.185088, 13.521229, 23.308640)

FIELD_META = {
    "total_weight_g": {"unit": "g", "min": 0.0},
    "total_calories_kcal": {"unit": "kcal", "min": 0.0},
    "protein_g": {"unit": "g", "min": 0.0},
    "fat_g": {"unit": "g", "min": 0.0},
    "carbohydrate_g": {"unit": "g", "min": 0.0},
}


@dataclass
class MealRecord:
    items: list[str] = field(default_factory=list)
    total_weight_g: float = 0.0
    total_calories_kcal: float = 0.0
    protein_g: float = 0.0
    fat_g: float = 0.0
    carbohydrate_g: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @staticmethod
    def from_dict(d: dict) -> "MealRecord":
        return MealRecord(
            items=list(d.get("items", []) or []),
            total_weight_g=float(d.get("total_weight_g", 0.0) or 0.0),
            total_calories_kcal=float(d.get("total_calories_kcal", 0.0) or 0.0),
            protein_g=float(d.get("protein_g", 0.0) or 0.0),
            fat_g=float(d.get("fat_g", 0.0) or 0.0),
            carbohydrate_g=float(d.get("carbohydrate_g", 0.0) or 0.0),
        )

    def clamp_nonneg(self) -> "MealRecord":
        for f in NUMERIC_FIELDS:
            setattr(self, f, max(0.0, float(getattr(self, f))))
        return self


def meal_numeric_to_tensor(record: "MealRecord") -> torch.Tensor:
    return torch.tensor([getattr(record, f) for f in NUMERIC_FIELDS], dtype=torch.float)


def normalize_numeric(nums: torch.Tensor) -> torch.Tensor:
    """原始量纲 -> 标准化空间（用于训练损失与数据层目标）。"""
    mean = torch.tensor(NUMERIC_MEAN, dtype=nums.dtype, device=nums.device)
    std = torch.tensor(NUMERIC_STD, dtype=nums.dtype, device=nums.device)
    return (nums - mean) / std


def denormalize_numeric(nums: torch.Tensor) -> torch.Tensor:
    """标准化空间 -> 原始量纲（用于 MealRecord 输出与评测汇报）。"""
    mean = torch.tensor(NUMERIC_MEAN, dtype=nums.dtype, device=nums.device)
    std = torch.tensor(NUMERIC_STD, dtype=nums.dtype, device=nums.device)
    return nums * std + mean


def tensor_to_meal_numeric(nums) -> dict:
    out = {}
    for i, f in enumerate(NUMERIC_FIELDS):
        v = nums[i]
        if hasattr(v, "detach"):  # 剥离计算图，避免 float() 警告
            v = v.detach()
        out[f] = float(v)
    return out
