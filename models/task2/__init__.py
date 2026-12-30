"""任务二模型包：固定契约 + 结构化头 + VLM 适配接口。"""
from models.task2.build import build_task2_model
from models.task2.json_head import MealHead, Task2CaptionModel
from models.task2.qwen_adapter import QwenNutritionAdapter
from models.task2.schema import (
    FIELD_META,
    MealRecord,
    NUMERIC_FIELDS,
    meal_numeric_to_tensor,
    tensor_to_meal_numeric,
)
from models.task2.vlm_adapter import DummyVLMAdapter, VLMAdapter

__all__ = [
    "MealRecord",
    "NUMERIC_FIELDS",
    "FIELD_META",
    "meal_numeric_to_tensor",
    "tensor_to_meal_numeric",
    "MealHead",
    "Task2CaptionModel",
    "build_task2_model",
    "VLMAdapter",
    "DummyVLMAdapter",
    "QwenNutritionAdapter",
]
