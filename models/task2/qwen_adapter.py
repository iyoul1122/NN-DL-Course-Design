"""Qwen2.5-VL Nutrition LoRA -> 课设契约 VLMAdapter 适配器（路线 B）。

弥合课设框架（NN-DL-Course-Design）与微调管线的偏差：
  1. items 拍平：[{"name":..,"weight_g":..}] -> list[str]（MealRecord 契约）
  2. 输入形式：契约签名收 (B,3,H,W) Tensor；Qwen 走 processor 动态预处理，
     故本实现接收图像路径列表或 PIL Image 列表（对契约签名的有意豁免）。

用法：
    from models.task2.qwen_adapter import QwenNutritionAdapter
    adapter = QwenNutritionAdapter(
        lora_adapter="path/to/checkpoint-584",
        base_model="path/to/Qwen2.5-VL-7B-Instruct",
    )
    records = adapter.predict_meal(["images/val/dish_xxx.png", ...])
"""
from __future__ import annotations

import json
from typing import Sequence

import torch
from PIL import Image

from models.task2.schema import MealRecord
from models.task2.vlm_adapter import VLMAdapter

PROMPT = "<image>请识别图中食物，输出其总重量、热量及各项营养成分的JSON。"
MAX_NEW_TOKENS = 192


def flatten_items(parsed: dict) -> list[str]:
    """偏差1：把训练格式的 items 拍平为契约要求的 list[str]（仅保留名称）。"""
    names = []
    for it in parsed.get("items", []):
        if isinstance(it, dict):
            name = it.get("name")
            if name:
                names.append(str(name))
        elif isinstance(it, str):
            names.append(it)
    return names


def parse_meal_record(text: str) -> MealRecord | None:
    """模型输出 JSON 字符串 -> MealRecord（拍平 items + clamp）。解析失败返回 None。"""
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    parsed["items"] = flatten_items(parsed)
    return MealRecord.from_dict(parsed).clamp_nonneg()


class QwenNutritionAdapter(VLMAdapter):
    """路线 B：Qwen2.5-VL LoRA 微调模型的 MealRecord 适配器。"""

    def __init__(
        self,
        lora_adapter: str = "",
        base_model: str = "",
        batch_size: int = 32,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.lora_adapter = lora_adapter
        self.base_model = base_model
        self.batch_size = batch_size
        self.device = device
        self._model = None
        self._processor = None

    # ---------- 懒加载（首次调用才占显存） ----------
    def _load(self):
        if self._model is not None:
            return
        from transformers import AutoProcessor, AutoModelForVision2Seq
        from peft import PeftModel

        processor = AutoProcessor.from_pretrained(self.base_model, trust_remote_code=True)
        processor.tokenizer.padding_side = "left"
        processor.padding_side = "left"
        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token

        model = AutoModelForVision2Seq.from_pretrained(
            self.base_model,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        ).eval()
        model = PeftModel.from_pretrained(model, self.lora_adapter).eval()
        self._processor = processor
        self._model = model

    # ---------- 契约实现 ----------
    def predict_meal(self, images) -> list[MealRecord]:
        """images: 图像路径/PIL Image 的列表（见模块 docstring 的契约豁免说明）。

        返回与输入等长的 list[MealRecord]；单条解析失败时返回字段全零的
        MealRecord()（与课设 DummyVLMAdapter 的占位行为一致，保证长度满足
        meal_metrics 的等长断言），并由 last_fail_count 记录失败条数。
        """
        self._load()
        paths: list = []
        for img in images:
            if isinstance(img, str):
                paths.append(img)
            elif isinstance(img, Image.Image):
                paths.append(img)
            else:
                raise TypeError(f"期望图像路径或 PIL Image，得到 {type(img)}")

        records: list[MealRecord | None] = []
        for i in range(0, len(paths), self.batch_size):
            batch = paths[i:i + self.batch_size]
            records.extend(self._generate_batch(batch))

        self.last_fail_count = sum(1 for r in records if r is None)
        return [r if r is not None else MealRecord() for r in records]

    def _generate_batch(self, batch) -> list[MealRecord | None]:
        images_pil = []
        for p in batch:
            img = Image.open(p).convert("RGB") if isinstance(p, str) else p
            images_pil.append(img)

        texts = [
            self._processor.apply_chat_template(
                [{"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": PROMPT.replace("<image>", "")},
                ]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for _ in batch
        ]
        inputs = self._processor(
            text=texts, images=images_pil, padding=True, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                num_beams=1,
                pad_token_id=self._processor.tokenizer.pad_token_id,
            )
        gen_ids = outputs[:, inputs["input_ids"].shape[1]:]
        decoded = self._processor.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        return [parse_meal_record(t.strip()) for t in decoded]