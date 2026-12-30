#!/usr/bin/env python3
"""Nutrition5K 评测脚本：items F1 + 5 字段数值 MSE（结题报告口径）

MSE 在标准化空间计算（train split 统计，schema.NUMERIC_MEAN/STD），并还原为
原始量纲逐字段明细；split 由 --split 参数选择（val / test，默认 val）。

与 scripts/eval.py --route vlm 的区别：
  - 本脚本在标准化空间计算 MSE（消除量纲差异影响），eval.py 在原始量纲计算
  - 本脚本支持逐 checkpoint 评测 + 保存预测 JSON，便于选最优 checkpoint
  - 本脚本可独立运行（不依赖 DataLoader），直接读 LLaMA-Factory 格式数据集

用法（在 NN-DL-Course-Design/ 目录下运行）：
    python scripts/evaluate_nutrition.py --lora_adapter ./output/qwen_vl_lora/checkpoint-584
    python scripts/evaluate_nutrition.py --lora_adapter ./output/qwen_vl_lora --split test
    python scripts/evaluate_nutrition.py --lora_adapter ./output/qwen_vl_lora --limit 8  # 冒烟
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.task2.schema import NUMERIC_FIELDS, NUMERIC_MEAN, NUMERIC_STD, MealRecord
from metrics.meal_metrics import items_f1


def parse_meal_record(text: str) -> MealRecord | None:
    """模型输出 JSON 字符串 -> MealRecord（拍平 items + clamp）。解析失败返回 None。"""
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    # items 拍平：[{"name":..,"weight_g":..}] -> list[str]（MealRecord 契约）
    names = []
    for it in parsed.get("items", []):
        if isinstance(it, dict):
            name = it.get("name")
            if name:
                names.append(str(name))
        elif isinstance(it, str):
            names.append(it)
    parsed["items"] = names
    return MealRecord.from_dict(parsed).clamp_nonneg()


def main() -> None:
    p = argparse.ArgumentParser(description="Nutrition5K LoRA 模型评测（items F1 + 标准化 MSE）")
    p.add_argument("--lora_adapter", required=True,
                   help="LoRA adapter 路径（checkpoint 目录或合并后的 adapter 目录）")
    p.add_argument("--base_model", default="./model/Qwen2.5-VL-7B-Instruct",
                   help="基座模型路径（默认 ./model/Qwen2.5-VL-7B-Instruct）")
    p.add_argument("--data_file", default=None,
                   help="评测数据 JSON 路径（默认 ./.cache/llamafactory/nutrition5k_{split}.json）")
    p.add_argument("--image_base", default="..",
                   help="图像路径根目录（默认 ..，即项目根目录）")
    p.add_argument("--split", choices=["val", "test"], default="val",
                   help="评测 split（默认 val）")
    p.add_argument("--limit", type=int, default=None,
                   help="只评测前 N 条（冒烟测试用）")
    p.add_argument("--batch_size", type=int, default=32,
                   help="推理 batch size（默认 32）")
    p.add_argument("--max_new_tokens", type=int, default=512,
                   help="最大生成 token 数（默认 512）")
    p.add_argument("--output", default=None,
                   help="预测结果输出 JSON 路径（默认 ./output/predictions_{split}.json）")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    code_root = Path(__file__).resolve().parent.parent

    # ---------- 确定数据文件路径 ----------
    if args.data_file:
        data_file = Path(args.data_file)
    else:
        data_file = code_root / ".cache" / "llamafactory" / f"nutrition5k_{args.split}.json"
    if not data_file.exists():
        raise FileNotFoundError(f"评测数据文件不存在: {data_file}\n"
                                 f"请先运行 scripts/build_lora_dataset.py 生成数据集")

    output_path = Path(args.output) if args.output else code_root / "output" / f"predictions_{args.split}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    image_base = Path(args.image_base)
    if not image_base.is_absolute():
        image_base = code_root.parent / image_base

    # ---------- 加载模型 ----------
    from transformers import AutoProcessor, AutoModelForVision2Seq
    from peft import PeftModel

    print("Loading model and processor...")
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    processor.tokenizer.padding_side = "left"
    processor.padding_side = "left"
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model = AutoModelForVision2Seq.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    ).eval()
    model = PeftModel.from_pretrained(model, args.lora_adapter).eval()

    # ---------- 读取评测数据 ----------
    with open(data_file, encoding="utf-8") as f:
        val_data = json.load(f)
    print(f"Loaded {len(val_data)} {args.split} samples.")

    if args.limit:
        val_data = val_data[:args.limit]
        print(f"--limit set, using first {len(val_data)} samples.")

    # ---------- 批量生成 ----------
    all_prompts = []
    all_images = []
    all_references = []

    for item in val_data:
        messages = item["messages"]
        user_msg = messages[0]
        assistant_msg = messages[1]

        image_path = (item.get("images") or [""])[0]
        if image_path and not image_path.startswith("/"):
            image_path = str(image_base / image_path)

        reference = assistant_msg["content"]
        all_prompts.append(user_msg["content"])
        all_images.append(image_path)
        all_references.append(reference)

    predictions = []
    for i in tqdm(range(0, len(all_prompts), args.batch_size), desc="Generating"):
        batch_prompts = all_prompts[i:i + args.batch_size]
        batch_images = all_images[i:i + args.batch_size]

        images_pil = []
        for path in batch_images:
            try:
                images_pil.append(Image.open(path).convert("RGB"))
            except Exception as e:
                print(f"Warning: cannot load {path}: {e}")
                images_pil.append(Image.new("RGB", (224, 224)))

        texts = [
            processor.apply_chat_template(
                [{"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt.replace("<image>", "")},
                ]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in batch_prompts
        ]

        inputs = processor(
            text=texts,
            images=images_pil,
            padding=True,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=processor.tokenizer.pad_token_id,
            )

        gen_ids = outputs[:, inputs["input_ids"].shape[1]:]
        decoded = processor.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        for gen in decoded:
            predictions.append(gen.strip())

    assert len(predictions) == len(all_references)

    # ---------- 计算指标 ----------
    print("\nComputing metrics...")

    pred_records, ref_records = [], []
    for ref, pred in zip(all_references, predictions):
        r_ref = parse_meal_record(ref)
        r_pred = parse_meal_record(pred)
        if r_ref is not None and r_pred is not None:
            ref_records.append(r_ref)
            pred_records.append(r_pred)

    skipped = len(all_references) - len(ref_records)
    if skipped:
        print(f"Warning: {skipped} samples skipped (JSON 解析失败，成对剔除)。")

    # items_F1：token 级 micro-F1
    _f1 = items_f1([p.items for p in pred_records], [r.items for r in ref_records])
    avg_f1 = _f1["items_F1"]

    # 5 字段 MSE：标准化空间计算，还原量纲后另附逐字段明细
    _std = np.array(NUMERIC_STD, dtype=np.float64)
    _mean = np.array(NUMERIC_MEAN, dtype=np.float64)

    def _field_values(records):
        return np.array([[getattr(r, f) for f in NUMERIC_FIELDS] for r in records], dtype=np.float64)

    pred_arr = _field_values(pred_records)
    ref_arr = _field_values(ref_records)
    sq_err = (pred_arr - ref_arr) ** 2

    mse_std = float(((sq_err / _std ** 2).sum(axis=0) / len(ref_arr)).mean())
    mse_raw = sq_err.sum(axis=0) / len(ref_arr)

    # ---------- 打印结果 ----------
    print("\n========== Evaluation Results ==========")
    print(f"Split: {args.split}")
    print(f"LoRA adapter: {args.lora_adapter}")
    print(f"F1 (items, token级): {avg_f1:.4f}")
    print(f"MSE (5字段均值, 标准化空间): {mse_std:.4f}")
    print("原始量纲逐字段 MSE（还原量纲，供分析用）:")
    for i, f in enumerate(NUMERIC_FIELDS):
        print(f"  {f}: {mse_raw[i]:.2f}")
    print(f"Samples:    {len(all_references)}")
    print(f"Valid MSE pairs: {len(ref_records)} (skipped {skipped})")
    print("========================================")

    # 保存预测结果
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"references": all_references, "predictions": predictions}, f, indent=2)
    print(f"Predictions saved to {output_path}")


if __name__ == "__main__":
    main()