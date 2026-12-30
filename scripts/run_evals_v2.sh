#!/bin/bash
# v2 重训后逐 checkpoint 评测（报告口径：items F1 + 标准化 5 字段 MSE）
#
# 用法（在 NN-DL-Course-Design/ 目录下运行）：
#   bash scripts/run_evals_v2.sh
#
# 环境变量：
#   LORA_DIR  — LoRA checkpoint 根目录（默认 ./output/qwen_vl_lora）
#   SPLIT     — 评测 split（默认 val）
#   BASE_MODEL — 基座模型路径（默认 ./model/Qwen2.5-VL-7B-Instruct）

set -e

LORA_DIR="${LORA_DIR:-./output/qwen_vl_lora}"
SPLIT="${SPLIT:-val}"
BASE_MODEL="${BASE_MODEL:-./model/Qwen2.5-VL-7B-Instruct}"

for ckpt in 146 292 438 584 730 876; do
  echo "=== Evaluating checkpoint-$ckpt ($(date +%H:%M:%S)) ==="
  python scripts/evaluate_nutrition.py \
    --lora_adapter "${LORA_DIR}/checkpoint-${ckpt}" \
    --base_model "${BASE_MODEL}" \
    --split "${SPLIT}" \
    --output "./output/predictions_v2_c${ckpt}.json" 2>&1 | tail -25
  echo "checkpoint-$ckpt exit=$?"
done
echo "=== ALL DONE ($(date +%H:%M:%S)) ==="