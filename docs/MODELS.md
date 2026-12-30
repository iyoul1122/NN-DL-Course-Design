# 模型资产说明与恢复指南

> 本文档说明路线 B（Qwen2.5-VL LoRA 微调）涉及的模型资产、存放位置及恢复方式。

---

## 一、模型清单

| 资产 | 类型 | 保存位置 | 说明 |
|---|---|---|---|
| Qwen2.5-VL-7B-Instruct | 基座模型（≈16GB） | 魔搭官方仓库 `Qwen/Qwen2.5-VL-7B-Instruct` | 未做任何修改，直接从官方拉取 |
| nutrition5k LoRA adapter（正式版） | 训练产物（≈93MB） | 魔搭 `aaabb122/qwen25vl-nutrition5k-lora` | 全量训练 876 步 / 3 epoch，loss 0.90→0.39 已收敛 |
| nutrition5k LoRA adapter（20 步冒烟版） | 训练产物 | 未上传 | 仅验证训练流程，可用 `configs/qwen_vl_lora_test.yaml` 复现 |

## 二、项目内保留的文件

```
NN-DL-Course-Design/
├── configs/
│   ├── qwen_vl_lora.yaml           # 正式训练配置（含断点续训说明）
│   ├── qwen_vl_lora_test.yaml      # 20 步冒烟训练配置
│   └── task2_vlm.yaml              # 框架内 VLM 评测配置
├── scripts/
│   ├── build_lora_dataset.py       # jsonl → LLaMA-Factory ShareGPT 数据集转换
│   ├── evaluate_nutrition.py       # 独立评测脚本（标准化空间 MSE + 逐 checkpoint 评测）
│   ├── run_evals_v2.sh             # 批量逐 checkpoint 评测
│   ├── eval.py                     # 框架统一评测（--route vlm）
│   └── prepare_meal_data.py        # jsonl → meal_annotations.json（路线 A/B 共用）
├── models/task2/
│   ├── qwen_adapter.py             # QwenNutritionAdapter（框架内版，路径参数化）
│   ├── vlm_adapter.py              # VLMAdapter 抽象契约
│   └── schema.py                   # MealRecord 数据结构
├── metrics/
│   └── meal_metrics.py             # items F1 + numeric MSE
└── routeB_model/
    └── checkpoint-584/             # LoRA adapter 权重文件
```

## 三、下次如何拉取模型

### 1. 拉取基座模型（约 16GB）

```bash
pip install modelscope
modelscope download --model Qwen/Qwen2.5-VL-7B-Instruct --local_dir ./model/Qwen2.5-VL-7B-Instruct
```

### 2. 拉取训练好的 LoRA adapter（约 93MB）

```bash
modelscope download --model aaabb122/qwen25vl-nutrition5k-lora --local_dir ./output/qwen_vl_lora
```

> 若未登录魔搭，先执行 `modelscope login` 输入 AccessToken（用户中心 → 访问令牌）。

### 3. 验证可用

```bash
# 冒烟验证（8 条）
python scripts/evaluate_nutrition.py --lora_adapter ./output/qwen_vl_lora --limit 8

# 全量评测
python scripts/evaluate_nutrition.py --lora_adapter ./output/qwen_vl_lora

# 框架统一评测
python scripts/eval.py --task task2 --route vlm \
  --config configs/task2_vlm.yaml \
  --checkpoint ./output/qwen_vl_lora
```

### 4. 继续训练（可选）

```bash
# 先构建数据集
python scripts/build_lora_dataset.py --ann_root ../annotations --out_dir ./.cache/llamafactory

# 使用 LLaMA-Factory 训练
llamafactory-cli train configs/qwen_vl_lora.yaml
```

训练配置已就绪：断点续训开启、tokenization 缓存复用、每 50 步保存 checkpoint。

### 5. 逐 checkpoint 评测选优

```bash
bash scripts/run_evals_v2.sh
```

## 四、上次训练的参考指标

- 输出格式正确率：99.5%（412/414）
- ROUGE-L：0.6022 / 食物名 F1：0.5611
- 重量中位误差：110.5g（MSE 受离群样本影响大，建议看中位数）

## 五、注意事项

- 基座模型和 LoRA adapter 不在代码仓库中保存，统一从魔搭恢复
- `routeB_model/checkpoint-584/` 是本地保留的 LoRA 权重副本
- 魔搭 AccessToken 有效期有限，失效时到 用户中心 → 访问令牌 重新生成