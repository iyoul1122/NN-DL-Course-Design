# 图像描述生成（FoodLens）—— 课设代码库

基于编解码框架的食物图像描述生成 + 结构化膳食记录。本仓库为**统一代码框架**：
三个人在同一套接口契约下并行开发，由架构负责人统一训练 / 评测 / 联调。

---

## 1. 项目目标

围绕**食物图像**这一垂直场景，实现两类深度学习任务与选做增强：

| 任务 | 内容 | 数据集 |
|------|------|--------|
| 任务一 | 食物图像 → 自然语言描述（Image Captioning） | Food-500 Cap |
| 任务二 | 食物图像 → 结构化膳食 JSON（原料 + 重量 + 热量 + 营养素） | Nutrition5K |
| 选做 | ① RL 优化描述指标（SCST）② LLM-as-Judge | —— |
### 任务一两条模型路线
- **模型1（CNN + GRU，Show-and-Tell 风格）**：ResNet-50 整体表示 + GRU 逐词解码。
- **模型3（Grid + Transformer）**：ResNet-50 网格表示（保留空间结构）+ Transformer 编码器/解码器。

### 任务二两条路线
- **路线A**：任务一 caption 模型 + `MealHead` 结构化输出头。
- **路线B**：微调多模态预训练模型（`VLMAdapter` 适配 Qwen2.5-VL）。

---

## 2. 项目架构

### 2.1 目录结构

```
code/
├── configs/      # 每实验一份 yaml（task1_cnn_gru / task1_grid_transformer / task2 / task2_demo）
├── data/         # vocab / transforms / datasets / build 工厂 / meal_dataset
├── models/
│   ├── backbones/   # CNNBackbone（global/grid 双模式）
│   ├── encoders/    # 整体表示编码器 / 网格序列编码器
│   ├── decoders/    # GRU 解码器 / Transformer 解码器
│   ├── task2/       # schema / json_head / vlm_adapter / build
│   └── base.py      # ★ 接口契约（所有模块都遵守）
├── metrics/      # caption_metrics / meal_metrics
├── training/     # trainer / decode / rl_trainer
├── eval/         # evaluate 统一入口 / llm_judge（LLM-as-Judge）
├── utils/        # logger / seed / device / config
├── webapp/       # Flask 演示网页（本地选图 → 生成描述）
└── scripts/      # train_task1 / train_task2 / eval / eval_llm_judge / make_meal_demo_data
```

### 2.2 核心接口契约（`models/base.py`）

| 契约 | 类型 | 作用 |
| --- | --- | --- |
| `VisionBackbone` | Protocol | 图像骨干，`extract(img, mode)` 返回整体或网格表示 |
| `ImageEncoder` | ABC | 把骨干输出转成解码器上下文 |
| `CaptionDecoder` | ABC | 文本解码，`forward` / `generate` |
| `CaptionModel` | ABC | 端到端模型，`forward` / `generate` |
| `CaptioningDataset` | Dataset | 统一返回 dict（训练 / 评测两种格式） |

实现者只需在各自模块里继承上述基类；训练与评测统一调用接口，不感知具体模型，
从而实现并行开发与低成本的联调。

### 2.3 整体架构清单

| 步骤 | 内容 | 关键交付 / 接口 |
|---|---|---|
| 1 | 基础层 | `utils/`（logger / seed / device / config）、`models/base.py` 接口契约 |
| 2 | 数据层（任务一） | `data/vocab.py`、`transforms.py`、`datasets.py`（Food500CapDataset）、`build.py`（build_dataloaders） |
| 3 | 模型层（任务一） | `backbones/cnn_backbone.py`（global/grid 双模式）、`encoders/`、`decoders/`、`caption_model.py`（build_model：cnn_gru / grid_transformer） |
| 4 | 任务二层 | `task2/schema.py`（MealRecord）、`json_head.py`（MealHead / Task2CaptionModel）、`vlm_adapter.py`、`build.py` |
| 5 | 指标层 | `caption_metrics.py`（BLEU / ROUGE-L / CIDEr-D）、`meal_metrics.py`（items_f1 / numeric_mse） |
| 6 | 训练层 + 评测层 | `training/decode.py`（greedy/beam/sample）、`trainer.py`（CaptionTrainer + scheduled sampling）、`rl_trainer.py`（RLTrainer / SCST）；`eval/evaluate.py`、`eval/llm_judge.py` |
| 7 | 脚本层 + 配置 | `scripts/train_task1.py` / `train_task2.py` / `eval.py` / `eval_llm_judge.py`；`configs/*.yaml`；`webapp/` 演示系统 |

---

## 3. 项目实现细节

### 3.1 数据层
- 数据由 `food500_task1_data.zip` 手动上传解压，按任务归类到 `dataset/task1/` 与
  `dataset/task2/`（任务一 Food-500 Cap / 任务二 Nutrition5K），已内置 train/val/test
  划分、目录/文件名统一小写、train/test 重叠图剔除；
- `build_dataloaders` 词频阈值参数化（`cfg.min_freq`）；
- 任务二数值字段标准化（均值/方差由 train split 统计），避免量纲差异使 MSE 被单一字段主导。

### 3.2 模型层（严格遵守 `models/base.py` 契约）
- `CNNBackbone`：修复冻结骨干时 BatchNorm 统计量漂移的问题（冻结阶段恒 eval）；
- `GlobalEncoder + GRUDecoder`（模型1）：Show-and-Tell 风格——图像特征生成 GRU
  初始隐状态；Teacher Forcing 单次序列前向；
- `SequenceEncoder + TransformerDecoder`（模型3）：**可学习 2D 网格位置编码**
  + **Pre-LN**（norm_first）+ tgt padding 掩码 + 词嵌入缩放；
- 两个解码器的贪心生成统一加"已结束序列填 `<pad>` + 首个 `<eos>` 截断"，
  修复骨架版 `<eos>` 之后继续生成、多余词混入句子的 bug；
- `build_model` 支持 `arch / finetune_backbone / 层数 / dropout` 等配置项；
- 任务二 `MealHead`：5 个数值字段回归 MLP + items 清单轻量 GRU 逐 token 生成，
  修复了 item 过度生成问题（数据层追加终止 `<eos>` + 生成端连续两个 `<eos>` 停止）。

### 3.3 训练层（`training/trainer.py`，全部可配置、默认值向后兼容）
- AMP 混合精度（GPU 自动启用）、梯度范数裁剪；
- 骨干分组学习率：`finetune_backbone=true` 时骨干单独用 `backbone_lr`（1e-5）；
- ReduceLROnPlateau + 早停 + **best.pt（按验证损失）**/ last.pt 双检查点；
- 新增 `validate_loss`（每轮验证损失，调度与早停依据；指标评测按
  `eval_every` 间隔进行，避免每轮束搜索拖慢训练）；
- 修复 scheduled sampling 每步重复前向 encoder 的性能问题；
- 选做①：`training/rl_trainer.py` 实现 Self-Critical Sequence Training（SCST），
  以 BLEU / ROUGE-L / CIDEr-D 均值作为 reward 直接优化评测指标。

### 3.4 指标与解码层
- `caption_metrics`：**统一分词口径**（预测与参考都先 tokenize，修复参考句带
  标点导致 BLEU/ROUGE 系统性低估）、输出 BLEU-1~4 全部、新增 **CIDEr-D**；
- `beam_search` 增加 **GNMT 式长度惩罚**（`length_penalty`，修复短句偏置）；
- 选做②：`eval/llm_judge.py` 实现 LLM-as-Judge（准确性/流畅度/相关性三维打分，
  支持 OpenAI 兼容接口 / z-ai CLI / 离线启发式兜底三种后端 + 批量模式抗限流）。

### 3.5 演示系统（`webapp/`）
- Flask 后端 `/predict` 接口，多模型懒加载缓存，支持模型1/模型3 切换；
- 前端原生 HTML + JavaScript，上传图片 → beam search 推理 → 展示描述与膳食记录。

---

## 4. 阶段更新说明

> 按开发时间线记录，便于追溯各阶段的交付与变更。

### 阶段 1：骨架搭建
建立统一接口契约（`models/base.py`）与整体分层结构，确定三个人并行开发的分工与
约定（顶层绝对导入、`code/` 目录下运行、评测栈不依赖 JVM）。

### 阶段 2：任务一联调
完成任务一两条模型路线（模型1 CNN+GRU、模型3 Grid+Transformer）的实现与训练/评测
增强，接口契约不变。数据层完成去重、泄漏剔除、大小写统一；训练层补齐 AMP、
分组学习率、双检查点、验证损失；指标层统一分词口径并加入 CIDEr-D。

### 阶段 3：任务二 + 选做
- 任务二路线A：打通 `train_task2.py` 全流程，修复 MealHead item 过度生成问题，
  补充演示数据生成器（`make_meal_demo_data.py`）以便无全量数据冒烟；
- 选做②：实现 LLM-as-Judge 评测模块（`eval/llm_judge.py` + `scripts/eval_llm_judge.py`，
  三维打分、三后端、批量模式）；
- 任务二路线B：微调 Qwen2.5-VL-7B（QLoRA），逐 checkpoint 选优。

### 阶段 4：网页演示
搭建 Flask 演示系统（`webapp/`），支持本地选图 → 生成描述，并加模型切换下拉框
对比模型1/模型3，用于课程答辩与成果展示。

### 阶段 5：选做① SCST 强化学习
- `training/rl_trainer.py`：在 RLTrainer 骨架上补齐 SCST 三处关键实现——
  **逐样本奖励**（`entity_f1_reward` 词级实体 F1、`cider_reward` 逐样本 CIDEr-D，
  `get_reward_fn` 按名选择；旧句群级 `composite_reward` 保留兼容）、
  **采样序列补 `<bos>`**（修复首 token 无梯度）、**NLL 目标保留 `<eos>`**（防止
  "停止"行为被训飞）；
- `scripts/train_rl.py`：训练入口——加载交叉熵权重 → 测试集评基线 → SCST
  （采样 reward 减 greedy 基线为优势）→ 按验证集 CIDEr-D 选最优 →
  输出前后对比 `outputs/<exp>/metrics_rl.json`；
- 配置：`configs/task1_rl.yaml`（正式，reward 可选 entity_f1 / cider / composite）
  与 `configs/task1_rl_demo.yaml`（演示，CPU 几分钟）。

```bash
# 正式（AutoDL，需先用 task1_cnn_gru.yaml 训出交叉熵基线）
python scripts/train_rl.py --config configs/task1_rl.yaml
```

---

## 快速开始

### 0. 环境
```bash
pip install -r requirements.txt
```

### 1. 准备数据（Food-500 Cap）
数据已打包为 `food500_task1_data.zip`，解压后按任务归类到 `dataset/` 目录
（任务一 `dataset/task1/`，任务二 `dataset/task2/`），与配置 `data_root` 对齐：

```bash
# 任务一数据：dataset/task1/{images, annotations.json}
unzip -q -o food500_task1_data.zip
# -> dataset/task1/images/（24695 张，494 类）+ dataset/task1/annotations.json
```

### 2. 训练任务一（GPU）
```bash
python scripts/train_task1.py --config configs/task1_cnn_gru.yaml
python scripts/train_task1.py --config configs/task1_grid_transformer.yaml
```

### 3. 单独评测某个 checkpoint
```bash
python scripts/eval.py --task task1 --config configs/task1_grid_transformer.yaml \
    --checkpoint outputs/task1_grid_transformer/best.pt
```

### 4. 训练任务二
```bash
# 正式：Nutrition5K 全量数据 + 骨干微调
python scripts/train_task2.py --config configs/task2.yaml
# 演示：无全量数据时先造合成菜子集冒烟
python scripts/make_meal_demo_data.py
python scripts/train_task2.py --config configs/task2_demo.yaml
```

### 5. LLM-as-Judge 评测
```bash
python scripts/eval_llm_judge.py --predictions outputs/eval_<实验名>/predictions_test.json \
    --backend openai --batch-size 20
```

### 6. 网页演示
```bash
python webapp/app.py
# 浏览器打开 http://127.0.0.1:5000
```

### 训练要点
- 默认**冻结 ResNet-50 骨干**（固定特征提取器，BN 恒 eval），只训练编码投影
  与解码器；`finetune_backbone: true` 端到端微调，骨干自动用 `backbone_lr`
  的小学习率，正式实验建议开启。
- 训练用 Teacher-Forcing + 词级交叉熵（ignore `<pad>`、label smoothing 0.1）、
  梯度裁剪 5.0、ReduceLROnPlateau 自动降 lr、验证损失连续若干轮不下降早停。
- 生成端：`beam_size: 5` + GNMT 长度惩罚 0.7（贪心可设 1）。
- 对比实验固定同一 `annotations.json` 与词表缓存，保证公平。

### 约定
- **导入约定**：所有模块内部用**顶层绝对导入**（`from data / models / utils / training / eval / metrics`），运行脚本时把 `code/` 加到 `sys.path`（脚本已自动处理）。
- **运行位置**：脚本在 **`code/` 目录下**执行，使 `configs` 里的 `data_root` 正确解析到各任务的数据目录（`dataset/task1` / `dataset/task2`）。
- **评测栈不依赖 JVM**：BLEU / ROUGE-L / CIDEr-D 走 pycocoevalcap 纯 Python 实现。

---

## About
课程：神经网络与深度学习课程设计。数据集 Food-500 Cap（ACM MM 2023），
24,700 张食物图像、494 类；图片源自 ISIA Food-500。
