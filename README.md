# 图像描述生成（FoodLens）—— 课设代码库
基于编解码框架的食物图像描述生成 + 结构化膳食记录。本仓库为**统一代码框架**：
三个人在同一套接口契约下并行开发，由架构负责人统一训练 / 评测 / 联调。

## 本次更新（任务二评测 + 选做二 LLM-as-Judge）
- **任务二路线 A 评测链路打通**：`train_task2.py` 全链路可跑
  （MSE + item CE 联合损失，按验证集 `numeric_MSE_mean` 选最优权重）；
- **修复 MealHead item 过度生成**：数据层末尾补终止 `<eos>`（空 item），
  生成端识别连续 `<eos>` 停止，不再一律生成到 `max_item_len`
  （演示集 items 精确率 0.056 → 0.208）；
- **任务二骨干策略与任务一对齐**：`build_task2_model` 透传
  `arch / pretrained / finetune_backbone`，微调时骨干自动用 `backbone_lr`
  分组学习率（`configs/task2.yaml` 已开启）；
- **新增任务二演示数据**：`scripts/make_meal_demo_data.py` 生成 240 道合成菜
  （图像内容与膳食字段可学习），无全量数据也能冒烟全链路；
- **选做二 LLM-as-Judge**（`eval/llm_judge.py` + `scripts/eval_llm_judge.py`）：
  大模型按 准确性/流畅度/相关性 三维打分（1~5），支持 OpenAI 兼容接口 /
  `z-ai` CLI / 离线启发式三种后端，带限流退避重试。

任务二冒烟（无需真实数据）：
```bash
python scripts/make_meal_demo_data.py --out demo_data_task2 --num 240
python scripts/train_task2.py --config configs/task2_demo.yaml
```
LLM-as-Judge（对任务一导出的预测打分）：
```bash
python scripts/eval.py --task task1 --config configs/task1_cnn_gru.yaml \
    --checkpoint outputs/task1_cnn_gru/best.pt          # 先导出 predictions_test.json
python scripts/eval_llm_judge.py \
    --predictions outputs/eval_task1_cnn_gru/predictions_test.json \
    --backend cli --batch-size 20                      # 批量模式抗限流；或 --backend openai（见脚本说明）
```

## 本次融合更新（任务一联调版）
在骨架基础上完成任务一两条模型路线的实现与训练/评测增强，接口契约不变：

**数据层**
- 数据由 `food500_task1_data.zip` 手动上传解压，按任务归类到 `dataset/task1/` 与
  `dataset/task2/`（任务一 Food-500 Cap / 任务二 Nutrition5K），已内置 train/val/test
  划分、目录/文件名统一小写、train/test 重叠图剔除；
- `build_dataloaders` 词频阈值参数化（`cfg.min_freq`）。

**模型层**（严格遵守 `models/base.py` 契约）
- `CNNBackbone`：修复冻结骨干时 BatchNorm 统计量漂移的问题（冻结阶段恒 eval）；
- `GlobalEncoder + GRUDecoder`（模型1）：Show-and-Tell 风格——图像特征生成 GRU
  初始隐状态；Teacher Forcing 单次序列前向；
- `SequenceEncoder + TransformerDecoder`（模型3）：**可学习 2D 网格位置编码**
  + **Pre-LN**（norm_first）+ tgt padding 掩码 + 词嵌入缩放；
- 两个解码器的贪心生成统一加"已结束序列填 `<pad>` + 首个 `<eos>` 截断"，
  修复骨架版 `<eos>` 之后继续生成、多余词混入句子的 bug；
- `build_model` 支持 `arch / finetune_backbone / 层数 / dropout` 等配置项。

**训练层**（`training/trainer.py`，全部可配置、默认值向后兼容）
- AMP 混合精度（GPU 自动启用）、梯度范数裁剪；
- 骨干分组学习率：`finetune_backbone=true` 时骨干单独用 `backbone_lr`（1e-5）；
- ReduceLROnPlateau + 早停 + **best.pt（按验证损失）**/ last.pt 双检查点；
- 新增 `validate_loss`（每轮验证损失，调度与早停依据；指标评测按
  `eval_every` 间隔进行，避免每轮束搜索拖慢训练）；
- 修复 scheduled sampling 每步重复前向 encoder 的性能问题。

**指标与解码层**
- `caption_metrics`：**统一分词口径**（预测与参考都先 tokenize，修复参考句带
  标点导致 BLEU/ROUGE 系统性低估）、输出 BLEU-1~4 全部、新增 **CIDEr-D**；
- `beam_search` 增加 **GNMT 式长度惩罚**（`length_penalty`，修复短句偏置）。

## 任务与分工
* **任务一（必做）**：食物图像 → 自然语言描述。数据集 Food-500 Cap。
  + 模型1（王语晨）：CNN 整体表示 + GRU
  + 模型3（严宇豪）：网格表示 + Transformer 编码器/解码器
  + 评测（罗伊）：BLEU + ROUGE-L + CIDEr-D
* **任务二（必做）**：食物图像 → 结构化膳食 JSON。
  + 对比模型 A：任务一 caption 模型（王语晨）
  + 对比模型 B：微调多模态预训练模型（严宇豪）
  + 评测：任务一指标 + F1 + MSE
* **选做**：① RL 优化描述指标（罗伊）② LLM-as-Judge（王语晨）

## 目录结构
```
code/
├── configs/      # 每实验一份 yaml
├── data/         # vocab / transforms / datasets / build 工厂
├── models/
│   ├── backbones/   # CNNBackbone（global/grid 双模式）
│   ├── encoders/    # 整体表示编码器 / 网格序列编码器
│   ├── decoders/    # GRU 解码器 / Transformer 解码器
│   ├── task2/       # schema / json_head / vlm_adapter
│   └── base.py      # ★ 接口契约（所有模块都遵守）
├── metrics/      # caption_metrics / meal_metrics
├── training/     # trainer / decode / rl_trainer
├── eval/         # evaluate 统一入口
├── utils/        # logger / seed / device / config
└── scripts/      # train_task1 / train_task2 / eval
```

## 核心接口契约（`models/base.py`）
| 契约 | 类型 | 作用 |
| --- | --- | --- |
| `VisionBackbone` | Protocol | 图像骨干，`extract(img, mode)` 返回整体或网格表示 |
| `ImageEncoder` | ABC | 把骨干输出转成解码器上下文 |
| `CaptionDecoder` | ABC | 文本解码，`forward` / `generate` |
| `CaptionModel` | ABC | 端到端模型，`forward` / `generate` |
| `CaptioningDataset` | Dataset | 统一返回 dict（训练 / 评测两种格式） |

实现者只需在各自模块里继承上述基类；训练与评测统一调用接口，
不感知具体模型，从而实现并行开发与低成本的联调。

## 整体架构清单

| 步骤 | 内容 | 关键交付 / 接口 |
|---|---|---|
| 1 | 基础层 | `utils/`（logger / seed / device / config）、`models/base.py` 接口契约 |
| 2 | 数据层（任务一） | `data/vocab.py`、`transforms.py`、`datasets.py`（Food500CapDataset）、`build.py`（build_dataloaders） |
| 3 | 模型层（任务一） | `backbones/cnn_backbone.py`（global/grid 双模式）、`encoders/`、`decoders/`、`caption_model.py`（build_model：cnn_gru / grid_transformer） |
| 4 | 任务二层 | `task2/schema.py`（MealRecord）、`json_head.py`（MealHead / Task2CaptionModel）、`vlm_adapter.py` |
| 5 | 指标层 | `caption_metrics.py`（BLEU / ROUGE-L / CIDEr-D）、`meal_metrics.py`（items_f1 / numeric_mse） |
| 6 | 训练层 + 评测层 | `training/decode.py`（greedy/beam/sample）、`trainer.py`（CaptionTrainer + scheduled sampling）、`rl_trainer.py`（RLTrainer / SCST）；`eval/evaluate.py` |
| 7 | 脚本层 + 配置 | `scripts/train_task1.py` / `train_task2.py` / `eval.py`；`configs/*.yaml`；`data/meal_dataset.py`（任务二数据集）+ `build_task2_model` |

### 约定（重要）

- **导入约定**：所有模块内部用**顶层绝对导入**（`from data / models / utils / training / eval / metrics`），运行脚本时把 `code/` 加到 `sys.path`（脚本已自动处理）。
- **运行位置**：脚本在 **`code/` 目录下**执行，使 `configs` 里的 `data_root` 正确解析到各任务的数据目录（`dataset/task1` / `dataset/task2`）。
- **评测栈不依赖 JVM**：BLEU / ROUGE-L / CIDEr-D 走 pycocoevalcap 纯 Python 实现。

## 快速开始（骨架阶段）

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

### 2. 训练（GPU）
```bash
python scripts/train_task1.py --config configs/task1_cnn_gru.yaml
python scripts/train_task1.py --config configs/task1_grid_transformer.yaml
```

### 3. 单独评测某个 checkpoint
```bash
python scripts/eval.py --task task1 --config configs/task1_grid_transformer.yaml \
    --checkpoint outputs/task1_grid_transformer/best.pt
```

### 4. 任务二
```bash
python scripts/train_task2.py --config configs/task2.yaml
```

### 训练要点
- 默认**冻结 ResNet-50 骨干**（固定特征提取器，BN 恒 eval），只训练编码投影
  与解码器；`finetune_backbone: true` 端到端微调，骨干自动用 `backbone_lr`
  的小学习率，正式实验建议开启。
- 训练用 Teacher-Forcing + 词级交叉熵（ignore `<pad>`、label smoothing 0.1）、
  梯度裁剪 5.0、ReduceLROnPlateau 自动降 lr、验证损失连续 6 轮不下降早停。
- 生成端：`beam_size: 5` + GNMT 长度惩罚 0.7（贪心可设 1）。
- 对比实验固定同一 `annotations.json` 与词表缓存，保证公平。

## About
课程：神经网络与深度学习课程设计。数据集 Food-500 Cap（ACM MM 2023），
24,700 张食物图像、494 类；图片源自 ISIA Food-500。
