# 图像描述生成（FoodLens）—— 课设代码库

基于编解码框架的食物图像描述生成 + 结构化膳食记录。本仓库为**统一代码框架**：
三个人在同一套接口契约下并行开发，由架构负责人统一训练 / 评测 / 联调。

## 任务与分工

- **任务一（必做）**：食物图像 → 自然语言描述。数据集 Food-500 Cap。
  - 模型1（王语晨）：CNN 整体表示 + GRU
  - 模型3（严宇豪）：网格表示 + Transformer 编码器/解码器
  - 评测（罗伊）：BLEU + METEOR + ROUGE-L
- **任务二（必做）**：食物图像 → 结构化膳食 JSON。
  - 对比模型 A：任务一 caption 模型（王语晨）
  - 对比模型 B：微调多模态预训练模型（严宇豪）
  - 评测：任务一指标 + F1 + MSE
- **选做**：① RL 优化描述指标（罗伊）② LLM-as-Judge（王语晨）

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
|---|---|---|
| `VisionBackbone` | Protocol | 图像骨干，`extract(img, mode)` 返回整体或网格表示 |
| `ImageEncoder` | ABC | 把骨干输出转成解码器上下文 |
| `CaptionDecoder` | ABC | 文本解码，`forward` / `generate` |
| `CaptionModel` | ABC | 端到端模型，`forward` / `generate` |
| `CaptioningDataset` | Dataset | 统一返回 dict（训练 / 评测两种格式） |

实现者只需在各自模块里继承上述基类、填充分号；训练与评测统一调用接口，
不感知具体模型，从而实现并行开发与低成本的联调。

## 整体架构清单

| 步骤 | 内容 | 关键交付 / 接口 |
|---|---|---|---|
| 1 | 基础层 | `utils/`（logger / seed / device / config）、`models/base.py` 接口契约 |
| 2 | 数据层（任务一） | `data/vocab.py`、`transforms.py`、`datasets.py`（Food500CapDataset）、`build.py`（build_dataloaders） |
| 3 | 模型层（任务一） | `backbones/cnn_backbone.py`（global/grid 双模式）、`encoders/`、`decoders/`、`caption_model.py`（build_model：cnn_gru / grid_transformer） |
| 4 | 任务二层 | `task2/schema.py`（MealRecord）、`json_head.py`（MealHead / Task2CaptionModel）、`vlm_adapter.py` |
| 5 | 指标层 | `caption_metrics.py`（BLEU / METEOR / ROUGE-L，**METEOR 用 nltk，全程无需 Java**）、`meal_metrics.py`（items_f1 / numeric_mse） |
| 6 | 训练层 + 评测层 | `training/decode.py`（greedy/beam/sample）、`trainer.py`（CaptionTrainer + scheduled sampling）、`rl_trainer.py`（RLTrainer / SCST）；`eval/evaluate.py` |
| 7 | 脚本层 + 配置 | `scripts/train_task1.py` / `train_task2.py` / `eval.py`；`configs/*.yaml`；`data/meal_dataset.py`（任务二数据集）+ `build_task2_model` |

### 约定（重要）

- **导入约定**：所有模块内部用**顶层绝对导入**（`from data / models / utils / training / eval / metrics`），运行脚本时把 `code/` 加到 `sys.path`（脚本已自动处理）。
- **运行位置**：脚本在 **`code/` 目录下**执行，使 `configs` 里的 `data_root: "."` 正确解析到 `annotations.json` 与 `images/`。
- **评测栈不依赖 JVM**：METEOR 走 nltk，BLEU/ROUGE-L 走 pycocoevalcap 纯 Python 实现。

## 快速开始（骨架阶段）

```bash
pip install -r requirements.txt
# 在 code/ 目录下运行：
python scripts/train_task1.py --config configs/task1_cnn_gru.yaml
python scripts/train_task2.py --config configs/task2.yaml
python scripts/eval.py --task task1 --config configs/task1_cnn_gru.yaml --checkpoint checkpoints/best.pt
```
