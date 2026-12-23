#!/usr/bin/env bash
# 任务一（Food-500 图像描述）云端一键运行脚本。
# 用法（在 code/ 目录下，即本仓库根目录执行）：
#   bash run_task1.sh [cnn_gru|grid_transformer]
# 默认 cnn_gru。也可只做某一步，见下方注释。

set -e  # 任一步失败即停止

MODEL="${1:-cnn_gru}"

case "$MODEL" in
  cnn_gru)         CFG="configs/task1_cnn_gru.yaml";;
  grid_transformer) CFG="configs/task1_grid_transformer.yaml";;
  *) echo "未知模型: $MODEL（可选 cnn_gru | grid_transformer）"; exit 1;;
esac

echo "========== [1/4] 安装依赖 =========="
pip install -r requirements.txt

echo "========== [2/4] 校验 GPU =========="
python -c "import torch; print('torch', torch.__version__); assert torch.cuda.is_available(), 'CUDA 不可用，请用 NVIDIA GPU 实例'; print('CUDA 可用，GPU:', torch.cuda.get_device_name(0))"

echo "========== [3/4] 解压上传的 Food-500 Cap 数据 =========="
# 期望 code/ 下已有 food500_task1_data.zip（提前上传）；解压得到 images/ 与 annotations.json
if [ -f "food500_task1_data.zip" ]; then
  unzip -q -o food500_task1_data.zip
  echo "已解压 food500_task1_data.zip -> images/ + annotations.json"
elif [ -f "annotations.json" ]; then
  echo "检测到 annotations.json 已就位，跳过解压"
else
  echo "未找到 food500_task1_data.zip 或 annotations.json，回退到在线下载..."
  python scripts/download_food500.py
fi

echo "========== [4/4] 训练 + 评测（$MODEL） =========="
python scripts/train_task1.py --config "$CFG"

echo "========== 完成 =========="
echo "评测结果见 outputs/ 下的 metrics_test.json；最优权重见 outputs/<exp_name>/best.pt"
