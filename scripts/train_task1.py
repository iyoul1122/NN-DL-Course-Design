"""任务一训练脚本：CNN+GRU 或 Grid+Transformer 图像描述模型。

用法（在 code/ 目录下运行）：
    python scripts/train_task1.py --config configs/task1_cnn_gru.yaml
    python scripts/train_task1.py --config configs/task1_grid_transformer.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 让脚本可直接 import 项目根包（models / training / data / utils / eval / metrics）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from utils.config import load_config
from utils.seed import set_seed
from utils.device import get_device
from utils.logger import setup_logging
from data.build import build_dataloaders
from models import build_model
from training.trainer import CaptionTrainer
from eval.evaluate import evaluate_caption_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="训练任务一（图像描述）模型")
    p.add_argument("--config", required=True, help="配置文件 yaml 路径")
    p.add_argument("--ckpt_dir", default="checkpoints", help="checkpoint 保存目录")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    device = get_device() if cfg.device == "auto" else torch.device(cfg.device)
    log = setup_logging("logs", cfg.exp_name)

    loaders, vocab = build_dataloaders(cfg)
    cfg.vocab_size = len(vocab)
    log.info(
        f"词表大小={len(vocab)}；数据量 "
        f"train={len(loaders['train'].dataset)} "
        f"val={len(loaders['val'].dataset)} "
        f"test={len(loaders['test'].dataset)}"
    )

    model = build_model(cfg, vocab).to(device)
    trainer = CaptionTrainer(model, cfg, vocab, device=device, log=log)

    # 验证集评测函数：包装 evaluate_caption_model（指标取 cfg.metrics 前三个）
    eval_fn = lambda m, loader: evaluate_caption_model(
        m, loader, vocab, cfg, device, tuple(cfg.metrics)
    )

    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    # 启动时做一次连通性校验：确认评测键名与选优判据一致，避免训练结束才发现最优权重失效
    val_probe = evaluate_caption_model(
        model, loaders["val"], vocab, cfg, device, tuple(cfg.metrics)
    )
    select_metric = "BLEU"
    if not any(str(k).lower() == select_metric.lower() for k in val_probe):
        raise KeyError(
            f"选优判据 {select_metric!r} 不在评测返回键 {list(val_probe)} 中，"
            "请统一指标键名后再训练。"
        )
    log.info(f"[probe] 验证指标键名校验通过: {list(val_probe)}")

    trainer.fit(
        loaders["train"],
        epochs=cfg.epochs,
        ckpt_dir=args.ckpt_dir,
        val_loader=loaders["val"],
        eval_fn=eval_fn,
        select_metric=select_metric,
    )
    # 最终用验证集最优权重在测试集上评测
    best_path = Path(args.ckpt_dir) / "best.pt"
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device))
        log.info(f"[test] 加载最优权重 {best_path}")
    test_scores = evaluate_caption_model(
        model, loaders["test"], vocab, cfg, device, tuple(cfg.metrics)
    )
    log.info(f"[test] {test_scores}")


if __name__ == "__main__":
    main()
