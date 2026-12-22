# -*- coding: utf-8 -*-
"""任务一训练脚本：CNN+GRU 或 Grid+Transformer 图像描述模型。

用法（在 code/ 目录下运行）：
    python scripts/train_task1.py --config configs/task1_cnn_gru.yaml
    python scripts/train_task1.py --config configs/task1_grid_transformer.yaml
    # 先跑通流程可用合成演示数据：
    python scripts/make_demo_data.py --num 240
    python scripts/train_task1.py --config configs/task1_cnn_gru_demo.yaml

产物（outputs/<exp_name>/）：config.yaml、best.pt（验证损失最优）、last.pt、
train_log.json（每轮损失/学习率）、predictions_test.json、metrics_test.json。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 让脚本可直接 import 项目根包（models / training / data / utils / eval / metrics）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from utils.config import load_config, save_config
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
    p.add_argument("--ckpt_dir", default=None,
                   help="checkpoint 保存目录（默认 outputs/<exp_name>）")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    device = get_device() if cfg.device == "auto" else torch.device(cfg.device)
    log = setup_logging("logs", cfg.exp_name)

    out_dir = Path("outputs") / cfg.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else out_dir
    save_config(cfg, out_dir / "config.yaml")  # 记录实验超参，便于复现

    loaders, vocab = build_dataloaders(cfg)
    cfg.vocab_size = len(vocab)
    log.info(
        f"词表大小={len(vocab)}；数据量 "
        f"train={len(loaders['train'].dataset)} "
        f"val={len(loaders['val'].dataset)} "
        f"test={len(loaders['test'].dataset)}"
    )
    log.info(f"设备={device}；骨干={cfg.arch}（finetune={cfg.finetune_backbone}）"
             f"；AMP={cfg.use_amp and device.type == 'cuda'}")

    model = build_model(cfg, vocab).to(device)
    trainer = CaptionTrainer(model, cfg, vocab, device=device, log=log)

    # 验证集评测函数：包装 evaluate_caption_model
    eval_fn = lambda m, loader: evaluate_caption_model(
        m, loader, vocab, cfg, device, tuple(cfg.metrics)
    )

    # 启动时做一次连通性校验：确认评测键名与选优判据一致，避免训练结束才发现最优权重失效
    select_metric = "BLEU"
    val_probe = eval_fn(model, [next(iter(loaders["val"]))])
    if not any(str(k).lower() == select_metric.lower() for k in val_probe):
        raise KeyError(
            f"选优判据 {select_metric!r} 不在评测返回键 {list(val_probe)} 中，"
            "请统一指标键名后再训练。"
        )
    log.info(f"[probe] 验证指标键名校验通过: {list(val_probe)}")
    trainer.fit(
        loaders["train"],
        epochs=cfg.epochs,
        ckpt_dir=ckpt_dir,
        val_loader=loaders["val"],
        val_loss_loader=loaders.get("val_loss"),
        eval_fn=eval_fn,
        select_metric=select_metric,
    )
    # 最终在测试集上评测：加载验证集最优的 best.pt
    best_ckpt = ckpt_dir / "best.pt"
    if best_ckpt.exists():
        trainer.load_checkpoint(best_ckpt)
        log.info(f"[test] 已加载最优检查点 {best_ckpt}")
    test_scores = evaluate_caption_model(
        model, loaders["test"], vocab, cfg, device, tuple(cfg.metrics),
        predictions_path=out_dir / "predictions_test.json",
    )
    log.info(f"[test] {test_scores}")
    with open(out_dir / "metrics_test.json", "w", encoding="utf-8") as f:
        json.dump(test_scores, f, ensure_ascii=False, indent=2)
    print(test_scores)


if __name__ == "__main__":
    main()
