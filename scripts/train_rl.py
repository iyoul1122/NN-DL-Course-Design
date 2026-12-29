"""选做一训练入口：SCST 强化学习微调（从交叉熵训练的权重热启动）。

用法（在 code/ 目录下运行）：
    python scripts/train_rl.py --config configs/task1_rl.yaml

流程：
  1) 加载任务一词表与模型，载入 cfg.init_checkpoint（任务一交叉熵训练的 best.pt）；
  2) RL 前先在测试集评一次指标，作为"交叉熵训练"基线；
  3) 在训练集上做 SCST（Self-Critical Sequence Training）：
     采样句 reward 减去 greedy 基线 reward 得到逐样本优势，REINFORCE 梯度
     直接优化 reward（entity_f1 / cider / composite，由 cfg.reward 选择）；
  4) 每轮在验证集评指标，按 CIDEr-D 选最优权重存 outputs/<exp_name>/best.pt；
  5) RL 结束后在测试集再评一次，前后对比写入 metrics_rl.json，
     即作业要求的"强化学习 vs 交叉熵训练"差异。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader

from utils.config import load_config
from utils.seed import set_seed
from utils.device import get_device
from utils.logger import setup_logging
from data.build import build_dataloaders
from data.datasets import Food500CapDataset, collate_fn
from models import build_model
from training.rl_trainer import RLTrainer
from eval.evaluate import evaluate_caption_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="选做一：SCST 强化学习优化描述指标")
    p.add_argument("--config", required=True, help="配置文件 yaml 路径")
    return p.parse_args()


def _load_state(model, path: str, device) -> None:
    """兼容原始 state_dict 与 {'model': ...} 两种保存格式。"""
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        ckpt = ckpt["model"]
    model.load_state_dict(ckpt)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    device = get_device() if cfg.device == "auto" else torch.device(cfg.device)
    log = setup_logging("logs", cfg.exp_name)
    out_dir = Path("outputs") / cfg.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 模型与词表（与任务一同一套构建逻辑）----
    loaders, vocab = build_dataloaders(cfg)
    cfg.vocab_size = len(vocab)
    model = build_model(cfg, vocab).to(device)
    if not cfg.init_checkpoint:
        raise SystemExit("请在配置里设置 init_checkpoint（任务一交叉熵训练的 best.pt）")
    _load_state(model, cfg.init_checkpoint, device)
    log.info(f"已加载交叉熵预训练权重: {cfg.init_checkpoint}")

    # ---- RL 前基线：交叉熵训练模型在测试集上的指标 ----
    baseline = evaluate_caption_model(model, loaders["test"], vocab, cfg, device,
                                      tuple(cfg.metrics))
    log.info(f"[baseline] 交叉熵训练: {baseline}")

    # ---- RL 训练集：需要参考句（评测格式），与任务一训练格式不同 ----
    data_root = Path(cfg.data_root)
    rl_ds = Food500CapDataset(
        data_root / "images", data_root / "annotations.json", vocab,
        split="train", max_len=cfg.max_caption_len, caption_mode=False,
    )
    rl_loader = DataLoader(rl_ds, batch_size=cfg.batch_size, shuffle=True,
                           num_workers=cfg.num_workers, collate_fn=collate_fn,
                           pin_memory=True)
    log.info(f"RL 训练样本 {len(rl_ds)} 条，reward={cfg.reward}，"
             f"采样温度={getattr(cfg, 'rl_temperature', 1.0)}")

    trainer = RLTrainer(model, cfg, vocab, device=device)

    # ---- SCST 训练循环：每轮验证集评指标，按 CIDEr-D 选最优 ----
    best_cider = None
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        for step, batch in enumerate(rl_loader, 1):
            images = batch["image"].to(device)
            refs = batch["reference"]
            losses.append(trainer.train_step(images, refs))
            if step % 5 == 0 or step == len(rl_loader):
                log.info(f"[epoch {epoch}] step {step}/{len(rl_loader)} "
                         f"loss={sum(losses[-5:]) / len(losses[-5:]):.4f}")
        log.info(f"[epoch {epoch}/{cfg.epochs}] SCST 平均损失 "
                 f"{sum(losses) / max(len(losses), 1):.4f}")

        scores = evaluate_caption_model(model, loaders["val"], vocab, cfg, device,
                                        tuple(cfg.metrics))
        log.info(f"[epoch {epoch}] val={scores}")
        cider = float(scores.get("CIDEr-D", 0.0))
        if best_cider is None or cider > best_cider:
            best_cider = cider
            torch.save(model.state_dict(), out_dir / "best.pt")
            log.info(f"[epoch {epoch}] new best CIDEr-D={cider:.2f} -> {out_dir/'best.pt'}")

    # ---- RL 后：最优权重在测试集上的指标，与基线对比 ----
    best_path = out_dir / "best.pt"
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device))
        log.info(f"加载 RL 最优权重 {best_path}")
    after = evaluate_caption_model(model, loaders["test"], vocab, cfg, device,
                                   tuple(cfg.metrics))
    log.info(f"[after_rl] {after}")

    comparison = {
        "config": str(args.config),
        "reward": cfg.reward,
        "init_checkpoint": cfg.init_checkpoint,
        "baseline_cross_entropy": baseline,
        "after_rl": after,
    }
    with open(out_dir / "metrics_rl.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)
    log.info(f"前后对比已写入 {out_dir/'metrics_rl.json'}")
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
