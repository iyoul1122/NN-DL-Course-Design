"""任务二训练脚本：视觉编码器 + MealHead 预测结构化膳食记录。

用法（在 code/ 目录下运行）：
    python scripts/train_task2.py --config configs/task2.yaml

损失 = MSE(数值字段) + CE(item token 序列，忽略 <pad>)。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.optim import Adam

from utils.config import load_config
from utils.seed import set_seed
from utils.device import get_device
from utils.logger import setup_logging
from data.build import build_meal_dataloaders
from models.task2 import build_task2_model
from eval.evaluate import evaluate_meal_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="训练任务二（结构化膳食记录）模型")
    p.add_argument("--config", required=True, help="配置文件 yaml 路径")
    p.add_argument("--ckpt_dir", default="checkpoints", help="checkpoint 保存目录")
    return p.parse_args()


def train_one_epoch(model, loader, optimizer, criterion_num: nn.MSELoss,
                    criterion_item: nn.CrossEntropyLoss, device, log):
    model.train()
    running, n = 0.0, 0
    for batch in loader:
        images = batch["image"].to(device)
        nums = batch["nums"].to(device)                 # (B, 5)
        item_tokens = batch["item_tokens"].to(device)   # (B, L)
        optimizer.zero_grad()
        out = model(images, item_tokens[:, :-1])
        loss_num = criterion_num(out["nums"], nums)
        loss_item = criterion_item(
            out["item_logits"].reshape(-1, out["item_logits"].size(-1)),
            item_tokens[:, 1:].reshape(-1),
        )
        loss = loss_num + loss_item
        loss.backward()
        optimizer.step()
        running += loss.item() * images.size(0)
        n += images.size(0)
    return running / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, item_vocab, cfg, device):
    model.eval().to(device)
    predictor = lambda imgs: model.predict_meal(imgs, item_vocab.decode)
    return evaluate_meal_model(predictor, loader, cfg, device)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    device = get_device() if cfg.device == "auto" else torch.device(cfg.device)
    log = setup_logging("logs", cfg.exp_name)

    loaders, item_vocab = build_meal_dataloaders(cfg)
    log.info(
        f"item 词表大小={len(item_vocab)}；数据量 "
        f"train={len(loaders['train'].dataset)} "
        f"val={len(loaders['val'].dataset)} "
        f"test={len(loaders['test'].dataset)}"
    )

    model = build_task2_model(cfg, item_vocab_size=len(item_vocab)).to(device)
    # 骨干分组学习率：微调骨干时骨干单独用较小的 backbone_lr（与任务一训练策略一致）
    if getattr(cfg, "finetune_backbone", False) and hasattr(model.encoder, "backbone"):
        backbone_ids = {id(p) for p in model.encoder.backbone.parameters()}
        optimizer = Adam(
            [{"params": [p for p in model.parameters() if id(p) not in backbone_ids],
              "lr": cfg.lr},
             {"params": list(model.encoder.backbone.parameters()),
              "lr": float(getattr(cfg, "backbone_lr", 1e-5))}],
            weight_decay=cfg.weight_decay,
        )
    else:
        optimizer = Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion_num = nn.MSELoss()
    criterion_item = nn.CrossEntropyLoss(ignore_index=item_vocab.pad_idx)

    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    # 启动时校验选优判据键名（大小写不敏感），避免最优权重判据失效
    select_metric = "numeric_MSE_mean"
    probe = evaluate(model, loaders["val"], item_vocab, cfg, device)
    key = next((k for k in probe if str(k).lower() == select_metric.lower()), None)
    if key is None:
        raise KeyError(
            f"选优判据 {select_metric!r} 不在评测返回键 {list(probe)} 中，"
            "请统一指标键名后再训练。"
        )
    log.info(f"[probe] 验证指标键名校验通过: {list(probe)}")

    best_val = None
    for epoch in range(1, cfg.epochs + 1):
        loss = train_one_epoch(
            model, loaders["train"], optimizer, criterion_num, criterion_item, device, log
        )
        log.info(f"[epoch {epoch}/{cfg.epochs}] train_loss={loss:.4f}")
        scores = evaluate(model, loaders["val"], item_vocab, cfg, device)
        log.info(f"[epoch {epoch}] val={scores}")
        val_mse = float(scores[key])
        if best_val is None or val_mse < best_val:
            best_val = val_mse
            torch.save(model.state_dict(), f"{args.ckpt_dir}/best.pt")
            log.info(f"[epoch {epoch}] new best {key}={val_mse:.4f} -> {args.ckpt_dir}/best.pt")

    # 用验证集最优权重在测试集上评测
    best_path = Path(args.ckpt_dir) / "best.pt"
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device))
        log.info(f"[test] 加载最优权重 {best_path}")
    test_scores = evaluate(model, loaders["test"], item_vocab, cfg, device)
    log.info(f"[test] {test_scores}")


if __name__ == "__main__":
    main()
