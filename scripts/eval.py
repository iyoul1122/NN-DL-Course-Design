# -*- coding: utf-8 -*-
"""统一评测脚本：在测试集上加载 checkpoint 并输出指标。

用法：
    python scripts/eval.py --task task1 --config configs/task1_cnn_gru.yaml \
        --checkpoint outputs/task1_cnn_gru/best.pt
    python scripts/eval.py --task task2 --config configs/task2.yaml \
        --checkpoint checkpoints/best.pt

任务一产物（outputs/eval_<exp_name>/）：metrics_test.json、predictions_test.json。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from utils.config import load_config
from utils.seed import set_seed
from utils.device import get_device
from utils.logger import setup_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="评测脚本")
    p.add_argument("--task", choices=["task1", "task2"], required=True)
    p.add_argument("--config", required=True, help="配置文件 yaml 路径")
    p.add_argument("--checkpoint", required=True, help="模型权重 .pt 路径")
    p.add_argument("--route", choices=["a", "vlm"], default="a",
                   help="task2 路线选择：a=caption模型+头（默认），vlm=微调VLM")
    p.add_argument("--out_dir", default=None,
                   help="结果输出目录（默认 outputs/eval_<exp_name>）")
    return p.parse_args()


def _load_state(model, path: str, device) -> None:
    """兼容两种保存格式：原始 state_dict 或 {'model':..., 'optimizer':...}。"""
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        ckpt = ckpt["model"]
    model.load_state_dict(ckpt)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    device = get_device() if cfg.device == "auto" else torch.device(cfg.device)
    log = setup_logging("logs", f"eval_{cfg.exp_name}")
    out_dir = Path(args.out_dir) if args.out_dir else Path("outputs") / f"eval_{cfg.exp_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.task == "task1":
        from data.build import build_dataloaders
        from models import build_model
        from eval.evaluate import evaluate_caption_model
        loaders, vocab = build_dataloaders(cfg)
        cfg.vocab_size = len(vocab)
        model = build_model(cfg, vocab).to(device)
        _load_state(model, args.checkpoint, device)
        scores = evaluate_caption_model(
            model, loaders["test"], vocab, cfg, device, tuple(cfg.metrics),
            predictions_path=out_dir / "predictions_test.json",
        )
    else:
        from data.build import build_meal_dataloaders
        from eval.evaluate import evaluate_meal_model, evaluate_meal_model_vlm
        loaders, item_vocab = build_meal_dataloaders(cfg)
        if args.route == "vlm":
            from models.task2 import QwenNutritionAdapter
            adapter = QwenNutritionAdapter(
                lora_adapter=args.checkpoint,
                base_model=cfg.vlm_base_model,
                batch_size=cfg.vlm_batch_size,
            )
            scores = evaluate_meal_model_vlm(adapter, loaders["test"], cfg, device)
        else:
            from models.task2 import build_task2_model
            model = build_task2_model(cfg, item_vocab_size=len(item_vocab)).to(device)
            _load_state(model, args.checkpoint, device)
            predictor = lambda imgs: model.predict_meal(imgs, item_vocab.decode)
            scores = evaluate_meal_model(predictor, loaders["test"], cfg, device)

    log.info(f"[eval/{args.task}] {scores}")
    with open(out_dir / "metrics_test.json", "w", encoding="utf-8") as f:
        json.dump(scores, f, ensure_ascii=False, indent=2)
    print(scores)


if __name__ == "__main__":
    main()
