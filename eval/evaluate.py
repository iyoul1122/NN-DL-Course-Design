"""统一评测入口：任务一 caption 模型 / 任务二 meal 模型，输出指标对比表。"""
from __future__ import annotations

import torch

from metrics.caption_metrics import evaluate_caption
from metrics.meal_metrics import evaluate_meal
from utils.config import Config
from utils.device import get_device
from training.decode import generate_captions


@torch.no_grad()
def evaluate_caption_model(model, loader, vocab, cfg: Config, device=None,
                           metrics=("BLEU", "METEOR", "ROUGE-L")) -> dict:
    """对任务一 caption 模型跑评测，返回 {指标: float}。"""
    device = device or get_device()
    model.eval().to(device)
    predictions, references = [], []
    for batch in loader:
        images = batch["image"].to(device)
        preds = generate_captions(
            model, images, beam_size=cfg.beam_size, max_len=cfg.max_len, vocab=vocab,
            bos_idx=vocab.bos_idx, eos_idx=vocab.eos_idx)
        predictions.extend(preds)
        references.extend(batch["reference"])
    return evaluate_caption(predictions, references, metrics)


@torch.no_grad()
def evaluate_meal_model(predictor, loader, cfg: Config, device=None) -> dict:
    """predictor: callable(images) -> list[MealRecord]。返回 meal 评测（F1+MSE+可选文本指标）。

    数据集需在 batch 中提供 'record'（MealRecord 形式的参考）。
    """
    device = device or get_device()
    pred_records, ref_records = [], []
    for batch in loader:
        images = batch["image"].to(device)
        pred_records.extend(predictor(images))
        ref_records.extend(batch["record"])
    return evaluate_meal(pred_records, ref_records)
