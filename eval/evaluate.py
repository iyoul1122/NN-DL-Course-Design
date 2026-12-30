# -*- coding: utf-8 -*-
"""统一评测入口：任务一 caption 模型 / 任务二 meal 模型，输出指标对比表。

本次融合：
  * generate_captions 透传 cfg.length_penalty（GNMT 长度惩罚）；
  * evaluate_caption_model 新增 predictions_path 参数，可把逐图预测导出为
    json（image_id / prediction / reference），方便定性检查与画示例图。
"""
from __future__ import annotations

import json

import torch

from metrics.caption_metrics import evaluate_caption
from metrics.meal_metrics import evaluate_meal
from utils.config import Config
from utils.device import get_device
from training.decode import generate_captions


@torch.no_grad()
def evaluate_caption_model(model, loader, vocab, cfg: Config, device=None,
                           metrics=("BLEU", "ROUGE-L", "CIDEr-D"),
                           predictions_path=None) -> dict:
    """对任务一 caption 模型跑评测，返回 {指标: float}（已乘 100）。"""
    device = device or get_device()
    model.eval().to(device)
    predictions, references, image_ids = [], [], []
    for batch in loader:
        images = batch["image"].to(device)
        preds = generate_captions(
            model, images, beam_size=cfg.beam_size, max_len=cfg.max_len, vocab=vocab,
            bos_idx=vocab.bos_idx, eos_idx=vocab.eos_idx,
            length_penalty=float(getattr(cfg, "length_penalty", 1.0)))
        predictions.extend(preds)
        references.extend(batch["reference"])
        image_ids.extend(batch["image_id"])
    scores = evaluate_caption(predictions, references, metrics)

    if predictions_path is not None:
        records = [{"image_id": int(i), "prediction": p, "reference": list(r)}
                   for i, p, r in zip(image_ids, predictions, references)]
        with open(predictions_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=1)
    return scores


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

def evaluate_meal_model_vlm(adapter, loader, cfg: Config, device=None) -> dict:
    """路线 B VLM 评测：adapter 接收图像路径列表而非 Tensor。

    adapter: VLMAdapter 实例（predict_meal 接收路径/PIL 列表）。
    数据集需在 batch 中提供 'record' 和 'file_name'。
    """
    image_root = loader.dataset.image_root
    pred_records, ref_records = [], []
    for batch in loader:
        paths = [str(image_root / fn) for fn in batch["file_name"]]
        pred_records.extend(adapter.predict_meal(paths))
        ref_records.extend(batch["record"])
    return evaluate_meal(pred_records, ref_records)
