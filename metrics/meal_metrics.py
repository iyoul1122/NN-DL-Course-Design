"""任务二结构化评测：items 的 F1 + 数值的 MSE，并可复用任务一文本指标。

evaluate_meal 汇总：
  - items_F1   : 食物名 token 级 micro-F1（按样本平均）
  - 数值 MSE   : 5 个字段各自 MSE + 平均（total_weight_g 等）
  - 文本指标   : 若同时传入 caption 字符串，复用 evaluate_caption（BLEU/ROUGE-L/CIDEr-D）
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

import torch

from models.task2.schema import NUMERIC_FIELDS, MealRecord, meal_numeric_to_tensor
from metrics.caption_metrics import evaluate_caption


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _tokenize_items(items: Sequence[str]) -> list[str]:
    toks: list[str] = []
    for it in items:
        toks.extend(str(it).lower().split())
    return toks


def items_f1(
    pred_items: Sequence[Sequence[str]], ref_items: Sequence[Sequence[str]]
) -> dict:
    """食物名 token 级 micro-F1（multiset），按样本平均。"""
    if len(pred_items) != len(ref_items):
        raise ValueError("pred_items 与 ref_items 长度必须一致。")
    ps, rs, fs = [], [], []
    for p, r in zip(pred_items, ref_items):
        pc, rc = Counter(_tokenize_items(p)), Counter(_tokenize_items(r))
        if not pc and not rc:
            ps.append(1.0); rs.append(1.0); fs.append(1.0); continue
        tp = sum((pc & rc).values())
        prec = tp / sum(pc.values()) if pc else 0.0
        rec = tp / sum(rc.values()) if rc else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        ps.append(prec); rs.append(rec); fs.append(f1)
    return {
        "items_precision": _mean(ps),
        "items_recall": _mean(rs),
        "items_F1": _mean(fs),
    }


def numeric_mse(
    pred_records: Sequence[MealRecord], ref_records: Sequence[MealRecord]
) -> dict:
    """5 个数值字段各自 MSE + 平均。"""
    if len(pred_records) != len(ref_records):
        raise ValueError("pred_records 与 ref_records 长度必须一致。")
    pred = torch.stack([meal_numeric_to_tensor(p) for p in pred_records])
    ref = torch.stack([meal_numeric_to_tensor(r) for r in ref_records])
    mse_per_field = torch.mean((pred - ref) ** 2, dim=0)
    out = {f"MSE_{f}": float(mse_per_field[i]) for i, f in enumerate(NUMERIC_FIELDS)}
    out["numeric_MSE_mean"] = float(mse_per_field.mean())
    return out


def evaluate_meal(
    pred_records: Sequence[MealRecord],
    ref_records: Sequence[MealRecord],
    pred_captions: Sequence[str] | None = None,
    ref_captions: Sequence[Sequence[str]] | None = None,
    caption_metrics: Sequence[str] = ("BLEU", "ROUGE-L", "CIDEr-D"),
) -> dict:
    """汇总任务二评测。可选传入 caption 字符串以复用任务一文本指标。"""
    result: dict = {}
    result.update(items_f1([p.items for p in pred_records], [r.items for r in ref_records]))
    result.update(numeric_mse(pred_records, ref_records))
    if pred_captions is not None and ref_captions is not None:
        result.update(evaluate_caption(pred_captions, ref_captions, caption_metrics))
    return result
