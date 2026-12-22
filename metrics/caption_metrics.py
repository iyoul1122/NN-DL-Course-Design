# -*- coding: utf-8 -*-
"""任务一 caption 评测：BLEU / METEOR / ROUGE-L / CIDEr-D（全程无需 Java）。

本次融合的修复与增强：
  * 统一分词口径：预测句与参考句都先用 data.vocab.tokenize 归一化（小写、
    去标点）再进指标，修复骨架版"参考句带标点、预测句经词表解码无标点"
    导致的 BLEU / ROUGE-L 系统性低估；
  * BLEU 输出 BLEU-1~4 全部（骨架版只取 BLEU-4），同时保留 "BLEU" 键 =
    BLEU-4 以兼容旧调用；
  * 新增 CIDEr-D（pycocoevalcap 纯 Python 实现，即 COCO 榜单口径）；
  * METEOR 用 nltk 纯 Python 实现（wordnet 语料首次运行自动下载），无需 JVM。
    注意：nltk 版与 pycocoevalcap 的 Java 版 METEOR 数值口径不同，报告中注明
    所用实现即可；nltk 不可用时自动跳过该项，其余指标不受影响。
所有分数统一乘 100 报告（越大越好）。
"""
from __future__ import annotations

from typing import Sequence

try:
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.cider.cider import Cider
    _HAS_PYCOCO = True
except Exception:  # 库未安装时仍可 import 本模块，调用时再报错
    _HAS_PYCOCO = False


def _ensure_nltk() -> None:
    """确保 METEOR 所需的 nltk 语料就绪；资源路径用 corpora/<pkg>，下载加超时保护。"""
    import socket
    import nltk
    for pkg in ("wordnet", "omw-1.4"):
        try:
            # 正确资源路径为 corpora/<pkg>；用裸包名会误判缺失并反复触发在线下载
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            old_timeout = socket.getdefaulttimeout()
            socket.setdefaulttimeout(15)
            try:
                ok = nltk.download(pkg, quiet=True)
            finally:
                socket.setdefaulttimeout(old_timeout)
            if not ok:
                raise RuntimeError(
                    f"缺少 nltk 语料 {pkg} 且自动下载失败；"
                    f"请手动下载到 nltk_data/corpora/{pkg} 后重试。"
                )


def _normalize(text: str) -> str:
    """统一分词口径：小写 + 去标点 + 空格拼接（与词表构建共用同一实现）。"""
    from data.vocab import tokenize
    return " ".join(tokenize(text))


def _to_coco_format(predictions, references):
    res = {i: [p] for i, p in enumerate(predictions)}
    gts = {i: list(refs) for i, refs in enumerate(references)}
    return res, gts


def _meteor_nltk(predictions, references) -> float | None:
    """nltk 纯 Python METEOR。不可用时返回 None（调用方跳过该项）。"""
    try:
        from nltk.translate.meteor_score import meteor_score
        _ensure_nltk()
        scores = []
        for pred, refs in zip(predictions, references):
            refs_list = [list(r) for r in refs]  # 参考句 token 列表
            scores.append(meteor_score(refs_list, list(pred)))
        return float(sum(scores) / len(scores)) if scores else 0.0
    except Exception as e:  # 无网络 / nltk 未安装 / 语料损坏
        print(f"[caption_metrics] METEOR 跳过（nltk 不可用: {e}）")
        return None


def evaluate_caption(
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
    metrics: Sequence[str] = ("BLEU", "METEOR", "ROUGE-L"),
) -> dict:
    """计算 caption 指标，返回 {指标名: 分数(float, 已乘 100)}。

    predictions: 长度 N 的句子列表（原始字符串即可，函数内部统一分词）。
    references : 长度 N 的列表，每项是该图的多句参考（>=1 句）。
    metrics    : 需要的指标，支持 "BLEU"（输出 BLEU-1~4）、"METEOR"、
                 "ROUGE-L"、"CIDEr" / "CIDEr-D"。
    """
    if len(predictions) != len(references):
        raise ValueError("predictions 与 references 长度必须一致。")

    # ---- 统一分词（预测与参考同口径）----
    pred_tokens = [_normalize(p).split() for p in predictions]
    ref_tokens = [[_normalize(r).split() for r in refs] for refs in references]
    # 过滤空预测（极少数生成失败的情况），避免除零
    pred_tokens = [t if t else ["empty"] for t in pred_tokens]
    ref_tokens = [[r if r else ["empty"] for r in refs] for refs in ref_tokens]

    out: dict = {"num_images": len(predictions)}
    want_bleu = any(m in metrics for m in ("BLEU", "BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"))
    want_rouge = "ROUGE-L" in metrics
    want_cider = any(m in metrics for m in ("CIDEr", "CIDEr-D"))

    if (want_bleu or want_rouge or want_cider) and not _HAS_PYCOCO:
        raise ImportError("请先 `pip install pycocoevalcap`（BLEU / ROUGE-L / CIDEr-D）。")

    res = {i: [" ".join(t)] for i, t in enumerate(pred_tokens)}
    gts = {i: [" ".join(r) for r in refs] for i, refs in enumerate(ref_tokens)}

    if want_bleu:
        score, _ = Bleu(4).compute_score(gts, res)
        for n, b in enumerate(score, 1):
            out[f"BLEU-{n}"] = round(float(b) * 100, 2)
        out["BLEU"] = out["BLEU-4"]  # 兼容旧调用：BLEU 默认指 BLEU-4

    if want_rouge:
        score, _ = Rouge().compute_score(gts, res)
        out["ROUGE-L"] = round(float(score) * 100, 2)

    if want_cider:
        score, _ = Cider().compute_score(gts, res)
        out["CIDEr-D"] = round(float(score) * 100, 2)

    if "METEOR" in metrics:
        m = _meteor_nltk(pred_tokens, ref_tokens)
        if m is not None:
            out["METEOR"] = round(m * 100, 2)

    return out
