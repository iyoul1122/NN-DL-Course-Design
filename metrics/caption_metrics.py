"""任务一 caption 评测：BLEU / METEOR / ROUGE-L（全程无需 Java）。

  - BLEU / ROUGE-L ：pycocoevalcap 的纯 Python 实现
  - METEOR          ：nltk 的纯 Python 实现（需 wordnet 语料，首次运行自动下载）
因此本评测栈不依赖 JVM。
"""
from __future__ import annotations

from typing import Sequence

try:
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.rouge.rouge import Rouge
    _HAS_PYCOCO = True
except Exception:  # 库未安装时仍可 import 本模块，调用时再报错
    _HAS_PYCOCO = False


def _ensure_nltk() -> None:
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


def _meteor_nltk(predictions: Sequence[str], references: Sequence[Sequence[str]]) -> float:
    from nltk.translate.meteor_score import meteor_score
    from data.vocab import tokenize
    _ensure_nltk()
    scores = []
    for pred, refs in zip(predictions, references):
        refs_list = list(refs) if isinstance(refs, (list, tuple)) else [refs]
        # nltk>=3.9 的 meteor_score 要求传入「已分词」的 token 列表（Iterable[str]），
        # 而非整句字符串；故这里对预测句与每句参考均先分词。
        pred_toks = tokenize(pred)
        refs_toks = [tokenize(r) for r in refs_list]
        scores.append(meteor_score(refs_toks, pred_toks))
    return float(sum(scores) / len(scores))


def _to_coco_format(predictions, references):
    res = {i: [p] for i, p in enumerate(predictions)}
    gts = {i: list(refs) for i, refs in enumerate(references)}
    return res, gts


def evaluate_caption(
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
    metrics: Sequence[str] = ("BLEU", "METEOR", "ROUGE-L"),
) -> dict:
    """计算 caption 指标，返回 {指标名: 分数(float)}。

    predictions: 长度 N 的句子列表（空格分词的 token 串）。
    references : 长度 N 的列表，每项是该图的多句参考（>=1 句）。
    """
    if len(predictions) != len(references):
        raise ValueError("predictions 与 references 长度必须一致。")
    out: dict = {}

    need_coco = any(m in metrics for m in ("BLEU", "ROUGE-L"))
    if need_coco:
        if not _HAS_PYCOCO:
            raise ImportError("请先 `pip install pycocoevalcap`（用于 BLEU / ROUGE-L）。")
        res, gts = _to_coco_format(predictions, references)

    if "BLEU" in metrics:
        score, _ = Bleu(4).compute_score(gts, res)
        out["BLEU"] = float(score[-1])  # 取 BLEU-4

    if "ROUGE-L" in metrics:
        score, _ = Rouge().compute_score(gts, res)
        out["ROUGE-L"] = float(score)

    if "METEOR" in metrics:
        out["METEOR"] = _meteor_nltk(predictions, references)

    return out
