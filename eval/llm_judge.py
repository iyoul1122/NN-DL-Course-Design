"""选做二：LLM-as-Judge —— 用大语言模型给生成描述打分，作为 n-gram 指标的语义补充。

动机：BLEU/ROUGE/CIDEr 只衡量字面重合，无法区分"同义但流畅"与"逐字命中但生硬"。
LLM-as-Judge 让大模型从 准确性 / 流畅度 / 相关性 三个维度打 1~5 分，
与任务一指标并列汇报，可校验自动指标排序是否与人类语义判断一致。

三种后端（可按环境选择，接口统一）：
  openai    : 任意 OpenAI 兼容接口（OpenAI / DeepSeek / 通译 / GLM OpenAI 兼容模式等），
              base_url + api_key（建议放环境变量）+ model 由命令行传入；
  cli       : 调用本机 `z-ai chat` CLI（本课程沙盒/开发机可用，无需自备 API key）；
  heuristic : 离线兜底 —— 词重叠 + 长度惩罚的启发式打分，无网络也能跑通流程。

用法：
    python scripts/eval_llm_judge.py \
        --predictions outputs/eval_task1_cnn_gru/predictions_test.json \
        --backend cli --limit 40
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Sequence

DIMENSIONS = ("accuracy", "fluency", "relevance")

SYSTEM_PROMPT = (
    "You are a strict judge for food image captions. "
    "Given a reference caption (ground truth) and a model-generated caption, "
    "score the generated caption on three dimensions with integers 1-5 "
    "(1 = worst, 5 = best): "
    "accuracy (does it mention the same food/content as the reference), "
    "fluency (grammar and readability), "
    "relevance (is it a sensible food-image description). "
    "Respond with ONLY a JSON object like "
    '{"accuracy": 4, "fluency": 5, "relevance": 4} with no other text.'
)


def _parse_scores(text: str) -> dict | None:
    """从模型回复中解析 {accuracy, fluency, relevance}，失败返回 None。"""
    m = re.search(r"\{[^{}]*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out = {}
    for k in DIMENSIONS:
        v = d.get(k)
        if isinstance(v, (int, float)) and 1 <= float(v) <= 5:
            out[k] = float(v)
    return out if len(out) == len(DIMENSIONS) else None


def _build_prompt(prediction: str, references: Sequence[str]) -> str:
    ref = " / ".join(references) if references else "(none)"
    return (
        f"Reference caption: {ref}\n"
        f"Generated caption: {prediction}\n\n"
        "Score the generated caption. Respond with ONLY the JSON object."
    )


class OpenAICompatClient:
    """OpenAI 兼容 chat/completions 客户端（标准库 urllib，零额外依赖）。"""

    def __init__(self, model: str, base_url: str, api_key: str, timeout: int = 60):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def chat(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


class CliClient:
    """调用 `z-ai chat` CLI 作为裁判（沙盒/开发机场景，无需自备 API key）。"""

    def __init__(self, cli: str = "z-ai", timeout: int = 120):
        self.cli = cli
        self.timeout = timeout

    def chat(self, prompt: str, retries: int = 3) -> str:
        """单次打分调用；429/网络错误按指数退避重试。"""
        import time

        last_err: Exception | None = None
        for attempt in range(1, retries + 1):
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                out_path = tf.name
            try:
                subprocess.run(
                    [self.cli, "chat", "-p", prompt, "-s", SYSTEM_PROMPT,
                     "-o", out_path],
                    check=True, capture_output=True, timeout=self.timeout,
                )
                data = json.loads(Path(out_path).read_text(encoding="utf-8"))
                return data["choices"][0]["message"]["content"]
            except Exception as e:  # noqa: BLE001 —— 429/超时/解析失败都重试
                last_err = e
                if attempt < retries:
                    time.sleep(5 * attempt)
            finally:
                os.unlink(out_path)
        raise RuntimeError(f"CLI 裁判调用失败（已重试 {retries} 次）: {last_err}")


def heuristic_judge(prediction: str, references: Sequence[str]) -> dict:
    """离线兜底裁判：词重叠（对参考句 multiset F1）映射到 1~5 分。

    仅供无网络环境跑通流程；正式实验请用 openai / cli 后端。
    """
    from collections import Counter

    def toks(s: str) -> list[str]:
        return re.findall(r"[a-z0-9']+", s.lower())

    pt = toks(prediction)
    best_f1 = 0.0
    for ref in references:
        rt = toks(ref)
        if not pt or not rt:
            continue
        common = Counter(pt) & Counter(rt)
        tp = sum(common.values())
        prec, rec = tp / len(pt), tp / len(rt)
        best_f1 = max(best_f1, 2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    overlap_score = 1 + 4 * best_f1  # [1,5]
    length_ok = 3 <= len(pt) <= 30
    return {
        "accuracy": round(overlap_score, 2),
        "fluency": 4.0 if length_ok else 2.5,
        "relevance": round(overlap_score, 2),
        "heuristic": True,
    }


def judge_one(prediction: str, references: Sequence[str], client) -> dict:
    """单条打分：先走 LLM，解析失败时回退启发式并在结果里标注。"""
    if client is None:
        return heuristic_judge(prediction, references)
    try:
        text = client.chat(_build_prompt(prediction, references))
        scores = _parse_scores(text)
        if scores is not None:
            return scores
    except Exception:
        pass
    fallback = heuristic_judge(prediction, references)
    fallback["llm_failed"] = True
    return fallback


def judge_predictions(records: list[dict], client=None, limit: int | None = None,
                      log=print, sleep: float = 2.0) -> dict:
    """对 predictions_test.json 的记录逐条打分并聚合。

    records: [{"image_id", "prediction", "reference": [...]}, ...]
    返回 {"count", "mean": {dim: float}, "details": [...]}。
    sleep: 相邻两次调用的间隔秒数（避免触发裁判模型限流）。
    """
    import time

    if limit is not None:
        records = records[:limit]
    details, fails = [], 0
    for i, rec in enumerate(records):
        refs = rec.get("reference") or []
        if isinstance(refs, str):
            refs = [refs]
        scores = judge_one(rec["prediction"], refs, client)
        fails += int(bool(scores.get("llm_failed") or scores.get("heuristic")))
        details.append({"image_id": rec.get("image_id"), "prediction": rec["prediction"],
                        "reference": list(refs), "scores": scores})
        if (i + 1) % 10 == 0:
            log(f"[llm-judge] {i + 1}/{len(records)} 已完成（回退 {fails} 条）")
        if client is not None and i + 1 < len(records):
            time.sleep(sleep)
    mean = {
        dim: round(sum(d["scores"][dim] for d in details) / len(details), 3)
        for dim in DIMENSIONS
    } if details else {}
    return {"count": len(details), "mean": mean,
            "llm_fallback_count": fails, "details": details}


def judge_predictions_batch(records: list[dict], client, batch_size: int = 20,
                            log=print) -> dict:
    """批量打分：一次请求评一整批，调用次数降为 ceil(N/batch_size)。

    限流敏感环境（如按请求数限流的免费 API）推荐用批量模式；
    某批解析失败时该批整体回退启发式打分。
    """
    import time

    details, fails = [], 0
    for start in range(0, len(records), batch_size):
        chunk = records[start:start + batch_size]
        lines, metas = [], []
        for i, rec in enumerate(chunk, 1):
            refs = rec.get("reference") or []
            if isinstance(refs, str):
                refs = [refs]
            ref = " / ".join(refs) if refs else "(none)"
            lines.append(f"{i}. REF: {ref}\n   GEN: {rec['prediction']}")
            metas.append((rec.get("image_id"), rec["prediction"], list(refs)))
        prompt = (
            "Score EACH generated caption below on accuracy / fluency / relevance "
            "(integers 1-5, 5 = best; accuracy = same food/content as the reference, "
            "fluency = grammar and readability, relevance = sensible food description). "
            f"Respond with ONLY a JSON array of {len(chunk)} objects IN ORDER, like "
            '[{"accuracy": 4, "fluency": 5, "relevance": 4}, ...].\n\n'
            + "\n".join(lines)
        )
        scores_list: list[dict] | None = None
        try:
            text = client.chat(prompt)
            m = re.search(r"\[.*\]", text, re.S)
            if m:
                arr = json.loads(m.group(0))
                if isinstance(arr, list) and len(arr) == len(chunk):
                    scores_list = []
                    for item in arr:
                        s = _parse_scores(json.dumps(item))
                        scores_list.append(s if s else
                                           heuristic_judge(*metas[len(scores_list)][1:]))
        except Exception:  # noqa: BLE001 —— 整批失败则整体回退
            scores_list = None
        if scores_list is None:
            scores_list = []
            for _id, pred, refs in metas:
                h = heuristic_judge(pred, refs)
                h["llm_failed"] = True
                scores_list.append(h)
        for (image_id, pred, refs), scores in zip(metas, scores_list):
            fails += int(bool(scores.get("llm_failed") or scores.get("heuristic")))
            details.append({"image_id": image_id, "prediction": pred,
                            "reference": refs, "scores": scores})
        log(f"[llm-judge] 批 {start // batch_size + 1}: "
            f"{min(start + batch_size, len(records))}/{len(records)} 已完成")
        if start + batch_size < len(records):
            time.sleep(2.0)
    mean = {
        dim: round(sum(d["scores"][dim] for d in details) / len(details), 3)
        for dim in DIMENSIONS
    } if details else {}
    return {"count": len(details), "mean": mean,
            "llm_fallback_count": fails, "details": details, "batch_mode": True}
