"""选做二入口：对任务一导出的 predictions_test.json 跑 LLM-as-Judge。

用法（在 code/ 目录下运行）：
    # 沙盒/开发机（z-ai CLI，无需 API key）：
    python scripts/eval_llm_judge.py \
        --predictions outputs/eval_task1_cnn_gru/predictions_test.json \
        --backend cli --limit 40

    # OpenAI 兼容接口（DeepSeek/通义/GLM 等）：
    export LLM_API_KEY=sk-xxx
    python scripts/eval_llm_judge.py \
        --predictions outputs/eval_task1_cnn_gru/predictions_test.json \
        --backend openai --base-url https://api.deepseek.com/v1 \
        --model deepseek-chat --limit 40

    # 无网络兜底（启发式）：
    python scripts/eval_llm_judge.py --predictions ... --backend heuristic

产物：outputs/llm_judge_<exp_name>.json（逐条分数 + 均值汇总）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.llm_judge import (
    DIMENSIONS, CliClient, OpenAICompatClient, heuristic_judge,
    judge_predictions, judge_predictions_batch,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LLM-as-Judge 评测（选做二）")
    p.add_argument("--predictions", required=True,
                   help="任务一 eval.py 导出的 predictions_test.json")
    p.add_argument("--backend", choices=["openai", "cli", "heuristic"],
                   default="heuristic", help="裁判后端")
    p.add_argument("--model", default="glm-4-plus", help="openai 后端的模型名")
    p.add_argument("--base-url", default=os.getenv("LLM_BASE_URL", ""),
                   help="OpenAI 兼容接口地址（或环境变量 LLM_BASE_URL）")
    p.add_argument("--api-key-env", default="LLM_API_KEY",
                   help="API key 所在环境变量名（默认 LLM_API_KEY）")
    p.add_argument("--limit", type=int, default=None, help="只评前 N 条（控制调用成本）")
    p.add_argument("--batch-size", type=int, default=0,
                   help=">0 时启用批量模式：一次请求评一批（限流环境推荐，如 20）")
    p.add_argument("--out", default=None, help="输出 json 路径")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    records = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    print(f"[llm-judge] 待评记录 {len(records)} 条，后端={args.backend}")

    if args.backend == "openai":
        api_key = os.getenv(args.api_key_env, "")
        if not api_key:
            raise SystemExit(
                f"缺少 API key：请 export {args.api_key_env}=... 后重试，"
                "或改用 --backend cli / heuristic。"
            )
        client = OpenAICompatClient(model=args.model, base_url=args.base_url,
                                    api_key=api_key)
    elif args.backend == "cli":
        client = CliClient()
    else:
        client = None  # heuristic_judge 兜底

    if args.batch_size and args.batch_size > 0 and client is not None:
        result = judge_predictions_batch(records, client=client,
                                         batch_size=args.batch_size)
    else:
        result = judge_predictions(records, client=client, limit=args.limit)

    pred_path = Path(args.predictions)
    out = (Path(args.out) if args.out else
           pred_path.parent / "llm_judge.json")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    print("[llm-judge] 均值：", {d: result["mean"][d] for d in DIMENSIONS})
    print(f"[llm-judge] LLM 回退启发式：{result['llm_fallback_count']}/{result['count']} 条")
    print(f"[llm-judge] 明细已写入 {out}")


if __name__ == "__main__":
    main()
