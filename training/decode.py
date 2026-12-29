# -*- coding: utf-8 -*-
"""解码工具：greedy（复用 decoder.generate）、beam search、stochastic sample。
generate_captions 是推理/评测统一入口：按 beam_size 选择 greedy 或 beam。

本次融合：
  * beam_search 增加 GNMT 式长度惩罚（length_penalty，默认 1.0 即不惩罚）：
    候选得分 = 累计对数概率 / ((len + 5) / 6) ** length_penalty，
    修复束搜索偏向短句的问题（0.7 为常用值，见 configs）。
"""
from __future__ import annotations

import torch


def _ctx_from(context):
    return context["context"] if isinstance(context, dict) else context


def _prefix_len(row: torch.Tensor, eos_idx: int) -> int:
    """首个 <eos> 之前的 token 数（无 <eos> 则为全长）。"""
    pos = (row == eos_idx).nonzero(as_tuple=False)
    return int(pos[0, 0].item()) if pos.numel() else int(row.numel())


def greedy_decode(decoder, context, max_len: int = 30, bos_idx: int = 1, eos_idx: int = 2):
    return decoder.generate(context, max_len=max_len, bos_idx=bos_idx, eos_idx=eos_idx)


@torch.no_grad()
def beam_search(decoder, context, beam_size: int = 3, max_len: int = 30,
                bos_idx: int = 1, eos_idx: int = 2, length_penalty: float = 1.0):
    """束搜索（通用：每步调用 decoder.forward 取末位 logits；恒定 beam 数）。

    length_penalty: GNMT 式长度惩罚指数。1.0 = 纯累计对数概率（原骨架行为）；
    0.7 常用于抑制短句偏置。已结束的 beam 继续填充 <eos> 之外会被 -inf 屏蔽，
    最终在首个 <eos> 处截断。
    """
    ctx = _ctx_from(context)
    B, device = ctx.size(0), ctx.device
    if ctx.dim() == 3:
        cb = ctx.unsqueeze(1).expand(B, beam_size, ctx.size(1), ctx.size(2)).reshape(
            B * beam_size, ctx.size(1), ctx.size(2))
    else:
        cb = ctx.unsqueeze(1).expand(B, beam_size, ctx.size(1)).reshape(B * beam_size, ctx.size(1))
    V = None
    results = []
    for b in range(B):
        cbb = cb[b * beam_size:(b + 1) * beam_size]
        ctx_dict = {"context": cbb}
        hyp = torch.full((beam_size, 1), bos_idx, dtype=torch.long, device=device)
        scores = torch.zeros(beam_size, device=device)
        done = torch.zeros(beam_size, dtype=torch.bool, device=device)
        for _ in range(max_len):
            logits = decoder.forward(ctx_dict, hyp)      # (beam, step, V)
            V = logits.size(-1)
            logp = torch.log_softmax(logits[:, -1], dim=-1)
            non_eos = torch.arange(V, device=device) != eos_idx
            logp = logp.masked_fill(done.unsqueeze(-1) & non_eos.unsqueeze(0), float("-inf"))
            cand = (scores.unsqueeze(-1) + logp).reshape(-1)
            topk_scores, topk_idx = cand.topk(beam_size)
            prev = topk_idx // V
            tok = topk_idx % V
            hyp = torch.cat([hyp[prev], tok.unsqueeze(1)], dim=1)
            scores = topk_scores
            cbb = cbb[prev]
            done = done[prev] | (tok == eos_idx)
        # GNMT 长度惩罚后在最终候选里选最优
        norm_scores = torch.tensor(
            [scores[i].item() / ((_prefix_len(hyp[i], eos_idx) + 5) / 6) ** max(length_penalty, 1e-6)
             for i in range(hyp.size(0))], device=device)
        best = hyp[norm_scores.argmax()][1:]
        if (best == eos_idx).any():
            best = best[:(best == eos_idx).nonzero(as_tuple=False)[0][0].item()]
        results.append(best)
    return results  # list[Tensor]


def sample_decode(decoder, context, max_len: int = 30, bos_idx: int = 1,
                  eos_idx: int = 2, temperature: float = 1.0):
    """随机采样解码（RL 的 SCST 采样路线用）。返回 list[1D Tensor]。"""
    ctx = _ctx_from(context)
    B, device = ctx.size(0), ctx.device
    ctx_dict = {"context": ctx}
    hyp = torch.full((B, 1), bos_idx, dtype=torch.long, device=device)
    ended = torch.zeros(B, dtype=torch.bool, device=device)
    for _ in range(max_len):
        logits = decoder.forward(ctx_dict, hyp)
        logp = torch.log_softmax(logits[:, -1] / max(temperature, 1e-5), dim=-1)
        tok = torch.multinomial(torch.exp(logp), 1).squeeze(-1)
        hyp = torch.cat([hyp, tok.unsqueeze(1)], dim=1)
        ended |= (tok == eos_idx)
        if ended.all():
            break
    out = []
    for row in hyp[:, 1:]:
        if (row == eos_idx).any():
            # 保留 <eos>：RL 的 NLL 目标需含终止符，避免训练中"停止"行为被训飞
            row = row[:(row == eos_idx).nonzero(as_tuple=False)[0][0].item() + 1]
        out.append(row)
    return out


def generate_captions(model, images, beam_size: int = 1, max_len: int = 30,
                      vocab=None, bos_idx: int = 1, eos_idx: int = 2,
                      length_penalty: float = 1.0):
    """统一生成入口：beam_size>1 用 beam，否则 greedy；vocab 给定则返回字符串列表。"""
    enc_out = model.encoder(images, mode=model.mode)
    if beam_size and beam_size > 1:
        ids_list = beam_search(model.decoder, enc_out, beam_size, max_len,
                               bos_idx, eos_idx, length_penalty)
        ids = torch.nn.utils.rnn.pad_sequence(ids_list, batch_first=True, padding_value=0)
    else:
        ids = model.decoder.generate(enc_out, max_len=max_len,
                                     bos_idx=bos_idx, eos_idx=eos_idx)
    if vocab is not None:
        return [" ".join(vocab.decode(row.tolist())) for row in ids]
    return ids
