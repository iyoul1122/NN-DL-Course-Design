"""选做一：强化学习优化描述指标（SCST，Self-Critical Sequence Training）。

包任意满足 CaptionModel 契约的解码器；对采样句按 reward 计算优势
（采样句 reward - greedy 基线 reward），用 REINFORCE 梯度直接优化评测指标。

本次更新（王语晨，衔接罗伊的 RLTrainer 骨架）：
  * 奖励函数逐样本化：新增 entity_f1_reward（词级实体 F1，纯 Python、确定性）
    与 cider_reward（逐样本 CIDEr-D，走 pycocoevalcap），
    get_reward_fn 按名字取函数；旧的 composite_reward（句群级）保留兼容。
    逐样本奖励让 SCST 的优势函数真正逐样本起作用（旧实现整批共享同一分数，
    优势恒定，退化成"整体推高/压低似然"）；
  * 修复 scst_loss 的输入错位：采样序列补 <bos> 后再切输入/目标
    （旧实现从第一个词开始喂解码器，首 token 拿不到梯度）；
  * sample_decode 返回的行保留 <eos>（NLL 目标含终止符，RL 不会训飞"停止"行为）。

用法见 scripts/train_rl.py。
"""
from __future__ import annotations

from collections import Counter

import torch
import torch.nn as nn
from torch.optim import Adam

from metrics.caption_metrics import evaluate_caption
from utils.config import Config
from utils.logger import get_logger
from utils.device import get_device
from training.decode import sample_decode


def composite_reward(predictions, references, metrics=("BLEU", "ROUGE-L", "CIDEr-D")) -> list:
    """句群级 reward（旧默认，保留兼容）：整批指标均值，批内所有样本同分。

    注意：批内同分意味着 SCST 的优势函数对每个样本都一样，逐样本信用分配失效；
    正式实验请改用 entity_f1_reward / cider_reward。
    """
    scores = evaluate_caption(predictions, references, metrics)
    val = sum(scores[m] for m in metrics) / len(metrics)
    return [val] * len(predictions)


def _tokens(s: str) -> list[str]:
    return [t for t in s.lower().replace(",", " ").replace(".", " ").split() if t]


def entity_f1_reward(predictions, references) -> list:
    """逐样本实体 F1（词级）：预测与参考的多重集 F1，再对多条参考取最大。

    无额外依赖、确定性、逐样本——SCST 默认 reward。对应作业"实体 F1"口径
    （食物名等实词以词为单位命中；演示与正式实验通用）。
    """
    out = []
    for pred, refs in zip(predictions, references):
        if isinstance(refs, str):
            refs = [refs]
        pt = Counter(_tokens(pred))
        best = 0.0
        for ref in refs:
            rt = Counter(_tokens(ref))
            if not pt or not rt:
                continue
            tp = sum((pt & rt).values())
            prec, rec = tp / sum(pt.values()), tp / sum(rt.values())
            best = max(best, 2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        out.append(best)
    return out


def cider_reward(predictions, references) -> list:
    """逐样本 CIDEr-D（0~1 区间）：pycocoevalcap 按图返回分数。

    注意：CIDEr 的 IDF 统计来自传入的参考句集合，逐批估计与全量统计有偏差；
    batch 越大越接近正式口径（建议 >= 16）。无法计算时回退 entity F1。
    """
    try:
        gts = {i: list(refs) if not isinstance(refs, str) else [refs]
               for i, refs in enumerate(references)}
        res = {i: [pred] for i, pred in enumerate(predictions)}
        from pycocoevalcap.cider.cider import Cider
        _, scores = Cider().compute_score(gts, res)
        return [float(s) for s in scores]
    except Exception:
        return entity_f1_reward(predictions, references)


REWARD_FNS = {
    "entity_f1": entity_f1_reward,
    "cider": cider_reward,
    "composite": composite_reward,
}


def get_reward_fn(name: str):
    """按配置名取 reward 函数（未知名字回退 entity_f1 并告警）。"""
    fn = REWARD_FNS.get(name)
    if fn is None:
        get_logger("rl_trainer").warning(f"未知 reward {name!r}，回退 entity_f1")
        fn = entity_f1_reward
    return fn


class RLTrainer:
    def __init__(self, model, cfg: Config, vocab, device=None, optimizer=None,
                 reward_fn=None, log=None):
        self.device = device or get_device()
        self.model = model.to(self.device)
        self.cfg = cfg
        self.vocab = vocab
        self.pad_idx = vocab.pad_idx
        self.criterion = nn.CrossEntropyLoss(ignore_index=self.pad_idx, reduction="none")
        # 未显式传 reward 时按 cfg.reward 选（默认逐样本实体 F1）
        self.reward_fn = reward_fn or get_reward_fn(getattr(cfg, "reward", "entity_f1"))
        self.optimizer = optimizer or Adam(model.parameters(), lr=cfg.lr)
        self.log = log or get_logger("rl_trainer")
        self.temperature = float(getattr(cfg, "rl_temperature", 1.0))

    def _reward(self, ids_list, references) -> torch.Tensor:
        preds = [" ".join(self.vocab.decode(r.tolist())) for r in ids_list]
        return torch.tensor(self.reward_fn(preds, references), device=self.device,
                            dtype=torch.float32)

    def scst_loss(self, images, references):
        self.model.train()
        enc_out = self.model.encoder(images, mode=self.model.mode)
        bos, eos = self.vocab.bos_idx, self.vocab.eos_idx
        with torch.no_grad():
            base_ids = self.model.decoder.generate(
                enc_out, max_len=self.cfg.max_len, bos_idx=bos, eos_idx=eos)
            reward_base = self._reward(base_ids, references)
        sample_ids = sample_decode(
            self.model.decoder, enc_out, max_len=self.cfg.max_len, bos_idx=bos,
            eos_idx=eos, temperature=self.temperature)
        reward_sample = self._reward(sample_ids, references)
        # 采样序列补 <bos> 作为解码输入起点：input=[<bos>,w1,...], target=[w1,...]
        # （旧实现直接从 w1 起喂，首 token 的对数似然拿不到梯度）
        ids_padded = torch.nn.utils.rnn.pad_sequence(
            [t.view(-1) if t.dim() > 1 else t for t in sample_ids],
            batch_first=True, padding_value=self.pad_idx)
        B = ids_padded.size(0)
        bos_col = torch.full((B, 1), bos, dtype=torch.long, device=ids_padded.device)
        full = torch.cat([bos_col, ids_padded], dim=1)
        logits = self.model.decoder(enc_out, full[:, :-1])  # (B, L, V)
        targets = full[:, 1:]
        nll = self.criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        nll = nll.reshape(targets.shape).sum(dim=1)               # 每样本 NLL 和
        return -((reward_sample - reward_base) * nll).mean()

    def train_step(self, images, references) -> float:
        self.optimizer.zero_grad()
        loss = self.scst_loss(images, references)
        loss.backward()
        if getattr(self.cfg, "grad_clip", 0):
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.cfg.grad_clip))
        self.optimizer.step()
        return loss.item()
