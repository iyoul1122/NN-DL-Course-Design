"""选做一：强化学习优化描述指标（SCST，Self-Critical Sequence Training）。

包任意满足 CaptionModel 契约的解码器；reward 默认用任务一指标（BLEU/ROUGE-L/CIDEr-D）
的均值（因作业去掉了 METEOR）。reward 可插拔。
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.optim import Adam

from metrics.caption_metrics import evaluate_caption
from utils.config import Config
from utils.logger import get_logger
from utils.device import get_device
from training.decode import sample_decode


def composite_reward(predictions, references, metrics=("BLEU", "ROUGE-L", "CIDEr-D")) -> list:
    """默认 reward：各指标取均值（指标本身大致在 [0,1]）。"""
    scores = evaluate_caption(predictions, references, metrics)
    val = sum(scores[m] for m in metrics) / len(metrics)
    return [val] * len(predictions)


class RLTrainer:
    def __init__(self, model, cfg: Config, vocab, device=None, optimizer=None,
                 reward_fn=None, log=None):
        self.device = device or get_device()
        self.model = model.to(self.device)
        self.cfg = cfg
        self.vocab = vocab
        self.pad_idx = vocab.pad_idx
        self.criterion = nn.CrossEntropyLoss(ignore_index=self.pad_idx, reduction="none")
        self.reward_fn = reward_fn or composite_reward
        self.optimizer = optimizer or Adam(model.parameters(), lr=cfg.lr)
        self.log = log or get_logger("rl_trainer")

    def _reward(self, ids_list, references) -> torch.Tensor:
        preds = [" ".join(self.vocab.decode(r.tolist())) for r in ids_list]
        return torch.tensor(self.reward_fn(preds, references), device=self.device)

    def scst_loss(self, images, references):
        self.model.train()
        enc_out = self.model.encoder(images, mode=self.model.mode)
        bos, eos = self.vocab.bos_idx, self.vocab.eos_idx
        with torch.no_grad():
            base_ids = self.model.decoder.generate(
                enc_out, max_len=self.cfg.max_len, bos_idx=bos, eos_idx=eos)
            reward_base = self._reward(base_ids, references)
        sample_ids = sample_decode(
            self.model.decoder, enc_out, max_len=self.cfg.max_len, bos_idx=bos, eos_idx=eos)
        reward_sample = self._reward(sample_ids, references)
        ids_padded = torch.nn.utils.rnn.pad_sequence(
            [t.view(-1) if t.dim() > 1 else t for t in sample_ids],
            batch_first=True, padding_value=self.pad_idx)
        logits = self.model.decoder(enc_out, ids_padded[:, :-1])  # (B, L-1, V)
        targets = ids_padded[:, 1:]
        nll = self.criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        nll = nll.reshape(targets.shape).sum(dim=1)               # 每样本 NLL 和
        return -((reward_sample - reward_base) * nll).mean()

    def train_step(self, images, references) -> float:
        self.optimizer.zero_grad()
        loss = self.scst_loss(images, references)
        loss.backward()
        self.optimizer.step()
        return loss.item()
