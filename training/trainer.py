"""通用训练器：任务一 caption 模型（任意满足 CaptionModel 契约的模型均可）。

支持 Teacher Forcing 与 token 级 scheduled sampling（teacher_forcing_ratio<1 开启）。
损失：交叉熵，忽略 <pad>。训练循环、checkpoint、日志统一在此。
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.optim import Adam

from models.base import CaptionModel
from utils.config import Config
from utils.device import get_device
from utils.logger import get_logger


class CaptionTrainer:
    def __init__(self, model: CaptionModel, cfg: Config, vocab, device=None,
                 optimizer=None, log=None):
        self.device = device or get_device()
        self.model = model.to(self.device)
        self.cfg = cfg
        self.vocab = vocab
        self.pad_idx = vocab.pad_idx
        self.criterion = nn.CrossEntropyLoss(ignore_index=self.pad_idx)
        self.optimizer = optimizer or Adam(
            self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.log = log or get_logger("trainer")

    def _forward_loss(self, images, captions) -> torch.Tensor:
        logits = self.model(images, captions[:, :-1])   # (B, L-1, V)
        targets = captions[:, 1:]
        return self.criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

    def _scheduled_loss(self, images, captions, tf_ratio) -> torch.Tensor:
        """token 级 scheduled sampling：每位置以 tf_ratio 用真值，否则用模型自身 argmax。"""
        B, L = captions.shape
        inp = captions[:, :1]
        losses = []
        for t in range(L - 1):
            logits = self.model(images, inp)             # (B, t+1, V)
            nxt = logits[:, -1]
            losses.append(self.criterion(nxt, captions[:, t + 1]))
            teacher = (torch.rand(B, device=self.device) < tf_ratio)
            gt = captions[:, t + 1]
            pred = nxt.argmax(dim=-1).detach()
            tok = torch.where(teacher, gt, pred)
            inp = torch.cat([inp, tok.unsqueeze(1)], dim=1)
        return torch.stack(losses).mean()

    def train_epoch(self, loader) -> float:
        self.model.train()
        tf_ratio = self.cfg.teacher_forcing_ratio
        running, n = 0.0, 0
        for batch in loader:
            images = batch["image"].to(self.device)
            captions = batch["caption"].to(self.device)
            self.optimizer.zero_grad()
            loss = self._forward_loss(images, captions) if tf_ratio >= 1.0 \
                else self._scheduled_loss(images, captions, tf_ratio)
            loss.backward()
            self.optimizer.step()
            running += loss.item() * images.size(0)
            n += images.size(0)
        return running / max(n, 1)

    def fit(self, loader, epochs=None, ckpt_dir=None, val_loader=None, eval_fn=None,
            select_metric="BLEU"):
        """训练并在验证集上按 select_metric 选优，仅保存最优权重 best.pt。

        有验证集时不再每轮无条件存 epoch_N.pt（避免几十 GB 磁盘占用），
        且最优权重判据对指标键名做大小写不敏感匹配，避免键名不一致导致失效。
        """
        import os
        epochs = epochs or self.cfg.epochs
        best_score = float("-inf")
        has_val = val_loader is not None and eval_fn is not None
        if ckpt_dir is not None:
            os.makedirs(ckpt_dir, exist_ok=True)
        for epoch in range(1, epochs + 1):
            loss = self.train_epoch(loader)
            self.log.info(f"[epoch {epoch}/{epochs}] train_loss={loss:.4f}")
            if has_val:
                self.model.eval()
                with torch.no_grad():
                    scores = eval_fn(self.model, val_loader)
                self.log.info(f"[epoch {epoch}] val={scores}")
                key = next((k for k in scores if str(k).lower() == select_metric.lower()), None)
                if key is None:
                    raise KeyError(
                        f"验证指标 {select_metric!r} 不在评测返回键 {list(scores)} 中，"
                        "最优权重判据无法取值；请统一指标键名。"
                    )
                score = float(scores[key])
                if ckpt_dir is not None and score > best_score:
                    best_score = score
                    torch.save(self.model.state_dict(), f"{ckpt_dir}/best.pt")
                    self.log.info(
                        f"[epoch {epoch}] new best {key}={score:.4f} -> {ckpt_dir}/best.pt"
                    )
            elif ckpt_dir is not None:
                # 无验证集时退化为保存最后一轮，便于评测脚本加载
                torch.save(self.model.state_dict(), f"{ckpt_dir}/last.pt")
        return self.model

    def save_checkpoint(self, path):
        torch.save({"model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict()}, path)

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
