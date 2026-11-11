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

    def fit(self, loader, epochs=None, ckpt_dir=None, val_loader=None, eval_fn=None):
        epochs = epochs or self.cfg.epochs
        for epoch in range(1, epochs + 1):
            loss = self.train_epoch(loader)
            self.log.info(f"[epoch {epoch}/{epochs}] train_loss={loss:.4f}")
            if val_loader is not None and eval_fn is not None:
                self.model.eval()
                with torch.no_grad():
                    scores = eval_fn(self.model, val_loader)
                self.log.info(f"[epoch {epoch}] val={scores}")
            if ckpt_dir is not None:
                self.save_checkpoint(f"{ckpt_dir}/epoch_{epoch}.pt")
        return self.model

    def save_checkpoint(self, path):
        torch.save({"model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict()}, path)

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
