# -*- coding: utf-8 -*-
"""通用训练器：任务一 caption 模型（任意满足 CaptionModel 契约的模型均可）。

支持 Teacher Forcing 与 token 级 scheduled sampling（teacher_forcing_ratio<1 开启）。
损失：词级交叉熵（ignore <pad>，可选 label smoothing）。

本次融合新增（均可通过 Config 关闭，保持骨架行为为默认退化）：
  * AMP 混合精度：GPU 上自动启用（cfg.use_amp），CPU 自动关闭；
  * 梯度范数裁剪：cfg.grad_clip（0 关闭）；
  * 骨干分组学习率：cfg.finetune_backbone=True 时骨干参数单独用
    cfg.backbone_lr（默认 1e-5），其余参数用 cfg.lr；
  * ReduceLROnPlateau：按验证损失自动降学习率（cfg.scheduler）；
  * 验证损失监控：最优模型存 best.pt、每轮存 last.pt、训练曲线存
    train_log.json；
  * 早停：验证损失连续 cfg.early_stop_patience 轮不下降则提前结束；
  * 指标评测按 cfg.eval_every 间隔进行（束搜索较慢，不宜每轮全量评测）；
  * 修复：scheduled sampling 原实现每步都重跑 encoder（L 次重复前向），
    现改为 encoder 只前向一次，循环内只调 decoder。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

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
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=self.pad_idx,
            label_smoothing=float(getattr(cfg, "label_smoothing", 0.0)),
        )
        self.optimizer = optimizer or self._build_optimizer()
        self.log = log or get_logger("trainer")
        self.use_amp = bool(getattr(cfg, "use_amp", True)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.use_amp)

    # ------------------------------------------------------------ 优化器
    def _build_optimizer(self) -> Adam:
        """解码器/编码投影用 cfg.lr；微调骨干时骨干参数用 cfg.backbone_lr。"""
        cfg = self.cfg
        backbone_params, other_params = [], []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("encoder.backbone."):
                backbone_params.append(p)
            else:
                other_params.append(p)
        groups = [{"params": other_params, "lr": cfg.lr}]
        if backbone_params:
            groups.append({"params": backbone_params,
                           "lr": float(getattr(cfg, "backbone_lr", 1e-5))})
        return Adam(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)

    def _amp_ctx(self):
        return torch.autocast(device_type=self.device.type, enabled=self.use_amp)

    # ------------------------------------------------------------ 损失
    def _forward_loss(self, images, captions) -> torch.Tensor:
        logits = self.model(images, captions[:, :-1])   # (B, L-1, V)
        targets = captions[:, 1:]
        return self.criterion(logits.reshape(-1, logits.size(-1)),
                              targets.reshape(-1))

    def _scheduled_loss(self, images, captions, tf_ratio) -> torch.Tensor:
        """token 级 scheduled sampling：encoder 只前向一次，逐步由解码器自回归。"""
        model = self.model
        enc_out = model.encoder(images, mode=model.mode)
        B, L = captions.shape
        inp = captions[:, :1]
        losses = []
        for t in range(L - 1):
            logits = model.decoder(enc_out, inp)        # (B, t+1, V)
            nxt = logits[:, -1]
            losses.append(self.criterion(nxt, captions[:, t + 1]))
            teacher = torch.rand(B, device=self.device) < tf_ratio
            gt = captions[:, t + 1]
            pred = nxt.argmax(dim=-1).detach()
            tok = torch.where(teacher, gt, pred)
            inp = torch.cat([inp, tok.unsqueeze(1)], dim=1)
        return torch.stack(losses).mean()

    # ------------------------------------------------------------ 训练 / 验证
    def train_epoch(self, loader) -> float:
        self.model.train()
        tf_ratio = self.cfg.teacher_forcing_ratio
        clip = float(getattr(self.cfg, "grad_clip", 0.0))
        running, n = 0.0, 0
        for batch in loader:
            images = batch["image"].to(self.device, non_blocking=True)
            captions = batch["caption"].to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            with self._amp_ctx():
                loss = (self._forward_loss(images, captions) if tf_ratio >= 1.0
                        else self._scheduled_loss(images, captions, tf_ratio))
            self.scaler.scale(loss).backward()
            if clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            running += loss.item() * images.size(0)
            n += images.size(0)
        return running / max(n, 1)

    @torch.no_grad()
    def validate_loss(self, loader):
        """验证集词级交叉熵（用于调度器 / 早停 / best 选择，比指标评测快得多）。

        若传入的 loader 是评测格式（批次无 caption 字段），返回 None，
        调用方自动跳过基于损失的监控，其余逻辑不受影响。
        """
        self.model.eval()
        running, n = 0.0, 0
        for batch in loader:
            if "caption" not in batch:
                return None
            images = batch["image"].to(self.device, non_blocking=True)
            captions = batch["caption"].to(self.device, non_blocking=True)
            with self._amp_ctx():
                loss = self._forward_loss(images, captions)
            running += loss.item() * images.size(0)
            n += images.size(0)
        return running / max(n, 1)

    # ------------------------------------------------------------ 主循环
    def fit(self, loader, epochs=None, ckpt_dir=None, val_loader=None, eval_fn=None,
            val_loss_loader=None, select_metric="BLEU"):
        """训练主循环。

        val_loader    : 评测格式的验证集（供 eval_fn 算指标）；
        val_loss_loader: 训练格式的验证集（供验证损失监控）；不传时退化为
                         复用 val_loader（若是评测格式则自动跳过损失监控）。
        best.pt 判据：优先按验证集 select_metric（大小写不敏感）选优；
        未跑指标评测的轮次退化为按 val_loss 选优；两者都无时保存 last.pt。
        不再每轮无条件存 epoch_N.pt。
        """
        epochs = epochs or self.cfg.epochs
        ckpt_dir = Path(ckpt_dir) if ckpt_dir else None
        if ckpt_dir is not None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
        loss_loader = val_loss_loader if val_loss_loader is not None else val_loader

        patience = int(getattr(self.cfg, "early_stop_patience", 0) or 0)
        eval_every = int(getattr(self.cfg, "eval_every", 0) or 0)
        scheduler = None
        if str(getattr(self.cfg, "scheduler", "none")) == "plateau" \
                and loss_loader is not None:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", factor=0.5, patience=2)

        best_loss, bad_epochs = float("inf"), 0
        best_metric = float("-inf")
        best_path = ckpt_dir / "best.pt" if ckpt_dir else None
        last_path = ckpt_dir / "last.pt" if ckpt_dir else None
        history = []

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_loss = self.train_epoch(loader)
            rec = {"epoch": epoch, "train_loss": round(train_loss, 4),
                   "lr": self.optimizer.param_groups[0]["lr"]}
            msg = f"[epoch {epoch}/{epochs}] train_loss={train_loss:.4f}"

            stop = False
            val_loss = None
            is_best_loss = False
            if loss_loader is not None:
                val_loss = self.validate_loss(loss_loader)
            if val_loss is not None:
                rec["val_loss"] = round(val_loss, 4)
                msg += f" val_loss={val_loss:.4f}"
                if scheduler is not None:
                    scheduler.step(val_loss)
                is_best_loss = val_loss < best_loss - 1e-4
                if is_best_loss:
                    best_loss, bad_epochs = val_loss, 0
                else:
                    bad_epochs += 1
                    if patience and bad_epochs >= patience:
                        stop = True

            # 指标评测较慢（含束搜索生成），按 eval_every 间隔进行
            scores = None
            if (eval_fn is not None and val_loader is not None and eval_every
                    and (epoch % eval_every == 0 or epoch == epochs)):
                self.model.eval()
                with torch.no_grad():
                    scores = eval_fn(self.model, val_loader)
                rec["val_metrics"] = scores
                msg += f" val_metrics={scores}"

            # best.pt 选优：优先用验证指标，否则退化为验证损失
            if scores is not None:
                key = next((k for k in scores if str(k).lower() == select_metric.lower()), None)
                if key is None:
                    raise KeyError(
                        f"验证指标 {select_metric!r} 不在评测返回键 {list(scores)} 中，"
                        "最优权重判据无法取值；请统一指标键名。"
                    )
                score = float(scores[key])
                if score > best_metric:
                    best_metric = score
                    if best_path is not None:
                        self.save_checkpoint(best_path, epoch, val_loss)
                        msg += f" (best {key}={score:.2f})"
            elif is_best_loss and best_metric == float("-inf"):
                if best_path is not None:
                    self.save_checkpoint(best_path, epoch, val_loss)
                    msg += " (best by val_loss)"

            rec["seconds"] = round(time.time() - t0, 1)
            history.append(rec)
            self.log.info(msg + (" | 早停" if stop else ""))
            if last_path is not None:
                self.save_checkpoint(last_path, epoch, val_loss)
            if stop:
                self.log.info(f"[early-stop] 验证损失连续 {patience} 轮未下降，提前结束")
                break

        if ckpt_dir is not None:
            with open(ckpt_dir / "train_log.json", "w", encoding="utf-8") as f:
                json.dump(history, f, ensure_ascii=False, indent=1)
        return self.model

    # ------------------------------------------------------------ 检查点
    def save_checkpoint(self, path, epoch=None, val_loss=None) -> None:
        torch.save({"model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "epoch": epoch, "val_loss": val_loss,
                    "cfg": self.cfg.to_dict()}, path)

    def load_checkpoint(self, path) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
