"""日志工具：统一的控制台 + 文件日志。

所有模块通过 get_logger(name) 获取 logger；实验级日志用 setup_logging。
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """返回一个已配置、不重复挂 handler 的 logger。"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter(
            "[%(asctime)s] %(name)s %(levelname)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def setup_logging(log_dir: str | Path, exp_name: str, level: int = logging.INFO) -> logging.Logger:
    """创建实验 logger，同时写控制台和 <log_dir>/<exp_name>.log。

    返回后可在训练脚本里用 log.info(...) 记录超参、loss、评测结果。
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger(exp_name, level=level)
    file_handler = logging.FileHandler(log_dir / f"{exp_name}.log", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] %(name)s %(levelname)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(file_handler)
    return logger
