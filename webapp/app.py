# -*- coding: utf-8 -*-
"""FoodLens 演示网页：本地选择图片 -> 生成描述 / 结构化膳食记录。

运行（在 code/ 目录下）：
    python webapp/app.py
然后浏览器打开 http://127.0.0.1:5000

任务一（图像描述）已接入真实推理（加载 outputs/*/best.pt）。
任务二（结构化膳食）暂未训练，返回占位。
"""
from __future__ import annotations

import io
import os
import sys

from flask import Flask, render_template, request, jsonify

# 把 code/ 加到 sys.path，使顶层绝对导入（from data / models / ...）可用
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 单张图上限 16MB

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ---- 推理组件（懒加载，按需缓存，避免 import 阶段耗时长）----
_MODELS = {}  # exp_name -> (model, vocab, cfg, transform, device, generate_fn)

# 可选模型
MODEL_TYPE_MAP = {
    "task1_cnn_gru": "cnn_gru",
    "task1_grid_transformer": "grid_transformer",
}
MODEL_LABELS = {
    "task1_cnn_gru": "模型1（CNN+GRU）",
    "task1_grid_transformer": "模型3（Grid+Transformer）",
}


def _load_model(exp_name: str):
    """加载指定实验的 best.pt + vocab，返回 (model, vocab, cfg, transform, device, generate_fn)。"""
    import torch
    from utils.config import load_config
    from utils.device import get_device
    from data.vocab import Vocabulary
    from data.transforms import get_image_transform
    from models import build_model
    from training.decode import generate_captions

    cfg_path = f"configs/{exp_name}.yaml"
    ckpt_path = f"outputs/{exp_name}/best.pt"

    cfg = load_config(cfg_path)
    cfg.model_type = MODEL_TYPE_MAP.get(exp_name, cfg.model_type)

    device = get_device(prefer_cuda=torch.cuda.is_available())

    vocab_path = cfg.data_root + "/vocab.json" if os.path.exists(cfg.data_root + "/vocab.json") else "vocab.json"
    if os.path.exists(vocab_path):
        vocab = Vocabulary.load(vocab_path)
    else:
        raise FileNotFoundError(f"词表文件不存在：{vocab_path}")

    cfg.vocab_size = len(vocab)
    model = build_model(cfg, vocab).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        ckpt = ckpt["model"]
    model.load_state_dict(ckpt)
    model.eval()

    transform = get_image_transform(train=False)
    return model, vocab, cfg, transform, device, generate_captions


def _get_model(exp_name: str):
    """按 exp_name 取模型（已加载则复用缓存，未加载则加载）。"""
    if exp_name not in _MODELS:
        _MODELS[exp_name] = _load_model(exp_name)
    return _MODELS[exp_name]


def _allowed(filename: str) -> bool:
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXTS


@app.route("/")
def index():
    return render_template("index.html")


DEFAULT_EXP = "task1_cnn_gru"


@app.route("/predict", methods=["POST"])
def predict():
    import torch
    from PIL import Image

    if "image" not in request.files:
        return jsonify({"error": "未收到图片"}), 400
    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "未选择文件"}), 400
    if not _allowed(file.filename):
        return jsonify({"error": f"不支持的格式，请上传 {'/'.join(ALLOWED_EXTS)}"}), 400

    exp_name = request.form.get("model", DEFAULT_EXP)
    if exp_name not in MODEL_TYPE_MAP:
        return jsonify({"error": f"未知模型：{exp_name}"}), 400

    try:
        model, vocab, cfg, transform, device, generate_captions = _get_model(exp_name)
    except FileNotFoundError as e:
        return jsonify({"error": f"模型或词表缺失：{e}"}), 500

    raw = file.read()
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            captions = generate_captions(
                model, tensor,
                beam_size=int(getattr(cfg, "beam_size", 5)),
                max_len=int(getattr(cfg, "max_len", 30)),
                vocab=vocab,
                bos_idx=vocab.bos_idx,
                eos_idx=vocab.eos_idx,
                length_penalty=float(getattr(cfg, "length_penalty", 1.0)),
            )
        caption = captions[0]
    except Exception as e:
        return jsonify({"error": f"推理失败：{e}"}), 500

    meal = {"items": [], "message": "（任务二模型尚未训练/加载）"}

    return jsonify({
        "caption": caption,
        "meal": meal,
        "size": len(raw),
        "model": exp_name,
        "model_label": MODEL_LABELS.get(exp_name, exp_name),
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
