"""端到端图文描述模型组合 + 构造器。

ImageCaptionModel 把 encoder + decoder 组合起来，统一 forward/generate；
generate 借助 Vocabulary 把 token id 解码成字符串（满足 CaptionModel 契约）。
build_model(cfg, vocab) 按 cfg.model_type 产出两套作业要求的模型之一：
  - 'cnn_gru'           -> GlobalEncoder + GRUDecoder（模型1）
  - 'grid_transformer'  -> SequenceEncoder + TransformerDecoder（模型3）
"""
from __future__ import annotations

from models.base import CaptionModel
from models.backbones.cnn_backbone import CNNBackbone
from models.decoders.gru_decoder import GRUDecoder
from models.decoders.transformer_decoder import TransformerDecoder
from models.encoders.global_encoder import GlobalEncoder
from models.encoders.sequence_encoder import SequenceEncoder
from utils.config import Config
from data.vocab import Vocabulary


class ImageCaptionModel(CaptionModel):
    def __init__(self, encoder, decoder, vocab: Vocabulary, mode: str = "global"):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.vocab = vocab
        self.mode = mode

    def forward(self, images: torch.Tensor, captions: torch.Tensor | None = None) -> torch.Tensor:
        enc_out = self.encoder(images, mode=self.mode)
        return self.decoder(enc_out, captions)

    def generate(self, images: torch.Tensor, **kwargs) -> list[str]:
        enc_out = self.encoder(images, mode=self.mode)
        ids = self.decoder.generate(enc_out, **kwargs)  # (B, L)
        return [" ".join(self.vocab.decode(row.tolist())) for row in ids]


def build_model(cfg: Config, vocab: Vocabulary) -> ImageCaptionModel:
    """按 cfg.model_type 构造模型。vocab 提供词表大小与解码。"""
    d = cfg.embed_dim
    if cfg.model_type == "cnn_gru":
        encoder = GlobalEncoder(embed_dim=d)
        decoder = GRUDecoder(
            vocab_size=len(vocab), embed_dim=d, hidden_dim=d, context_dim=d
        )
        mode = "global"
    elif cfg.model_type == "grid_transformer":
        encoder = SequenceEncoder(d_model=d)
        decoder = TransformerDecoder(
            vocab_size=len(vocab), d_model=d, num_layers=3, nhead=8
        )
        mode = "grid"
    else:
        raise ValueError(f"未知的 model_type: {cfg.model_type}")
    return ImageCaptionModel(encoder, decoder, vocab, mode=mode)
