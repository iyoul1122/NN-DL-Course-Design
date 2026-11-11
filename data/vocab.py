"""英文词表：构建、加载、编码/解码。

任务一（Food-500 Cap）为英文描述，词表在此统一构建，供所有模型与评测共享。
特殊符固定为：<pad>(0) <bos>(1) <eos>(2) <unk>(3) —— 索引顺序全局一致。
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]


def tokenize(text: str) -> list[str]:
    """英文分词：小写 + 按词切分，保留单词内撇号。

    足够覆盖 Food-500 Cap 这类英文 caption；如需子词可后续换 BPE。
    """
    return re.findall(r"[a-z0-9']+", text.lower())


class Vocabulary:
    """词表：word2idx / idx2word 互查，含特殊符索引属性。"""

    def __init__(self, word2idx: dict, min_freq: int = 1):
        self.word2idx = word2idx
        self.idx2word = {idx: w for w, idx in word2idx.items()}
        self.min_freq = min_freq

    def __len__(self) -> int:
        return len(self.word2idx)

    @property
    def pad_idx(self) -> int:
        return self.word2idx[PAD_TOKEN]

    @property
    def bos_idx(self) -> int:
        return self.word2idx[BOS_TOKEN]

    @property
    def eos_idx(self) -> int:
        return self.word2idx[EOS_TOKEN]

    @property
    def unk_idx(self) -> int:
        return self.word2idx[UNK_TOKEN]

    def __getitem__(self, word: str) -> int:
        return self.word2idx.get(word, self.word2idx[UNK_TOKEN])

    def encode(self, tokens: list[str]) -> list[int]:
        return [self[w] for w in tokens]

    def decode(self, indices, skip_special: bool = True) -> list[str]:
        words = []
        for i in indices:
            w = self.idx2word.get(int(i), UNK_TOKEN)
            if skip_special and w in SPECIAL_TOKENS:
                continue
            words.append(w)
        return words

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"word2idx": self.word2idx, "min_freq": self.min_freq},
                      f, ensure_ascii=False, indent=2)

    @staticmethod
    def load(path: str | Path) -> "Vocabulary":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return Vocabulary(d["word2idx"], d.get("min_freq", 1))


def build_vocab(captions: list[str], min_freq: int = 5) -> Vocabulary:
    """从 caption 列表构建词表（词频 >= min_freq 才收录）。"""
    counter = Counter()
    for cap in captions:
        counter.update(tokenize(cap))
    word2idx = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for w, c in counter.most_common():
        if c >= min_freq:
            word2idx[w] = len(word2idx)
    return Vocabulary(word2idx, min_freq)
