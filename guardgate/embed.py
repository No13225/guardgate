"""嵌入模型介面。

- HashingEmbedder：字元 n-gram 雜湊向量，不需下載模型，用於離線開發與單元測試。
  它只抓「字面相近」，抓不到真正的換句話說，正式實驗要換成 bge-m3。
- SentenceTransformerEmbedder：bge-m3 等句向量模型（Colab 上用）。
"""
from __future__ import annotations

import hashlib

import numpy as np

from .text import normalize


class HashingEmbedder:
    def __init__(self, dim: int = 512, ngram: tuple[int, ...] = (1, 2, 3)):
        self.dim = dim
        self.ngram = ngram
        self.name = f"hashing-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        t = normalize(text).replace(" ", "")
        v = np.zeros(self.dim, dtype=np.float32)
        for n in self.ngram:
            for i in range(len(t) - n + 1):
                h = int.from_bytes(hashlib.md5(t[i:i + n].encode()).digest()[:4], "little")
                v[h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-m3", device: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.name = model_name

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=32),
                          dtype=np.float32)


def get_embedder(kind: str = "hashing", **kw):
    if kind == "hashing":
        return HashingEmbedder(**kw)
    return SentenceTransformerEmbedder(model_name=kind, **kw)
