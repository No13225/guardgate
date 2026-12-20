"""向量近鄰搜尋：自行實作的暴力搜尋（對照組）與 hnswlib 的 HNSW。

兩者介面相同：add(vectors, ids) / search(query, k) -> [(id, cosine_similarity)]
向量一律先做 L2 正規化，內積即為 cosine 相似度。
"""
from __future__ import annotations

import numpy as np


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


class BruteForceIndex:
    """O(N·d) 逐一比較，結果是精確答案，用來量 HNSW 的 recall 與加速比。"""

    def __init__(self, dim: int):
        self.dim = dim
        self.vecs = np.zeros((0, dim), dtype=np.float32)
        self.ids: list[int] = []

    def add(self, vectors, ids) -> None:
        self.vecs = np.vstack([self.vecs, _normalize(vectors)])
        self.ids.extend(int(i) for i in ids)

    def search(self, query, k: int = 1):
        if not self.ids:
            return []
        sims = self.vecs @ _normalize(query)[0]
        k = min(k, len(self.ids))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [(self.ids[i], float(sims[i])) for i in top]

    def __len__(self):
        return len(self.ids)


class HNSWIndex:
    """包裝 hnswlib。ef_search 越大越準越慢；M 為每層鄰居數。"""

    def __init__(self, dim: int, max_elements: int = 10000, M: int = 16,
                 ef_construction: int = 200, ef_search: int = 64):
        import hnswlib
        self.dim = dim
        self.index = hnswlib.Index(space="ip", dim=dim)
        self.index.init_index(max_elements=max_elements, M=M, ef_construction=ef_construction)
        self.index.set_ef(ef_search)
        self.n = 0

    def add(self, vectors, ids) -> None:
        v = _normalize(vectors)
        if self.n + len(v) > self.index.get_max_elements():
            self.index.resize_index(max(2 * self.index.get_max_elements(), self.n + len(v)))
        self.index.add_items(v, np.asarray(list(ids), dtype=np.int64))
        self.n += len(v)

    def search(self, query, k: int = 1):
        if self.n == 0:
            return []
        k = min(k, self.n)
        self.index.set_ef(max(self.index.ef, k))
        labels, dists = self.index.knn_query(_normalize(query), k=k)
        # space="ip" 時 hnswlib 回傳 1 - 內積
        return [(int(l), float(1.0 - d)) for l, d in zip(labels[0], dists[0])]

    def __len__(self):
        return self.n


def make_index(kind: str, dim: int, **kw):
    if kind == "hnsw":
        try:
            return HNSWIndex(dim, **kw)
        except ImportError:
            pass  # 沒裝 hnswlib 時退回暴力搜尋
    return BruteForceIndex(dim)
