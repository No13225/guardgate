"""自行實作的 Bloom Filter。

用 m 個位元、k 個雜湊函數。雜湊採 double hashing：
    h_i(x) = (h1(x) + i * h2(x)) mod m
h1、h2 取自 blake2b 的兩段 64-bit，避免依賴 Python 內建 hash（每次啟動都會變）。

Bloom Filter 只會「可能在」或「一定不在」，所以第一層把它當成快速前置過濾：
說「可能在」時，再用精確集合確認，誤判就不會變成誤擋。
"""
from __future__ import annotations

import hashlib
import math


class BloomFilter:
    def __init__(self, capacity: int, error_rate: float = 0.01):
        if capacity <= 0 or not (0 < error_rate < 1):
            raise ValueError("capacity 需 > 0，error_rate 需介於 0 與 1")
        self.capacity = capacity
        self.error_rate = error_rate
        # 最佳參數：m = -n ln p / (ln 2)^2，k = (m/n) ln 2
        self.m = max(8, math.ceil(-capacity * math.log(error_rate) / (math.log(2) ** 2)))
        self.k = max(1, round(self.m / capacity * math.log(2)))
        self.bits = bytearray((self.m + 7) // 8)
        self.count = 0

    def _hashes(self, item: str):
        d = hashlib.blake2b(item.encode("utf-8"), digest_size=16).digest()
        h1 = int.from_bytes(d[:8], "little")
        h2 = int.from_bytes(d[8:], "little") | 1  # 奇數，避免與 m 有公因數時退化
        for i in range(self.k):
            yield (h1 + i * h2) % self.m

    def add(self, item: str) -> None:
        for pos in self._hashes(item):
            self.bits[pos >> 3] |= 1 << (pos & 7)
        self.count += 1

    def __contains__(self, item: str) -> bool:
        return all(self.bits[pos >> 3] & (1 << (pos & 7)) for pos in self._hashes(item))

    def theoretical_fp_rate(self, n: int | None = None) -> float:
        """目前存放 n 個元素時的理論誤判率 (1 - e^{-kn/m})^k。"""
        n = self.count if n is None else n
        return (1 - math.exp(-self.k * n / self.m)) ** self.k

    def __repr__(self) -> str:
        return f"BloomFilter(m={self.m}, k={self.k}, n={self.count})"
