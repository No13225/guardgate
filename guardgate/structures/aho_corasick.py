"""自行實作的 Aho-Corasick 自動機。

建構：
  1. 把所有關鍵字插進 trie（goto 函數）
  2. 用 BFS 算 failure link：節點 v 的 fail 指向「v 所代表字串的最長真後綴」且該後綴也在 trie 中
  3. output link 合併：fail 鏈上的節點若是某關鍵字結尾，也算 v 的輸出
掃描：文字長度 n、所有命中數 z，時間 O(n + z)，與關鍵字數量無關。

以字元（不是位元組）為單位，中文可直接用。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Match:
    start: int      # 命中起點（含）
    end: int        # 命中終點（不含）
    keyword: str
    payload: object = None


class AhoCorasick:
    def __init__(self):
        self.goto: list[dict[str, int]] = [{}]
        self.fail: list[int] = [0]
        self.out: list[list[int]] = [[]]       # 每個節點結尾的關鍵字 id
        self.keywords: list[str] = []
        self.payloads: list[object] = []
        self._built = False

    def add(self, keyword: str, payload: object = None) -> None:
        if not keyword:
            return
        if self._built:
            raise RuntimeError("build() 之後不能再加關鍵字")
        node = 0
        for ch in keyword:
            nxt = self.goto[node].get(ch)
            if nxt is None:
                nxt = len(self.goto)
                self.goto[node][ch] = nxt
                self.goto.append({})
                self.fail.append(0)
                self.out.append([])
            node = nxt
        self.out[node].append(len(self.keywords))
        self.keywords.append(keyword)
        self.payloads.append(payload)

    def build(self) -> "AhoCorasick":
        q = deque()
        for nxt in self.goto[0].values():
            self.fail[nxt] = 0
            q.append(nxt)
        while q:
            u = q.popleft()
            for ch, v in self.goto[u].items():
                q.append(v)
                f = self.fail[u]
                while f and ch not in self.goto[f]:
                    f = self.fail[f]
                cand = self.goto[f].get(ch, 0)
                self.fail[v] = cand if cand != v else 0
                self.out[v] = self.out[v] + self.out[self.fail[v]]
        self._built = True
        return self

    def iter_matches(self, text: str):
        if not self._built:
            self.build()
        node = 0
        for i, ch in enumerate(text):
            while node and ch not in self.goto[node]:
                node = self.fail[node]
            node = self.goto[node].get(ch, 0)
            for kid in self.out[node]:
                kw = self.keywords[kid]
                yield Match(i + 1 - len(kw), i + 1, kw, self.payloads[kid])

    def find_all(self, text: str) -> list[Match]:
        return list(self.iter_matches(text))

    def __len__(self) -> int:
        return len(self.keywords)
