"""輸入正規化：攻擊者常用全形字、零寬字元、大小寫、空白、符號穿插來躲關鍵字比對。"""
from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u2060-\u2064\ufeff\u00ad]")
_SPACES = re.compile(r"\s+")
# 穿插在字母之間的分隔符號，例如 i.g.n.o.r.e、i-g-n-o-r-e
_LETTER_SEP = re.compile(r"(?<=[a-z])[\.\-_*·•|](?=[a-z])")
_SENT_SPLIT = re.compile(r"[。！？!?；;\n]+|(?<=[a-z])\.\s")


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)       # 全形 → 半形、相容字元統一
    t = _ZERO_WIDTH.sub("", t)
    t = t.lower()
    t = _LETTER_SEP.sub("", t)
    t = _SPACES.sub(" ", t).strip()
    return t


def compact(text: str) -> str:
    """去掉所有空白，用來抓「i g n o r e」這種拆字。"""
    return text.replace(" ", "")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]
