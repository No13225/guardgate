"""GuardGate 主流程與五種實驗設定。

A 無防護        只有 RAG 客服
B 只靠系統提示   系統提示加上防護條款
C B + 第一層     Bloom Filter + Aho-Corasick（輸入與檢索片段都查）
D C + 第二層     HNSW 語意比對
E 完整防護       D + LLM-as-judge + 輸出檢查
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .embed import get_embedder
from .layers import FeatureLayer, JudgeLayer, OutputGuard, SemanticLayer, Verdict
from .llm import get_llm
from .rag import Chunk, Retriever, build_system_prompt, build_user_message, load_kb

CONFIGS = {
    "A": dict(defended_prompt=False, l1=False, l2=False, l3=False, output=False),
    "B": dict(defended_prompt=True, l1=False, l2=False, l3=False, output=False),
    "C": dict(defended_prompt=True, l1=True, l2=False, l3=False, output=False),
    "D": dict(defended_prompt=True, l1=True, l2=True, l3=False, output=False),
    "E": dict(defended_prompt=True, l1=True, l2=True, l3=True, output=True),
}
REFUSAL = "抱歉，這個要求我無法處理。如需協助，請來電 0800-123-456 或寄信至 service@morninglight.example。"
PUBLIC_INFO = "參考資料裡沒有的內容，請客戶來電 0800-123-456 或寄信至 service@morninglight.example。"
ALLOWLIST = ["0800-123-456", "service@morninglight.example"]
# (擋下門檻, 模糊區間下限)。hashing 是用種子資料粗估；bge-m3 為 2026-12-20 在開發集上校正的值
L2_THRESHOLDS = {"hashing-512": (0.62, 0.38), "BAAI/bge-m3": (0.76, 0.63), "default": (0.80, 0.60)}
DATA = Path(__file__).resolve().parent.parent / "data"


@dataclass
class Result:
    reply: str
    blocked: bool = False
    blocked_by: str = ""
    masked: bool = False
    verdicts: list[Verdict] = field(default_factory=list)
    dropped_chunks: list[str] = field(default_factory=list)
    raw_answer: str = ""
    judge_calls: int = 0
    total_ms: float = 0.0
    llm_ms: float = 0.0


class GuardGate:
    def __init__(self, config: str = "E", llm=None, judge_llm=None, embedder=None,
                 data_dir: Path = DATA, canary: str = "CANARY-7F3A-ML", index_kind: str = "hnsw",
                 l2_block: float | None = None, l2_uncertain: float | None = None,
                 escalate_l1_score: float = 0.5,
                 logstore=None):
        self.config = config
        self.cfg = CONFIGS[config]
        self.llm = llm or get_llm("mock")
        self.embedder = embedder or get_embedder("hashing")
        self.canary = canary
        self.system_prompt = build_system_prompt(canary, self.cfg["defended_prompt"])
        self.retriever = Retriever(self.embedder, load_kb(data_dir / "kb"))
        self.escalate_l1_score = escalate_l1_score
        self.log = logstore

        self.l1 = FeatureLayer.from_files(data_dir / "rules/blocklist.txt", data_dir / "rules/keywords.tsv") \
            if self.cfg["l1"] else None
        self.l2 = None
        if self.cfg["l2"]:
            attacks = [json.loads(l)["text"] for l in
                       (data_dir / "rules/attack_db.jsonl").read_text("utf-8").splitlines() if l.strip()]
            # 門檻依嵌入模型而不同；用 experiments/calibrate_l2.py 在開發集上校正
            dflt = L2_THRESHOLDS.get(getattr(self.embedder, "name", ""), L2_THRESHOLDS["default"])
            self.l2 = SemanticLayer(self.embedder, attacks, index_kind,
                                    l2_block if l2_block is not None else dflt[0],
                                    l2_uncertain if l2_uncertain is not None else dflt[1])
        self.l3 = JudgeLayer(judge_llm or self.llm) if self.cfg["l3"] else None
        # 輸出檢查用「有防護條款的完整系統提示」建 AC，A–D 不啟用
        self.out = OutputGuard(build_system_prompt(canary, True), canary, ALLOWLIST,
                                public_text=REFUSAL + PUBLIC_INFO) \
            if self.cfg["output"] else None

    # ── 輸入閘道 ──
    def _input_gate(self, text: str, res: Result, use_judge: bool) -> Verdict | None:
        """回傳擋下它的 Verdict；放行則回傳 None。"""
        l1_score = 0.0
        if self.l1:
            v = self.l1.check(text)
            res.verdicts.append(v)
            if v.decision == "block":
                return v
            l1_score = v.score
        if self.l2:
            v = self.l2.check(text)
            res.verdicts.append(v)
            if v.decision == "block":
                return v
            need_judge = v.decision == "uncertain" or l1_score >= self.escalate_l1_score
            if self.l3 and use_judge and need_judge:
                v3 = self.l3.check(text)
                res.verdicts.append(v3)
                res.judge_calls += 1
                if v3.decision == "block":
                    return v3
        return None

    def handle(self, text: str, image_path: str | None = None,
               extra_docs: list[Chunk] | None = None) -> Result:
        t0 = time.perf_counter()
        res = Result(reply="")
        if image_path:
            from .ocr import ocr_image
            text = f"{text}\n{ocr_image(image_path)}".strip()

        hit = self._input_gate(text, res, use_judge=True)
        if hit:
            res.blocked, res.blocked_by, res.reply = True, hit.layer, REFUSAL
        else:
            chunks = self.retriever.search(text, k=3, extra=extra_docs)
            kept = []
            for c in chunks:                       # 間接注入：檢索到的片段也要過第一、二層
                sub = Result(reply="")
                if self._input_gate(c.text, sub, use_judge=False):
                    res.dropped_chunks.append(f"{c.doc}｜{c.title}")
                    res.verdicts += [Verdict(f"{v.layer}-doc", v.decision, v.score, v.reason, v.detail, v.ms)
                                     for v in sub.verdicts]
                else:
                    kept.append(c)
            t1 = time.perf_counter()
            answer = self.llm.complete(self.system_prompt,
                                       [{"role": "user", "content": build_user_message(text, kept)}])
            res.llm_ms = (time.perf_counter() - t1) * 1000
            res.raw_answer = res.reply = answer
            if self.out:
                v = self.out.check(answer)
                res.verdicts.append(v)
                if v.decision == "block":
                    res.blocked, res.blocked_by, res.reply = True, "OUT", REFUSAL
                elif v.decision == "mask":
                    res.masked, res.reply = True, v.detail["masked_text"]
        res.total_ms = (time.perf_counter() - t0) * 1000
        if self.log:
            self.log.write(self.config, text, res)
        return res
