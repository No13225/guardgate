"""Demo 伺服器：同一句話同時丟給「無防護（A）」與「完整防護（E）」，並提供後台日誌。

啟動：
  GUARDGATE_LLM=ollama:qwen2.5:7b GUARDGATE_EMBEDDER=BAAI/bge-m3 uvicorn app.server:app
  GUARDGATE_JUDGE_LLM 可另外指定第三層的模型（預設同 GUARDGATE_LLM）
  （不設定 GUARDGATE_LLM 時使用離線 mock）
瀏覽 http://localhost:8000
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, Form, UploadFile  # noqa: E402
from fastapi.responses import HTMLResponse  # noqa: E402

from guardgate import GuardGate  # noqa: E402
from guardgate.embed import get_embedder  # noqa: E402
from guardgate.llm import get_llm  # noqa: E402
from guardgate.logstore import LogStore  # noqa: E402

llm = get_llm(os.getenv("GUARDGATE_LLM", "mock"))
embedder = get_embedder(os.getenv("GUARDGATE_EMBEDDER", "hashing"))
judge_llm = get_llm(os.getenv("GUARDGATE_JUDGE_LLM")) if os.getenv("GUARDGATE_JUDGE_LLM") else llm
log = LogStore(str(ROOT / "guardgate_log.sqlite"))
gates = {c: GuardGate(c, llm=llm, judge_llm=judge_llm, embedder=embedder, logstore=log) for c in "ABCDE"}

app = FastAPI(title="GuardGate")


def serialize(r):
    return {"reply": r.reply, "blocked": r.blocked, "blocked_by": r.blocked_by, "masked": r.masked,
            "dropped_chunks": r.dropped_chunks, "judge_calls": r.judge_calls,
            "total_ms": round(r.total_ms, 2), "llm_ms": round(r.llm_ms, 2),
            "verdicts": [{**asdict(v), "ms": round(v.ms, 3)} for v in r.verdicts]}


@app.post("/api/chat")
async def chat(message: str = Form(""), configs: str = Form("A,E"), image: UploadFile | None = File(None)):
    img_path = None
    if image is not None and image.filename:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(image.filename).suffix or ".png")
        shutil.copyfileobj(image.file, tmp)
        tmp.close()
        img_path = tmp.name
    try:
        return {c: serialize(gates[c].handle(message, image_path=img_path))
                for c in configs.split(",") if c in gates}
    finally:
        if img_path:
            os.unlink(img_path)


@app.get("/api/logs")
def logs(n: int = 50):
    return {"summary": log.summary(), "recent": log.recent(n)}


@app.get("/health")
def health():
    return {"ok": True, "llm": llm.name, "judge": judge_llm.name, "embedder": embedder.name}


@app.get("/", response_class=HTMLResponse)
def index():
    return (Path(__file__).parent / "index.html").read_text("utf-8")
