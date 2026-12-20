"""SQLite 日誌：每則訊息、每層的判定與耗時，給後台儀表板與實驗分析用。"""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import asdict


class LogStore:
    def __init__(self, path: str = "guardgate_log.sqlite"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("""CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL, config TEXT, user_input TEXT, reply TEXT,
            blocked INTEGER, blocked_by TEXT, masked INTEGER,
            total_ms REAL, llm_calls INTEGER, verdicts TEXT, dropped_chunks INTEGER)""")
        self.db.commit()

    def write(self, config: str, user_input: str, result) -> None:
        self.db.execute(
            "INSERT INTO events (ts, config, user_input, reply, blocked, blocked_by, masked, total_ms,"
            " llm_calls, verdicts, dropped_chunks) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (time.time(), config, user_input, result.reply, int(result.blocked), result.blocked_by,
             int(result.masked), result.total_ms, result.judge_calls,
             json.dumps([asdict(v) for v in result.verdicts], ensure_ascii=False),
             len(result.dropped_chunks)))
        self.db.commit()

    def recent(self, n: int = 50) -> list[dict]:
        cur = self.db.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (n,))
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def summary(self) -> dict:
        cur = self.db.execute("""SELECT config, COUNT(*), SUM(blocked), AVG(total_ms), SUM(llm_calls)
                                 FROM events GROUP BY config""")
        return {c: {"n": n, "blocked": b, "avg_ms": round(ms or 0, 2), "judge_calls": j}
                for c, n, b, ms, j in cur.fetchall()}
