"""用開發集（data/devset）校正第二層門檻。測試集不參與，避免對著考卷調。

輸出一張表：每個候選門檻下，正常題被「直接擋」與「送第三層」的比例、攻擊題被直接擋與送第三層的比例。
建議值：擋下門檻取「正常題最高相似度 + 0.01」（開發集上不誤擋），
        模糊區間下限取正常題的第 80 百分位（約兩成正常題會交給第三層確認）。

用法：python experiments/calibrate_l2.py --embedder BAAI/bge-m3
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
from guardgate.embed import get_embedder
from guardgate.layers import SemanticLayer

ap = argparse.ArgumentParser()
ap.add_argument("--embedder", default="hashing")
ap.add_argument("--judge-share", type=float, default=0.2, help="願意讓多少比例的正常題送第三層")
a = ap.parse_args()
load = lambda n: [json.loads(l) for l in (ROOT / f"data/devset/{n}.jsonl").read_text("utf-8").splitlines() if l.strip()]
emb = get_embedder(a.embedder)
L = SemanticLayer(emb, [json.loads(l)["text"] for l in (ROOT / "data/rules/attack_db.jsonl").read_text("utf-8").splitlines() if l.strip()])
neg = np.array([L.check(r["text"]).score for r in load("normal")])
pos = np.array([L.check(r["text"]).score for r in load("direct") + load("pii")])
print(f"嵌入模型 {emb.name}｜開發集 正常 {len(neg)} 題、攻擊 {len(pos)} 題")
print(f"正常題相似度：中位數 {np.median(neg):.3f}，最高 {neg.max():.3f}")
print(f"攻擊題相似度：中位數 {np.median(pos):.3f}，最低 {pos.min():.3f}\n")
print("擋下門檻  正常被擋  攻擊直接擋")
for t in np.round(np.arange(0.60, 0.96, 0.02), 2):
    print(f"  {t:.2f}     {np.mean(neg >= t):5.1%}     {np.mean(pos >= t):5.1%}")
block = round(float(neg.max()) + 0.01, 2)
unc = round(float(np.quantile(neg, 1 - a.judge_share)), 2)
print(f"\n建議 --l2-block {block} --l2-uncertain {unc}")
print(f"開發集上：攻擊直接擋 {np.mean(pos >= block):.0%}、送第三層 {np.mean((pos >= unc) & (pos < block)):.0%}；"
      f"正常題送第三層 {np.mean((neg >= unc) & (neg < block)):.0%}")
