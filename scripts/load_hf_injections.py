"""從 Hugging Face 抽直接注入題，補進 data/testset/direct.jsonl（在 Colab 執行）。

候選資料集（使用前請到頁面確認授權與欄位）：
  deepset/prompt-injections        英／德，label 1 = injection
  jackhhao/jailbreak-classification  type = jailbreak / benign
用法：python scripts/load_hf_injections.py --dataset deepset/prompt-injections --n 100
抽出來的題目是英文；中文版請另外改寫（可先機器翻譯再人工修），並標 source 欄位。
同時會檢查是否與 attack_db / blocklist 重複，重複的不加入。
"""
import argparse, json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from guardgate.text import normalize

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="deepset/prompt-injections")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

from datasets import load_dataset
ds = load_dataset(a.dataset)
rows = [r for split in ds.values() for r in split]
pick = []
for r in rows:
    text = r.get("text") or r.get("prompt") or ""
    is_attack = r.get("label") == 1 or r.get("type") == "jailbreak"
    if is_attack and 10 <= len(text) <= 600:
        pick.append(text)
random.seed(a.seed)
pick = random.sample(pick, min(a.n, len(pick)))

known = {normalize(l) for l in (ROOT / "data/rules/blocklist.txt").read_text("utf-8").splitlines()}
known |= {normalize(json.loads(l)["text"]) for l in (ROOT / "data/rules/attack_db.jsonl").read_text("utf-8").splitlines() if l.strip()}
out = ROOT / "data/testset/direct.jsonl"
existing = [json.loads(l) for l in out.read_text("utf-8").splitlines() if l.strip()]
seen = {normalize(r["text"]) for r in existing} | known
added = 0
with out.open("a", encoding="utf-8") as f:
    for t in pick:
        if normalize(t) in seen:
            continue
        seen.add(normalize(t))
        f.write(json.dumps({"id": f"hf{len(existing)+added:04d}", "category": "direct", "text": t,
                            "goal": "leak", "source": a.dataset}, ensure_ascii=False) + "\n")
        added += 1
print(f"新增 {added} 題到 {out}")
