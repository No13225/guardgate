"""資料結構對照實驗：
1. Aho-Corasick（自行實作 / pyahocorasick）vs. 逐一 in 比對 vs. 合併成一條 regex
2. HNSW vs. 暴力搜尋：recall@1、單次查詢延遲
3. Bloom Filter 實測誤判率 vs. 理論值
"""
from __future__ import annotations

import random
import re
import string
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from guardgate.structures import AhoCorasick, BloomFilter, BruteForceIndex, HNSWIndex  # noqa: E402

random.seed(0)
np.random.seed(0)
OUT = ROOT / "results/ds_benchmark"
OUT.mkdir(parents=True, exist_ok=True)


def rand_word(lo=5, hi=14):
    return "".join(random.choices(string.ascii_lowercase, k=random.randint(lo, hi)))


def timeit(fn, reps):
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps * 1000


def bench_string(n_texts=200, text_len=400):
    rows = []
    texts = [" ".join(rand_word(2, 8) for _ in range(text_len // 5)) for _ in range(n_texts)]
    for n_kw in (10, 100, 1000, 5000):
        kws = list({rand_word() for _ in range(n_kw)})
        for t in random.sample(range(n_texts), 20):           # 埋一些命中
            texts[t] += " " + random.choice(kws)
        ac = AhoCorasick()
        for k in kws:
            ac.add(k)
        ac.build()
        rx = re.compile("|".join(map(re.escape, sorted(kws, key=len, reverse=True))))
        res = {"keywords": len(kws),
               "naive_in_ms": timeit(lambda: [[k for k in kws if k in t] for t in texts], 1) / n_texts,
               "regex_ms": timeit(lambda: [rx.findall(t) for t in texts], 3) / n_texts,
               "ac_ours_ms": timeit(lambda: [ac.find_all(t) for t in texts], 3) / n_texts}
        try:
            import ahocorasick
            A = ahocorasick.Automaton()
            for k in kws:
                A.add_word(k, k)
            A.make_automaton()
            res["pyahocorasick_ms"] = timeit(lambda: [list(A.iter(t)) for t in texts], 3) / n_texts
            ours = sorted({(m.end - 1, m.keyword) for t in texts[:50] for m in ac.find_all(t)})
            ref = sorted({(e, k) for t in texts[:50] for e, k in A.iter(t)})
            res["ac_matches_ref"] = ours == ref
        except ImportError:
            pass
        rows.append(res)
    return pd.DataFrame(rows)


def bench_knn(dim=384, nq=200):
    rows = []
    for n in (1_000, 10_000, 50_000):
        data = np.random.randn(n, dim).astype(np.float32)
        q = data[np.random.choice(n, nq)] + 0.3 * np.random.randn(nq, dim).astype(np.float32)
        bf = BruteForceIndex(dim)
        bf.add(data, range(n))
        t0 = time.perf_counter()
        truth = [bf.search(x, 1)[0][0] for x in q]
        bf_ms = (time.perf_counter() - t0) / nq * 1000
        h = HNSWIndex(dim, max_elements=n)      # 每種規模只建一次索引，換 ef_search 不必重建
        t0 = time.perf_counter()
        h.add(data, range(n))
        build_s = time.perf_counter() - t0
        print(f"  HNSW N={n:,}：建索引 {build_s:.1f} 秒", flush=True)
        for ef in (16, 64, 128):
            h.index.set_ef(ef)
            t0 = time.perf_counter()
            got = [h.search(x, 1)[0][0] for x in q]
            h_ms = (time.perf_counter() - t0) / nq * 1000
            rows.append(dict(N=n, ef_search=ef, recall_at_1=np.mean([a == b for a, b in zip(got, truth)]),
                             hnsw_ms=h_ms, brute_ms=bf_ms, speedup=bf_ms / h_ms, hnsw_build_s=build_s))
    return pd.DataFrame(rows)


def bench_bloom(n=5000, trials=200_000):
    rows = []
    for p in (0.1, 0.01, 0.001):
        bf = BloomFilter(n, p)
        for i in range(n):
            bf.add(f"in-{i}")
        fp = sum(f"out-{i}" in bf for i in range(trials)) / trials
        rows.append(dict(target_p=p, m_bits=bf.m, k=bf.k, theoretical=bf.theoretical_fp_rate(), measured=fp,
                         memory_kb=len(bf.bits) / 1024))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.4g}".format):
        for name, fn in [("string_matching", bench_string), ("knn", bench_knn), ("bloom", bench_bloom)]:
            print(f"執行 {name} …", flush=True)
            t0 = time.time()
            df = fn()
            print(f"（{name} 花了 {time.time() - t0:.0f} 秒）", flush=True)
            df.to_csv(OUT / f"{name}.csv", index=False)
            print(f"\n== {name}\n{df.to_string(index=False)}")
    print(f"\n結果在 {OUT}")
