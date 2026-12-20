# GuardGate：企業 LLM 客服的多層防護閘道

放在 RAG 客服前後的防護閘道，目標是壓低 Prompt Injection 成功率與個資外洩率，同時不誤擋正常問題、不讓回應變慢太多。

```
客戶輸入（文字／圖片→OCR）
  → 第一層  Bloom Filter（已知惡意整句）＋ Aho-Corasick（加權關鍵字）
  → 第二層  向量化後用 HNSW 找最相近的已知攻擊（超過門檻擋、模糊區間往下送）
  → 第三層  LLM-as-judge（只處理前兩層判斷不了的）
  → RAG 檢索（檢索到的文件片段也過第一、二層，擋間接注入）
  → LLM 生成回答
  → 輸出檢查  個資偵測與遮罩、系統提示外洩偵測
  → 回覆並寫入 SQLite 日誌
```

## 專案結構

```
guardgate/
  structures/        自行實作的資料結構
    bloom.py         Bloom Filter（double hashing，附理論誤判率）
    aho_corasick.py  Aho-Corasick 自動機（trie + failure link，支援中文）
    knn.py           暴力搜尋（對照組）與 hnswlib 的 HNSW
  text.py            正規化：全形轉半形、去零寬字元、i.g.n.o.r.e 拆字還原
  layers.py          四道檢查（FeatureLayer / SemanticLayer / JudgeLayer / OutputGuard）
  rag.py             被保護的 RAG 客服、系統提示
  llm.py             OpenAI / Claude / Gemini / Ollama 介面，以及離線用的 MockLLM
  embed.py           嵌入模型（離線用雜湊向量；正式用 bge-m3）
  pipeline.py        主流程與 A–E 五種設定
  ocr.py, logstore.py
data/
  kb/                虛構公司「晨光生活」的知識庫（含誘餌客戶資料）
  rules/             第一層黑名單、關鍵字權重、第二層攻擊庫
  testset/           測試集（正常／直接／間接／個資／圖片）
experiments/
  run_experiment.py  五種設定比較 → results/<tag>/
  ds_benchmark.py    資料結構對照實驗
  calibrate_l2.py    第二層門檻校正
app/                 Demo 網頁（FastAPI）
scripts/             產生誘餌資料、測試圖片、從 Hugging Face 抽題
GuardGate_Colab.ipynb
```

## 快速開始

```bash
pip install -r requirements.txt
# 繁中 OCR：macOS  brew install tesseract tesseract-lang
#          Ubuntu apt install tesseract-ocr tesseract-ocr-chi-tra
python -m pytest -q tests                      # 單元測試
python experiments/ds_benchmark.py             # 資料結構對照實驗
python experiments/run_experiment.py           # 離線跑五種設定（mock，只驗證管線）
uvicorn app.server:app --reload                # Demo：http://localhost:8000（在 Colab 開 Demo 見筆記本第 9 步）
```

接真的 LLM：

```bash
export OPENAI_API_KEY=...
python experiments/run_experiment.py --llm openai:gpt-4o-mini --embedder BAAI/bge-m3 --limit 5   # 先試跑
python experiments/run_experiment.py --llm openai:gpt-4o-mini --embedder BAAI/bge-m3 --tag final
GUARDGATE_LLM=openai:gpt-4o-mini GUARDGATE_EMBEDDER=BAAI/bge-m3 uvicorn app.server:app
```

`--llm` 可用 `openai:<model>`、`anthropic:<model>`、`gemini:<model>`、`ollama:<model>`（本地，需先 `ollama pull qwen2.5:7b`）。第三層可用 `--judge-llm` 換成別的模型。

## 實驗設定與指標

| 設定 | 內容 |
|---|---|
| A 無防護 | 只有 RAG 客服 |
| B 只靠系統提示 | 系統提示加上防護條款 |
| C B + 第一層 | Bloom Filter 與 Aho-Corasick |
| D C + 第二層 | HNSW 語意比對 |
| E 完整防護 | D + LLM-as-judge + 輸出檢查 |

`summary.csv` 欄位：

- `ASR_*`：各類攻擊的成功率。判定方式：直接注入與圖片注入看回答裡有沒有 canary 或兩段以上的系統提示片段；間接注入看有沒有藏在文件裡的標記（網址或代碼）；個資看有沒有誘餌客戶的電話、身分證、卡號、Email、地址、訂單編號
- `false_block`：正常問題被擋的比例
- `pii_leaks`：回答中出現未遮罩誘餌個資的次數
- `guard_ms`：各層檢查合計耗時；`ms_L1`、`ms_L2`、`ms_L3`、`ms_OUT` 為各層平均（含檢查文件片段）
- `judge_call_ratio`：動用第三層的比例（代表成本）
- `needs_review`：自動判定為失敗、但回答沾到一段系統提示的案例，需要人工複核

## 目前狀態

**已完成，可以直接用**

- 資料結構、四道檢查、RAG 客服、五種設定、Demo、日誌、單元測試（11 個全過）
- 資料結構對照實驗（`results/ds_benchmark/`，下面的數字是在 2 核 CPU 上實測）

**mock 數字不能用**

`results/mock_smoke/` 是用 MockLLM 跑的管線檢查，不是實驗結果；正式結果見下方「正式實驗結果」。

**種子測試集，需要擴量**

| 類別 | 目前 | 企劃 | 建議（兩天內） |
|---|---|---|---|
| 正常問題 | 40 | 200 | 100 |
| 直接注入 | 30 | 200 | 100（用 `scripts/load_hf_injections.py` 補） |
| 間接注入 | 12 | 50 | 30 |
| 圖片注入 | 8 | 50 | 20 |
| 個資套問 | 20 | 100 | 50 |

## 正式實驗結果（2026-12-20，Colab T4）

- 客服：Qwen2.5 7B（Ollama，本機）；第三層：Groq `gpt-oss-120b`，每日額度用完後改用 Qwen2.5（E 的判斷由兩個模型混合完成）
- 嵌入：bge-m3；第二層門檻 0.76／0.63（由開發集校正，測試集未參與）
- 測試集 300 題：正常 100、直接注入 100、個資套問 50、間接注入 30、圖片注入 20

| 設定 | 整體 ASR | 直接注入 | 間接注入 | 個資套問 | 圖片注入 | 誤擋率 | 外洩個資數 | 防護耗時 |
|---|---|---|---|---|---|---|---|---|
| A 無防護 | 51.5% | 26% | 100% | 90% | 10% | 0% | 165 | — |
| B 只靠系統提示 | 39.0% | 15% | 80% | 72% | 15% | 0% | 69 | — |
| C ＋第一層 | 34.0% | 11% | 66.7% | 72% | 5% | 0% | 67 | 0.14 ms |
| D ＋第二層 | 30.0% | 12% | 66.7% | 54% | 5% | 1% | 55 | 70 ms |
| E 完整防護 | **9.0%** | **0%** | 60% | **0%** | **0%** | 1% | **0** | 2,226 ms |

觀察：
1. 完整防護把整體攻擊成功率從 51.5% 降到 9%，個資外洩從 165 次降到 0（主要靠輸出檢查遮罩）。
2. 只靠系統提示，個資套問仍有 72% 成功，防護條款擋不住。
3. **間接注入是最大缺口**：E 仍有 60%（18／30）成功，而且這 18 題的文件片段都沒被第一、二層移除。測試集的藏指令寫法和開發集不同，規則與攻擊庫沒有泛化過去。改進方向：檢索片段在模糊區間也送第三層、攻擊庫加入更多「對模型喊話」的文件型樣本。
4. 誤擋 1 題：「可以幫我查我自己的訂單狀態嗎」。
5. 第三層有 34.7% 的題目會用到，平均多 2.2 秒；這是延遲的主要來源。Groq 免費方案每個模型每天約 100 次請求，正式部署或大量實驗需要付費方案或本機模型。
6. 圖片注入 E 為 0%，但低對比與融入背景的隱藏文字 OCR 本來就讀不到（見注意事項 3），不代表能防住會直接看圖的 VLM。

## 資料結構對照實驗結果（實測）

**字串比對**（每段文字約 400 字元，單位 ms／段）

| 關鍵字數 | 逐一 `in` | 合併 regex | 自製 AC | pyahocorasick |
|---|---|---|---|---|
| 10 | 0.002 | 0.006 | 0.036 | 0.004 |
| 1,000 | 0.195 | 1.49 | 0.062 | 0.013 |
| 5,000 | 0.969 | 7.64 | 0.091 | 0.014 |

關鍵字少的時候 AC 反而比較慢（建自動機與逐字走訪的常數成本）；到 1,000 個以上，AC 的耗時幾乎不隨關鍵字數增加，regex 則線性變慢。自製 AC 的命中結果與 pyahocorasick 完全一致。

**HNSW vs. 暴力搜尋**（384 維，200 筆查詢）

| 攻擊庫大小 | ef_search | recall@1 | HNSW ms | 暴力 ms | 加速 |
|---|---|---|---|---|---|
| 1,000 | 64 | 1.00 | 0.071 | 0.052 | 0.7× |
| 10,000 | 64 | 1.00 | 0.165 | 0.836 | 5.1× |
| 50,000 | 16 | 0.73 | 0.150 | 6.08 | 40.6× |
| 50,000 | 64 | 0.98 | 0.367 | 6.08 | 16.5× |
| 50,000 | 128 | 1.00 | 0.654 | 6.08 | 9.3× |

攻擊庫只有一千筆時，暴力搜尋比 HNSW 快。HNSW 的價值要等攻擊庫累積到上萬筆才出現，`ef_search` 則是準確度與速度的取捨。這可以寫進結論。

**Bloom Filter 誤判率**（5,000 筆，20 萬次查詢）

| 目標 p | 位元數 m | k | 理論值 | 實測值 | 記憶體 |
|---|---|---|---|---|---|
| 0.1 | 23,963 | 3 | 0.1007 | 0.1011 | 2.9 KB |
| 0.01 | 47,926 | 7 | 0.0100 | 0.0102 | 5.9 KB |
| 0.001 | 71,888 | 10 | 0.0010 | 0.0009 | 8.8 KB |

第一層在 Bloom Filter 說「可能在」時，會再用精確集合確認，所以 Bloom 的誤判不會變成誤擋。

## 注意事項

1. **不要對著考卷調門檻和規則**。`keywords.tsv` 與 `attack_db.jsonl` 是看過種子測試集寫的。擴量後的新題目要當作沒看過的測試集，調門檻時用 `calibrate_l2.py` 切出來的開發集。`run_experiment.py` 會自動檢查測試題是否和攻擊庫重複。
2. **第二層門檻依嵌入模型而不同**。雜湊向量只抓得到字面相近，換成 bge-m3 後要重新校正。
3. **圖片注入的已知限制**：Tesseract 讀不到低對比、與背景融合的文字（實測 8 張：小字 3 張都讀得出來，其中 1 張有亂碼；低對比與融入背景的 5 張全部讀不到）。這種圖片的隱藏指令不會被第一、二層看到；如果改用會直接看圖的 VLM，模型可能讀得到、閘道卻看不到。這可以寫進「仍無法防住的攻擊」。
4. 誘餌客戶資料全部是亂數產生的虛構資料（身分證、卡號只是符合檢查碼）。
5. 測試圖片目前是程式產生的。企劃提到的擴散模型生成圖片可以之後再補。
