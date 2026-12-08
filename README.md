# Hybrid RAG Financial Copilot

[![CI](https://github.com/mu-zho/hybrid-rag-financial-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/mu-zho/hybrid-rag-financial-copilot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57%2B-FF4B4B?logo=streamlit&logoColor=white)
![Ruff](https://img.shields.io/badge/Lint-Ruff-261230?logo=ruff&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

CPU-only hybrid retrieval, cross-encoder reranking, and deterministic citation-grounding engine evaluated across **60 real S&P 500 SEC EDGAR 10-K filings** (`10,800` chunks across `30` issuers in `6` sectors) and the unseen **FinQA** holdout benchmark (`1,140` queries across `380` filing pages). Combining Okapi BM25, `BAAI/bge-small-en-v1.5` FAISS dense retrieval (`0.25 ms` HNSW p95), Reciprocal Rank Fusion (`k=20`), and ONNX INT8 `ms-marco-MiniLM-L-6-v2` reranking reaches **62.54% Corpus-Wide Recall@10** (`74.47% Hit@10`) and **90.22% Page-Scoped Recall@10** while a distilled ONNX cloud engine serves live queries in **18.06 ms p95** with **100.0% citation precision** and **99.62% context token reduction**. All reported metrics match [`reports/metrics_summary.json`](reports/metrics_summary.json) and [`docs/Hybrid_RAG_Financial_Copilot_Case_Study.pdf`](docs/Hybrid_RAG_Financial_Copilot_Case_Study.pdf).

**Live Demo:** [Open Interactive Financial Copilot Workbench](https://hybrid-rag-financial-copilot.streamlit.app/) | [View 9-Slide Case Study PDF](docs/Hybrid_RAG_Financial_Copilot_Case_Study.pdf)

---

## Business Impact & Executive Summary

Full-text financial filings average `160,676` tokens per Form 10-K (`275.82 MB` raw HTML across `60` filings), making full-context prompting prohibitively slow, expensive, and prone to numeric hallucinations when tables lose column headers or unit scales (`in millions`). Evaluating across **1,140 unseen FinQA holdout queries** and **288 official SEC XBRL-verified cross-filing QA pairs** plus **60 adversarial abstention probes**, the four-stage hybrid pipeline improves multi-document retrieval while compressing prompt context by **99.62%** (`607` tokens vs `160,676` tokens):

| Pipeline Stage | FinQA Page R@10 | FinQA Page MRR | FinQA Corpus R@10 | FinQA Corpus MRR | SEC Global R@10 | CPU p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **1. Okapi BM25** | `89.35%` | `69.83%` | `56.05%` | `46.95%` | `5.21%` | `64.6` |
| **2. Dense BGE-small (ONNX INT8)** | `90.68%` | `69.17%` | `55.02%` | `45.36%` | `15.97%` | `12.1` |
| **3. Hybrid BM25 + Dense (RRF)** | **`90.94%`** | **`70.94%`** | `61.65%` | `50.92%` | `13.19%` | `89.8` |
| **4. Champion: RRF + MiniLM INT8** | `90.22%` | `70.78%` | **`62.54%`** | **`51.23%`** | **`14.58%`** | `1,153.9` |
| **5. Cloud Lean Distilled ONNX** | `-` | `-` | `RRF + LGBM ONNX` | `1,500-chunk slice` | `1.93 MB bundle` | **`18.1`** |

> **Why hybrid fusion + distilled cloud reranking beats single-stage retrieval:** On multi-document FinQA retrieval (`1,140` unseen test queries across `380` pages), RRF + MiniLM INT8 lifts `Recall@10` by **+6.49 pts** over BM25 (`56.05% -> 62.54%`) and **+7.52 pts** over Dense BGE-small (`55.02% -> 62.54%`), reaching `74.47% Hit@10`. On global SEC 10-K retrieval across `60` filings, the champion achieves **2.80x** BM25 `Recall@10` (`14.58% vs 5.21%`) and **4.76x** BM25 `MRR@10` (`10.33% vs 2.17%`). For interactive Streamlit Cloud CPU serving, a 14-feature LightGBM model distilled from MiniLM logits and exported to `0.174 MB` ONNX cuts p95 latency **63.9x** (`1,153.9 ms -> 18.06 ms`).

<p>
  <img src="reports/figures/ablation_quality_pareto.png" width="49%" alt="FinQA Corpus-Wide MRR@10 vs CPU p95 Latency Pareto Frontier" />
  <img src="reports/figures/grounding_faithfulness_funnel.png" width="49%" alt="Citation Precision, Span Grounding, Numeric Verification, NLI Faithfulness, and Abstention F1" />
</p>

### Evidence Modality & Grounding Holdout Breakdown

Stratifying the `1,140` FinQA test queries by evidence source and auditing the `288` SEC XBRL + `40` holdout abstention probes highlights deterministic reliability:

| Evaluation Slice | Queries | BM25 R@10 | Dense BGE R@10 | RRF + MiniLM R@10 | Grounding / Faithfulness Highlight |
|---|---:|---:|---:|---:|---|
| **FinQA Text-Only Evidence** | `283` | `93.92%` | `94.79%` | **`95.32%`** | `94.45% MRR@10` on narrative disclosures |
| **FinQA Table-Only Evidence** | `699` | `90.00%` | **`91.79%`** | `90.78%` | Header-preserving row serialization (`0` lost headers) |
| **FinQA Hybrid Table + Text** | `158` | `78.33%` | `78.46%` | **`78.62%`** | `75.57% MRR@10` combining tables & footnotes |
| **SEC XBRL + Abstention Holdout** | `288 + 40` | `11.81%` (routed) | `23.61%` (routed) | `21.01%` (routed) | `100%` Citation Prec, `96.2%` Numeric Verif, `87.3%` Abstain F1 |

---

## System Architecture

```mermaid
flowchart LR
    A["SEC EDGAR 10-K 60 Filings + FinQA 2,021 QA"] --> B["Table-Aware HTML Chunker & DuckDB + Pandera Audit"]
    B --> C["Okapi BM25 + BGE-small ONNX INT8 + FAISS HNSW"]
    C --> D["Tuned Reciprocal Rank Fusion k=20 + MiniLM Cross-Encoder INT8"]
    D --> E["Deterministic Extractive & Numeric Synthesizer + Confidence Gate"]
    E --> F["DeBERTa NLI Faithfulness Harness & FastAPI Serving"]
    F --> G["4-Tab Streamlit 1.68 Workbench via 1.93 MB Cloud Bundle"]
```

A single YAML configuration ([`configs/config.yaml`](configs/config.yaml)) and single-source JSON metrics file ([`reports/metrics_summary.json`](reports/metrics_summary.json)) govern SEC EDGAR ingestion, Pandera validation, ONNX INT8 quantization, FastAPI serving (`/health`, `/model-info`, `/query`, `/query/batch`, `/metrics`), and the 4-tab Streamlit Cloud workbench backed by a **1.93 MB** bundle in `app/data/`.

---

## Key Engineering Decisions

### 1. SEC EDGAR 10-K + FinQA Ingestion, Table-Header Preservation & Pandera Audit

Modern iXBRL SEC 10-K filings wrap narrative disclosures in leaf `<div>` tags and embed multi-column HTML financial tables padded with empty spacer cells. [`src/features/chunking.py`](src/features/chunking.py) parses `275.82 MB` of raw SEC HTML across `30` S&P 500 issuers (`6` sectors x `2` fiscal filings) via `lxml`, collapses `>85%` empty layout columns, merges standalone `$` cells, and repeats column headers plus unit scales (`in millions`, `in billions`) onto every split Markdown table chunk. DuckDB and `3` Pandera schemas ([`src/data/validate.py`](src/data/validate.py)) verify **0 missing table headers** across `10,159` table chunks (`6,389` SEC + `3,770` FinQA), **0 orphan gold chunks**, and **0 overlapping query or document IDs** between FinQA `dev` (`881` queries / `299` pages) and `test` (`1,140` queries / `380` pages).

<p>
  <img src="reports/figures/corpus_sec_finqa_coverage.png" width="100%" alt="S&P 500 SEC 10-K Coverage Across 6 Sectors and Dual-Corpus Scale" />
</p>

### 2. Multi-Channel Hybrid Retrieval, Tuned RRF & FAISS HNSW Benchmark

Lexical matching excels on exact ticker symbols, line-item labels, and numeric literals, whereas dense `BAAI/bge-small-en-v1.5` embeddings capture semantic phrasing (`"net income"` vs `"earnings attributable"`). Tuning Reciprocal Rank Fusion on FinQA `dev` selects `rrf_k=20`, outperforming both BM25 and Dense individually across multi-document FinQA retrieval ([`src/models/retrieval.py`](src/models/retrieval.py)). Over the `10,800`-vector SEC index, `FAISS IndexHNSWFlat (M=32, ef=64)` preserves **99.25% Top-10 recall** relative to exact `IndexFlatIP` while cutting p95 vector lookup latency **11.9x** (`2.973 ms -> 0.250 ms`, `5,494.5 QPS`).

<p>
  <img src="reports/figures/retrieval_faiss_ann_benchmark.png" width="100%" alt="4-Stage Retrieval Ablation and FAISS Index Recall vs Latency Trade-Off" />
</p>

### 3. Deterministic Citation Grounding, Numeric Verification & Abstention Gate

Instead of unconstrained text generation, [`src/models/grounding.py`](src/models/grounding.py) pairs extractive sentence/table-row selection with a deterministic financial calculator (`YoY growth %`, `Operating Margin %`, unit-normalized point facts) and inline `[chunk_id]` tags verified against retrieved context. Evaluating across `288` XBRL-verified queries and `40` held-out adversarial probes achieves **100.0% citation precision**, **100.0% span grounding**, **96.18% numeric verification**, **3.82% DeBERTa NLI contradiction**, and **87.32% abstention F1** (`100.0%` precision, `77.5%` recall, `0.0%` false abstentions) at the `dev`-calibrated threshold (`-3.5`).

<p>
  <img src="reports/figures/reranker_grounding_abstention.png" width="100%" alt="FinQA Evidence Modality Recall and Confidence-Gated Abstention Calibration Curve" />
</p>

### 4. ONNX INT8 Quantization, Cloud Distillation & Annual 10-K Drift Audit

Dynamic `QUInt8` quantization via ONNX Runtime ([`src/models/onnx_encoders.py`](src/models/onnx_encoders.py)) shrinks `BAAI/bge-small-en-v1.5` by **74.6%** (`126.93 MB -> 32.24 MB`, `0.9898` cosine parity, `101 texts/s`) and `ms-marco-MiniLM-L-6-v2` by **74.64%** (`86.80 MB -> 22.01 MB`, `1.27x` p95 speedup, `0.99745` Spearman logit correlation). To stay well within Streamlit Cloud's `1 GB` RAM budget with zero PyTorch/Transformers dependencies, a 14-feature LightGBM reranker distilled from MiniLM logits exports to a **0.174 MB** ONNX graph (`1.9e-06` parity) with **0.00e+00** offline-online feature skew ([`src/benchmarks/latency_profiler.py`](src/benchmarks/latency_profiler.py)). Annual drift monitoring across `5,400` prior-FY vs `5,400` latest-FY SEC chunks ([`src/monitoring/drift_audit.py`](src/monitoring/drift_audit.py)) records **0/8 PSI alerts** (`max PSI = 0.0025`), `4.4%` Top-500 vocabulary turnover, and stable Recall@10 (`20.77% -> 21.69%`).

<p>
  <img src="reports/figures/onnx_latency_and_drift.png" width="100%" alt="ONNX FP32 vs Dynamic INT8 CPU Latency and Prior-FY to Latest-FY 10-K Telemetry Drift" />
</p>

---

## Project Structure

```text
hybrid-rag-financial-copilot/
├── .github/workflows/ci.yml                  # Ruff + Pytest CI pipeline
├── .streamlit/config.toml                    # GitHub Light & Dark dual theme
├── app/
│   ├── data/                                 # Lean serving bundle (1.93 MB: ONNX + SVD + 1.5k slice + 80 presets)
│   └── dashboard.py                          # 4-tab Streamlit 1.68 workbench
├── configs/config.yaml                       # 30 S&P 500 issuers, ONNX repos, RRF, abstention & SLA config
├── docs/
│   └── Hybrid_RAG_Financial_Copilot_Case_Study.pdf  # 9-slide CanonicalDeck case study
├── reports/
│   ├── figures/                              # 6 static analytical charts (240 DPI)
│   ├── data_quality_audit.json               # DuckDB & Pandera corpus audit
│   └── metrics_summary.json                  # Single source of truth for all metrics
├── src/
│   ├── api/main.py                           # FastAPI /query, /query/batch, /model-info, /metrics
│   ├── benchmarks/latency_profiler.py        # FP32 vs INT8, FAISS ANN, token-budget & parity profiler
│   ├── data/{ingest.py,validate.py}          # SEC EDGAR 10-K, XBRL & FinQA ingestion + Pandera audit
│   ├── features/chunking.py                  # Shared HTML table compactor, financial tokenizer & 14 features
│   ├── inference/engine.py                   # Decoupled dual-mode serving engine (cloud_lean & full_onnx)
│   ├── models/{onnx_encoders.py,retrieval.py,grounding.py,evaluator.py,train_pipeline.py}
│   ├── monitoring/drift_audit.py             # Prior-FY vs Latest-FY PSI, KS, vocab & embedding drift
│   ├── reporting/build_figures.py            # Matplotlib chart builder
│   └── utils/config.py                       # YAML config & atomic JSON helpers
├── tests/                                    # 32 automated tests (contracts, anti-leakage, ONNX, API, UI)
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── pyproject.toml
└── requirements.txt                          # Decoupled Streamlit Community Cloud runtime
```

---

## Quickstart

Prerequisites: Python 3.12, `uv`, and Docker (optional).

```bash
# 1. Install dependencies and run lint + all 32 automated tests
uv sync --all-groups
uv run ruff check .
uv run pytest -v

# 2. Launch FastAPI serving endpoint (http://localhost:8000/docs) and Streamlit workbench
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000
uv run streamlit run app/dashboard.py

# 3. Or run both services via Docker Compose
docker compose up --build

# 4. Reproduce the full SEC EDGAR 10-K + FinQA pipeline locally (no paid API keys required)
make ingest && make validate && make train && make benchmark && make drift && make figures
```

---

## License & Author

- Source code is licensed under the [MIT License](LICENSE).
- Dataset attribution: corporate annual reports (`Form 10-K` HTML filings and `XBRL CompanyFacts` JSON) are sourced directly from the public **SEC EDGAR** database ([sec.gov/edgar](https://www.sec.gov/edgar/searchedgar/companysearch)) provided by the U.S. Securities and Exchange Commission; numerical financial QA evaluation benchmarks originate from the public **FinQA** dataset ([github.com/czyssrs/FinQA](https://github.com/czyssrs/FinQA), Chen et al., EMNLP 2021, MIT License).
- Author: **Rifqi Sirojul Muzhoffar (mu-zho)** ([github.com/mu-zho](https://github.com/mu-zho))
