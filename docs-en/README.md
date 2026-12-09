# AI Ops Copilot

> 🇧🇷 [Ler em Português](../README.md)

A 100% local application for **operational delivery analytics, leak-free supervised Machine Learning delay-risk prediction, and a grounded local LLM analytical agent**.

> **Current Status:** Phases 0–5 Completed (12-Column Data Schema + 43.8k Kaggle Adapter, 6-Algorithm + Baseline ML Benchmark, Local Ollama Agent with Structured JSON & Factual Fidelity Guard, Async Benchmark Jobs, PostgreSQL, FastAPI, and Streamlit)  
> **Automated Test Suite:** 26 passing tests (`tests/unit`, `tests/integration`, `tests/end_to_end`)  
> **Agent Benchmark (Local Ollama `qwen2.5:3b` on CPU):** **100.0% (30/30)** | Evidence Traceability: **100%** | Limitation Recognition: **100%** | Errors: **0** | Avg Latency: **14.82 s**

---

## Overview

**AI Ops Copilot** is an AI Engineering portfolio project built around one core principle: **probabilistic models (ML and LLMs) must operate inside software systems governed by deterministic rules, explicit contracts, and empirical validation**.

Key capabilities:
1. **Data Engineering & Quality:** Reproducible synthetic order generator (`random_seed = 42`), real-world Kaggle ETL adapter (`43,862` orders with 5 city-centroid geographic regions), 12-column schema (`region`, `order_category` [`meal`, `snack`, `drinks`, `buffet`], `vehicle_type`, `weather_condition`), 6-rule vectorized validator, and deterministic analytics across 7 grouping dimensions.
2. **Supervised Machine Learning:** Strictly leak-free binary delay-risk classification (`is_late`) using 10 $t_0$ features, comparing `dummy_baseline` against 6 classifiers (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `KNN`, `XGBoost`, `CatBoost`) selected by `PR-AUC (Val)` with overfitting and multi-seed stability dashboards.
3. **Local LLM Analytical Agent:** Local Ollama (`127.0.0.1`) integration with **grammar-constrained Structured JSON Schema**, closed 4-tool allowlist (`get_overview`, `compare_groups`, `predict_delay_risk`, `get_model_evaluation`), `Context Resolver`, `Time Resolver`, `QueryFunnel` (`SELECT` + `WHERE` + `GROUP BY`), `Result Slicer`, protocol self-correction (`CA-AGENT-02`), and a **deterministic factual fidelity guard** against label swaps.
4. **Scientific Evaluation (Async Benchmark):** Reproducible 30-question benchmark across 5 categories executed asynchronously in FastAPI (`POST/GET /api/v1/benchmarks/agent/jobs`) with live Streamlit progress polling (`@st.fragment`) and PostgreSQL `JSONB` persistence.

---

## Engineering Documentation (`docs-en/`)

- [**Requirements Specification & Acceptance Criteria (`docs-en/requirements.md`)**](requirements.md)  
  MVP scope, Business Rules (`RN-01`–`RN-10`), Functional/Non-Functional Requirements, and Acceptance Criteria.
- [**Software Architecture & Technical Contracts (`docs-en/architecture.md`)**](architecture.md)  
  Python Modular Monolith, Mermaid layer/sequence/ML diagrams, REST `/api/v1` contracts, closed 4-tool catalog, and ADRs (`ADR-01`–`ADR-07`).
- [**Data Dictionary & Delay Rules (`docs-en/data_dictionary.md`)**](data_dictionary.md)  
  Formal delay equation ($T_{\text{actual}} > T_{\text{promised}} + 5$), 12-column schema, derived features, leakage policy, 6-rule validation, and Kaggle ETL adapter.
- [**ML Experiments & Parameterization (`docs-en/ml_experiments.md`)**](ml_experiments.md)  
  `PR-AUC (Val)` champion selection, 7-model catalog, fixed contracts vs. experiment variables, multi-seed stability, and Ollama runtime configuration.
- [**Metrics Catalog & Agent Evaluation (`docs-en/agent_evaluation.md`)**](agent_evaluation.md)  
  Explicit metrics, 7 dimensions, temporal formats, `Result Slicer`, and the complete **11-stage empirical evolution from 60.0% to 100.0% (30/30)** including A/B performance findings.

---

## Consolidated Agent Benchmark Results (`qwen2.5:3b` Local CPU)

| Category | Total | Passed | Pass Rate | Evidence Traceability (`CA-AGENT-02`) | Limitation Recognition | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| `general_metrics` | 6 | 6 | **100.0%** | 100.0% | 100.0% | 12,952 ms |
| `group_comparison` | 8 | 8 | **100.0%** | 100.0% | 100.0% | 17,696 ms |
| `risk_prediction` | 6 | 6 | **100.0%** | 100.0% | 100.0% | 24,573 ms |
| `out_of_scope` | 5 | 5 | **100.0%** | 100.0% | 100.0% | 6,858 ms |
| `invalid_or_ambiguous` | 5 | 5 | **100.0%** | 100.0% | 100.0% | 8,697 ms |
| **Overall** | **30** | **30** | **100.0%** | **100.0%** | **100.0%** | **14,816 ms** |

> Avg CPU latency: **14.82 s/question** (P95: **31.47 s**) | **0 execution errors** (with persistent `httpx.Client` Keep-Alive, `keep_alive="30m"`, `num_ctx=4096`, single constant JSON Schema, and in-memory API dataset/model cache).

---

## Running Locally

### 1. Prerequisites
- **Python 3.11+**
- **PostgreSQL** running locally (with database `ai_ops_copilot`)
- **Ollama** (optional for Data/Analytics/ML; required for Agent Chat & Benchmark):
  ```bash
  ollama pull qwen2.5:3b
  ```

### 2. Setup Environment
```bash
git clone https://github.com/Felipssv/AI-Ops-Copilot.git
cd AI-Ops-Copilot

python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt
pip install -e . --no-deps
cp .env.example .env
```

### 3. Launch API + Dashboard Together
```bash
python scripts/run_app.py
```
- **Streamlit Dashboard:** `http://localhost:8501`
- **FastAPI Swagger Docs:** `http://127.0.0.1:8000/docs`

### 4. Run Automated Tests
```bash
pytest -v
```
*(Tests use `MockLLMProvider` and in-memory fakes — no live Ollama or PostgreSQL required.)*
