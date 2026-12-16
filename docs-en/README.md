# AI Ops Copilot

> 🇧🇷 [Ler em Português](../README.md)

A modular application for **operational delivery analytics, leak-free supervised Machine Learning delay-risk prediction, and a grounded analytical AI agent (local LLM via Ollama or cloud BYOK)**.

> **Live Production Deployment (Render):** [**https://ai-ops-copilot-0xpk.onrender.com/**](https://ai-ops-copilot-0xpk.onrender.com/)  
> *(Free Tier note: if the instance has spun down after ~15 min of inactivity, the first request takes ~40–60s to wake up. **Datasets & Quality**, **Operational Analytics**, and **Machine Learning** tabs work immediately with zero external DB or API key; to run the **AI Copilot** or **Benchmark**, connect your own **BYOK** key in the sidebar.)*

> **Consolidated Production Baseline (`main`):** Phases 0–6 Completed & Live on Render (12-Column Schema + 43.8k Kaggle ETL Adapter, 6-Algorithm + Baseline ML Comparison, Local/BYOK Agent with Structured JSON + Factual Guard + `503`/`429` Auto-Retry, Async Benchmarks, PostgreSQL or FIFO `InMemoryStore`, Ephemeral Fernet BYOK Sessions, and Single-Container Docker Packaging).  
> **Automated Test Suite:** **41 passing tests** (`tests/unit`, `tests/integration`, `tests/end_to_end`) | **Local Benchmark (`qwen2.5:3b` CPU):** **100.0% (30/30)** (`14.82 s` avg) | **Live Cloud Gemini BYOK (`gemini-flash-latest`):** **100.0% (5/5)** (`6.14 s` avg) | **Docker 512 MB Peak RAM:** **430 MB** during full ML training.

---

## Overview

**AI Ops Copilot** is an AI Engineering project built around one core principle: **probabilistic models (ML and LLMs) must operate inside software systems governed by deterministic rules, explicit contracts, and empirical validation**.

Key production capabilities consolidated on `main`:
1. **Data Engineering, Security & Quality:**
   - Reproducible synthetic order generator (`random_seed = 42`), official 12-column schema, Kaggle ETL adapter (`43,862` orders), and **empty-state cloud onboarding** (zero pre-seeded data, zero `localStorage`, downloadable 12-column CSV template).
   - **Hardened CSV Upload (`inspect_uploaded_csv_bytes`):** blocks bad extensions, path traversal, disallowed MIME types, null bytes, disguised binary/script signatures (`MZ`, ELF, ZIP, PDF, HTML, PHP, shebang), duplicate headers, column bombs (>50 columns), oversized cells (>128 chars), HTML/XSS payloads, and formula injection across **all 12 columns** (including numeric columns and `is_late`), while stripping extra columns silently.
   - **Safe Automatic Truncation:** valid CSV files exceeding **10 MB** or **10,000 rows** in cloud mode (`25 MB` / `100,000` local) are truncated cleanly at the last complete newline and return an explicit warning in the API and Streamlit UI.
2. **Supervised Machine Learning:**
   - Strictly leak-free binary delay-risk pipeline (`is_late`) using 10 $t_0$ features, comparing `dummy_baseline` against 6 classifiers (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `KNN`, `XGBoost`, `CatBoost`) selected by `PR-AUC (Val)`.
   - `.joblib` artifacts confined to `artifacts/models/`, with concurrency semaphores and `n_jobs=1` in cloud mode to prevent CPU/RAM exhaustion.
3. **Hybrid AI Agent (Local Ollama or Ephemeral Cloud BYOK):**
   - **Local Mode:** Ollama (`127.0.0.1`) with grammar-constrained **Structured JSON Schema** decoding.
   - **Cloud / BYOK Mode (`Gemini`, `Claude`, `OpenAI`, `Groq`):** users enter their API Key once in **"Validar e Conectar"**; FastAPI verifies the credential against `/v1/models` (also auto-discovering allowed models for the sidebar dropdown), seals it in RAM with **Fernet** (`LLMSessionVault`), immediately clears the browser input (`clear_on_submit=True`), and issues a temporary **opaque token (`X-LLM-Session-Token`)** with **sliding TTL** (default 20 min) and explicit revocation. External BYOK adapters include **automatic backoff retry** for transient `503`/`429` upstream spikes and timeouts.
   - **Deterministic Agent Scaffolding:** closed 4-tool allowlist (`get_overview`, `compare_groups`, `predict_delay_risk`, `get_model_evaluation`), `Context Resolver`, `Time Resolver`, `QueryFunnel`, `Result Slicer`, protocol self-correction (`CA-AGENT-02`), and factual fidelity guard against label swaps.
4. **Adaptive Persistence, Concurrency Telemetry & Async Evaluation:**
   - Automatically uses **PostgreSQL** when `POSTGRES_DSN` is available, or thread-safe **`InMemoryStore`** with FIFO eviction in DB-free deployments such as Render Free.
   - Emits sanitized single-line JSON `http_request` + `runtime_summary` logs to `stdout` (visible privately in Render Dashboard Logs on `429`/`503`/`5xx` and every 25 requests), keeps `GET /api/v1/metrics/runtime` fail-closed (`404` unless `ADMIN_METRICS_TOKEN` is set) and the sidebar expander local-only, and includes `scripts/test_concurrency.py`.

---

## Engineering Documentation (`docs-en/`)

- [**Cloud, Docker & Render Report (`docs-en/render_branch_report.md`)**](render_branch_report.md)  
  Full history of cloud/BYOK hardening (merged into `main`), opaque session vault + `/v1/models` discovery, `503`/`429` auto-retry, upload/API/ML security, Docker (`430 MB` peak RAM), and live Render deployment.
- [**Requirements Specification & Acceptance Criteria (`docs-en/requirements.md`)**](requirements.md)  
  Consolidated scope, Business Rules (`RN-01`–`RN-10`), Functional/Non-Functional Requirements, and Branch DoD.
- [**Software Architecture & Technical Contracts (`docs-en/architecture.md`)**](architecture.md)  
  Python Modular Monolith, REST `/api/v1` contracts (including `/llm/session` and `/health`), single-container Docker/Render topology, and ADRs (`ADR-01`–`ADR-12`).
- [**Data Dictionary & Delay Rules (`docs-en/data_dictionary.md`)**](data_dictionary.md)  
  Formal delay equation, 12-column schema, leakage policy, Level 0 upload security + Level 2 validation rules, and Kaggle ETL adapter.
- [**ML Experiments & Parameterization (`docs-en/ml_experiments.md`)**](ml_experiments.md)  
  `PR-AUC (Val)` champion selection, 7-model catalog, 10 $t_0$ features, cloud safety (`n_jobs=1`), and Local + BYOK runtime parameters.
- [**Metrics Catalog & Agent Evaluation (`docs-en/agent_evaluation.md`)**](agent_evaluation.md)  
  Explicit metrics, 7 dimensions, temporal formats, `Result Slicer`, 11-stage evolution (**60.0% -> 100.0%**), and production BYOK notes.

---

## Consolidated Local Benchmark Results (`qwen2.5:3b` on CPU)

| Category | Total | Passed | Pass Rate | Evidence Traceability (`CA-AGENT-02`) | Limitation Recognition | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| `general_metrics` | 6 | 6 | **100.0%** | 100.0% | 100.0% | 12,952 ms |
| `group_comparison` | 8 | 8 | **100.0%** | 100.0% | 100.0% | 17,696 ms |
| `risk_prediction` | 6 | 6 | **100.0%** | 100.0% | 100.0% | 24,573 ms |
| `out_of_scope` | 5 | 5 | **100.0%** | 100.0% | 100.0% | 6,858 ms |
| `invalid_or_ambiguous` | 5 | 5 | **100.0%** | 100.0% | 100.0% | 8,697 ms |
| **Overall** | **30** | **30** | **100.0%** | **100.0%** | **100.0%** | **14,816 ms** |

---

## Dockerization & Render Deployment

To host the full stack for free inside a **512 MB RAM** container without paying for separate backend/frontend/DB services, the application uses a **single-container** process topology supervised by [`scripts/run_app.py`](../scripts/run_app.py):

- **Process Supervisor (`scripts/run_app.py`):** runs as **PID 1** via exec-form `CMD ["python", "scripts/run_app.py"]`, traps `SIGTERM`/`SIGINT` for clean container shutdown, and orchestrates:
  1. **Private FastAPI (`127.0.0.1:8000`)** — bound strictly to loopback inside the container (waited up to 45s until `/api/v1/health` responds).
  2. **Public Streamlit (`0.0.0.0:$PORT`)** — exposed externally using Render's dynamic `PORT` environment variable (`8501` default) with `--server.maxUploadSize 15`.
- **Engineering Choices in [`Dockerfile`](../Dockerfile), [`.dockerignore`](../.dockerignore), and [`docker-compose.yml`](../docker-compose.yml):**
  - Lean `python:3.11-slim` base image installing only `libgomp1` (OpenMP runtime required by **XGBoost**) with cleaned `apt` lists.
  - **Layer caching:** `COPY requirements.txt .` + `pip install --no-cache-dir` executes before copying `src/`, `app/`, and `scripts/`.
  - **Non-root execution:** dedicated `appuser:appgroup` (`groupadd --system appgroup && useradd --system --gid appgroup`).
  - **Dual `HEALTHCHECK`:** probes both `http://127.0.0.1:8000/api/v1/health` and `http://127.0.0.1:${PORT}/_stcore/health`.
  - **Verified 512 MB memory budget:** tested locally under `docker-compose.yml` (`mem_limit: 512m`), peaking at **430 MB RAM** during full 6-model ML training on 10,000 rows (~82 MB headroom).
- **Render Production Service (`https://ai-ops-copilot-0xpk.onrender.com/`):**
  - **Web Service (Docker runtime)** · **Branch:** `main` · **Health Check Path:** `/_stcore/health` · **Env:** `DEPLOY_MODE=cloud`, `STORAGE_BACKEND=memory`, `LLM_SESSION_TTL_SECONDS=1200`.

---

## Running Locally & Simulating Cloud Mode

### 1. Setup Environment
```powershell
git clone https://github.com/Felipssv/AI-Ops-Copilot.git
cd AI-Ops-Copilot

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e . --no-deps
```

### 2. Run in Standard Local Mode (Ollama + optional PostgreSQL)
```powershell
.\venv\Scripts\python.exe scripts\run_app.py
```
- **Streamlit Dashboard:** `http://127.0.0.1:8501`
- **FastAPI Swagger Docs:** `http://127.0.0.1:8000/docs`

### 3. Simulate Cloud / Render Mode Locally (No DB + BYOK Opaque Sessions)
```powershell
$env:DEPLOY_MODE = "cloud"
$env:STORAGE_BACKEND = "memory"
$env:LLM_SESSION_TTL_SECONDS = "1200" # default 20 min; e.g. "20" to test fast expiration
.\venv\Scripts\python.exe scripts\run_app.py
```
### 4. Run via Docker (Single Container / 512 MB Render Simulation)
```powershell
docker compose up -d --build
docker logs -f ai-ops-copilot
```

### 5. Run Automated Tests (`pytest`) & Concurrency Script
```powershell
.\venv\Scripts\pytest.exe -v
```
*(**41 passing tests** using `MockLLMProvider`, `httpx.MockTransport`, concurrency barriers, and in-memory stores — no live Ollama, PostgreSQL, or real API keys required.)*

Run the reproducible concurrency check against a local or Docker API instance:
```powershell
.\venv\Scripts\python.exe scripts\test_concurrency.py --base-url http://127.0.0.1:8000/api/v1 --orders 2000
```
