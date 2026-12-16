# AI Ops Copilot — Software Architecture and Technical Contracts

> **Status:** Consolidated Production Architecture (Phases 0–6 — `main` Live on Render)  
> **Version:** 1.2.0 (`main` — [Live on Render](https://ai-ops-copilot-0xpk.onrender.com/))  
> **Architectural Style:** Modular Monolith in Python (Single-Container Docker Deployment)  
> **Core Stack:** Python · FastAPI · Streamlit · Pydantic · pandas · scikit-learn · XGBoost · CatBoost · PostgreSQL / `InMemoryStore` · Ollama / BYOK (`Fernet` + `503`/`429` Retry) · Docker · Render · pytest

---

## 1. Overview and Architectural Principles

**AI Ops Copilot** adopts a **Modular Monolith** architecture in Python, exposed via a REST API (**FastAPI**) and consumed by an interactive analytics dashboard (**Streamlit**).

### 1.1. Guiding Principles
1. **AI as a Controlled Component:** The LLM (local Ollama or user-provided BYOK adapter) acts strictly as an intent interpreter, tool selector, and grounded response synthesizer. All calculations, aggregations, and ML predictions execute deterministically on the backend.
2. **Explicit, Decoupled Boundaries:** A single repository and backend process internally partitioned into clean layers connected by typed **Pydantic** contracts, preventing coupling between UI, business rules, ML pipelines, and LLM providers.
3. **Training Isolated from Inference:** Model training (`ml.training`) produces versioned artifacts (`ModelArtifact`) confined to `artifacts/models/`, with concurrency semaphores and `n_jobs=1` in cloud mode. Online inference (`ml.inference`) loads artifacts from cache/disk for fast predictions.
4. **Local-First Default with Isolated Cloud BYOK Mode:** In `DEPLOY_MODE=local`, the entire stack (FastAPI, PostgreSQL, Ollama) runs on `localhost` / `127.0.0.1`. In `DEPLOY_MODE=cloud` (live on Render), the app runs DB-optional via FIFO `InMemoryStore`, empty onboarding, zero `localStorage`, and BYOK keys (`Gemini`, `Claude`, `OpenAI`, `Groq`) sealed in RAM by `LLMSessionVault` (`Fernet` + opaque token + sliding TTL + `503`/`429` auto-retry).
5. **Scientific Reproducibility:** Random seeds (`random_seed`), SHA-256 dataset hashes, training configurations, and model versions are recorded for full auditability.

---

## 2. Architecture Diagrams

### 2.1. Layered View and Dependency Flow

```mermaid
flowchart TD
    subgraph UI["Presentation Layer (app/)"]
        ST["Streamlit Dashboard<br/>Upload · Quality · Analytics · ML · Chat · Async Benchmark"]
    end

    subgraph API["HTTP Interface Layer (src/ai_ops_copilot/api/)"]
        FA["FastAPI (/api/v1)<br/>Routes · Pydantic Validation · Error Handlers · In-Memory Cache"]
    end

    subgraph CORE["Domain & Technical Capabilities"]
        DOM["domain/<br/>Entities, Enums, Contracts, Rules"]
        DATA["data/<br/>Generator · Ingestion · Validation · Analytics"]
        ML["ml/<br/>Preprocessing · Training · Evaluation · Inference · Artifacts"]
        AGENT["agent/<br/>Context/Time/Funnel · Orchestration · Slicer · Tools · Runtime"]
        EVAL["evaluation/<br/>30-Question Benchmark · Runners · Reports"]
    end

    subgraph INFRA["Persistence, Ephemeral BYOK Vault & LLM Runtime"]
        PG[("PostgreSQL (if POSTGRES_DSN)<br/>or InMemoryStore FIFO (Cloud)")]
        FS[("Local Filesystem<br/>data/ · artifacts/models/")]
        VAULT["LLMSessionVault<br/>(Fernet RAM Seal + Opaque Token + TTL)"]
        OLLAMA[["LLM Runtime<br/>Local Ollama OR BYOK (Gemini/Claude/OpenAI/Groq)"]]
    end

    ST -->|"HTTP REST / JSON + X-LLM-Session-Token"| FA
    FA --> DOM & DATA & ML & AGENT & EVAL
    FA --> PG & FS & VAULT
    AGENT -->|"OllamaAdapter / BYOK Adapters"| OLLAMA
```

### 2.2. Agent Question Execution Flow

```mermaid
sequenceDiagram
    autonumber
    actor User as Analyst (Streamlit)
    participant API as FastAPI (/api/v1/agent/chat)
    participant Orch as AgentOrchestrator
    participant Pre as Context + Time + QueryFunnel
    participant LLM as OllamaAdapter (Structured JSON)
    participant Tool as ToolRegistry + Result Slicer
    participant Val as Evidence & Fidelity Guard
    participant DB as PostgreSQL

    User->>API: POST /api/v1/agent/chat {dataset_id, question, history}
    API->>Orch: run(question, context, history)
    Orch->>Pre: Resolve follow-ups, time ranges, filters, metrics, GROUP BY & schema warnings
    Pre-->>Orch: QueryFunnelSpec
    Orch->>LLM: System prompt + bounded history (6 msgs) + funneled question
    LLM-->>Orch: action="call_tool" (grammar-constrained JSON)
    Orch->>Tool: apply_funnel_to_tool_request -> execute(call_id="call_1")
    Tool-->>Orch: Full ToolCallRecord + sliced JSON (answer_target)
    Orch->>LLM: Filtered tool payload (call_1)
    LLM-->>Orch: action="final_answer" (answer, evidence, limitations)
    Orch->>Val: validate_final_turn (CA-AGENT-02) + answer_target fidelity check
    Val-->>Orch: Validated AgentResponse
    Orch->>DB: Persist AgentRun & ToolCalls (JSONB)
    API-->>User: HTTP 200 OK
```

### 2.3. ML Training vs. Online Inference Pipeline

```mermaid
flowchart LR
    subgraph TRAIN["Offline Experimental Training"]
        D1["Validated Dataset (12 cols)"] --> D2["Stratified Split<br/>70% Train / 15% Val / 15% Test"]
        D2 --> D3["Fit ColumnTransformer<br/>ONLY on Train"]
        D3 --> D4["Train: Baseline +<br/>6 Candidate Classifiers"]
        D4 --> D5["Select Winner by<br/>Validation PR-AUC (tie: F1)"]
        D5 --> D6["Save .joblib Artifact<br/>+ Persist ExperimentRun"]
    end

    subgraph INFER["Online Inference (/api/v1/ml/predict)"]
        I1["Order Features at t0<br/>(10 allowed features)"] --> I2["Pydantic Validation<br/>(OrderPredictionFeatures)"]
        I2 --> I3["Cached Pipeline<br/>(Transform + Predict)"]
        I3 --> I4["Prediction: is_late,<br/>risk_probability, risk_level"]
    end

    D6 -.->|"Immutable Versioned Artifact"| I3
```

### 2.4. Docker Container & Render Deployment Topology (Single Container)

To run publicly on **Render Free (512 MB RAM)** without multi-service hosting costs or exposing internal API routes directly, [`Dockerfile`](../Dockerfile), [`.dockerignore`](../.dockerignore), [`docker-compose.yml`](../docker-compose.yml), and [`scripts/run_app.py`](../scripts/run_app.py) package the stack into one non-root container (`python:3.11-slim`, `libgomp1`, `appuser:appgroup`, measured at **430 MB peak RAM** during full 6-model ML training):

```mermaid
flowchart TD
    EXT["Browser / Render HTTPS Router"] -->|"Dynamic PORT -> /_stcore/health and UI"| PUB["Streamlit Public UI (0.0.0.0:PORT)"]
    subgraph CONT["Single Docker Container (python:3.11-slim · appuser · 512 MB cap)"]
        SUP["scripts/run_app.py (PID 1 · SIGTERM handler)"] -->|"Starts & polls health (45s timeout)"| API["Private FastAPI (127.0.0.1:8000 /api/v1)"]
        SUP -->|"Starts after API ready (--server.maxUploadSize 15)"| PUB
        PUB -->|"Loopback HTTP + X-LLM-Session-Token"| API
        API -->|"Fernet-encrypted RAM"| VAULT["LLMSessionVault (Sliding TTL)"]
        API -->|"FIFO eviction"| MEM["InMemoryStore + Confined Disk (artifacts/models)"]
        HC["Docker HEALTHCHECK (30s)"] -->|"Local probes"| API & PUB
    end
    API -->|"HTTPS BYOK + 503/429 Backoff Retry"| EXTLLM["Gemini / Claude / OpenAI / Groq"]
```

---

## 3. Repository Structure and Layer Boundaries

| Layer / Module | Primary Responsibility | What It Must NOT Do |
|---|---|---|
| `domain` | Core entities, enums (`Region`, `OrderCategory`, `VehicleType`, `WeatherCondition`), delay rules, exceptions. | Import web frameworks (`fastapi`, `streamlit`) or database drivers. |
| `data` | Synthetic generation, CSV loading, 6-rule quality validation, deterministic `pandas`/`numpy` analytics. | Generate natural language text or call the LLM. |
| `ml` | Leak-free preprocessing, 7-model training, evaluation metrics, `.joblib` registry, inference. | Access HTTP routes or retrain models during inference calls. |
| `agent` | Local Ollama adapter (Structured JSON), 4-tool allowlist, pre-LLM resolvers (`Context`, `Time`, `QueryFunnel`), `Result Slicer`, evidence & factual fidelity guards. | Compute metrics inside the LLM or run arbitrary SQL/code. |
| `evaluation` | Reproducible 30-question benchmark across 5 categories with progress callback. | Alter reference rules to favor the evaluated model. |
| `persistence` | Adaptive `PostgresStore` (`psycopg` v3, `JSONB`) and `InMemoryStore` FIFO (evicting old CSV/`.joblib` files in DB-free cloud mode). | Contain business classification rules or statistical logic. |
| `api` | FastAPI `/api/v1` REST endpoints, `/llm/session` vault routes, `/docs` disabled & global 500 handler in cloud, semaphores, bounded caches. | Embed complex domain math inside route handlers. |
| `app` | Interactive 5-tab Streamlit dashboard (BYOK opaque token sidebar, SSRF lock in cloud, `@st.fragment` async polling, zero `localStorage`). | Access PostgreSQL directly or store raw API keys after connect. |

---

## 4. Local LLM and Agent Architecture

### 4.1. Closed 4-Tool Catalog

| Tool Name | Key Arguments (Pydantic-Validated) | Deterministic Output |
|---|---|---|
| `get_overview` | Optional `start_date`, `end_date`, `start_hour`, `end_hour`, `filters` | Global order volume, `late_rate`, average ticket, estimated vs. actual prep/delivery times, average delay. |
| `compare_groups` | `group_by` (`region`, `order_category`, `vehicle_type`, `weather_condition`, `hour_of_day`, `day_of_week`, `is_weekend`), `metric` or `metrics`, optional `filters` & time bounds | Sorted list of groups (`group`, `value`, `sample_count`) + `summary` (`highest`, `lowest`). |
| `predict_delay_risk` | `features: OrderPredictionFeatures` (`hour_of_day`, `day_of_week`, `region`, `order_category`, `vehicle_type`, `weather_condition`, `order_value`, `estimated_prep_minutes`, `estimated_delivery_minutes`) | `is_late`, `risk_probability`, `risk_level` (`low`/`medium`/`high`), `model_id`, `model_version`. |
| `get_model_evaluation` | Optional `model_id` / `experiment_id` | Active champion model, test metrics vs. baseline (`PR-AUC`, `F1`, `Precision`, `Recall`, `ROC-AUC`), candidate ranking. |

### 4.2. Reliability and Safety Controls
- **Grammar-Constrained Structured JSON:** `OllamaAdapter` passes a dynamically built JSON Schema derived from domain enums directly in `"format"`, preventing malformed JSON, invalid tool names, or text inside numeric fields at the token level.
- **Strict Tool Allowlist & Iteration Cap:** Maximum 3 tool calls per user turn.
- **Protocol & Factual Self-Correction:** Automatic recovery loops for `INVALID_TOOL_ARGUMENTS`, premature `INVALID_AGENT_EVIDENCE` (`max_evidence_retries = 1`), and competing-label swaps against `answer_target` (`max_fidelity_retries = 1`).
- **Reliability & Resiliency Controls:** `_post_json_with_retry` automatically retries transient HTTP `429`/`500`/`502`/`503`/`504` responses and network timeouts up to 2 times (`1.5s` / `3.0s` linear backoff) across `OpenAICompatibleAdapter` and `AnthropicAdapter`, returning clear overload (`503`) or quota (`429`) guidance if exhaustion persists.
- **Prompt Injection Defense:** User inputs and tool outputs are treated strictly as data blocks; injection attempts (e.g., `DROP TABLE`) are flagged and neutralized.

---

## 5. REST API Contracts (`/api/v1`)

| Domain | Method & Endpoint | Responsibility |
|---|---|---|
| **Health & Telemetry** | `GET /api/v1/health`, `GET /api/v1/metrics/runtime` | API status, `deploy_mode`, `has_active_model` (local adds RSS/in-flight); `/metrics/runtime` is `404` fail-closed in cloud unless `ADMIN_METRICS_TOKEN` is configured via `X-Admin-Token` |
| **BYOK Session** | `POST/GET/DELETE /api/v1/llm/session` | Validate BYOK key via `/v1/models` (+ live model list, 15/min rate limit), issue opaque token (`Fernet` in RAM + TTL), revoke |
| **Datasets** | `POST /api/v1/datasets/generate`, `POST /api/v1/datasets`, `GET /api/v1/datasets`, `GET /api/v1/datasets/{id}`, `POST /api/v1/datasets/{id}/validate`, `GET /api/v1/datasets/{id}/quality` | Synthetic generation, hardened 12-col CSV upload with safe 10 MB / 10k truncation, SHA-256 tracking, 6-rule validation |
| **Analytics** | `GET /api/v1/analytics/overview`, `GET /api/v1/analytics/late-rate`, `GET /api/v1/analytics/groups` | Deterministic operational KPIs and group comparisons |
| **ML** | `POST /api/v1/ml/experiments`, `GET /api/v1/ml/experiments/{id}`, `POST /api/v1/ml/predict` | 7-model training comparison and single-order delay risk inference |
| **Agent** | `GET /api/v1/agent/health`, `POST /api/v1/agent/chat`, `GET /api/v1/agent/runs` | Local Ollama health check, conversational analytics with sliding-window history, execution audit trail |
| **Benchmarks** | `POST /api/v1/benchmarks/agent` (sync), `POST /api/v1/benchmarks/agent/jobs` (`202 Accepted`), `GET /api/v1/benchmarks/agent/jobs/{job_id}` | Synchronous and background async 30-question agent benchmark execution with live progress |

---

## 6. Architectural Decision Records (ADRs)

| ID | Decision | Chosen Option | Technical Rationale |
|---|---|---|---|
| **ADR-01** | Architectural Style | Python Modular Monolith | Avoids distributed-systems overhead while preserving strict package boundaries and typed internal contracts. |
| **ADR-02** | API & Validation | FastAPI + Pydantic | Automatic OpenAPI docs, strict declarative validation, and clean contract testing. |
| **ADR-03** | Analytics UI | Streamlit | Rapid end-to-end interactive dashboard with native Altair charts and `@st.fragment` async polling. |
| **ADR-04** | Metadata Database | PostgreSQL (`psycopg` v3) | Native `JSONB` support for nested reports/tool calls, ACID integrity, and production-grade reliability. |
| **ADR-05** | Data & ML Stack | pandas, NumPy, scikit-learn, XGBoost, CatBoost | Industry-standard tabular pipelines (`ColumnTransformer`, `Pipeline`) with leak-free reproducibility. |
| **ADR-06** | LLM Runtime | Local Ollama + Multi-Provider BYOK | Keeps 100% private zero-cost local execution by default while supporting optional BYOK (`Gemini`, `Claude`, `OpenAI`, `Groq`) under the same `LLMProvider` protocol. |
| **ADR-07** | Agent Evaluation | Deterministic 30-Question Benchmark | Evaluates tool selection, `CA-AGENT-02` evidence traceability, limitation recognition, and latency objectively against deterministic ground truth. |
| **ADR-08** | BYOK Key Protection | Ephemeral `LLMSessionVault` (`Fernet` + Opaque Token + TTL) | Validates keys once via `/v1/models`, encrypts them in RAM under an ephemeral key, clears browser inputs (`clear_on_submit=True`), and rejects raw key persistence. |
| **ADR-09** | Cloud DB-Free Ops & Upload Defense | `InMemoryStore` FIFO + `inspect_uploaded_csv_bytes` | Runs without pre-seeded DBs while defending against disguised binaries, 12-col payloads, and OOM via safe 10 MB / 10k truncation. |
| **ADR-10** | Single-Container Render Packaging | `python:3.11-slim` + `libgomp1` + non-root `appuser` + `run_app.py` (PID 1) | Keeps FastAPI private (`127.0.0.1:8000`) and Streamlit public (`0.0.0.0:$PORT`) inside one 512 MB Render Free container with layer caching, clean `SIGTERM`, dual `HEALTHCHECK`, and **430 MB** measured peak RAM. |
| **ADR-11** | Upstream BYOK Transient Resilience | `_post_json_with_retry` (`503`/`429`/5xx/network) | Absorbs transient demand spikes (`HTTP 503`) and brief rate-limit windows on external providers using 2 linear-backoff retries (`1.5s`/`3.0s`) without compromising key isolation. |
| **ADR-12** | Private Production Concurrency Observability | `observability/` (JSON `http_request` + `runtime_summary` to `stdout`, fail-closed `/metrics/runtime`) | Streams concurrency/RSS summaries to Render Dashboard Logs while hiding server telemetry from public cloud visitors (`404` without `ADMIN_METRICS_TOKEN`, sidebar expander local-only). |
