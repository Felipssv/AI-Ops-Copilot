# AI Ops Copilot — Software Architecture and Technical Contracts

> **Status:** Consolidated Architecture (Phases 0–5 Implemented)  
> **Version:** 1.0.0  
> **Architectural Style:** Modular Monolith in Python  
> **Core Stack:** Python · FastAPI · Streamlit · Pydantic · pandas · scikit-learn · XGBoost · CatBoost · PostgreSQL · Ollama · pytest

---

## 1. Overview and Architectural Principles

**AI Ops Copilot** adopts a **Modular Monolith** architecture in Python, exposed via a REST API (**FastAPI**) and consumed by an interactive analytics dashboard (**Streamlit**).

### 1.1. Guiding Principles
1. **AI as a Controlled Component:** The local LLM acts strictly as an intent interpreter, tool selector, and grounded response synthesizer. All calculations, aggregations, and ML predictions are executed deterministically by the backend.
2. **Explicit, Decoupled Boundaries:** A single repository and backend process internally partitioned into clean layers connected by typed **Pydantic** contracts, preventing coupling between UI, business rules, ML pipelines, and the LLM provider.
3. **Training Isolated from Inference:** Model training (`ml.training`) is an offline/experimental workflow producing immutable versioned artifacts (`ModelArtifact`). Online inference (`ml.inference`) only loads approved artifacts from cache/disk.
4. **100% Local and Private Execution:** The entire stack (FastAPI, PostgreSQL, local CSV/model storage, and Ollama LLM runtime) runs on `localhost` / `127.0.0.1` with zero external API calls.
5. **Scientific Reproducibility:** Random seeds (`random_seed`), SHA-256 dataset hashes, training configurations, and model versions are persisted in PostgreSQL for full auditability.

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

    subgraph INFRA["Local Persistence & Infrastructure"]
        PG[("PostgreSQL Database<br/>Metadata, Runs, ToolCalls (JSONB)")]
        FS[("Local Filesystem<br/>data/ · artifacts/")]
        OLLAMA[["Local LLM Runtime<br/>Ollama (127.0.0.1:11434)"]]
    end

    ST -->|"HTTP REST / JSON"| FA
    FA --> DOM & DATA & ML & AGENT & EVAL
    FA --> PG & FS
    AGENT -->|"Local HTTP (Structured JSON Schema)"| OLLAMA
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

---

## 3. Repository Structure and Layer Boundaries

| Layer / Module | Primary Responsibility | What It Must NOT Do |
|---|---|---|
| `domain` | Core entities, enums (`Region`, `OrderCategory`, `VehicleType`, `WeatherCondition`), delay rules, exceptions. | Import web frameworks (`fastapi`, `streamlit`) or database drivers. |
| `data` | Synthetic generation, CSV loading, 6-rule quality validation, deterministic `pandas`/`numpy` analytics. | Generate natural language text or call the LLM. |
| `ml` | Leak-free preprocessing, 7-model training, evaluation metrics, `.joblib` registry, inference. | Access HTTP routes or retrain models during inference calls. |
| `agent` | Local Ollama adapter (Structured JSON), 4-tool allowlist, pre-LLM resolvers (`Context`, `Time`, `QueryFunnel`), `Result Slicer`, evidence & factual fidelity guards. | Compute metrics inside the LLM or run arbitrary SQL/code. |
| `evaluation` | Reproducible 30-question benchmark across 5 categories with progress callback. | Alter reference rules to favor the evaluated model. |
| `persistence` | PostgreSQL (`psycopg` v3, `JSONB`, `TIMESTAMPTZ`) storage for datasets, experiments, models, agent runs, and benchmarks. | Contain business classification rules or statistical logic. |
| `api` | FastAPI `/api/v1` REST endpoints, global domain error handler, async benchmark job manager, in-memory DataFrame/pipeline cache. | Embed complex domain math inside route handlers. |
| `app` | Interactive 5-tab Streamlit dashboard consuming `/api/v1/*` with `@st.fragment` async benchmark polling. | Access PostgreSQL directly or reimplement backend calculations. |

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
- **Prompt Injection Defense:** User inputs and tool outputs are treated strictly as data blocks; injection attempts (e.g., `DROP TABLE`) are flagged and neutralized.

---

## 5. REST API Contracts (`/api/v1`)

| Domain | Method & Endpoint | Responsibility |
|---|---|---|
| **Health** | `GET /api/v1/health` | API liveness check |
| **Datasets** | `POST /api/v1/datasets/generate`, `POST /api/v1/datasets`, `GET /api/v1/datasets`, `GET /api/v1/datasets/{id}`, `POST /api/v1/datasets/{id}/validate`, `GET /api/v1/datasets/{id}/quality` | Synthetic generation, CSV upload, SHA-256 tracking, 6-rule quality validation |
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
| **ADR-06** | Local LLM Runtime | Ollama Adapter (`127.0.0.1`) | 100% private, zero-cost local execution with native Structured JSON Schema decoding via `LLMProvider`. |
| **ADR-07** | Agent Evaluation | Deterministic 30-Question Benchmark | Evaluates tool selection, `CA-AGENT-02` evidence traceability, limitation recognition, and latency objectively against deterministic ground truth. |
