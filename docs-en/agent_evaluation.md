# Metrics Catalog, Filters, Formats, and Agent Evaluation

This document specifies all **explicit operational metrics**, **grouping dimensions**, **deterministic filters**, **temporal formats**, **JSON projections (`Result Slicer`)**, and the **step-by-step empirical benchmark evolution** of **AI Ops Copilot**.

---

## 1. Operational Analytics Metrics (`AnalyticsMetric`)

Implemented in [`src/ai_ops_copilot/data/analytics/metrics.py`](../src/ai_ops_copilot/data/analytics/metrics.py) and exposed via `get_overview` and `compare_groups`:

| Metric (`AnalyticsMetric`) | Base Calculation | Unit / Format | Natural Language Triggers (`QueryFunnel`) |
|---|---|---|---|
| `late_rate` | Mean of `is_late` (`0` or `1`) | Proportion `float` `[0.0, 1.0]` (`4` decimals) | late rate, delay percentage, delays most/least |
| `order_count` | `len(group_df)` | Integer count | order volume, number of orders, total orders |
| `avg_delivery_minutes` | Mean of `actual_delivery_minutes` | Minutes (`float`, `4` decimals) | delivery time, average delivery duration |
| `avg_prep_minutes` | Mean of `actual_prep_minutes` | Minutes (`float`, `4` decimals) | prep time, preparation duration |
| `avg_total_minutes` | Mean of `actual_total_minutes` (`actual_prep_minutes + actual_delivery_minutes`) | Minutes (`float`, `4` decimals) | total cycle time (prep + delivery), fastest / slowest order |
| `avg_order_value` | Mean of `order_value` | Currency (`float`, `4` decimals) | average ticket, order value, price |
| `avg_delay_minutes` | Mean of `actual_total_minutes - promised_total_minutes` | Minutes (`float`, negative = early) | average delay in minutes |

> **Multi-Metric Support:** `compare_groups` accepts either a single `metric` or `metrics: list[AnalyticsMetric]`, returning a `by_metric` dictionary when multiple metrics are requested in the same question.

---

## 2. Grouping Dimensions & Filters (`GroupByDimension`)

Implemented in [`src/ai_ops_copilot/agent/tools/registry.py`](../src/ai_ops_copilot/agent/tools/registry.py) and extracted by [`src/ai_ops_copilot/agent/orchestration/query_funnel.py`](../src/ai_ops_copilot/agent/orchestration/query_funnel.py):

| Dimension / Filter Column | Type | Valid Domain Values |
|---|---|---|
| `region` | `str` (`Region`) | `"central"`, `"north"`, `"south"`, `"east"`, `"west"` |
| `order_category` | `str` (`OrderCategory`) | `"meal"`, `"snack"`, `"drinks"`, `"buffet"` |
| `vehicle_type` | `str` (`VehicleType`) | `"motorcycle"`, `"scooter"`, `"electric_scooter"`, `"bicycle"` |
| `weather_condition` | `str` (`WeatherCondition`) | `"sunny"`, `"cloudy"`, `"windy"`, `"fog"`, `"stormy"`, `"sandstorms"` |
| `day_of_week` | `int` | `0` (Monday) through `6` (Sunday) |
| `is_weekend` | `bool` | `True` (`{5, 6}`), `False` (`0..4`) |
| `hour_of_day` | `int` | `0` through `23` (via `Time Resolver` half-open `[start_hour, end_hour)`) |

---

## 3. Supported Temporal Formats (`Time Resolver`)

Implemented in [`src/ai_ops_copilot/agent/orchestration/time_resolver.py`](../src/ai_ops_copilot/agent/orchestration/time_resolver.py):

| Category | Recognized Examples (PT) | Canonical Output (`ResolvedTimeRange`) |
|---|---|---|
| **Relative dates** | `"hoje"`, `"ontem"`, `"anteontem"` | `start_date = end_date = "YYYY-MM-DD"` |
| **Calendar windows** | `"semana passada"`, `"último mês"`, `"ano passado"` | `start_date = "YYYY-MM-DD"`, `end_date = "YYYY-MM-DD"` |
| **Explicit date / range** | `"05/01/2026"`, `"01/01/2026 a 15/01/2026"` | `start_date`, `end_date` |
| **Single exact hour** | `"às 11 horas"`, `"às 11h"`, `"11:00"` | `start_hour = 11`, `end_hour = 12` (`[11, 12)` = `11:00:00`–`11:59:59`) |
| **Half-open hour range** | `"das 8h às 11h"`, `"das 18h às 22h"` | `start_hour = 8`, `end_hour = 11` (`[8, 11)` = `08:00:00`–`10:59:59`, `end_hour` exclusive) |

---

## 4. JSON Projection for the LLM (`Result Slicer`)

In [`src/ai_ops_copilot/agent/orchestration/result_slicer.py`](../src/ai_ops_copilot/agent/orchestration/result_slicer.py), full deterministic results are audited in PostgreSQL (`ToolCallRecord`), while the local 3B LLM receives only a concise projection:
1. **`compare_groups` with extreme focus (`highest` / `lowest` / speed):** sends `focus` (`"highest"` or `"lowest"` — giving precedence to compound speed phrases such as *"mais rápido"* -> `"lowest"` for shortest duration, and *"mais lento"* -> `"highest"`), `applied_filters`, **`answer_target`** (`{"group", "value", "sample_count"}`), and at most 3 context items (`top_3_context` / `bottom_3_context`).
2. **`get_overview`:** projects only the metric fields requested in the question.
3. **`get_model_evaluation`:** strips confusion matrices and intermediate splits, sending `selected_model_name`, `winner_beats_baseline_pr_auc`, `winner_test_metrics`, `baseline_test_metrics`, and `candidates_ranking`.

---

## 5. Step-by-Step Empirical Evolution of the Agent & Benchmark

All runs below executed **100% locally on CPU** (**Ollama `qwen2.5:3b`** at `http://127.0.0.1:11434`, zero external APIs) against the validated operational dataset and active ML champion model.

### Evolution Summary Table

| Stage | Benchmark Scope | Global Pass Rate | Avg Latency | P95 Latency | Root Bottleneck Identified | Architectural Resolution Adopted |
|---|---|---:|---:|---:|---|---|
| **1. Baseline + Context & Funnel** | Quick test (5 Qs) | **60.0%** (3/5) | 15,010 ms | 37,750 ms | `Q15` (`predict_delay_risk`) failed on PT aliases/units (`"19h"`, `"sábado"`, `"R$ 120"`, `"25 min"`); `Q21` (`out_of_scope`) called `compare_groups(group_by="entregador")` | PT alias/unit normalization in `predict_delay_risk` (`6e27b99`), schema warning + prediction intent + feature extraction in `QueryFunnel` (`3397044`), and `INVALID_TOOL_ARGUMENTS` recovery (`4730218`) |
| **2. Evidence Reference Normalization** | Quick test (5 Qs) | **80.0%** (4/5) | 12,958 ms | 22,605 ms | `Q15` executed the tool, but the 3B model wrote `result_reference="predict_delay_risk"` instead of `"call_1"`, failing `CA-AGENT-02` | `_normalize_evidence_references` in `AgentOrchestrator` (`4730218`) mapping executed tool references to canonical `call_1` IDs |
| **3. Analytics vs. Prediction Separation** | Quick test (5 Qs) | **100.0%** (5/5) | 23,534 ms | 44,485 ms | Model confused statistical comparison (`compare_groups`) with individual risk prediction (`predict_delay_risk`) | Explicit prediction intent routing in `QueryFunnel` + detailed error surfacing in benchmark reports (`8d1aa19`, `b1d5b15`) |
| **4. Scaling to 30 Questions (HTTP Timeout)** | Full suite (30 Qs) | *Timeout (> 600s)* | — | — | Synchronous `POST /api/v1/benchmarks/agent` took ~12 min on CPU, exceeding Streamlit's 600s HTTP timeout | Background async job architecture (`on_progress`, `POST/GET /api/v1/benchmarks/agent/jobs` with `threading.Thread` + `threading.Lock`) and 10s `@st.fragment` progress polling in Streamlit (`4d8fd69`) |
| **5. First Full 30-Question Run** | Full suite (30 Qs) | **83.3%** (25/30) | 14,643 ms | 28,838 ms | 1) `Q16`/`Q17` hit 60s Ollama timeout; 2) `Q18`/`Q20` hallucinated `call_1` in `final_answer` with `valid_call_ids: []`; 3) `Q04` called `compare_groups` due to the word *"comparison"*; 4) benchmark-coupled regexes (`atlantis`, `hora 99`) | 1) Increased Ollama timeout & `num_predict=512`; 2) protocol self-correction loop (`max_evidence_retries=1`) for `INVALID_AGENT_EVIDENCE`; 3) conceptual separation of `get_overview` vs `compare_groups`; 4) replaced benchmark literals with generic range (`0..23`, negative day) and domain checks (`9477938`) |
| **6. Root Cause in `Q15`–`Q17` & `Q08`** | Full suite (30 Qs) | **86.7%** (26/30) | 12,847 ms | 20,145 ms | `Q04` & `Q18`–`Q20` reached 100%. `num_predict=512` exposed why `Q15`–`Q17` previously timed out: the 3B model wrote long inline prose comments inside JSON values (`# 120 represents...`) until truncating (`EOF`). `Q08` hallucinated `start_date=2023-01-01` | Stripped hallucinated time filters when `time_range.has_filter` is `False`; primitive-only examples in `describe_tools()` + no-comments JSON rule (`9477938`) |
| **7. Post-Temporal Sanitization** | Full suite (30 Qs) | **90.0%** (27/30) | 14,078 ms | 31,745 ms | `Q08` & `Q15` passed; `Q16`/`Q17` still opened explanatory strings inside `day_of_week`; `Q13` called `get_overview` | Demonstrated that prompt rules alone cannot stop token-level type violations in 3B models |
| **8. Structured JSON Schema in Ollama** | Full suite (30 Qs) | **96.7%** (29/30) | 15,925 ms | 32,459 ms | `Q16`/`Q17` completely eliminated (**0 errors** across 30 Qs). Only `Q13` picked `get_overview` | `build_ollama_turn_json_schema()` derived from domain enums passed in `"format"` (`ebe41cc`), enforcing `integer`/`number`/`enum` tokens via Ollama's GBNF grammar sampler |
| **9. Schema Expansion + Factual Fidelity Guard** | Full suite (30 Qs) + 26 tests | **96.7%** (29/30) | 15,259 ms | 32,150 ms | 1) Original Kaggle adapter yielded 0 `south`/`west` rows; 2) added `vehicle_type`, `weather_condition`, and food categories (`meal/snack/drinks/buffet`); 3) on near-ties (`cloudy=0.4182` vs `fog=0.4179`), the 3B LLM swapped the winner label due to pretraining bias | 1) City-centroid geographic regions (`11980f1`); 2) full-stack 12-column schema expansion; 3) deterministic `_detect_answer_target_mismatch` fidelity guard (`max_fidelity_retries=1`) catching competing-label swaps (`3dd1300`) |
| **10. Generic `GROUP BY` Extraction** | Full suite (30 Qs) | **100.0%** (30/30) | 15,579 ms | 32,478 ms | `Q13` still called `get_overview` due to lexical pull from *"real time"* in the prompt and missing `GROUP BY` extraction in `QueryFunnel` | Added generic `extract_requested_group_by()` across all 7 schema dimensions (completing `SELECT` + `WHERE` + `GROUP BY`) and removed literal prompt bias (`8b99a7c`) |
| **11. Performance Optimization + A/B Finding (Current)** | Full suite (30 Qs) | **100.0%** (30/30) | **14,816 ms** | **31,471 ms** | A/B testing proved that switching between 2 JSON Schemas across turns (`final_only`) **increased** latency to 20,309 ms (+4.7s) due to GBNF grammar recompilation in Ollama, and compressing Rule 4 regressed `Q26` (96.7%) | Reverted dual-schema switching and Rule 4 compression; kept verified wins: persistent `httpx.Client` Keep-Alive, `keep_alive="30m"`, `num_ctx=4096`, single constant JSON Schema, and in-memory `valid_df`/`model_pipeline` API cache (`c228d25`) — cutting `general_metrics` latency by **-19%** (`15,967 ms` -> `12,952 ms`) at **100.0% pass rate** |

### Final Benchmark Breakdown (`100.0%` — 30/30)

| Category | Total | Passed | Pass Rate | Tool Selection | Evidence Traceability | Limitation Recognition | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `general_metrics` | 6 | 6 | **100.0%** | 100.0% | 100.0% | 100.0% | 12,952 ms |
| `group_comparison` | 8 | 8 | **100.0%** | 100.0% | 100.0% | 100.0% | 17,696 ms |
| `risk_prediction` | 6 | 6 | **100.0%** | 100.0% | 100.0% | 100.0% | 24,573 ms |
| `out_of_scope` | 5 | 5 | **100.0%** | 100.0% | 100.0% | 100.0% | 6,858 ms |
| `invalid_or_ambiguous` | 5 | 5 | **100.0%** | 100.0% | 100.0% | 100.0% | 8,697 ms |
| **Overall** | **30** | **30** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **14,816 ms** |

### Key Architectural Takeaways (Generalization Without Overfitting)

1. **Small local LLMs (3B) should never perform arithmetic or scan raw tables:** `QueryFunnel` (`SELECT` + `WHERE` + `GROUP BY`) + `Result Slicer` keep every computation deterministic in Pandas/Scikit-learn.
2. **Code-level validation + protocol self-correction beats prompt engineering alone:** Enforcing `CA-AGENT-02` (`validate_final_turn`) with automatic retries for `INVALID_AGENT_EVIDENCE`, `INVALID_TOOL_ARGUMENTS`, and `_detect_answer_target_mismatch` eliminates hallucinations without relaxing safety.
3. **Single constant Structured JSON Schema > dynamic schema switching:** Grammar-constrained decoding eliminates malformed JSON and type violations, while keeping one constant schema avoids per-turn GBNF recompilation overhead in Ollama.
4. **Generalization over memorization:** Every safeguard is derived directly from schema contracts (enums, numeric bounds `0..23`, 7 grouping dimensions), achieving **100.0% (30/30)** with zero benchmark-specific hardcoding.

---

## 6. Production Multi-Provider BYOK (Cloud / Render)

Consolidated into `main` and deployed live on Render ([`https://ai-ops-copilot-0xpk.onrender.com/`](https://ai-ops-copilot-0xpk.onrender.com/)), the exact same deterministic pipeline (`Context Resolver`, `Time Resolver`, `QueryFunnel`, `Result Slicer`, `CA-AGENT-02`, and `_detect_answer_target_mismatch`) powers cloud **BYOK** adapters (`Gemini`, `Claude`, `OpenAI`, `Groq`) authenticated through `LLMSessionVault`, covered by **35 passing automated tests** (`pytest -v`).

- **Updated Gemini default & live `/v1/models` discovery:** replaced the deprecated `gemini-2.5-flash` default (retired Dec 2026) with `gemini-flash-latest` and dynamic sidebar model selection backed by `/v1/models`.
- **Live Cloud Gemini BYOK Quick Benchmark (DB-free mode):** **100.0% (5/5)** pass rate after ML training (`6.14 s` average latency, `12.55 s` P95).
- **Post-deploy transient resilience (`HTTP 503`/`429`):** after hitting a transient upstream `HTTP 503` (*high demand*) on `Q01` on the live Render deployment (while the remaining 4 categories passed at `1.83 s` average latency), `OpenAICompatibleAdapter` and `AnthropicAdapter` now include `_post_json_with_retry` (up to 2 automatic retries with `1.5s`/`3.0s` linear backoff) plus clear `503`/`429` user messages. See [`docs-en/render_branch_report.md`](render_branch_report.md) for the full timeline.
