# Cloud, Docker & Render Deployment Report (Merged `upload-on-render` -> `main`)

> **Status:** **Merged into `main` (`3f56ef6`) & Deployed Live on Render** — [**https://ai-ops-copilot-0xpk.onrender.com/**](https://ai-ops-copilot-0xpk.onrender.com/)  
> **Test Suite:** **41 passed** (`pytest -v`) and clean `py_compile`  
> **Docker RAM Budget (512 MB cap):** Measured peak of **430 MB** during full 6-model ML training on 10,000 rows  
> **Live Cloud Validation (DB-Free + Gemini BYOK Quick Suite):** **100.0% (5/5)** (`6.14 s` avg | `12.55 s` P95) + post-deploy `HTTP 503`/`429` transient backoff retry.

---

## 1. Branch Objective

Prepare **AI Ops Copilot** — originally built for 100% local execution with PostgreSQL and Ollama — for safe public cloud hosting (e.g., Render), while keeping local execution intact:

1. Operate **without a pre-populated database** (empty-state onboarding prompting CSV upload or synthetic generation).
2. **Never use `localStorage`** and never persist user API keys to disk, databases, or logs.
3. Support **BYOK (Bring Your Own Key)** across **Google Gemini**, **Anthropic Claude**, **OpenAI**, and **Groq**, while preserving **Ollama (`localhost`)** in local mode.
4. Accept external CSV uploads with strict defenses against disguised malware, memory/disk DoS, and CSV formula injection.

---

## 2. Full Commit History (`75355ab` -> Production `main`)

| Order | Commit | Scope | Summary |
|---:|---|---|---|
| 1 | `22ac137` | `persistence` | Thread-safe `InMemoryStore` with dataset/model caps and FIFO disk artifact eviction |
| 2 | `06d9774` | `data` | In-memory `validate_uploaded_csv_bytes` check before touching disk |
| 3 | `82e3bc8` | `ml` | Confine `load_model_pipeline` to `artifacts/models` and parameterize `n_jobs` |
| 4 | `b3d1026` | `agent` | Ephemeral BYOK adapters (`Gemini`, `Claude`, `OpenAI`, `Groq`) with error sanitization |
| 5 | `3abd337` | `api` | `DEPLOY_MODE=cloud`, disabled `/docs`, concurrency semaphores, and bounded caches/jobs |
| 6 | `7ab0d4f` | `dashboard` | Sidebar BYOK selector, CSV template download, anti-SSRF URL lock, empty onboarding |
| 7 | `eeb0a12` | `scripts` | `PORT` and `0.0.0.0` binding in `scripts/run_app.py` for cloud mode |
| 8 | `8a68661` | `e2e` | Added `test_cloud_mode_empty_onboarding_csv_security_and_byok_isolation` |
| 9 | `01c45de` | `security` | `LLMSessionVault` with process-ephemeral Fernet RAM encryption, opaque tokens, and sliding TTL |
| 10 | `04d5cf3` | `agent` | `/v1/models` credential verification, wrapped JSON extraction, and consecutive-role merging |
| 11 | `b2e9003` | `data` | Hardened all 12 CSV columns and added safe newline/row upload truncation |
| 12 | `03980e2` | `api` | Exposed `/api/v1/llm/session`, raised cloud upload cap to 10 MB with truncation + E2E tests |
| 13 | `3bfc352` | `dashboard` | Replaced session-stored raw keys with opaque tokens (`clear_on_submit=True`) and preserved alerts |
| 14 | `943123e` | `api` | Moved `OrderedDict` annotations off `app.state` attributes (Pylance fix) |
| 15 | `d5cc1f8` | `deps` | Declared `python-dotenv`, `xgboost`, `catboost`, and `psycopg[binary]` dependencies |
| 16 | `5e38791` | `agent` | Switched Gemini default to `gemini-flash-latest`, parsed JSON `error.message`, added `/v1/models` discovery |
| 17 | `7de24fc` | `api` | Added `get_store()` lock, `_experiments` eviction, sync benchmark semaphore, 15/min `/llm/session` rate limit, and `has_active_model` in `/health` |
| 18 | `648ef85` | `dashboard` | Added live model selector dropdown, tab/missing-model guards, and `SIGTERM`/`maxUploadSize` in `run_app.py` |
| 19 | `ae5e6de` | `docker` | Added production `Dockerfile` (`python:3.11-slim`, `libgomp1`, non-root `appuser`, `HEALTHCHECK`), `.dockerignore`, and `docker-compose.yml` (`mem_limit: 512m`) |
| 20 | `fb82970` | `docs` | Documented Docker execution and Render deployment steps |
| 21 | `3f56ef6` | `merge` | Merged `upload-on-render` cleanly into `main` (`--no-ff`) for Render deployment |
| 22 | `fd393ad` | `agent` | Added `_post_json_with_retry` (`503`/`429`/5xx/network with `1.5s`/`3.0s` backoff) after transient live Render `HTTP 503` |

---

## 3. Implemented Security & Cloud Architecture

### 3.1. Ephemeral BYOK Session Vault (`LLMSessionVault`) & Opaque Tokens
- **Single-entry validation:** users submit their API Key once via `st.form("byok_connect_form", clear_on_submit=True)` to `POST /api/v1/llm/session`.
- **Zero-token credential check:** FastAPI verifies the key against the provider's lightweight `GET /v1/models` endpoint before issuing a session.
- **Process-ephemeral RAM sealing:** a fresh `Fernet` key is generated in RAM only at process startup; the key is encrypted in memory under a random opaque token (`secrets.token_urlsafe(32)`).
- **Immediate browser cleanup:** Streamlit clears the password input immediately upon submission and stores only `{token, provider, model_name, key_hint, expires_at}` in `st.session_state["llm_session"]`.
- **Expiration & revocation:** default **1200s (20 min)** sliding TTL refreshed only on real `/agent/chat` and `/benchmarks` calls (passive `/health` checks do not extend idle TTL), plus explicit **"Desconectar / Revogar Chave"** (`DELETE /api/v1/llm/session`).

### 3.2. CSV Upload Security & Safe 10 MB / 10k-Row Truncation
- Before writing any bytes to disk, `inspect_uploaded_csv_bytes(...)` enforces:
  - Filename hygiene, `.csv` extension, no path traversal, MIME allowlist, non-empty check.
  - Magic-byte blocklist (`MZ`, `\x7fELF`, `PK\x03\x04`, `%PDF`, PNG/JPEG/GIF, HTML, `<script`, `<?php`, shebang `#!/`) checked BEFORE any byte slicing.
  - Strict `utf-8-sig` decoding, no `\x00` null bytes, `<= 50` columns, no duplicate headers, all 12 `REQUIRED_ORDER_COLUMNS` present.
  - Cell-level checks across **all 12 columns**: `<= 128` chars/cell, `<script`/`javascript:`/HTML rejection, formula prefixes blocked in text fields, numeric parsing in numeric columns, and allowed boolean tokens in `is_late`. Extra columns (in any position) are silently dropped via `usecols` and never written to disk.
  - In cloud mode, uploads up to **10 MB** / **10,000 rows** are bounded during streaming and truncated cleanly at the last complete `\n` with an explicit API/UI `warning`.

### 3.3. Single-Container Docker Packaging & Live Render Deployment
- **Hardened slim image ([`Dockerfile`](../Dockerfile)):** based on `python:3.11-slim`, installs minimal `libgomp1` (OpenMP required by XGBoost), caches `pip install` layers before copying app code, creates a dedicated non-root system user (`groupadd --system appgroup && useradd --system --gid appgroup --create-home appuser`), uses exec-form `CMD ["python", "scripts/run_app.py"]` so PID 1 traps `SIGTERM`, and sets a dual `HEALTHCHECK` (`/api/v1/health` on `8000` + `/_stcore/health` on `$PORT`).
- **Context slimming ([`.dockerignore`](../.dockerignore)) & 512 MB profiling ([`docker-compose.yml`](../docker-compose.yml)):** excludes `.git/`, `venv/`, `tests/`, `docs/`, local CSVs, and `.joblib` artifacts; locally verified under `mem_limit: 512m` with a measured **430 MB peak RAM** during full 6-model ML training on 10,000 rows (~82 MB headroom).
- **Live Render Web Service (`https://ai-ops-copilot-0xpk.onrender.com/`):** single-container Docker Web Service on `main` (`Health Check Path: /_stcore/health`, `DEPLOY_MODE=cloud`, `STORAGE_BACKEND=memory`, `LLM_SESSION_TTL_SECONDS=1200`), keeping FastAPI private on `127.0.0.1:8000` and Streamlit public on `0.0.0.0:$PORT`.

### 3.4. Private Production Concurrency Monitoring & Observability (Phase 6.3a)
- **Sanitized JSON `stdout` logs (`observability/logging.py`):** streams `http_request` events (`timestamp`, `method`, `path` without query params, `normalized_path`, `status_code`, `duration_ms`, `in_flight`, `rss_mb`) plus automatic `runtime_summary` snapshots on `429`/`503`/`5xx` and every 25 requests — visible strictly in Render's private **Logs** tab, never logging headers, API keys, tokens, or payloads.
- **Fail-closed cloud endpoints (`observability/metrics.py` + `api/main.py`):** `/api/v1/health` omits `rss_mb` and `in_flight_requests` in `DEPLOY_MODE=cloud`, and `GET /api/v1/metrics/runtime` returns `404` in cloud by default (or requires `X-Admin-Token` checked via `secrets.compare_digest` when `ADMIN_METRICS_TOKEN` is set).
- **Local operator tooling:** the sidebar **Telemetria & Concorrência** expander renders only in `DEPLOY_MODE=local`, and [`scripts/test_concurrency.py`](../scripts/test_concurrency.py) automates parallel bursts + semaphore contention tests (with optional `--admin-token` / `ADMIN_METRICS_TOKEN`).

---

## 4. Issues Identified So Far

### 4.A. Already Resolved on This Branch

| # | Issue | Root Cause | Resolution |
|---|---|---|---|
| 1 | Raw API key exposed in browser DOM & per-request headers | Password input persisted in `st.session_state` | `clear_on_submit=True` form + `LLMSessionVault` Fernet RAM vault + opaque token (`01c45de`, `3bfc352`) |
| 2 | Uploaded CSVs could persist extra columns to disk | Writer saved raw uploaded DataFrame | API now writes strictly `df[list(REQUIRED_ORDER_COLUMNS)]` (`3abd337`) |
| 3 | Payloads inside numeric/boolean columns & giant cells | `_check_csv_injection_and_scripts` only scanned 6 text columns | Extended validation to all 12 columns + 128-char cap + duplicate-header check (`b2e9003`) |
| 4 | Copilot chat appeared silent on failure | `st.rerun()` ran on failed `/agent/chat` calls, wiping `st.error(...)` | Only append turns & rerun on success; added `st.spinner` and unvalidated dataset warning (`04d5cf3`, `3bfc352`) |
| 5 | External API JSON/role rejections | Prose around JSON or consecutive `user` roles | Added `{...}` JSON extraction and `_merge_consecutive_messages` (`04d5cf3`) |
| 6 | Valid CSVs > 5 MB / 10k rows rejected outright | Hard rejection hurt real-world demo UX | Raised cloud limit to **10 MB** with newline-safe truncation + explicit warning (`b2e9003`, `03980e2`) |
| 7 | Security sweep risks | Unconfined `joblib.load`, `n_jobs=-1`, leaked `httpx.Client`, unbounded caches/jobs, open `/docs`, UI SSRF | Fixed in `82e3bc8`, `b3d1026`, `3abd337`, `7ab0d4f` |
| 8 | Pylance `reportInvalidTypeForm` in `api/main.py` | Inline `OrderedDict[...]` type annotations on `app.state.*` attributes | Moved to typed local variables (`943123e`) |
| 9 | Gemini HTTP 404, truncated upstream errors, and static model input | `gemini-2.5-flash` deprecated Dec 1, 2026; httpx URL boilerplate cut off `error.message` | Switched default to `gemini-flash-latest`, added dict/list JSON `error.message` parser, live `/v1/models` discovery, and sidebar model dropdown — live-verified **100% (5/5)** with Gemini |
| 10 | Tabs & benchmark fired errors without validated dataset or active ML model | `Analytics` called `/overview` immediately; Benchmark `Q15` failed silently until training | Added `is_selected_validated` guards on all 4 tabs + `/health` `has_active_model` flag with warnings in ML & Benchmark |
| 11 | `get_store` race, `_experiments` growth, sync benchmark semaphore, rate limit & Render lifecycle | Missing `Lock`, unbounded `_experiments`, unsynchronized sync benchmark, missing rate limit, missing `python-dotenv` dep, missing `SIGTERM`/`maxUploadSize` in `run_app.py`, deprecated `use_container_width` | All fixed and verified in `pytest -v` (`7de24fc`, `648ef85`, `d5cc1f8`) |
| 12 | Live Render Gemini `HTTP 503` transient overload | Temporary demand spike on Gemini's public API caused `Q01` to fail once during live Render verification (4 other categories passed at `1.83 s` avg) | Added `_post_json_with_retry` (up to 2 automatic retries with `1.5s`/`3.0s` linear backoff) + clear `503`/`429` messages in `OpenAICompatibleAdapter` and `AnthropicAdapter` (**35 passed**) |

### 4.B. Optional Post-Deploy Checks & Free-Tier Trade-offs

1. **Optional live smoke test on `Claude`, `OpenAI`, and `Groq`**
   - The full DB-free cloud flow + 10k CSV truncation + Copilot + ML + Quick Benchmark (**100% / 5-5**) is live-verified on **Google Gemini** and deployed publicly on Render; live checks against `Claude`, `OpenAI`, and `Groq` with real keys remain optional (endpoints are test-covered via `httpx.MockTransport`).
2. **Known Render Free (512 MB) container trade-offs**
   - **Cold starts:** after ~15 minutes of inactivity, Render spins the container down (~40–60s wake-up on the next request).
   - **Ephemeral single-process state:** `InMemoryStore` clears datasets, trained models, and BYOK sessions on restart or sleep; BYOK credentials remain encrypted in RAM and strictly isolated per visitor via opaque `X-LLM-Session-Token`.
