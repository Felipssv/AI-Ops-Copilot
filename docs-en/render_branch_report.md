# `upload-on-render` Branch Report — Cloud Readiness, BYOK Security & Identified Issues

> **Branch:** `upload-on-render` (branched from `main` @ `75355ab`)  
> **Test Suite:** **34 passed** (`pytest -v`) and clean `py_compile`  
> **Live Cloud Validation (DB-Free + Gemini BYOK Quick Suite):** **100.0% (5/5)** | Avg Latency: **6.14 s** | P95: **12.55 s**  
> **Intentionally deferred:** `Dockerfile` and Render deployment (pending a Docker/WSL-enabled host).

---

## 1. Branch Objective

Prepare **AI Ops Copilot** — originally built for 100% local execution with PostgreSQL and Ollama — for safe public cloud hosting (e.g., Render), while keeping local execution intact:

1. Operate **without a pre-populated database** (empty-state onboarding prompting CSV upload or synthetic generation).
2. **Never use `localStorage`** and never persist user API keys to disk, databases, or logs.
3. Support **BYOK (Bring Your Own Key)** across **Google Gemini**, **Anthropic Claude**, **OpenAI**, and **Groq**, while preserving **Ollama (`localhost`)** in local mode.
4. Accept external CSV uploads with strict defenses against disguised malware, memory/disk DoS, and CSV formula injection.

---

## 2. Commit History (`main..3bfc352`)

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
| 11 | `get_store` race, `_experiments` growth, sync benchmark semaphore, rate limit & Render lifecycle | Missing `Lock`, unbounded `_experiments`, unsynchronized sync benchmark, missing rate limit, missing `python-dotenv` dep, missing `SIGTERM`/`maxUploadSize` in `run_app.py`, deprecated `use_container_width` | All fixed and verified across **34 passing tests** |

### 4.B. Remaining Items Before Render Deployment

1. **Live operational smoke test on `Claude`, `OpenAI`, and `Groq` (Medium Priority)**
   - End-to-end DB-free cloud flow + 10k CSV truncation + Copilot + ML + Quick Benchmark (**100% / 5-5**) is live-verified on **Google Gemini**; live checks on `Claude`, `OpenAI`, and `Groq` remain optional before launch.
2. **`Dockerfile` / `.dockerignore` + 512 MB Render Free RAM profiling (High Priority for Deploy)**
   - Create `Dockerfile` (Python 3.11-slim exposing `$PORT` running `python scripts/run_app.py`) and `.dockerignore` on a Docker-enabled host, and monitor peak RAM across FastAPI + Streamlit + 6 ML models on 10,000 rows.
3. **Known free-tier container trade-offs**
   - Single-process `InMemoryStore` clears datasets/models/sessions on container restart/hibernation and shares in-memory datasets per demo instance (BYOK keys remain strictly isolated per opaque session token).
