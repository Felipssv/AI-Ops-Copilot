# AI Ops Copilot

> 🇺🇸 [Read in English](docs-en/README.md)

Aplicação modular de **análise operacional, previsão de risco de atraso com Machine Learning e agente analítico (LLM Local via Ollama ou Cloud BYOK)** para operações de delivery.

> **Aplicação no Ar (Deploy em Produção — Render):** [**https://ai-ops-copilot-0xpk.onrender.com/**](https://ai-ops-copilot-0xpk.onrender.com/)  
> *(Plano Free: caso a instância esteja hibernada após ~15 min de inatividade, o primeiro acesso leva ~40–60s para despertar. As abas de **Datasets & Qualidade**, **Analytics Operacional** e **Machine Learning** funcionam imediatamente sem banco externo nem API Key; para usar o **Copiloto IA** e o **Benchmark**, conecte sua própria chave **BYOK** na barra lateral.)*

> **Branch Principal Consolidada (`main`):** Fases 0 a 6 Concluídas e em Produção (Dados 12 colunas + Adaptador Kaggle 43,8k pedidos, ML Comparativo com 6 Algoritmos + Baseline, Agente com Structured JSON + Trava de Fidelidade + Retry Automático `503`/`429`, Benchmark Assíncrono, PostgreSQL ou `InMemoryStore` FIFO, BYOK com **token opaco + Fernet em RAM + TTL deslizante** e Docker/Render).  
> **Suíte de Testes:** **41 testes automatizados passando** (`tests/unit`, `tests/integration`, `tests/end_to_end`) | **Benchmark Local (`qwen2.5:3b` CPU):** **100,0% (30/30)** (`14,82 s` média) | **Cloud Gemini BYOK (`gemini-flash-latest`):** **100,0% (5/5)** (`6,14 s` média) | **Docker 512 MB:** Pico medido em **430 MB** de RAM durante treino completo de ML.

---

## Visão Geral

O **AI Ops Copilot** é um projeto de engenharia de IA construído sob o princípio de que **modelos probabilísticos (ML e LLMs) devem operar dentro de sistemas de software governados por regras determinísticas, contratos explícitos e validação empírica**.

Principais capacidades consolidadas em produção na `main`:
1. **Engenharia, Segurança e Qualidade de Dados:**
   - Geração reproduzível de datasets sintéticos (`random_seed = 42`), schema oficial de **12 colunas** e **onboarding vazio** em nuvem (sem dados pré-carregados e sem `localStorage`), com modelo CSV para download.
   - **Upload CSV blindado (`inspect_uploaded_csv_bytes`):** barra extensões inválidas, path traversal, MIME não autorizado, bytes nulos, assinaturas binárias/scripts (`MZ`, ELF, ZIP, PDF, HTML, PHP, shebang), cabeçalhos duplicados, *column bombs* (>50 colunas), células >128 chars, HTML/XSS e *formula injection* em **todas as 12 colunas** (incluindo numéricas e `is_late`).
   - **Corte seguro automático:** arquivos CSV válidos que excedam **10 MB** ou **10.000 registros** no modo cloud (`25 MB` / `100.000` local) são cortados na fronteira da última linha completa e retornam aviso explícito na API e no Dashboard.
2. **Machine Learning Supervisionado:**
   - Pipeline de classificação binária de risco de atraso (`is_late`) estritamente livre de *data leakage* (10 features disponíveis no instante $t_0$), comparando `dummy_baseline` contra 6 algoritmos (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `KNN`, `XGBoost`, `CatBoost`) selecionados por `PR-AUC (Val)`.
   - Artefatos `.joblib` confinados em diretório seguro (`artifacts/models`) e `n_jobs=1` + semáforo em modo cloud para evitar exaustão de CPU/RAM.
3. **Agente de IA Híbrido (Ollama Local ou Cloud BYOK com Cofre Efêmero):**
   - **Modo Local:** Ollama (`127.0.0.1`) com **Structured JSON Schema** no decodificador e latência otimizada.
   - **Modo Cloud / BYOK (`Gemini`, `Claude`, `OpenAI`, `Groq`):** o usuário cola sua API Key uma única vez no formulário **"Validar e Conectar"**; a API valida a credencial em `/v1/models` (com descoberta automática dos modelos disponíveis para dropdown), sela a chave em RAM com **Fernet** (`LLMSessionVault`), limpa imediatamente o campo do navegador e devolve apenas um **token opaco aleatório (`X-LLM-Session-Token`)** com **TTL deslizante** (padrão 20 min) e botão **"Desconectar / Revogar Chave"**. Adaptadores externos contam ainda com **retry automático com backoff** para picos transitórios `503`/`429` e timeouts.
   - **Governança do Agente:** catálogo fechado de 4 ferramentas determinísticas (`get_overview`, `compare_groups`, `predict_delay_risk`, `get_model_evaluation`), `Context Resolver`, `Time Resolver`, `QueryFunnel`, `Result Slicer`, autocorreção de protocolo (`CA-AGENT-02`) e **trava determinística de fidelidade factual** ao `answer_target`.
4. **Persistência Adaptativa e Benchmark Assíncrono:**
   - Usa **PostgreSQL** quando configurado (`POSTGRES_DSN`), ou **`InMemoryStore`** thread-safe com limite FIFO (evicção automática de CSVs e `.joblib` antigos) em ambientes sem banco (como Render Free).
   - Bateria reproduzível de 30 perguntas em 5 categorias executada em segundo plano na API (`POST/GET /api/v1/benchmarks/agent/jobs`) com atualização automática no Streamlit (`@st.fragment`).

---

## Documentação de Engenharia e Relatórios

- [**Relatório Cloud, Docker & Render (`docs/render_branch_report.md`)**](docs/render_branch_report.md)  
  Histórico completo da evolução para nuvem (integrada na `main`), arquitetura BYOK com token opaco + descoberta de modelos via `/v1/models`, retry `503`/`429`, blindagem de upload/API/ML, empacotamento Docker (`430 MB` de pico) e deploy ao vivo no Render.
- [**Especificação de Requisitos e Rastreabilidade (`docs/requirements.md`)**](docs/requirements.md)  
  Escopo do MVP, Regras de Negócio (`RN-01` a `RN-10`), Requisitos Funcionais (`RF-01` a `RF-20`), Requisitos Não Funcionais (`RNF-01` a `RNF-10`), Critérios de Aceite e Backlog.
- [**Arquitetura de Software e Contratos Técnicos (`docs/architecture.md`)**](docs/architecture.md)  
  Monólito modular em Python, diagramas, estrutura de diretórios, contratos REST (`/api/v1`), catálogo de ferramentas e ADRs.
- [**Dicionário de Dados e Regras de Geração (`docs/data_dictionary.md`)**](docs/data_dictionary.md)  
  Definição formal de atraso ($T_{\text{real}} > T_{\text{prometido}} + 5$), esquema completo das 12 colunas, prevenção de *data leakage* e esquema PostgreSQL.
- [**Experimentos de ML e Parametrização (`docs/ml_experiments.md`)**](docs/ml_experiments.md)  
  Critério de seleção (`PR-AUC (Val)`), catálogo de 6 algoritmos + *baseline* e estudo multi-seed.
- [**Catálogo de Métricas, Filtros, Formatos e Avaliação do Agente (`docs/agent_evaluation.md`)**](docs/agent_evaluation.md)  
  Evolução completa do agente até 100% no benchmark, métricas analíticas/ML, `Time Resolver`, `QueryFunnel` e `Result Slicer`.

---

## Stack Tecnológica

| Componente | Tecnologia |
|---|---|
| **Arquitetura** | Monólito Modular (`src/ai_ops_copilot/`) |
| **Linguagem** | Python 3.11+ |
| **API Backend** | FastAPI + Pydantic (`/docs` desabilitado em `DEPLOY_MODE=cloud`) |
| **Interface Analítica** | Streamlit (`app/dashboard.py`, sem `localStorage`) |
| **Processamento e ML** | pandas, NumPy, scikit-learn, XGBoost, CatBoost |
| **Segurança BYOK** | `cryptography` (Fernet em RAM), tokens opacos (`secrets.token_urlsafe`), TTL deslizante |
| **Persistência** | PostgreSQL (local/produção) **ou** `InMemoryStore` com evicção FIFO (sem banco) |
| **Provedores de LLM** | Ollama (`localhost` no modo local) + Gemini, Claude, OpenAI e Groq (BYOK com retry `503`/`429`) |
| **Empacotamento & Deploy** | Docker (`python:3.11-slim`, não-root `appuser`, `libgomp1`) · Render Web Service (Free 512 MB) |
| **Observabilidade & Concorrência** | Logs JSON em `stdout` (`http_request` + `runtime_summary` privado no Render), `/api/v1/metrics/runtime` (local ou via `ADMIN_METRICS_TOKEN`), expander local e `scripts/test_concurrency.py` |
| **Testes Automatizados** | `pytest` (**41 testes**: unitários, integração, concorrência e E2E) |

---

## Fluxo Completo da Aplicação

```mermaid
flowchart TD
    UI["Streamlit Dashboard (app/dashboard.py)"] -->|"HTTP JSON (/api/v1 + X-LLM-Session-Token)"| API["FastAPI (api/main.py)"]

    subgraph F0 ["0. Sessão BYOK Efêmera (Modo Cloud / Opcional Local)"]
        UI -->|"POST /llm/session (1x API Key)"| VER["Verify /v1/models + Fernet Seal"]
        VER -->|"Token Opaco + key_hint (TTL)"| VAULT["LLMSessionVault (RAM apenas)"]
        UI -.->|"Limpa input da chave no navegador"| UI
    end

    subgraph F1 ["1. Fluxo de Dados e Qualidade"]
        API -->|"POST /datasets/generate"| GEN["Gerador Sintético"]
        API -->|"POST /datasets (CSV <= 10 MB / 10k cloud)"| CSV["CSV Security & Corte Seguro (SHA-256)"]
        GEN & CSV -->|"POST /datasets/{id}/validate"| VAL["Validador de Qualidade (6 regras)"]
        VAL -->|"valid_df"| ANA["Analytics Determinístico (Overview & Grupos)"]
    end

    subgraph F2 ["2. Fluxo de Machine Learning"]
        VAL -->|"POST /ml/experiments (semáforo + n_jobs=1 cloud)"| SPLIT["Split 70/15/15 (Sem Data Leakage)"]
        SPLIT --> TRAIN["Baseline vs 6 Algoritmos (LogReg / RF / HistGB / KNN / XGB / CatBoost)"]
        TRAIN -->|"Melhor PR-AUC Val"| JOB["Artefato .joblib Confinado (artifacts/models)"]
        API -->|"POST /ml/predict"| PRED["Predictor (10 features t0)"]
        JOB --> PRED
    end

    subgraph F3 ["3. Fluxo do Chatbot (Agente + LLM)"]
        API -->|"POST /agent/chat (+ últimas 6 msgs)"| ORCH["AgentOrchestrator.run"]
        ORCH --> CR["Context Resolver + Time Resolver + QueryFunnel"]
        VAULT -->|"Decifra chave na requisição"| LLM["Ollama Local / Gemini / Claude / OpenAI / Groq"]
        CR --> LLM
        LLM -->|"action: call_tool (máx 3x)"| TREG["ToolRegistry (4 ferramentas)"]
        TREG -->|"Result Slicer (answer_target + call_id)"| LLM
        LLM -->|"action: final_answer"| EVal["Response Validator + Trava de Fidelidade Factual"]
    end

    subgraph F4 ["4. Persistência Adaptativa e Benchmark"]
        API -->|"POST/GET /benchmarks/agent/jobs"| BENCH["Benchmark Runner (30 perguntas)"]
        BENCH --> ORCH
        GEN & VAL & TRAIN & EVal & BENCH --> STORE["PostgreSQL (se POSTGRES_DSN) OU InMemoryStore FIFO"]
    end
```

---

## Dockerização e Deploy no Render

Para hospedar a aplicação gratuitamente em um plano com **512 MB de RAM** sem depender de múltiplos serviços pagos, o projeto foi empacotado em uma arquitetura de **contêiner único** gerenciada por [`scripts/run_app.py`](scripts/run_app.py):

- **Processo Supervisor (`scripts/run_app.py`):** roda como **PID 1** (via `CMD ["python", "scripts/run_app.py"]` em forma `exec`), captura `SIGTERM`/`SIGINT` para encerramento limpo e inicia:
  1. **FastAPI privado (`127.0.0.1:8000`)** — inacessível externamente; atende apenas o dashboard local dentro do mesmo contêiner (`API` aguardada por até 45s antes de subir a UI).
  2. **Streamlit público (`0.0.0.0:$PORT`)** — única porta exposta ao roteador do Render, respeitando a variável dinâmica `PORT` (`8501` por padrão) e `--server.maxUploadSize 15`.
- **Decisões de Engenharia no [`Dockerfile`](Dockerfile), [`.dockerignore`](.dockerignore) e [`docker-compose.yml`](docker-compose.yml):**
  - Imagem base `python:3.11-slim` com instalação mínima de `libgomp1` (biblioteca OpenMP exigida pelo **XGBoost**) e limpeza de cache do `apt`.
  - **Cache de camadas:** copia `requirements.txt` e executa `pip install --no-cache-dir` **antes** de copiar `src/`, `app/` e `scripts/`, acelerando rebuilds de código.
  - **Segurança em runtime:** criação de diretório e execução com usuário não-root dedicado (`groupadd --system appgroup` + `useradd --system --gid appgroup appuser`).
  - **Healthcheck duplo (`HEALTHCHECK`):** verifica tanto `http://127.0.0.1:8000/api/v1/health` quanto `http://127.0.0.1:${PORT}/_stcore/health`.
  - **Enxugamento de contexto (`.dockerignore`):** exclui `.git/`, `venv/`, `tests/`, `docs/`, `docs-en/`, CSVs locais, `.joblib` e arquivos de cache/IDE.
  - **Orçamento de memória validado:** testado localmente com `mem_limit: 512m` no `docker-compose.yml`, atingindo **430 MB de pico de RAM** durante o treinamento completo de 6 modelos em 10.000 linhas (~82 MB de folga abaixo do teto de 512 MB do Render Free).
- **Configuração em Produção no Render (`https://ai-ops-copilot-0xpk.onrender.com/`):**
  - **Service Type:** Web Service · **Runtime:** Docker · **Branch:** `main` (auto-deploy).
  - **Health Check Path:** `/_stcore/health`.
  - **Variáveis padrão no container:** `DEPLOY_MODE=cloud`, `STORAGE_BACKEND=memory`, `LLM_SESSION_TTL_SECONDS=1200`.

---

## Como Executar Localmente

### 1. Pré-requisitos
- **Python 3.11+**
- **Modo Local Completo:** PostgreSQL rodando localmente (opcional nesta branch se usar `STORAGE_BACKEND=memory`) + Ollama (`ollama pull qwen2.5:3b`) ou uma API Key BYOK (Gemini, Claude, OpenAI, Groq).

### 2. Clonar e Configurar o Ambiente

```powershell
git clone https://github.com/Felipssv/AI-Ops-Copilot.git
cd AI-Ops-Copilot

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e . --no-deps
```

*(Opcional para PostgreSQL local)* Crie o `.env` a partir de `.env.example` e ajuste `POSTGRES_DSN`:
```powershell
Copy-Item .env.example .env
```

### 3. Executar no Modo Local Padrão

```powershell
.\venv\Scripts\python.exe scripts\run_app.py
```

- **Dashboard Streamlit:** `http://127.0.0.1:8501`
- **Swagger da API:** `http://127.0.0.1:8000/docs`

### 4. Simular o Modo Cloud / Render Localmente (Sem Banco + BYOK + Token Opaco)

Para testar exatamente como a aplicação se comportará hospedada no Render (sem banco pré-populado, com onboarding vazio, `/docs` bloqueado, limite de 10 MB / 10.000 linhas com corte automático e sessão BYOK via token opaco):

```powershell
$env:DEPLOY_MODE = "cloud"
$env:STORAGE_BACKEND = "memory"
$env:LLM_SESSION_TTL_SECONDS = "1200" # padrão: 1200s (20 min); use ex. "20" para testar expiração rápida
.\venv\Scripts\python.exe scripts\run_app.py
```

Acesse `http://localhost:8501` e confira o guia completo de testes operacionais e variáveis de ambiente em [`docs/render_branch_report.md`](docs/render_branch_report.md).

### 5. Executar via Docker (Contêiner Único com Limite 512 MB / Render)

Com Docker Desktop ativo, crie e suba o container já configurado em modo cloud (`mem_limit: 512m` no `docker-compose.yml`):

```powershell
docker compose up -d --build
docker logs -f ai-ops-copilot
```

Ou via `docker build` / `docker run` diretamente:

```powershell
docker build -t ai-ops-copilot:1.0 .
docker run -d --name ai-ops-copilot -p 8501:8501 --memory=512m ai-ops-copilot:1.0
```

### 6. Executar os Testes Automatizados (`pytest`) e Stress de Concorrência

```powershell
.\venv\Scripts\pytest.exe -v
```
*(**41 testes** rodando sem necessidade de Ollama, PostgreSQL ou chaves externas reais — incluindo concorrência de semáforos, rate limit, logs JSON, fail-closed em cloud e RSS.)*

Para testar concorrência real contra a API local ou container Docker (512 MB):
```powershell
.\venv\Scripts\python.exe scripts\test_concurrency.py --base-url http://127.0.0.1:8000/api/v1 --orders 2000
```

---

## Roadmap de Desenvolvimento

- [x] **Fase 0 a 5 (`main`):** Requisitos, Dados (12 colunas + Kaggle), ML (6 algoritmos + baseline), Agente Local (Structured JSON + trava factual -> **100% no benchmark**), PostgreSQL, FastAPI e Streamlit.
- [x] **Fase 6.1 (Cloud & Segurança BYOK -> `main`):** Modo Cloud sem banco (`InMemoryStore` FIFO), onboarding vazio, multi-provedor BYOK (`Gemini`, `Claude`, `OpenAI`, `Groq`), cofre efêmero com token opaco Fernet + TTL deslizante, descoberta automática de modelos via `/v1/models` (`gemini-flash-latest` validado ao vivo com **100% / 5-5**), extração limpa de erros JSON, blindagem completa de upload CSV (12 colunas, 10 MB + corte seguro), travas de abas/modelo ausente e hardening de container (`SIGTERM` / `--server.maxUploadSize`).
- [x] **Fase 6.2 (Docker, Render & Resiliência):** Criação de `Dockerfile` (`python:3.11-slim`, usuário non-root `appuser`, `libgomp1`, `HEALTHCHECK`), `.dockerignore`, `docker-compose.yml`, validação de pico em **430 MB** dentro do teto de **512 MB**, deploy em produção no Render ([`https://ai-ops-copilot-0xpk.onrender.com/`](https://ai-ops-copilot-0xpk.onrender.com/)) e retry automático com backoff para erros transitórios `503`/`429` em provedores BYOK.
- [x] **Fase 6.3a (Monitoramento & Concorrência):** Camada `src/ai_ops_copilot/observability/` (`logging.py` e `metrics.py`), logs estruturados JSON em `stdout` (`http_request` + `runtime_summary` automático em `429`/`503`/`5xx` e a cada 25 requisições para o painel privado do Render), `GET /api/v1/metrics/runtime` fechado por padrão em cloud (`404`, ou `X-Admin-Token` via `ADMIN_METRICS_TOKEN` com `secrets.compare_digest`), expander **Telemetria & Concorrência** restrito ao modo local, `scripts/test_concurrency.py` e **41 testes aprovados**.
- [ ] **Fase 6.3b (Opcional futuro):** Testes operacionais ao vivo com chaves reais de `Claude`, `OpenAI` e `Groq` (atualmente apenas **Gemini** foi validado ao vivo; os demais provedores seguem cobertos por `MockTransport`).
