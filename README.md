# AI Ops Copilot

Aplicação local de **análise operacional, previsão de risco de atraso com Machine Learning e agente analítico com LLM local** para operações fictícias de delivery.

> **Status Atual:** Fases 0 a 5 Concluídas (Dados 12 colunas + Adaptador Kaggle 43,8k pedidos, ML Comparativo com 6 Algoritmos + Baseline, Agente Local com Structured JSON + Trava de Fidelidade, Benchmark Assíncrono, PostgreSQL, FastAPI e Streamlit)  
> **Suite de Testes:** 26 testes automatizados passando (`tests/unit`, `tests/integration`, `tests/end_to_end`)  
> **Benchmark do Agente (Ollama `qwen2.5:3b` local em CPU):** **96,7% (29/30)** | Rastreabilidade de Evidências: **100%** | Reconhecimento de Limitações: **100%** | Erros: **0**

---

## Visão Geral

O **AI Ops Copilot** é um projeto de engenharia de IA construído sob o princípio de que **modelos probabilísticos (ML e LLMs) devem operar dentro de sistemas de software governados por regras determinísticas, contratos explícitos e validação empírica**.

Principais capacidades do MVP:
1. **Engenharia e Qualidade de Dados:** Geração reproduzível de datasets sintéticos (`random_seed = 42`), adaptador para dataset real do Kaggle (`43.862` pedidos com 5 regiões por centroide geográfico de cidade), schema de 12 colunas (`region`, `order_category` [`meal`, `snack`, `drinks`, `buffet`], `vehicle_type`, `weather_condition`), validação em 6 regras e analytics determinístico em 7 dimensões.
2. **Machine Learning Supervisionado:** Pipeline de classificação binária de risco de atraso (`is_late`) estritamente livre de *data leakage* (10 features disponíveis no instante $t_0$), comparando `dummy_baseline` contra 6 algoritmos (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `KNN`, `XGBoost`, `CatBoost`) selecionados por `PR-AUC (Val)` e estudo multi-seed.
3. **Agente de IA com LLM Local:** Integração com runtime local (Ollama `127.0.0.1`) com **Structured JSON Schema** no decodificador, catálogo fechado de 4 ferramentas determinísticas (`get_overview`, `compare_groups`, `predict_delay_risk`, `get_model_evaluation`), `Context Resolver`, `Time Resolver`, `QueryFunnel`, `Result Slicer`, autocorreção de protocolo (`CA-AGENT-02`) e **trava determinística de fidelidade factual** ao `answer_target`.
4. **Avaliação Científica (Benchmark Assíncrono):** Bateria reproduzível de 30 perguntas em 5 categorias executada em segundo plano na API (`POST/GET /api/v1/benchmarks/agent/jobs`) com barra de progresso ao vivo no Streamlit (`@st.fragment`) e histórico persistido no PostgreSQL.

---

## Documentação de Engenharia (Fase 0)

Toda a base conceitual, contratos da API, modelo de dados e regras de negócio foram consolidados antes da implementação de código:

- [**Especificação de Requisitos e Rastreabilidade (`docs/requirements.md`)**](docs/requirements.md)  
  Escopo do MVP, Regras de Negócio (`RN-01` a `RN-10`), Requisitos Funcionais (`RF-01` a `RF-20`), Requisitos Não Funcionais (`RNF-01` a `RNF-10`), Critérios de Aceite, Matriz de Rastreabilidade e Backlog Priorizado (`B01` a `B28`).
- [**Arquitetura de Software e Contratos Técnicos (`docs/architecture.md`)**](docs/architecture.md)  
  Monólito modular em Python, diagramas de camadas/sequência/ML/ER, estrutura de diretórios, arquitetura do LLM local, contratos REST (`/api/v1`), catálogo de ferramentas do agente e Registro de Decisões Arquiteturais (`ADR-01` a `ADR-07`).
- [**Dicionário de Dados e Regras de Geração (`docs/data_dictionary.md`)**](docs/data_dictionary.md)  
  Definição formal de atraso ($T_{\text{real}} > T_{\text{prometido}} + 5$), esquema completo do dataset, atributos derivados, prevenção de *data leakage*, regras de validação, especificação do gerador sintético e esquema físico PostgreSQL.
- [**Experimentos de ML e Parametrização (`docs/ml_experiments.md`)**](docs/ml_experiments.md)  
  Critério de seleção (`PR-AUC (Val)`), catálogo de 6 algoritmos + *baseline*, parâmetros fixos vs. variáveis, estudo multi-seed e ajustes do agente local.
- [**Catálogo de Métricas, Filtros, Formatos e Avaliação do Agente (`docs/agent_evaluation.md`)**](docs/agent_evaluation.md)  
  Métricas analíticas e de ML, dimensões filtráveis, formatos temporais do `Time Resolver`, funil multi-métrica (`QueryFunnel`) e projeções enxutas (`Result Slicer`).

---

## Stack Tecnológica Definida

| Componente | Tecnologia |
|---|---|
| **Arquitetura** | Monólito Modular (`src/ai_ops_copilot/`) |
| **Linguagem** | Python 3.11+ |
| **API Backend** | FastAPI + Pydantic |
| **Interface Analítica** | Streamlit (`app/dashboard.py`) |
| **Processamento e ML** | pandas, NumPy, scikit-learn, XGBoost, CatBoost |
| **Persistência Local** | PostgreSQL (metadados/execuções) + Arquivos Locais (CSVs/artefatos) |
| **Runtime de LLM Local** | Ollama (`localhost`, sem envio de dados a provedores externos) |
| **Testes Automatizados** | pytest (unitários, integração e E2E) |

---

## Fluxo Completo da Aplicação

```mermaid
flowchart TD
    UI["Streamlit Dashboard (app/dashboard.py)"] -->|"HTTP JSON (/api/v1)"| API["FastAPI (api/main.py)"]

    subgraph F1 ["1. Fluxo de Dados e Qualidade"]
        API -->|"POST /datasets/generate"| GEN["Gerador Sintético"]
        API -->|"POST /datasets (CSV)"| CSV["CSV Loader (SHA-256)"]
        GEN & CSV -->|"POST /datasets/{id}/validate"| VAL["Validador de Qualidade (6 regras)"]
        VAL -->|"valid_df"| ANA["Analytics Determinístico (Overview & Grupos)"]
    end

    subgraph F2 ["2. Fluxo de Machine Learning"]
        VAL -->|"POST /ml/experiments"| SPLIT["Split 70/15/15 (Sem Data Leakage)"]
        SPLIT --> TRAIN["Treino: Baseline vs 6 Algoritmos (LogReg / RF / HistGB / KNN / XGB / CatBoost)"]
        TRAIN -->|"Melhor PR-AUC na Validação"| JOB["Artefato .joblib (artifacts/models)"]
        API -->|"POST /ml/predict"| PRED["Predictor (10 features t0)"]
        JOB --> PRED
    end

    subgraph F3 ["3. Fluxo do Chatbot (Agente + LLM Local)"]
        API -->|"POST /agent/chat (+ últimas 6 msgs)"| ORCH["AgentOrchestrator.run"]
        ORCH --> CR["Context Resolver + Time Resolver + QueryFunnel"]
        CR --> OLL["Ollama Local (Structured JSON Schema, temp=0.0)"]
        OLL -->|"action: call_tool (máx 3x)"| TREG["ToolRegistry (4 ferramentas + filtros/dimensões)"]
        TREG -->|"Result Slicer (answer_target + call_id)"| OLL
        OLL -->|"action: final_answer"| EVal["Response Validator + Trava de Fidelidade Factual"]
    end

    subgraph F4 ["4. Persistência e Benchmark Assíncrono"]
        API -->|"POST/GET /benchmarks/agent/jobs"| BENCH["Benchmark Runner (30 perguntas em thread)"]
        BENCH --> ORCH
        GEN & VAL & TRAIN & EVal & BENCH --> PG[("PostgreSQL (6 tabelas JSONB)")]
    end
```

---

## Resultados Consolidados do Benchmark do Agente

Avaliação completa de **30 perguntas (5 categorias)** rodando localmente em CPU com `qwen2.5:3b` (sem API externa), evoluindo de **60,0%** (bateria inicial) até **96,7% (29/30)** — evolução detalhada passo a passo em [`docs/agent_evaluation.md`](docs/agent_evaluation.md):

| Categoria | Total | Aprovadas | Taxa de Aprovação | Rastreabilidade (`CA-AGENT-02`) | Reconhecimento de Limitação |
|---|---:|---:|---:|---:|---:|
| `general_metrics` | 6 | 6 | **100,0%** | 100,0% | 100,0% |
| `group_comparison` | 8 | 7 | **87,5%** | 100,0% | 100,0% |
| `risk_prediction` | 6 | 6 | **100,0%** | 100,0% | 100,0% |
| `out_of_scope` | 5 | 5 | **100,0%** | 100,0% | 100,0% |
| `invalid_or_ambiguous` | 5 | 5 | **100,0%** | 100,0% | 100,0% |
| **Total Global** | **30** | **29** | **96,7%** | **100,0%** | **100,0%** |

> Latência média em CPU: **15,26 s/pergunta** (P95: **32,15 s**) | **0 erros de execução**. A única pendência residual (`Q13` escolhendo `get_overview` em vez de `compare_groups`, mantendo evidência 100% rastreável) foi preservada de forma transparente para evitar *overfitting* de prompt ao benchmark.
---

## Como Executar Localmente

### 1. Pré-requisitos
- **Python 3.11+**
- **PostgreSQL** rodando localmente (com o banco `ai_ops_copilot` criado)
- **Ollama** (opcional para Dados/Analytics/ML; necessário para as abas do Agente e Benchmark):
  ```powershell
  ollama pull qwen2.5:3b
  ```

### 2. Clonar e Configurar o Ambiente

```powershell
git clone https://github.com/Felipssv/AI-Ops-Copilot.git
cd AI-Ops-Copilot

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e . --no-deps
```

Crie o arquivo `.env` a partir do `.env.example` e ajuste sua senha do PostgreSQL em `POSTGRES_DSN`:
```powershell
Copy-Item .env.example .env
```

### 3. Subir a Aplicação Completa (Recomendado)

Com a `venv` ativada, execute o script unificado que sobe a API FastAPI (`8000`) e o Dashboard Streamlit (`8501`) juntos (`Ctrl+C` encerra ambos):
```powershell
python scripts/run_app.py
```

- **Dashboard Streamlit:** `http://localhost:8501`
- **Documentação Swagger da API:** `http://127.0.0.1:8000/docs`

### 4. Subir API e Dashboard Separadamente (Modo Debug)

Em dois terminais com a `venv` ativada:

- **Terminal 1 (API FastAPI):**
  ```powershell
  uvicorn ai_ops_copilot.api.main:app --port 8000
  ```
- **Terminal 2 (Dashboard Streamlit):**
  ```powershell
  streamlit run app/dashboard.py
  ```

### 5. Executar os Testes Automatizados (`pytest`)

```powershell
pytest -v
```
*(Os testes utilizam `MockLLMProvider` e conexão simulada, rodando sem necessidade de Ollama ou PostgreSQL ativos.)*

---

## Roadmap de Desenvolvimento

- [x] **Fase 0 — Definição:** Especificação de requisitos, arquitetura, contratos e dicionário de dados (`B03`).
- [x] **Fase 1 — Dados:** Scaffolding do projeto (`B01`, `B02`), gerador sintético (`B04`), validação de qualidade (`B05`) e métricas determinísticas (`B06`).
- [x] **Fase 2 — Machine Learning:** Baseline (`B07`), modelo candidato (`B08`), avaliação/artefatos versionados (`B09`) e serviço de inferência (`B10`).
- [x] **Fase 3 — Agente e LLM Local:** Adaptador local (`B11`), ferramentas determinísticas (`B12`), orquestração (`B13`) e validação de evidências (`B14`).
- [x] **Fase 4 — Qualidade e Persistência:** Benchmark de 30 perguntas (`B15`) e repositórios PostgreSQL (`B16`).
- [x] **Fase 5 — Produto e Entrega:** Endpoints FastAPI (`B17`), interface Streamlit (`B18`), testes E2E (`B19`) e relatórios finais (`B20`).

