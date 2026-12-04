# AI Ops Copilot

Aplicação local de **análise operacional, previsão de risco de atraso com Machine Learning e agente analítico com LLM local** para operações fictícias de delivery.

> **Status Atual:** Fases 0 a 5 Concluídas (Pipeline de Dados, ML Comparativo, Agente Local com Context/Time Resolver, PostgreSQL, API FastAPI e Dashboard Streamlit)  
> **Suite de Testes:** 20 testes automatizados passando (`tests/unit`, `tests/integration`, `tests/end_to_end`)

---

## Visão Geral

O **AI Ops Copilot** é um projeto de engenharia de IA construído sob o princípio de que **modelos probabilísticos (ML e LLMs) devem operar dentro de sistemas de software governados por regras determinísticas, contratos explícitos e validação empírica**.

Principais capacidades do MVP:
1. **Engenharia e Qualidade de Dados:** Geração reproduzível de datasets sintéticos de pedidos (`random_seed = 42`), importação de CSVs, validação estrutural/domínio e cálculo determinístico de indicadores operacionais.
2. **Machine Learning Supervisionado:** Pipeline de classificação binária de risco de atraso (`is_late`) estritamente livre de *data leakage* (utilizando apenas variáveis disponíveis no instante de criação do pedido), comparando *baseline* e modelos candidatos em partições isoladas.
3. **Agente de IA com LLM Local:** Integração com runtime local (Ollama) restrita a um catálogo fechado de 4 ferramentas determinísticas (`get_overview`, `compare_groups`, `predict_delay_risk`, `get_model_evaluation`), exigindo respostas fundamentadas em evidências (`result_reference`) e separação entre fatos, hipóteses e limitações.
4. **Avaliação Científica (Benchmark):** Bateria reproduzível de avaliação de ML e benchmark de 30 perguntas para o agente, comparando respostas contra gabaritos calculados por código.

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
        SPLIT --> TRAIN["Treino: Baseline vs LogReg / RF / HistGB"]
        TRAIN -->|"Melhor na Validação"| JOB["Artefato .joblib (artifacts/models)"]
        API -->|"POST /ml/predict"| PRED["Predictor (OrderPredictionFeatures)"]
        JOB --> PRED
    end

    subgraph F3 ["3. Fluxo do Chatbot (Agente + LLM Local)"]
        API -->|"POST /agent/chat (+ últimas 6 msgs)"| ORCH["AgentOrchestrator.run"]
        ORCH --> CR["Context Resolver (Reescreve continuações)"]
        CR --> TR["Time Resolver (Datas e horas relativas)"]
        TR --> OLL["Ollama Local (127.0.0.1:11434, temp=0.0)"]
        OLL -->|"action: call_tool (máx 3x)"| TREG["ToolRegistry (4 ferramentas + filtro temporal)"]
        TREG -->|"summary + dados exatos (call_id)"| OLL
        OLL -->|"action: final_answer"| EVal["Response Validator (Checa result_reference)"]
    end

    subgraph F4 ["4. Persistência e Benchmark"]
        API -->|"POST /benchmarks/agent"| BENCH["Benchmark Runner (30 perguntas)"]
        BENCH --> ORCH
        GEN & VAL & TRAIN & EVal & BENCH --> PG[("PostgreSQL (6 tabelas JSONB)")]
    end
```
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

