# AI Ops Copilot — Arquitetura de Software e Contratos Técnicos

> **Status:** Arquitetura Consolidada e em Produção (Fases 0–6 — `main` @ Render)  
> **Versão:** 1.2.0 (`main` — [Live no Render](https://ai-ops-copilot-0xpk.onrender.com/))  
> **Estilo Arquitetural:** Monólito Modular em Python (Contêiner Único Docker em Produção)  
> **Stack Principal:** Python · FastAPI · Streamlit · Pydantic · pandas · scikit-learn · XGBoost · CatBoost · PostgreSQL / `InMemoryStore` · Ollama / BYOK (`Fernet` + Retry `503`/`429`) · Docker · Render · pytest

---

## 1. Visão Geral e Princípios Arquiteturais

O **AI Ops Copilot** adota uma arquitetura de **Monólito Modular em Python**, exposta por uma API REST (**FastAPI**) e consumida por uma interface analítica (**Streamlit**).

### 1.1. Princípios Norteadores
1. **IA como Componente Controlado:** O LLM (Ollama local ou provedor BYOK escolhido pelo usuário) atua exclusivamente como interpretador de intenção, seletor de ferramentas permitidas e sintetizador de respostas fundamentadas. Cálculos, agregações e predições são executados deterministicamente pelo backend.
2. **Fronteiras Explícitas e Desacopladas:** Um único repositório e processo de backend, porém internamente particionado em camadas com contratos tipados via **Pydantic**, evitando acoplamento entre interface visual, regras de negócio, modelos de ML e provedor de LLM.
3. **Treinamento Separado da Inferência:** O treinamento de modelos (`ml.training`) produz artefatos versionados (`ModelArtifact`) confinados em `artifacts/models/`, com semáforo de concorrência e `n_jobs=1` em modo cloud. A inferência (`ml.inference`) carrega artefatos do cache/disco apenas para predições rápidas.
4. **Local-First por Padrão com Modo Cloud BYOK Isolado:** No modo padrão (`DEPLOY_MODE=local`), toda a pilha (API, PostgreSQL e Ollama) executa em `localhost`. No modo nuvem (`DEPLOY_MODE=cloud`, em produção no Render), a persistência funciona opcionalmente sem banco via `InMemoryStore` FIFO, sem dados pré-carregados, sem `localStorage` e com chaves BYOK (`Gemini`, `Claude`, `OpenAI`, `Groq`) seladas em RAM por `LLMSessionVault` (`Fernet` + token opaco + TTL deslizante).
5. **Reprodutibilidade Científica:** Sementes aleatórias (`random_seed`), hashes SHA-256 de datasets, configurações de treino e versões de modelos são registrados para permitir auditoria e repetição exata de experimentos.

---

## 2. Diagramas de Arquitetura

### 2.1. Visão em Camadas e Fluxo de Dependências

```mermaid
flowchart TD
    subgraph UI["Camada de Apresentação (app/)"]
        ST["Streamlit Dashboard<br/>Upload · Qualidade · Métricas · Previsões · Chat · Benchmark"]
    end

    subgraph API["Camada de Interface HTTP (src/ai_ops_copilot/api/)"]
        FA["FastAPI (/api/v1)<br/>Rotas · Validação Pydantic · Error Handlers · Dependencies"]
    end

    subgraph APP["Camada de Aplicação / Casos de Uso (src/ai_ops_copilot/application/)"]
        UC_DS["Datasets Use Cases"]
        UC_AN["Analytics Use Cases"]
        UC_ML["Training & Prediction Use Cases"]
        UC_AG["Agent & Evaluation Use Cases"]
    end

    subgraph CORE["Módulos de Domínio e Capacidades Técnicas"]
        DOM["domain/<br/>Entidades, Contratos e Regras"]
        DATA["data/<br/>Generator · Ingestion · Validation · Analytics"]
        ML["ml/<br/>Preprocessing · Training · Evaluation · Inference · Artifacts"]
        AGENT["agent/<br/>Orchestration · Tools · Prompts · Validation · Runtime"]
        EVAL["evaluation/<br/>Benchmark Datasets · Runners · Reports"]
        OBS["observability/<br/>Structured Logging · Latency Metrics"]
    end

    subgraph INFRA["Camada de Persistência, Cofre BYOK e Runtime de LLM"]
        PG[("PostgreSQL (se POSTGRES_DSN)<br/>ou InMemoryStore FIFO (Cloud)")]
        FS[("Sistema de Arquivos Local<br/>data/samples · data/generated · artifacts/models")]
        VAULT["LLMSessionVault<br/>(Fernet em RAM + Token Opaco + TTL)"]
        OLLAMA[["Runtime LLM<br/>Ollama Local OU BYOK (Gemini/Claude/OpenAI/Groq)"]]
    end

    ST -->|"HTTP REST / JSON + X-LLM-Session-Token"| FA
    FA --> UC_DS & UC_AN & UC_ML & UC_AG
    UC_DS --> DOM & DATA
    UC_AN --> DOM & DATA
    UC_ML --> DOM & ML
    UC_AG --> DOM & AGENT & EVAL
    DATA & ML & AGENT & EVAL --> OBS
    UC_DS & UC_AN & UC_ML & UC_AG --> PG & FS
    FA --> VAULT
    AGENT -->|"OllamaAdapter / BYOK Adapters"| OLLAMA
```

### 2.2. Fluxo de Execução de uma Pergunta ao Agente

```mermaid
sequenceDiagram
    autonumber
    actor User as Analista (Streamlit)
    participant API as FastAPI (/api/v1/agent/chat)
    participant Orch as AgentOrchestrator
    participant LLM as LocalLLMProvider (Ollama)
    participant Val as Tool & Output Validator
    participant Tool as Deterministic Tool (Data/ML)
    participant DB as PostgreSQL Repository

    User->>API: POST /api/v1/agent/chat {dataset_id, question}
    API->>Orch: execute_question(dataset_id, question)
    Orch->>DB: Verifica dataset ativo e cria AgentRun (RUNNING)
    Orch->>LLM: Envia prompt + schemas das 4 ferramentas permitidas
    LLM-->>Orch: Solicita chamada de ferramenta (ex.: compare_groups)
    Orch->>Val: Valida nome da ferramenta (allowlist) e argumentos (Pydantic)
    alt Argumentos válidos e limite de chamadas <= 3
        Val->>Tool: Executa cálculo determinístico no backend
        Tool-->>Orch: Retorna resultado estruturado + gera result_reference
        Orch->>DB: Persiste ToolCall com argumentos, resultado e duration_ms
        Orch->>LLM: Devolve resultado estruturado da ferramenta
        LLM-->>Orch: Gera resposta final estruturada (JSON)
        Orch->>Val: Valida schema de saída e vínculo com result_reference
        Val-->>Orch: Resposta validada
        Orch->>DB: Atualiza AgentRun (COMPLETED)
        Orch-->>API: AgentChatResponse (answer, evidence, recommendations, limitations)
        API-->>User: HTTP 200 OK
    else Argumentos inválidos ou falha de validação
        Val-->>Orch: Erro estruturado (TOOL_EXECUTION_FAILED / INVALID_AGENT_RESPONSE)
        Orch->>DB: Atualiza AgentRun (FAILED)
        Orch-->>API: Erro controlado
        API-->>User: HTTP 422 / 503 com payload padronizado
    end
```

### 2.3. Pipeline de Treinamento vs. Inferência de Machine Learning

```mermaid
flowchart LR
    subgraph TRAIN["Fluxo Offline / Experimental de Treinamento"]
        D1["Dataset Validado"] --> D2["Split Estratificado/Temporal<br/>Treino / Validação / Teste"]
        D2 --> D3["Fit do Pré-processamento<br/>APENAS no Treino"]
        D3 --> D4["Treino: Baseline +<br/>Modelos Candidatos"]
        D4 --> D5["Avaliação no Conjunto<br/>Reservado de Teste"]
        D5 --> D6["Serialização de ModelArtifact<br/>+ Registro de ExperimentRun"]
    end

    subgraph INFER["Fluxo Online de Inferência (/api/v1/ml/predict)"]
        I1["Features do Pedido<br/>(no instante created_at)"] --> I2["Validação contra<br/>feature_schema"]
        I2 --> I3["Pipeline Carregado<br/>(Transform + Predict)"]
        I3 --> I4["Predição: is_late,<br/>risk_probability, risk_level"]
    end

    D6 -.->|"Artefato Imutável Versionado"| I3
```

### 2.4. Topologia de Container Docker e Deploy no Render (Contêiner Único)

Para viabilizar hospedagem pública no **Render Free (512 MB RAM)** sem custos de múltiplos serviços nem exposição direta do backend, [`Dockerfile`](../Dockerfile), [`.dockerignore`](../.dockerignore), [`docker-compose.yml`](../docker-compose.yml) e [`scripts/run_app.py`](../scripts/run_app.py) estruturam um único contêiner seguro (`python:3.11-slim`, usuário não-root `appuser:appgroup`, pico medido em **430 MB** de RAM durante treino completo de ML):

```mermaid
flowchart TD
    EXT["Navegador / Roteador HTTPS Render"] -->|"Porta dinâmica PORT -> /_stcore/health e UI"| PUB["Streamlit Public UI (0.0.0.0:PORT)"]
    subgraph CONT["Contêiner Docker Único (python:3.11-slim · user appuser · 512 MB cap)"]
        SUP["scripts/run_app.py (PID 1 · SIGTERM trap)"] -->|"Sobe e monitora (45s startup wait)"| API["FastAPI Privado (127.0.0.1:8000 /api/v1)"]
        SUP -->|"Inicia após API healthy (--server.maxUploadSize 15)"| PUB
        PUB -->|"HTTP loopback + X-LLM-Session-Token"| API
        API -->|"RAM cifrada (Fernet)"| VAULT["LLMSessionVault (TTL deslizante)"]
        API -->|"Evicção FIFO"| MEM["InMemoryStore + Disco Confinado (artifacts/models)"]
        HC["Docker HEALTHCHECK (30s)"] -->|"Probes locais"| API & PUB
    end
    API -->|"HTTPS BYOK + Retry 503/429"| EXTLLM["Gemini / Claude / OpenAI / Groq"]
```

---

## 3. Estrutura do Repositório e Camadas

### 3.1. Árvore de Diretórios Definitiva

```text
ai-ops-copilot/
│
├── app/
│   └── dashboard.py
│
├── src/
│   └── ai_ops_copilot/
│       ├── api/
│       │   ├── routes/
│       │   ├── dependencies.py
│       │   └── error_handlers.py
│       │
│       ├── application/
│       │   ├── datasets/
│       │   ├── analytics/
│       │   ├── training/
│       │   ├── prediction/
│       │   └── agent/
│       │
│       ├── domain/
│       │   ├── datasets/
│       │   ├── orders/
│       │   ├── models/
│       │   └── agent/
│       │
│       ├── data/
│       │   ├── generator/
│       │   ├── ingestion/
│       │   ├── validation/
│       │   └── analytics/
│       │
│       ├── ml/
│       │   ├── preprocessing/
│       │   ├── training/
│       │   ├── evaluation/
│       │   ├── inference/
│       │   └── artifacts/
│       │
│       ├── agent/
│       │   ├── runtime/
│       │   ├── prompts/
│       │   ├── tools/
│       │   ├── orchestration/
│       │   └── validation/
│       │
│       ├── evaluation/
│       │   ├── datasets/
│       │   ├── benchmarks/
│       │   └── reports/
│       │
│       ├── persistence/
│       │   ├── database/
│       │   ├── repositories/
│       │   └── files/
│       │
│       └── observability/
│           ├── logging.py
│           └── metrics.py
│
├── data/
│   ├── generated/
│   └── samples/
│
├── artifacts/
│   ├── models/
│   └── reports/
│
├── experiments/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── end_to_end/
│
├── docs/
│   ├── requirements.md
│   ├── architecture.md
│   ├── data_dictionary.md
│   ├── ml_experiments.md
│   ├── agent_evaluation.md
│   └── render_branch_report.md
│
├── docs-en/
├── scripts/
│   ├── run_app.py
│   └── test_concurrency.py
├── Dockerfile
├── .dockerignore
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

### 3.2. Responsabilidades e Limites de Cada Camada

| Camada / Módulo | Responsabilidade Principal | O Que NÃO Deve Fazer |
|---|---|---|
| `domain` | Definir entidades centrais, enums de estado, regras de atraso e contratos de valor. | Importar frameworks web (`fastapi`, `streamlit`), clientes HTTP ou bibliotecas de banco. |
| `application` | Orquestrar casos de uso combinando domínio, serviços técnicos e repositórios. | Conter detalhes de formatação visual ou lógica SQL bruta. |
| `data` | Gerar dados sintéticos, ingerir CSVs, validar qualidade e calcular agregações em `pandas`/`numpy`. | Gerar texto em linguagem natural ou chamar o LLM. |
| `ml` | Pré-processar atributos permitidos, treinar baseline/candidatos, avaliar métricas e executar inferência. | Acessar diretamente rotas HTTP ou retreinar modelos durante chamadas de predição. |
| `agent` | Gerenciar o adaptador do LLM local, expor ferramentas permitidas, orquestrar chamadas e validar evidências. | Calcular métricas por conta própria ou executar código/SQL arbitrário. |
| `evaluation` | Executar benchmarks reproduzíveis de ML e do agente (30 perguntas) e consolidar relatórios. | Alterar gabaritos de referência para favorecer o modelo avaliado. |
| `persistence` | Gerenciar conexão PostgreSQL, repositórios transacionais e leitura/escrita controlada em disco. | Conter regras de negócio de classificação ou validação estatística. |
| `api` | Expor contratos HTTP REST (`/api/v1`), validar payloads e mapear exceções de domínio para códigos HTTP. | Concentrar regras de negócio ou cálculos nos *controllers* das rotas. |
| `observability` | Prover logs estruturados e medição padronizada de tempo de execução (`duration_ms`). | Registrar dados sensíveis, segredos ou dumps integrais desnecessários. |
| `app` | Apresentar fluxos interativos em Streamlit consumindo a API. | Acessar o banco PostgreSQL diretamente ou reimplementar cálculos do backend. |

---

## 4. Arquitetura do LLM (Local & BYOK) e do Agente

### 4.1. Desacoplamento de Runtime e Cofre Efêmero BYOK

```mermaid
flowchart TD
    A["AgentOrchestrator<br/>(Coordena pergunta, contexto e loop de ferramentas)"] --> B["LLMProvider (Protocol)<br/>(Contrato independente do runtime)"]
    B --> C["OllamaAdapter<br/>(Modo Local: http://127.0.0.1:11434 + Structured JSON)"]
    B --> F["OpenAICompatibleAdapter & AnthropicAdapter<br/>(Modo Cloud/BYOK: Gemini, OpenAI, Groq, Claude)"]
    B --> D["MockLLMProvider<br/>(Fakes determinísticos para testes automatizados)"]
    V["LLMSessionVault (Fernet RAM + TTL)"] -.->|"Decifra chave apenas por requisição"| F
```

- **Modo Local (`DEPLOY_MODE=local`):** usa `OllamaAdapter` apontando estritamente para `localhost`/`127.0.0.1` com **Structured JSON Schema** no decodificador (`qwen2.5:3b` ou similar).
- **Modo Cloud / BYOK (`DEPLOY_MODE=cloud`):** bloqueia `ollama` no servidor e exige um provedor externo autorizado (`gemini`, `claude`, `openai`, `groq`). Em `POST /api/v1/llm/session` (protegido por *rate limit* de 15 req/min/IP em nuvem), a chave é validada contra `/v1/models` — retornando também `available_models` para seleção dinâmica na UI —, cifrada com `Fernet` em RAM e associada a um token opaco (`X-LLM-Session-Token`) com TTL deslizante (padrão `1200s`), permitindo limpar o input do navegador imediatamente. As chamadas aos provedores externos contam com `_post_json_with_retry` (até 2 retentativas com backoff linear `1.5s` / `3.0s`) para absorver picos transitórios `429`/`500`/`502`/`503`/`504` e timeouts de rede.

### 4.2. Catálogo Fechado de Ferramentas do Agente

O agente só pode solicitar a execução das quatro ferramentas registradas abaixo:

| Nome Lógico | Argumentos de Entrada (Validados via Pydantic) | Saída Determinística |
|---|---|---|
| `get_overview` | `start_date`, `end_date`, `start_hour`, `end_hour`, `filters` (todos opcionais) | Volume total de pedidos, registros válidos, taxa global de atraso (`late_rate`), ticket médio e tempos médios estimados e reais de preparo/entrega/ciclo total. |
| `compare_groups` | `group_by` (`region`, `order_category`, `vehicle_type`, `weather_condition`, `hour_of_day`, `day_of_week`, `is_weekend`), `metric` ou `metrics` (`late_rate`, `order_count`, `avg_delivery_minutes`, `avg_prep_minutes`, `avg_total_minutes`, `avg_order_value`, `avg_delay_minutes`), filtros/período opcionais | Lista ordenada de grupos contendo chave do grupo (`group`), valor (`value`) e tamanho da amostra (`sample_count`), além de `summary` (`highest`, `lowest`). |
| `predict_delay_risk` | `model_id: Optional[str]`, `features: OrderPredictionFeatures` (`hour_of_day`, `day_of_week`, `region`, `order_category`, `vehicle_type`, `weather_condition`, `order_value`, `estimated_prep_minutes`, `estimated_delivery_minutes`) | `is_late` (`bool`), `risk_probability` (`float`), `risk_level` (`low`, `medium`, `high`), `model_id` e `model_version` (`str`). |
| `get_model_evaluation` | `model_id: Optional[str]`, `experiment_id: Optional[str]` | Métricas de avaliação no conjunto de teste (Precision, Recall, F1-score, PR-AUC, ROC-AUC, matriz de confusão) e ranking frente à *baseline*. |

### 4.3. Controles de Segurança e Confiabilidade do Agente
- **Allowlist Estrita:** Qualquer tentativa do LLM de invocar ferramenta fora das 4 registradas é bloqueada pelo validador.
- **Limite de Iterações:** Máximo de **3 chamadas de ferramentas** por pergunta do usuário para evitar loops infinitos.
- **Prevenção de *Prompt Injection*:** Conteúdos textuais e retornos de ferramentas são encapsulados como blocos de dados, nunca interpretados como instruções de sistema capazes de alterar permissões.
- **Estrutura Epistemológica da Resposta:**
  - **Fato:** Valor retornado pela ferramenta e vinculado via `result_reference`.
  - **Interpretação:** Leitura direta da comparação entre grupos ou métricas.
  - **Hipótese:** Possível explicação operacional marcada explicitamente com `type: "hypothesis"`.
  - **Recomendação:** Próximo passo investigativo sugerido ao analista.
  - **Limitação:** Avisos obrigatórios (ex.: dados sintéticos, tamanho amostral reduzido ou variáveis não observadas).

---

## 5. Contratos da API REST (`/api/v1`)

Todas as rotas utilizam prefixo `/api/v1`, comunicação JSON e validação automática via Pydantic.

### 5.1. Datasets e Qualidade (`/datasets`)

| Método | Endpoint | Responsabilidade |
|---|---|---|
| `POST` | `/api/v1/datasets` | Importar CSV com blindagem pré-disco (12 colunas) e corte seguro automático (10 MB / 10k em cloud) |
| `POST` | `/api/v1/datasets/generate` | Gerar novo dataset sintético reproduzível |
| `GET` | `/api/v1/datasets` | Listar datasets registrados |
| `GET` | `/api/v1/datasets/{dataset_id}` | Consultar metadados de um dataset |
| `POST` | `/api/v1/datasets/{dataset_id}/validate` | Executar validação estrutural e de domínio |
| `GET` | `/api/v1/datasets/{dataset_id}/quality` | Obter relatório detalhado de qualidade |

**Exemplo — `POST /api/v1/datasets/generate`:**
```json
// Request
{
  "number_of_orders": 10000,
  "random_seed": 42,
  "late_tolerance_minutes": 5
}

// Response (201 Created)
{
  "dataset_id": "ds_001",
  "status": "created",
  "records": 10000,
  "random_seed": 42,
  "late_tolerance_minutes": 5
}
```

**Exemplo — `GET /api/v1/datasets/{dataset_id}/quality`:**
```json
{
  "dataset_id": "ds_001",
  "total_records": 10000,
  "valid_records": 9980,
  "invalid_records": 20,
  "warnings": [
    {
      "field": "order_value",
      "issue": "missing_values",
      "count": 12
    }
  ],
  "status": "completed"
}
```

### 5.2. Análise Operacional (`/analytics`)

| Método | Endpoint | Responsabilidade |
|---|---|---|
| `GET` | `/api/v1/analytics/overview` | Indicadores operacionais globais do dataset |
| `GET` | `/api/v1/analytics/late-rate` | Estatísticas detalhadas de taxa de atraso |
| `GET` | `/api/v1/analytics/groups` | Comparação de métricas agrupadas por dimensão |

**Exemplo — `GET /api/v1/analytics/groups?dataset_id=ds_001&group_by=hour_of_day&metric=late_rate`:**
```json
{
  "dataset_id": "ds_001",
  "group_by": "hour_of_day",
  "metric": "late_rate",
  "results": [
    {
      "group": "12",
      "value": 0.23,
      "sample_count": 850
    }
  ]
}
```

### 5.3. Machine Learning (`/ml`)

| Método | Endpoint | Responsabilidade |
|---|---|---|
| `POST` | `/api/v1/ml/experiments` | Iniciar experimento de treino e avaliação (baseline + candidato) |
| `GET` | `/api/v1/ml/experiments/{experiment_id}` | Consultar status e metadados do experimento |
| `GET` | `/api/v1/ml/experiments/{experiment_id}/metrics` | Consultar métricas comparativas detalhadas |
| `GET` | `/api/v1/ml/models` | Listar artefatos de modelos disponíveis para inferência |
| `POST` | `/api/v1/ml/predict` | Estimar risco de atraso para um pedido |

**Exemplo — `POST /api/v1/ml/predict`:**
```json
// Request
{
  "model_id": "delay_classifier_v1",
  "features": {
    "hour_of_day": 19,
    "day_of_week": 5,
    "region": "north",
    "order_category": "meal",
    "vehicle_type": "motorcycle",
    "weather_condition": "sunny",
    "order_value": 65.90,
    "estimated_prep_minutes": 25,
    "estimated_delivery_minutes": 35
  }
}

// Response (200 OK)
{
  "model_id": "delay_classifier_v1",
  "prediction": {
    "is_late": true,
    "risk_probability": 0.78,
    "risk_level": "high"
  },
  "model_version": "1.0.0"
}
```

### 5.4. Sessão BYOK (`/llm/session`), Agente (`/agent`) e Health (`/health`)

| Método | Endpoint | Responsabilidade |
|---|---|---|
| `GET` | `/api/v1/health` | Status da API, `deploy_mode`, `storage_backend`, `has_active_model` e limites de upload (inclui `rss_mb` e `in_flight_requests` apenas em `DEPLOY_MODE=local`) |
| `GET` | `/api/v1/metrics/runtime` | Telemetria de runtime (em cloud: `404` por padrão ou protegido por `X-Admin-Token` se `ADMIN_METRICS_TOKEN` estiver configurado) |
| `POST` | `/api/v1/llm/session` | Validar API Key BYOK via `/v1/models` (+ lista de modelos), rate limit 15/min e token opaco (`LLMSessionVault`) |
| `GET` | `/api/v1/llm/session` | Consultar status e tempo restante da sessão via `X-LLM-Session-Token` |
| `DELETE` | `/api/v1/llm/session` | Revogar e apagar imediatamente a sessão da RAM |
| `POST` | `/api/v1/agent/chat` | Enviar pergunta em linguagem natural ao agente (máx. 2000 chars, janela de histórico limitada) |
| `GET` | `/api/v1/agent/runs` | Listar histórico de execuções do agente e trilha de ferramentas |
| `GET` | `/api/v1/agent/health` | Verificar conectividade do runtime ativo (Ollama local ou sessão/cabeçalho BYOK) |

**Exemplo — `POST /api/v1/agent/chat`:**
```json
// Request
{
  "dataset_id": "ds_001",
  "question": "Qual horário apresenta a maior taxa de atraso?"
}

// Response (200 OK)
{
  "run_id": "run_001",
  "status": "completed",
  "answer": "A faixa horária com maior taxa de atraso foi...",
  "evidence": [
    {
      "tool": "compare_groups",
      "metric": "late_rate",
      "group": "hour_of_day",
      "result_reference": "evidence_001"
    }
  ],
  "recommendations": [
    {
      "text": "Investigar a capacidade operacional e o tempo estimado nessa faixa horária.",
      "type": "hypothesis"
    }
  ],
  "limitations": [
    "Os dados utilizados são sintéticos."
  ],
  "model": {
    "provider": "local",
    "name": "configured-model"
  }
}
```

### 5.5. Avaliação e Benchmark (`/benchmarks`)

| Método | Endpoint | Responsabilidade |
|---|---|---|
| `POST` | `/api/v1/benchmarks/agent` | Executar benchmark das 30 perguntas de forma síncrona |
| `POST` | `/api/v1/benchmarks/agent/jobs` | Iniciar job assíncrono de benchmark em thread (`202 Accepted`, limitado por semáforo) |
| `GET` | `/api/v1/benchmarks/agent/jobs/{job_id}` | Consultar progresso ao vivo e relatório final do job |

### 5.6. Contrato Padronizado de Erros

Qualquer falha de validação, regra de negócio ou infraestrutura retorna um envelope JSON uniforme, sem expor *stack traces*, caminhos absolutos do sistema operacional ou segredos:

```json
{
  "error": {
    "code": "DATASET_NOT_VALIDATED",
    "message": "O dataset precisa ser validado antes desta operação.",
    "details": {
      "dataset_id": "ds_001"
    }
  }
}
```

**Catálogo Inicial de Códigos de Erro:**

| Código de Erro | HTTP Status | Cenário de Ocorrência |
|---|---:|---|
| `INVALID_FILE_FORMAT` | `400` / `422` | Arquivo enviado não é um CSV UTF-8 válido, falhou na inspeção de segurança pré-disco ou possui cabeçalho inválido. |
| `DATASET_NOT_FOUND` | `404` | O `dataset_id` informado não existe no repositório. |
| `DATASET_NOT_VALIDATED` | `400` | Tentativa de analisar, treinar ou consultar agente sobre dataset ainda não validado. |
| `INVALID_FEATURES` | `400` / `422` | Atributos inválidos, categorias desconhecidas na inferência ou limite de geração sintética excedido em cloud. |
| `MODEL_NOT_AVAILABLE` | `400` / `404` | Nenhum modelo treinado disponível ou `model_id` inválido. |
| `TOO_MANY_REQUESTS` | `429` | Já existe um treinamento de ML ou benchmark em execução concorrente. |
| `LLM_UNAVAILABLE` | `503` | Ollama local desligado, API Key BYOK ausente/inválida, sessão expirada/revogada ou erro no provedor externo. |
| `INTERNAL_SERVER_ERROR` | `500` | Erro interno inesperado tratado pelo handler global sem vazar stack trace nem segredos. |

---

## 6. Modelo de Persistência Adaptativo (`PostgresStore` / `InMemoryStore`)

A persistência combina **Arquivos Locais controlados** (`data/samples/`, `data/generated/`, `artifacts/models/`) com seleção automática de repositório:
- **`PostgresStore` (modo local padrão):** armazena metadados, experimentos, execuções e benchmarks em 6 tabelas no PostgreSQL sempre que `POSTGRES_DSN` estiver configurado e disponível (`STORAGE_BACKEND=auto` ou `postgres`).
- **`InMemoryStore` FIFO (modo cloud / sem banco):** ativado automaticamente em `DEPLOY_MODE=cloud` sem `POSTGRES_DSN` (ou `STORAGE_BACKEND=memory`), mantendo limites rígidos em memória (ex.: 5 datasets e 3 modelos em cloud) com evicção FIFO que remove também CSVs e `.joblib` antigos do disco.

### 6.1. Diagrama Entidade-Relacionamento (PostgreSQL)

```mermaid
erDiagram
    DATASET ||--o{ EXPERIMENT_RUN : used_in
    EXPERIMENT_RUN ||--o{ MODEL_ARTIFACT : produces
    DATASET ||--o{ AGENT_RUN : analyzed_in
    AGENT_RUN ||--o{ TOOL_CALL : executes
    DATASET ||--o{ EVALUATION_RUN : evaluated_in
    MODEL_ARTIFACT ||--o{ EVALUATION_RUN : evaluated_by

    DATASET {
        string id PK
        string name
        string source_type
        string file_path
        string file_hash
        int record_count
        string validation_status
        datetime created_at
    }

    EXPERIMENT_RUN {
        string id PK
        string dataset_id FK
        string experiment_type
        string model_type
        json config_json
        json metrics_json
        int random_seed
        string status
        datetime created_at
    }

    MODEL_ARTIFACT {
        string id PK
        string experiment_id FK
        string name
        string version
        string artifact_path
        json feature_schema
        string status
        datetime created_at
    }

    AGENT_RUN {
        string id PK
        string dataset_id FK
        string question
        json answer_json
        string model_name
        string status
        int duration_ms
        datetime created_at
    }

    TOOL_CALL {
        string id PK
        string agent_run_id FK
        string tool_name
        json arguments_json
        json result_json
        string status
        int duration_ms
    }

    EVALUATION_RUN {
        string id PK
        string evaluation_type
        string dataset_id FK
        string model_reference FK
        json config_json
        json results_json
        string status
        datetime created_at
    }
```

### 6.2. Regras Invariantes de Persistência
1. Todo `Dataset` possui identificador único e hash SHA-256 (`file_hash`) calculado sobre o arquivo bruto.
2. Todo `ExperimentRun` referencia obrigatoriamente o `dataset_id`, a semente (`random_seed`) e o dicionário completo de parâmetros (`config_json`).
3. Nenhum `ModelArtifact` pode ser registrado sem vínculo válido ao `ExperimentRun` que o produziu.
4. Todo `ModelArtifact` ativo para inferência armazena seu `feature_schema` explícito para validação pré-predição.
5. Todo `AgentRun` registra o nome/identificador do modelo local utilizado e todas as `ToolCall`s acionadas na sessão.
6. Todo `EvaluationRun` preserva de forma imutável a configuração e o resultado detalhado por categoria.
7. Artefatos em disco (`artifacts/models/`, `artifacts/reports/`) utilizam nomes versionados/únicos e jamais sobrescrevem execuções anteriores.

---

## 7. Registro de Decisões Arquiteturais (ADRs)

| ID | Decisão | Escolha Adotada | Justificativa Técnica |
|---|---|---|---|
| **ADR-01** | Estilo Arquitetural | Monólito Modular em Python | Elimina a sobrecarga operacional de múltiplos serviços distribuídos, mantendo separação rigorosa de pacotes e contratos internos claros. |
| **ADR-02** | Framework de API e Validação | FastAPI + Pydantic | Geração automática de documentação OpenAPI, validação declarativa forte de entradas/saídas e excelente suporte a testes de contrato. |
| **ADR-03** | Interface de Usuário | Streamlit | Permite construir rapidamente uma interface analítica funcional para demonstração ponta a ponta, mantendo o foco de engenharia no backend, ML e agente. |
| **ADR-04** | Banco de Dados de Metadados | PostgreSQL | Banco relacional robusto, com suporte nativo a `JSONB`, integridade transacional ACID e excelente aderência a ambientes locais e de produção via `psycopg`. |
| **ADR-05** | Processamento e ML | pandas, NumPy e scikit-learn | Ferramentas padrão da indústria para dados tabulares e pipelines supervisionados reproduzíveis (`Pipeline`, `ColumnTransformer`), sem complexidade desnecessária de *deep learning*. |
| **ADR-06** | Runtime de LLM | Adaptador Local (Ollama) + BYOK Multi-Provedor | Mantém execução gratuita e privada por padrão via Ollama local e adiciona suporte opcional BYOK (Gemini, Claude, OpenAI, Groq) no modo nuvem sob o mesmo contrato `LLMProvider`. |
| **ADR-07** | Estratégia de Avaliação do Agente | Benchmark Determinístico Próprio (30 perguntas) | Em vez de usar um LLM para julgar outro LLM sem controle, compara-se a resposta do agente diretamente contra gabaritos calculados pelas funções determinísticas do sistema. |
| **ADR-08** | Segurança BYOK sem `localStorage` | Cofre Efêmero em RAM (`LLMSessionVault` + Fernet + Token Opaco) | Valida a API Key uma única vez via `/v1/models`, cifra a chave em memória com chave `Fernet` efêmera do processo, limpa o campo do navegador (`clear_on_submit=True`) e usa token opaco temporário com TTL deslizante. |
| **ADR-09** | Persistência Sem Banco e Upload Seguro em Cloud | `InMemoryStore` FIFO + `inspect_uploaded_csv_bytes` | Permite subir a aplicação em containers sem banco pré-populado, blindando uploads nas 12 colunas oficiais e aplicando corte seguro automático (10 MB / 10.000 linhas) para evitar *OOM* em hosts gratuitos. |
| **ADR-10** | Empacotamento em Contêiner Único para Render Free | `python:3.11-slim` + `libgomp1` + não-root `appuser` + `run_app.py` (PID 1) | Evita custos de múltiplos serviços mantendo FastAPI privado em `127.0.0.1:8000`, Streamlit público em `0.0.0.0:$PORT`, cache de camadas no `Dockerfile`, `SIGTERM` limpo, `HEALTHCHECK` duplo e pico validado de **430 MB** abaixo do limite de **512 MB**. |
| **ADR-11** | Resiliência contra Instabilidade Upstream em BYOK | `_post_json_with_retry` (`503`/`429`/5xx/rede) | Absorve picos transitórios de demanda (`HTTP 503`) e throttling momentâneo em APIs gratuitas/pagas com 2 retentativas automáticas (`1.5s`/`3.0s`) sem sacrificar segurança nem rastreabilidade. |
| **ADR-12** | Observabilidade de Concorrência Privada para Produção | `observability/` (JSON `http_request` + `runtime_summary` em `stdout`, `/metrics/runtime` *fail-closed* em cloud) | Emite telemetria rica para a aba privada de Logs do Render sem expor consumo de RAM ou contadores `429` a visitantes públicos na nuvem (`404` sem `ADMIN_METRICS_TOKEN`, expander apenas em modo local). |

