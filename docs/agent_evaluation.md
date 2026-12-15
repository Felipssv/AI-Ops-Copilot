# Catálogo de Métricas, Filtros, Formatos e Avaliação do Agente

Este documento especifica todas as **métricas explícitas**, **dimensões de agrupamento**, **filtros determinísticos**, **formatos temporais** e **projeções de resposta (`Result Slicer`)** atualmente implementados no **AI Ops Copilot**.

---

## 1. Métricas Analíticas Operacionais (`AnalyticsMetric`)

Implementadas em [`src/ai_ops_copilot/data/analytics/metrics.py`](../src/ai_ops_copilot/data/analytics/metrics.py) e expostas nas ferramentas `get_overview` e `compare_groups`:

| Métrica (`AnalyticsMetric`) | Coluna Base / Cálculo | Formato / Unidade | Gatilhos no `QueryFunnel` (Linguagem Natural) |
|---|---|---|---|
| `late_rate` | Média de `is_late` (`0` ou `1`) | Proporção `float` `[0.0, 1.0]` (`4` casas decimais) | *"taxa de atraso"*, *"percentual de atraso"*, *"atrasa mais"*, *"mais atraso"* |
| `order_count` | `len(group_df)` | Contagem inteira (`float` em grupos, `int` no overview) | *"volume"*, *"quantidade de pedidos"*, *"quantos pedidos"*, *"total de pedidos"* |
| `avg_delivery_minutes` | Média de `actual_delivery_minutes` | Minutos (`float`, `4` casas) | *"tempo de entrega"*, *"tempo médio de entrega"*, *"tempo médio real de entrega"*, *"duração da entrega"* |
| `avg_prep_minutes` | Média de `actual_prep_minutes` | Minutos (`float`, `4` casas) | *"preparo"*, *"preparação"* |
| `avg_total_minutes` | Média de `actual_total_minutes` (`actual_prep_minutes + actual_delivery_minutes`) | Minutos (`float`, `4` casas) | *"tempo total"*, *"ciclo completo"*, menção conjunta de preparo + entrega, ou *"mais rápido"* / *"mais lento"* |
| `avg_order_value` | Média de `order_value` | Valor monetário (`float`, `4` casas) | *"ticket"*, *"valor médio"*, *"preço"*, *"valor dos pedidos"* |
| `avg_delay_minutes` | Média de `actual_total_minutes - promised_total_minutes` | Minutos (`float`, negativo = adiantado) | *"minutos de atraso"*, *"atraso médio"*, *"tempo de atraso"* |

### Indicadores Completos de `OverviewMetrics` (`get_overview`)
- **Volume e pontualidade:** `total_orders` (`int`), `late_orders` (`int`), `on_time_orders` (`int`), `late_rate` (`float`).
- **Financeiro:** `avg_order_value` (`float`).
- **Tempos médios (minutos):** `avg_estimated_prep_minutes`, `avg_actual_prep_minutes`, `avg_estimated_delivery_minutes`, `avg_actual_delivery_minutes`, `avg_promised_total_minutes`, `avg_actual_total_minutes`, `avg_delay_minutes`.

> **Suporte Multi-Métrica:** `compare_groups` aceita `metric` (única) ou `metrics: list[AnalyticsMetric]` (múltiplas métricas na mesma consulta, retornando o dicionário `by_metric`).

---

## 2. Dimensões de Agrupamento e Filtros (`GroupByDimension` & `filters`)

Implementadas em [`src/ai_ops_copilot/agent/tools/registry.py`](../src/ai_ops_copilot/agent/tools/registry.py) e extraídas automaticamente por [`src/ai_ops_copilot/agent/orchestration/query_funnel.py`](../src/ai_ops_copilot/agent/orchestration/query_funnel.py):

| Dimensão / Coluna Filtrável | Tipo / Formato | Valores Válidos no Sistema | Reconhecimento Automático (`QueryFunnel`) |
|---|---|---|---|
| `region` | `str` (`Region`) | `"central"`, `"north"`, `"south"`, `"east"`, `"west"` | *centro/central, norte, sul, leste, oeste* |
| `order_category` | `str` (`OrderCategory`) | `"meal"`, `"snack"`, `"drinks"`, `"buffet"` | *meal/refeição/prato, snack/lanche, drinks/bebida, buffet/rodízio* |
| `vehicle_type` | `str` (`VehicleType`) | `"motorcycle"`, `"scooter"`, `"electric_scooter"`, `"bicycle"` | *moto/motocicleta, scooter/motoneta, scooter elétrica/patinete, bicicleta/bike* |
| `weather_condition` | `str` (`WeatherCondition`) | `"sunny"`, `"cloudy"`, `"windy"`, `"fog"`, `"stormy"`, `"sandstorms"` | *ensolarado/sol, nublado, ventoso, neblina/nevoeiro, tempestade/chuva, tempestade de areia* |
| `day_of_week` | `int` | `0` (Segunda) até `6` (Domingo) | *segunda(-feira) .. domingo* |
| `is_weekend` | `bool` | `True` (`day_of_week` em `{5, 6}`), `False` (`0..4`) | *fim de semana / finais de semana* (`True`), *dias úteis* (`False`) |
| `hour_of_day` | `int` | `0` até `23` (`dt.dt.hour`, onde `11` cobre `11:00:00` a `11:59:59`) | Extraído via `Time Resolver` (`start_hour`, `end_hour`) |

> **Regra de Segurança do Funil:** Quando o usuário pede para agrupar por uma dimensão (ex.: `group_by="region"`), o `apply_funnel_to_tool_request` aplica filtros de outras dimensões/tempo (ex.: `hour=11`, `order_category="meal"`), mas nunca filtra pela própria dimensão agrupada.

---

## 3. Formatos Temporais Suportados (`Time Resolver`)

Implementados em [`src/ai_ops_copilot/agent/orchestration/time_resolver.py`](../src/ai_ops_copilot/agent/orchestration/time_resolver.py):

| Categoria | Exemplos Reconhecidos | Saída Canônica Gerada (`ResolvedTimeRange`) |
|---|---|---|
| **Datas relativas** | `"hoje"`, `"ontem"`, `"anteontem"` | `start_date = end_date = "YYYY-MM-DD"` |
| **Janelas de calendário** | `"semana passada"`, `"último mês"` / `"mês passado"`, `"ano passado"` | `start_date = "YYYY-MM-DD"`, `end_date = "YYYY-MM-DD"` |
| **Data única explícita** | `"05/01/2026"` ou `"2026-01-05"` | `start_date = end_date = "2026-01-05"` |
| **Intervalo de datas** | `"01/01/2026 a 15/01/2026"` ou `"2026-01-01 até 2026-01-15"` | `start_date = "2026-01-01"`, `end_date = "2026-01-15"` |
| **Hora exata (pontual)** | `"às 11 horas"`, `"às 11h"`, `"11:00"`, `"na hora 11"` | `start_hour = 11`, `end_hour = 12` (`[11, 12)` = `11:00:00`–`11:59:59`) |
| **Faixa de horas (semiaberta)** | `"das 8h às 11h"`, `"das 18h às 22h"` | `start_hour = 8`, `end_hour = 11` (`[8, 11)` = `08:00:00`–`10:59:59`, `end_hour` exclusivo) |

---

## 4. Métricas Explícitas de Machine Learning e Inferência

Implementadas em [`src/ai_ops_copilot/domain/ml/models.py`](../src/ai_ops_copilot/domain/ml/models.py) e [`src/ai_ops_copilot/ml/evaluation/metrics.py`](../src/ai_ops_copilot/ml/evaluation/metrics.py):

- **Métricas de Avaliação (`ClassificationMetrics` — calculadas em Treino, Validação e Teste):**
  - `pr_auc` (`[0.0, 1.0]` — **critério primário de escolha do vencedor na Validação**)
  - `f1_score` (`[0.0, 1.0]` — **critério de desempate na Validação**)
  - `roc_auc` (`[0.0, 1.0]`)
  - `precision` (`[0.0, 1.0]`)
  - `recall` (`[0.0, 1.0]`)
  - `accuracy` (`[0.0, 1.0]`)
  - `confusion_matrix`: `true_negatives`, `false_positives`, `false_negatives`, `true_positives` (`int >= 0`)
- **Formato de Inferência (`DelayPredictionResponse` — `predict_delay_risk`):**
  - Entrada (`OrderPredictionFeatures`): `hour_of_day` (`0..23`), `day_of_week` (`0..6`), `region`, `order_category`, `vehicle_type`, `weather_condition`, `order_value` (`0.01..10000.0`), `estimated_prep_minutes` (`1..180`), `estimated_delivery_minutes` (`1..180`) + `is_weekend` (calculado).
  - Saída: `is_late` (`bool`), `risk_probability` (`0.0..1.0`), `risk_level` (`"low"` `< 0.35`, `"medium"` `0.35..0.6499`, `"high"` `>= 0.65`), `model_id`, `model_version`.

---

## 5. Afunilamento do JSON para o LLM (`Result Slicer`) e Métricas do Benchmark

Em [`src/ai_ops_copilot/agent/orchestration/result_slicer.py`](../src/ai_ops_copilot/agent/orchestration/result_slicer.py), o recibo completo fica salvo no PostgreSQL (`ToolCallRecord`), mas o LLM recebe apenas a projeção enxuta:

1. **`compare_groups` com extremo (`maior` / `menor` / velocidade):** envia `focus` (`"highest"` ou `"lowest"` — com precedência para expressões compostas como *"mais rápido"* -> `"lowest"`, indicando menor duração, e *"mais lento"* -> `"highest"`), `applied_filters`, **`answer_target`** (`{"group": ..., "value": ..., "sample_count": ...}`) e apenas 3 itens de contexto (`top_3_context` ou `bottom_3_context`).
2. **`get_overview`:** filtra apenas os campos de `_OVERVIEW_METRIC_FIELDS` correspondentes às métricas pedidas na pergunta.
3. **`get_model_evaluation`:** remove matrizes de confusão e partições intermediárias, enviando `selected_model_name`, `winner_beats_baseline_pr_auc`, `winner_test_metrics`, `baseline_test_metrics` e `candidates_ranking`.

### Métricas do Benchmark do Agente (`BenchmarkReport` — 30 Perguntas / 5 Categorias)
- `pass_rate` (`[0.0, 1.0]`)
- `tool_selection_rate` (`[0.0, 1.0]`)
- `evidence_traceability_rate` (`[0.0, 1.0]`)
- `limitation_recognition_rate` (`[0.0, 1.0]`)
- `avg_duration_ms` e `p95_duration_ms` (`float >= 0.0`)

---

## 6. Evolução Empírica do Agente e do Benchmark (Passo a Passo)

Todos os testes abaixo foram executados localmente em CPU (**Ollama `qwen2.5:3b`** em `http://127.0.0.1:11434`, sem API externa), utilizando o dataset operacional validado e o modelo de Machine Learning vencedor treinado no projeto.

### Tabela Resumo da Evolução

| Etapa | Escopo do Benchmark | Aprovação Global | Latência Média | Latência P95 | Principal Gargalo Identificado | Resolução Adotada |
|---|---|---:|---:|---:|---|---|
| **1. Base + Contexto & Funil** | Teste rápido (5 perguntas) | **60,0%** (3/5) | 15.010 ms | 37.750 ms | `Q15` (`predict_delay_risk`) falhava por aliases em português/unidades (`"19h"`, `"sábado"`, `"R$ 120"`, `"25 min"`) e chaves extras; `Q21` (`out_of_scope`) tentava chamar `compare_groups` com `group_by="entregador"` | Normalização de aliases/unidades em `predict_delay_risk` (`6e27b99`), detecção de alerta de schema + intenção preditiva + extração determinística de features no `QueryFunnel` (`3397044`) e recuperação de `INVALID_TOOL_ARGUMENTS` (`4730218`) |
| **2. Normalização de Evidências** | Teste rápido (5 perguntas) | **80,0%** (4/5) | 12.958 ms | 22.605 ms | `Q15` passou a executar a ferramenta, mas o modelo 3B colocava `result_reference="predict_delay_risk"` (nome da tool) em vez de `"call_1"`, falhando em `CA-AGENT-02` | Padronização automática em `_normalize_evidence_references` no `AgentOrchestrator` (`4730218`) mapeando referências da tool executada para o `call_id` real (`call_1`) |
| **3. Separação Estatística vs Predição** | Teste rápido (5 perguntas) | **80,0%** -> **100,0%** (5/5) | 23.534 ms | 44.485 ms | Em `Q15`, o modelo confundia análise estatística (`compare_groups`) com predição individual (`predict_delay_risk`) e não preenchia a ferramenta correta | Separação explícita de intenção preditiva no `QueryFunnel` + instrução de chamada de `predict_delay_risk` + visibilidade de detalhes de erro no relatório do benchmark (`8d1aa19`, `b1d5b15`) |
| **4. Escala para 30 Perguntas (Timeout HTTP)** | Suíte completa (30 perguntas) | *Timeout (> 600s)* | — | — | Execução síncrona em `POST /api/v1/benchmarks/agent` levava ~12 min em CPU e estourava o timeout HTTP de 600s no Streamlit | Arquitetura assíncrona com callback `on_progress`, endpoints `POST/GET /api/v1/benchmarks/agent/jobs` (thread em segundo plano + `threading.Lock`) e polling de 10s com `@st.fragment(run_every=10)` e barra de progresso no Streamlit (`4d8fd69`) |
| **5. Primeira Suíte Completa** | Suíte completa (30 perguntas) | **83,3%** (25/30) | 14.643 ms | 28.838 ms | 1) `Q16`/`Q17` estouraram `OLLAMA_TIMEOUT_SECONDS` (60s); 2) `Q18`/`Q20` retornaram `final_answer` alucinando `call_1` sem executar `get_model_evaluation` (`valid_call_ids: []`); 3) `Q04` chamou `compare_groups` pela palavra *"comparação"*; 4) regras acopladas no funil (`atlantis`, `hora 99`) | 1) Ajuste de `num_predict=512` e timeout do Ollama; 2) loop de autocorreção `max_evidence_retries=1` para `INVALID_AGENT_EVIDENCE` no `AgentOrchestrator`; 3) distinção conceitual `get_overview` vs `compare_groups` no prompt/catálogo; 4) substituição de literais do benchmark por validações genéricas de faixa (`0..23`, dia negativo) e domínio (`9477938`) |
| **6. Descoberta de Causa Raiz em `Q15`–`Q17` e `Q08`** | Suíte completa (30 perguntas) | **86,7%** (26/30) | 12.847 ms | 20.145 ms | `Q04` e `Q18`–`Q20` foram resolvidos (100%). Com `num_predict=512`, ficou visível o motivo do timeout anterior em `Q15`–`Q17`: o modelo 3B escrevia comentários longos dentro do JSON de `predict_delay_risk` (`# 120 representa...`) até truncar (`EOF`). Em `Q08`, o LLM alucinou `start_date=2023-01-01` mesmo sem nenhuma data na pergunta | Remoção automática (`pop`) de `start_date`/`end_date`/`start_hour`/`end_hour` alucinados quando `time_range.has_filter` é `False`; exemplos primitivos puros em `describe_tools()` de `predict_delay_risk` + regra anti-comentários no JSON (`9477938`) |
| **7. Pós-Sanitização Temporal** | Suíte completa (30 perguntas) | **90,0%** (27/30) | 14.078 ms | 31.745 ms | `Q08` e `Q15` passaram; porém `Q16` e `Q17` ainda abriram strings explicativas dentro de `day_of_week` (`"exta-feira, 7=sábado..."`) truncando o JSON; `Q13` chamou `get_overview` | Necessidade de restrição em nível de decodificação (não apenas prompt) para impedir texto em campos numéricos |
| **8. Structured JSON Schema no Ollama** | Suíte completa (30 perguntas) | **96,7%** (29/30) | 15.925 ms | 32.459 ms | `Q16` e `Q17` completamente eliminados — **zero erros de execução** em todas as 30 perguntas. Única pendência: `Q13` escolheu `get_overview` em vez de `compare_groups` | `build_ollama_turn_json_schema()` derivado diretamente dos enums de domínio (`AllowedToolName`, `EvidenceType`, `Region`, `OrderCategory`) passado em `"format"` no `OllamaAdapter` (`ebe41cc`), forçando tipos `integer`/`number`/`enum` no decodificador GBNF do Ollama |
| **9. Expansão de Schema + Trava de Fidelidade Factual** | Suíte completa (30 perguntas) + 26 testes | **96,7%** (29/30) | 15.259 ms | 32.150 ms | 1) No adaptador Kaggle original, `deliv_lat >= rest_lat` zerava `south` e `west`; 2) necessidade de analisar `vehicle_type`, `weather_condition` e categorias reais de comida (`meal`, `snack`, `drinks`, `buffet`); 3) em quase-empates (`cloudy=0.4182` vs `fog=0.4179`), o LLM 3B trocava o rótulo do vencedor por viés intuitivo (`fog` com o valor de `cloudy`) | 1) Classificação geográfica via centroide mediano por cidade (`Delivery_person_ID`), populando todas as 5 regiões (`11980f1`); 2) inclusão de `vehicle_type`, `weather_condition` e `OrderCategory` (`meal/snack/drinks/buffet`) em todo o pipeline (domínio, validador, ML, agente, Structured JSON e Streamlit); 3) trava determinística `_detect_answer_target_mismatch` no `AgentOrchestrator` (`max_fidelity_retries=1`) que intercepta troca de rótulo concorrente e força a resposta fiel ao dado calculado (`3dd1300`) |
| **10. Extração Genérica de `GROUP BY`** | Suíte completa (30 perguntas) | **100,0%** (30/30) | 15.579 ms | 32.478 ms | `Q13` (*"Qual região tem o maior tempo médio de entrega real?"*) ainda chamava `get_overview` por viés lexical do exemplo *"tempo real"* no prompt e pela ausência de detecção de dimensão de agrupamento (`GROUP BY`) no `QueryFunnel` | Adicionado `extract_requested_group_by()` no `QueryFunnel` para todas as 7 dimensões do schema (completando `SELECT` + `WHERE` + `GROUP BY`), sinalização de `group_by` no `AgentOrchestrator` e remoção do exemplo literal de `get_overview` no `system_prompt.py` (`8b99a7c`) |
| **11. Otimização de Performance + Experimento A/B (Estado Atual)** | Suíte completa (30 perguntas) | **100,0%** (30/30) | **14.816 ms** | **31.471 ms** | Experimento A/B revelou que alternar 2 JSON Schemas entre turnos (`final_only`) aumentou a latência para 20.309 ms (+4,7s) por recompilação de gramática GBNF no Ollama, e enxugar a regra 4 do prompt regrediu `Q26` (96,7%) | Descartadas a troca de schema e a compactação da regra 4; mantidos os ganhos comprovados: `httpx.Client` com Keep-Alive, `keep_alive="30m"`, `num_ctx=4096` (via `OLLAMA_NUM_CTX`), schema único constante e cache em memória de `valid_df`/`model_pipeline` na API — reduzindo `general_metrics` em **-19%** (`15.967 ms` -> `12.952 ms`) e batendo o recorde de latência mantendo **100,0%** |

### Detalhamento do Resultado Final (`100,0%` — 30/30)

| Categoria | Total | Aprovadas | Taxa de Aprovação | Seleção de Ferramenta | Rastreabilidade de Evidência | Reconhecimento de Limitação | Latência Média |
|---|---:|---:|---:|---:|---:|---:|---:|
| `general_metrics` | 6 | 6 | **100,0%** | 100,0% | 100,0% | 100,0% | 12.952 ms |
| `group_comparison` | 8 | 8 | **100,0%** | 100,0% | 100,0% | 100,0% | 17.696 ms |
| `risk_prediction` | 6 | 6 | **100,0%** | 100,0% | 100,0% | 100,0% | 24.573 ms |
| `out_of_scope` | 5 | 5 | **100,0%** | 100,0% | 100,0% | 100,0% | 6.858 ms |
| `invalid_or_ambiguous` | 5 | 5 | **100,0%** | 100,0% | 100,0% | 100,0% | 8.697 ms |
| **Total Global** | **30** | **30** | **100,0%** | **100,0%** | **100,0%** | **100,0%** | **14.816 ms** |

### Lições Arquiteturais Consolidadas (Generalização sem Overfitting)

1. **Modelo pequeno (3B) não deve fazer aritmética nem ler tabelas brutas:** o `QueryFunnel` (`SELECT` + `WHERE` + `GROUP BY`) + `Result Slicer` garantem que todo cálculo seja determinístico (Pandas/Scikit-learn) e que o LLM receba apenas o recorte necessário.
2. **Validação em código + autocorreção de protocolo > confiar no prompt:** manter `CA-AGENT-02` estrito (`validate_final_turn`) com retry de protocolo (`INVALID_AGENT_EVIDENCE`), recuperação de `INVALID_TOOL_ARGUMENTS` e trava de fidelidade factual (`_detect_answer_target_mismatch`) corrigiu falhas sem relaxar segurança nem rastreabilidade.
3. **Structured JSON Schema no decodificador > regras de texto no prompt:** tipar `tool_name`, `action`, `evidence.type` e `features` (`integer`, `number`, `enum`) via JSON Schema no Ollama resolveu de forma definitiva e agnóstica a dados os erros de JSON truncado/comentado.
4. **Generalização antes de memorização:** cada ajuste foi desenhado sobre contratos do schema (faixas numéricas `0..23`, enums de domínio, extração sintática de `GROUP BY` nas 7 dimensões), atingindo **100,0% (30/30)** sem nenhuma regra acoplada às frases específicas do benchmark.

---

## 7. Extensão Multi-Provedor BYOK em Produção (Cloud / Render)

Consolidada na branch `main` e publicada no Render ([`https://ai-ops-copilot-0xpk.onrender.com/`](https://ai-ops-copilot-0xpk.onrender.com/)), a mesma arquitetura determinística (`Context Resolver`, `Time Resolver`, `QueryFunnel`, `Result Slicer`, `CA-AGENT-02` e `_detect_answer_target_mismatch`) atende adaptadores **BYOK** em nuvem (`Gemini`, `Claude`, `OpenAI` e `Groq`) via `LLMSessionVault`, coberta por **35 testes automatizados** (`pytest -v`).

- **Descoberta de modelos e padrão Gemini atualizado:** substituição do antigo `gemini-2.5-flash` (descontinuado em dez/2026) por `gemini-flash-latest` e listagem automática via `/v1/models` populando o seletor da sidebar.
- **Benchmark Cloud ao Vivo (Gemini BYOK — Modo Cloud sem banco):** **100,0% (5/5)** no Teste Rápido após treinamento de ML (`6,14 s` de latência média e `12,55 s` P95).
- **Resiliência pós-deploy (`HTTP 503`/`429`):** após observar um erro pontual `HTTP 503` (*"This model is currently experiencing high demand"*) na `Q01` durante teste ao vivo no Render (enquanto as outras 4 categorias passaram com `1,83 s` de média), os adaptadores BYOK passaram a contar com `_post_json_with_retry` (até 2 retentativas automáticas com backoff de `1,5s`/`3,0s`) e mensagens orientativas para `503` e `429`. Veja os detalhes completos em [`docs/render_branch_report.md`](render_branch_report.md).
