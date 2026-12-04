# Catálogo de Métricas, Filtros, Formatos e Avaliação do Agente

Este documento especifica todas as **métricas explícitas**, **dimensões de agrupamento**, **filtros determinísticos**, **formatos temporais** e **projeções de resposta (`Result Slicer`)** atualmente implementados no **AI Ops Copilot**.

---

## 1. Métricas Analíticas Operacionais (`AnalyticsMetric`)

Implementadas em [`src/ai_ops_copilot/data/analytics/metrics.py`](../src/ai_ops_copilot/data/analytics/metrics.py) e expostas nas ferramentas `get_overview` e `compare_groups`:

| Métrica (`AnalyticsMetric`) | Coluna Base / Cálculo | Formato / Unidade | Gatilhos no `QueryFunnel` (Linguagem Natural) |
|---|---|---|---|
| `late_rate` | Média de `is_late` (`0` ou `1`) | Proporção `float` `[0.0, 1.0]` (`4` casas decimais) | *"taxa de atraso"*, *"percentual de atraso"*, *"atrasa mais"*, *"mais atraso"* |
| `order_count` | `len(group_df)` | Contagem inteira (`float` em grupos, `int` no overview) | *"volume"*, *"quantidade de pedidos"*, *"quantos pedidos"*, *"total de pedidos"* |
| `avg_delivery_minutes` | Média de `actual_delivery_minutes` | Minutos (`float`, `4` casas) | *"tempo de entrega"*, *"tempo médio de entrega"*, *"duração da entrega"* |
| `avg_prep_minutes` | Média de `actual_prep_minutes` | Minutos (`float`, `4` casas) | *"preparo"*, *"preparação"* |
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
| `order_category` | `str` (`OrderCategory`) | `"restaurant"`, `"fast_food"`, `"market"`, `"pharmacy"`, `"bakery"` | *restaurante, fast food/lanche, mercado, farmácia, padaria* |
| `day_of_week` | `int` | `0` (Segunda) até `6` (Domingo) | *segunda(-feira) .. domingo* |
| `is_weekend` | `bool` | `True` (`day_of_week` em `{5, 6}`), `False` (`0..4`) | *fim de semana / finais de semana* (`True`), *dias úteis* (`False`) |
| `hour_of_day` | `int` | `0` até `23` (`dt.dt.hour`, onde `11` cobre `11:00:00` a `11:59:59`) | Extraído via `Time Resolver` (`start_hour`, `end_hour`) |

> **Regra de Segurança do Funil:** Quando o usuário pede para agrupar por uma dimensão (ex.: `group_by="region"`), o `apply_funnel_to_tool_request` aplica filtros de outras dimensões/tempo (ex.: `hour=11`, `order_category="restaurant"`), mas nunca filtra pela própria dimensão agrupada.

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
  - Entrada (`OrderPredictionFeatures`): `hour_of_day` (`0..23`), `day_of_week` (`0..6`), `region`, `order_category`, `order_value` (`0.01..10000.0`), `estimated_prep_minutes` (`1..180`), `estimated_delivery_minutes` (`1..180`) + `is_weekend` (calculado).
  - Saída: `is_late` (`bool`), `risk_probability` (`0.0..1.0`), `risk_level` (`"low"` `< 0.35`, `"medium"` `0.35..0.6499`, `"high"` `>= 0.65`), `model_id`, `model_version`.

---

## 5. Afunilamento do JSON para o LLM (`Result Slicer`) e Métricas do Benchmark

Em [`src/ai_ops_copilot/agent/orchestration/result_slicer.py`](../src/ai_ops_copilot/agent/orchestration/result_slicer.py), o recibo completo fica salvo no PostgreSQL (`ToolCallRecord`), mas o LLM recebe apenas a projeção enxuta:

1. **`compare_groups` com extremo (`maior` / `menor`):** envia `focus` (`"highest"` ou `"lowest"`), `applied_filters`, **`answer_target`** (`{"group": ..., "value": ..., "sample_count": ...}`) e apenas 3 itens de contexto (`top_3_context` ou `bottom_3_context`).
2. **`get_overview`:** filtra apenas os campos de `_OVERVIEW_METRIC_FIELDS` correspondentes às métricas pedidas na pergunta.
3. **`get_model_evaluation`:** remove matrizes de confusão e partições intermediárias, enviando `selected_model_name`, `winner_beats_baseline_pr_auc`, `winner_test_metrics`, `baseline_test_metrics` e `candidates_ranking`.

### Métricas do Benchmark do Agente (`BenchmarkReport` — 30 Perguntas / 5 Categorias)
- `pass_rate` (`[0.0, 1.0]`)
- `tool_selection_rate` (`[0.0, 1.0]`)
- `evidence_traceability_rate` (`[0.0, 1.0]`)
- `limitation_recognition_rate` (`[0.0, 1.0]`)
- `avg_duration_ms` e `p95_duration_ms` (`float >= 0.0`)
