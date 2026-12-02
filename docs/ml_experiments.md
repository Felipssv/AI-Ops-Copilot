# Experimentos de Machine Learning, Parametrização e Decisões Técnicas

Este documento registra as decisões experimentais, a parametrização do pipeline de Machine Learning (`src/ai_ops_copilot/ml/`) e do Agente Local (`src/ai_ops_copilot/agent/`), diferenciando claramente **o que é fixo por contrato** e **o que varia entre experimentos**.

---

## 1. Critério Oficial de Seleção do Modelo Campeão

No arquivo [`src/ai_ops_copilot/ml/training/trainer.py`](../src/ai_ops_copilot/ml/training/trainer.py), o modelo vencedor é selecionado **exclusivamente sobre a partição de Validação** (mantendo a partição de Teste isolada para avaliação final imparcial):

- **Métrica Primária:** `validation_metrics.pr_auc` (*Precision-Recall AUC*)
- **Métrica de Desempate:** `validation_metrics.f1_score`

### Por que priorizar `PR-AUC (Val)` em vez de apenas `F1 (Val)`?
1. O `F1-score` avalia apenas o corte binário fixo de `50%` (`predict()`).
2. O produto AI Ops Copilot entrega **probabilidade contínua** (`predict_proba()`) e classifica pedidos em três faixas de risco (`low < 0.35`, `medium < 0.65`, `high >= 0.65`).
3. Em testes empíricos com o dataset real do Kaggle (`43.862` pedidos válidos, taxa de atraso `33.86%`, seed `123`), o `RandomForest` obteve `F1 (Val) = 0.5439` contra `0.5411` do `CatBoost`, mas o `CatBoost` superou em **Accuracy (`0.7199`)**, **Precision (`0.6177`)**, **PR-AUC (`0.6085`)** e **ROC-AUC (`0.7655`)**. Priorizar `PR-AUC (Val)` garante a escolha do modelo com melhor ordenação probabilística em todas as faixas de risco.

---

## 2. Catálogo de Algoritmos Avaliados

| Identificador | Classe | Família | Hiperparâmetros Configurados | Papel no Experimento |
|---|---|---|---|---|
| `dummy_baseline` | `DummyClassifier` | Baseline | `strategy="prior"` | Régua mínima (frequência de classe do treino, sem olhar *features*) |
| `logistic_regression` | `LogisticRegression` | Linear | `max_iter=500` | Referência linear rápida e interpretável |
| `knn` | `KNeighborsClassifier` | Baseado em Distância | `n_neighbors=11`, `weights="distance"` | Classifica pelos 11 pedidos mais próximos no espaço padronizado |
| `random_forest` | `RandomForestClassifier` | Bagging (Árvores) | `n_estimators=80`, `max_depth=10` | Comitê paralelo robusto contra ruído |
| `gradient_boosting` | `HistGradientBoostingClassifier` | Boosting (Árvores) | `max_iter=80`, `max_depth=6` | Árvores sequenciais em histogramas |
| `xgboost` | `XGBClassifier` | Boosting Regularizado | `n_estimators=100`, `max_depth=6`, `learning_rate=0.1`, `eval_metric="logloss"` | Boosting com regularização L1/L2 |
| `catboost` | `CatBoostClassifier` | Boosting Simétrico | `iterations=120`, `depth=6`, `learning_rate=0.1` | Árvores simétricas (*oblivious trees*) resistentes a *overfitting* |

---

## 3. Parametrização: O que é Fixo vs. O que Pode Variar

### 3.1. Parâmetros Fixos (Contratos e Regras de Domínio)
Estes elementos **não mudam** entre experimentos para garantir comparabilidade científica e prevenção de *data leakage*:

- **Regra de atraso (`RN-01`):** `is_late = (actual_prep + actual_delivery) > (estimated_prep + estimated_delivery + late_tolerance_minutes)` (padrão `5` minutos).
- **Features permitidas ($X$):** apenas as 8 variáveis disponíveis no instante $t_0$:
  - Numéricas/booleanas (`StandardScaler`): `hour_of_day`, `day_of_week`, `is_weekend`, `order_value`, `estimated_prep_minutes`, `estimated_delivery_minutes`.
  - Categóricas (`OneHotEncoder(handle_unknown="ignore")`): `region`, `order_category`.
- **Colunas bloqueadas (*Data Leakage*):** `order_id`, `created_at`, `actual_prep_minutes`, `actual_delivery_minutes`, `actual_total_minutes`, `delay_minutes`, `is_late`.
- **Particionamento estratificado:** `70%` Treino / `15%` Validação / `15%` Teste, com ajuste (`fit`) dos transformadores exclusivamente no Treino.
- **Faixas de risco (`classify_risk_level`):** `< 0.35` (`low`), `0.35` a `< 0.65` (`medium`), `>= 0.65` (`high`).

### 3.2. Parâmetros Variáveis (Controláveis por Experimento)
- **`random_seed`:** controla tanto o embaralhamento do `split_dataset` quanto o `random_state` interno dos estimadores (exceto `knn`, que é determinístico dado o split).
- **Fonte de dados (`dataset_id`):** pode alternar entre a base sintética controlada (`generate_synthetic_dataset`) e bases reais adaptadas (como `scripts/adapt_food_delivery_dataset.py` com 43.862 pedidos do Kaggle).
- **Pesos aprendidos (`.joblib`):** cada execução de `POST /api/v1/ml/experiments` gera novos pesos treinados, salva um artefato `.joblib` versionado em `artifacts/models/` e atualiza a tabela `ml_models` no PostgreSQL marcando o novo campeão como `is_active = TRUE`.

---

## 4. Interpretação de Seeds, Overfitting e Estabilidade

Na Aba 3 do Dashboard Streamlit (`app/dashboard.py`):
- **Diagnóstico de Overfitting (`Treino` vs. `Validação` vs. `Teste`):** barras próximas indicam generalização real; queda acentuada entre Treino e Teste indica memorização (*overfitting*).
- **Estudo Multi-Seed (ex.: `42, 7, 123`):** avalia a média e o desvio-padrão do `PR-AUC (Test)` e `F1 (Test)` entre diferentes divisões dos dados. O melhor algoritmo para produção combina **alta média** com **baixo desvio-padrão**.

---

## 5. Parâmetros do Agente Local (LLM via Ollama)

Diferente dos modelos de ML tabular, o LLM local (`qwen2.5:3b` via `OllamaAdapter`) possui **pesos congelados** durante o uso. Sua qualidade é refinada por configuração de runtime, engenharia de contexto e benchmark:

- **`temperature = 0.0`:** elimina aleatoriedade na leitura dos JSONs retornados pelas ferramentas.
- **`num_ctx` (janela de contexto):** deve ser dimensionada acima do padrão (`2048`/`4096`) para comportar `system_prompt` + histórico + retorno das ferramentas sem truncamento.
- **Janela deslizante conversacional (`max_history_messages = 6`):** mantém as últimas 6 mensagens no contexto sem degradar a latência em CPU.
- **Resolvedores determinísticos pré-LLM:**
  - `Context Resolver`: expande continuações curtas (ex.: *"e a maior?"*) usando a última pergunta do usuário.
  - `Time Resolver`: converte datas relativas (*"ontem"*, *"semana passada"*, *"último mês"*, *"ano passado"*) e intervalos explícitos de data/hora para filtros exatos em `get_overview` e `compare_groups`.
- **Verificação de melhoria:** toda alteração no agente deve ser medida quantitativamente na Aba 5 (**Benchmark de 30 Perguntas**) comparando `pass_rate`, seleção de ferramenta, rastreabilidade de evidências e latência `p95_duration_ms` antes e depois da mudança.
