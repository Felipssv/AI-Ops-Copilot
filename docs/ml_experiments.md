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
- **Features permitidas ($X$):** apenas as **10 variáveis** disponíveis no instante $t_0$:
  - Numéricas/booleanas (`StandardScaler`): `hour_of_day`, `day_of_week`, `is_weekend`, `order_value`, `estimated_prep_minutes`, `estimated_delivery_minutes`.
  - Categóricas (`OneHotEncoder(handle_unknown="ignore")`): `region`, `order_category`, `vehicle_type`, `weather_condition`.
- **Colunas bloqueadas (*Data Leakage*):** `order_id`, `created_at`, `actual_prep_minutes`, `actual_delivery_minutes`, `actual_total_minutes`, `delay_minutes`, `is_late`.
- **Particionamento estratificado:** `70%` Treino / `15%` Validação / `15%` Teste, com ajuste (`fit`) dos transformadores exclusivamente no Treino.
- **Faixas de risco (`classify_risk_level`):** `< 0.35` (`low`), `0.35` a `< 0.65` (`medium`), `>= 0.65` (`high`).

### 3.2. Parâmetros Variáveis (Controláveis por Experimento)
- **`random_seed`:** controla tanto o embaralhamento do `split_dataset` quanto o `random_state` interno dos estimadores (exceto `knn`, que é determinístico dado o split).
- **Fonte de dados (`dataset_id`):** pode alternar entre a base sintética controlada (`generate_synthetic_dataset`) e bases reais adaptadas (como `scripts/adapt_food_delivery_dataset.py` com 43.862 pedidos do Kaggle).
- **Pesos aprendidos (`.joblib`) e Proteções Cloud:** cada execução de `POST /api/v1/ml/experiments` gera novos pesos treinados, salva um artefato `.joblib` versionado e confinado em `artifacts/models/` (validação anti-path traversal em `load_model_pipeline`) e registra no `PostgresStore` ou no `InMemoryStore` FIFO (que remove artefatos antigos do disco quando atinge o teto de modelos). Em `DEPLOY_MODE=cloud`, o treino força `n_jobs=1` e usa semáforo para evitar exaustão de CPU/RAM. Na UI, o estudo **Multi-Seed** é limitado a no máximo 5 seeds por rodada.

---

## 4. Interpretação de Seeds, Overfitting e Estabilidade

Na Aba 3 do Dashboard Streamlit (`app/dashboard.py`):
- **Diagnóstico de Overfitting (`Treino` vs. `Validação` vs. `Teste`):** barras próximas indicam generalização real; queda acentuada entre Treino e Teste indica memorização (*overfitting*).
- **Estudo Multi-Seed (ex.: `42, 7, 123`):** avalia a média e o desvio-padrão do `PR-AUC (Test)` e `F1 (Test)` entre diferentes divisões dos dados. O melhor algoritmo para produção combina **alta média** com **baixo desvio-padrão**.

---

## 5. Parâmetros do Agente (Ollama Local e Cloud BYOK)

Diferente dos modelos de ML tabular, os LLMs atuam com pesos congelados durante o uso. Na versão consolidada em produção (`main`), o agente suporta dois modos sob o mesmo contrato `LLMProvider`:
- **Modo Local (`OllamaAdapter` com `qwen2.5:3b`):** usa `temperature = 0.0`, `num_ctx = 4096`, `keep_alive = "30m"`, HTTP Keep-Alive (`httpx.Client`) e decodificação restrita por **Structured JSON Schema** (`format`).
- **Modo Cloud / BYOK (`OpenAICompatibleAdapter` para `Gemini`, `OpenAI`, `Groq` e `AnthropicAdapter` para `Claude`):** chaves validadas previamente em `/v1/models` (com descoberta dinâmica de modelos disponíveis para dropdown), seladas no cofre efêmero `LLMSessionVault` (`Fernet` em RAM + token opaco + TTL deslizante de `1200s`), com normalização de JSON envelopado, fusão de mensagens consecutivas do mesmo papel e **retry automático (`_post_json_with_retry`, backoff `1.5s`/`3.0s`)** contra picos `503`/`429`/5xx e timeouts.
- **Governança compartilhada em ambos os modos:** janela deslizante (`max_history_messages = 6`), `Context Resolver`, `Time Resolver`, `QueryFunnel` (`SELECT` + `WHERE` + `GROUP BY`) e `Result Slicer` determinísticos antes e depois da chamada ao LLM.
- **Verificação de melhoria:** toda alteração no agente deve ser medida quantitativamente na Aba 5 (**Benchmark de 30 Perguntas**) comparando `pass_rate`, seleção de ferramenta, rastreabilidade de evidências e latência `p95_duration_ms`.
