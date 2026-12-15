# Machine Learning Experiments, Parameterization, and Technical Decisions

This document records the experimental protocol, parameterization of the Machine Learning pipeline (`src/ai_ops_copilot/ml/`), and runtime settings of the local AI Agent (`src/ai_ops_copilot/agent/`), clearly separating **contract-fixed rules** from **experiment-controlled variables**.

---

## 1. Official Champion Model Selection Criterion

In [`src/ai_ops_copilot/ml/training/trainer.py`](../src/ai_ops_copilot/ml/training/trainer.py), the champion model is selected **exclusively on the Validation split** (keeping the Test split untouched for unbiased final evaluation):

- **Primary Metric:** `validation_metrics.pr_auc` (*Precision-Recall AUC*)
- **Tie-Breaker Metric:** `validation_metrics.f1_score`

### Why Prioritize `PR-AUC (Val)` Over `F1 (Val)` Alone?
1. `F1-score` evaluates only a single fixed binary threshold (`0.50` via `predict()`).
2. AI Ops Copilot outputs **continuous delay probabilities** (`predict_proba()`) mapped to three operational risk tiers (`low < 0.35`, `medium < 0.65`, `high >= 0.65`).
3. In empirical runs on the adapted Kaggle dataset (`43,862` valid orders, `33.86%` late rate, seed `123`), `RandomForest` achieved `F1 (Val) = 0.5439` vs. `0.5411` for `CatBoost`, whereas `CatBoost` outperformed across **Accuracy (`0.7199`)**, **Precision (`0.6177`)**, **PR-AUC (`0.6085`)**, and **ROC-AUC (`0.7655`)**. Selecting by `PR-AUC (Val)` guarantees better probability ranking across all risk tiers.

---

## 2. Evaluated Algorithm Catalog (Baseline + 6 Classifiers)

| Identifier | Class | Family | Configured Hyperparameters | Role in Experiment |
|---|---|---|---|---|
| `dummy_baseline` | `DummyClassifier` | Baseline | `strategy="prior"` | Minimum reference bar (class prior only, ignores features) |
| `logistic_regression` | `LogisticRegression` | Linear | `max_iter=500` | Fast, interpretable linear baseline |
| `knn` | `KNeighborsClassifier` | Distance-Based | `n_neighbors=11`, `weights="distance"` | Classifies via 11 nearest standardized orders |
| `random_forest` | `RandomForestClassifier` | Bagging (Trees) | `n_estimators=80`, `max_depth=10` | Parallel ensemble resilient to noise |
| `gradient_boosting` | `HistGradientBoostingClassifier` | Histogram Boosting | `max_iter=80`, `max_depth=6` | Sequential histogram-binned trees |
| `xgboost` | `XGBClassifier` | Regularized Boosting | `n_estimators=100`, `max_depth=6`, `learning_rate=0.1`, `eval_metric="logloss"` | L1/L2-regularized gradient boosting |
| `catboost` | `CatBoostClassifier` | Symmetric Boosting | `iterations=120`, `depth=6`, `learning_rate=0.1` | Oblivious trees resistant to overfitting |

---

## 3. Fixed Contracts vs. Variable Experiment Parameters

### 3.1. Fixed Parameters (Domain Contracts)
- **Delay rule (`RN-01`):** `is_late = (actual_prep + actual_delivery) > (estimated_prep + estimated_delivery + late_tolerance_minutes)` (default `5` min).
- **Allowed features ($X$ — 10 variables available at $t_0$):**
  - Numeric/boolean (`StandardScaler`): `hour_of_day`, `day_of_week`, `is_weekend`, `order_value`, `estimated_prep_minutes`, `estimated_delivery_minutes`.
  - Categorical (`OneHotEncoder(handle_unknown="ignore")`): `region`, `order_category`, `vehicle_type`, `weather_condition`.
- **Blocked leakage columns:** `order_id`, `created_at`, `actual_prep_minutes`, `actual_delivery_minutes`, `actual_total_minutes`, `delay_minutes`, `is_late`.
- **Stratified split:** `70%` Train / `15%` Validation / `15%` Test, fitting preprocessors strictly on Train.
- **Risk tiers (`classify_risk_level`):** `< 0.35` (`low`), `0.35` to `< 0.65` (`medium`), `>= 0.65` (`high`).

### 3.2. Variable Parameters (Per Experiment)
- **`random_seed`:** Controls both `split_dataset` shuffling and estimator `random_state`.
- **Dataset (`dataset_id`):** Switch seamlessly between synthetic datasets and real-world adapted Kaggle data (`43,862` orders).
- **Versioned artifacts (`.joblib`) & Cloud Guards:** Every `POST /api/v1/ml/experiments` run persists an immutable `.joblib` pipeline confined inside `artifacts/models/` (path-traversal guarded in `load_model_pipeline`) and records metadata in `PostgresStore` or FIFO `InMemoryStore` (which deletes evicted `.joblib` files from disk). In `DEPLOY_MODE=cloud`, training enforces `n_jobs=1` and a concurrency semaphore, while the UI Multi-Seed study is capped at 5 seeds.

---

## 4. Multi-Seed Stability and Overfitting Diagnostics

In **Tab 3 (Machine Learning)** of `app/dashboard.py`:
- **Overfitting Chart (`Train` vs. `Validation` vs. `Test` F1):** Close bars indicate healthy generalization; a steep drop from Train to Test flags memorization.
- **Multi-Seed Stability Study (e.g., `42, 7, 123`):** Computes mean and standard deviation of `PR-AUC (Test)` and `F1 (Test)` across splits, identifying both the highest average performer and the lowest-variance algorithm.

---

## 5. LLM Agent Runtime Parameters (Local Ollama & Cloud BYOK)

Unlike tabular ML models, LLMs operate with frozen weights at runtime under a unified `LLMProvider` protocol:
- **Local Mode (`OllamaAdapter` with `qwen2.5:3b`):** `temperature = 0.0`, grammar-constrained **Structured JSON Schema** (`format`), `num_ctx = 4096`, `keep_alive = "30m"`, and persistent HTTP Keep-Alive (`httpx.Client`).
- **Cloud / BYOK Mode (`OpenAICompatibleAdapter` for `Gemini`, `OpenAI`, `Groq` and `AnthropicAdapter` for `Claude`):** keys are verified once via `/v1/models` (with dynamic allowed-model discovery for the sidebar dropdown), sealed in RAM inside `LLMSessionVault` (`Fernet` + opaque token + `1200s` sliding TTL), and handled with wrapped JSON extraction, consecutive-role normalization, and **automatic retry (`_post_json_with_retry`, `1.5s`/`3.0s` backoff)** against transient `503`/`429`/5xx spikes and network timeouts.
- **Shared Deterministic Scaffolding:** Bounded Conversational Window (`max_history_messages = 6`), `Context Resolver`, `Time Resolver`, and `QueryFunnel` (`SELECT` + `WHERE` + `GROUP BY` + schema warnings).
