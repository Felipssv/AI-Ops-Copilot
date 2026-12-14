# AI Ops Copilot — Data Dictionary, Delay Rules, and Synthetic Generation

> **Status:** Consolidated Data Specification (12-Column Schema)  
> **Version:** 1.1.0  
> **Unit of Analysis:** 1 row = 1 delivery order (`order_id`)  
> **Storage Format:** UTF-8 CSV (`data/generated/` and `data/samples/`)

---

## 1. Formal Mathematical Definition of Delay

Each order contains estimated durations known at creation time ($t_0$) and actual durations observed only after delivery completion.

### 1.1. Time Equations and Delay Criterion

Let:
- $T_{\text{prep\_est}}$ (`estimated_prep_minutes`): estimated preparation time (minutes).
- $T_{\text{deliv\_est}}$ (`estimated_delivery_minutes`): estimated delivery time (minutes).
- $T_{\text{prep\_act}}$ (`actual_prep_minutes`): observed actual preparation time (minutes).
- $T_{\text{deliv\_act}}$ (`actual_delivery_minutes`): observed actual delivery time (minutes).
- $\tau$ (`late_tolerance_minutes`): configurable operational tolerance (default: $\tau = 5\text{ minutes}$).

Total promised time at order creation:

$$
T_{\text{promised}} = T_{\text{prep\_est}} + T_{\text{deliv\_est}}
$$

Total actual elapsed time:

$$
T_{\text{actual}} = T_{\text{prep\_act}} + T_{\text{deliv\_act}}
$$

An order is classified as **late** (`is_late = True`) if and only if total actual time exceeds total promised time plus tolerance $\tau$:

$$
\text{is\_late} = \begin{cases} 
\text{True}, & \text{if } T_{\text{actual}} > T_{\text{promised}} + \tau \\
\text{False}, & \text{otherwise } (T_{\text{actual}} \le T_{\text{promised}} + \tau)
\end{cases}
$$

---

## 2. Main Dataset Schema (12 Required CSV Columns)

| Column | Logical Type | Pandas Type | Domain / Constraints | Required | Used in ML? | Description |
|---|---|---|---|---|---|---|
| `order_id` | `string` | `str` | Unique per dataset (e.g., `"ORD-000001"`) | Yes | **No** (ID) | Unique order identifier. |
| `created_at` | `datetime` | `datetime64[ns]` | ISO-8601 (`YYYY-MM-DDTHH:MM:SS`) | Yes | **Indirect** (extract hour/day) | Order creation timestamp ($t_0$). |
| `region` | `category` | `str` | `{"north", "south", "east", "west", "central"}` | Yes | **Yes** (Categorical feature) | Delivery geographic zone (in the Kaggle adapter, derived from the cardinal quadrant relative to each city's median centroid). |
| `order_category` | `category` | `str` | `{"meal", "snack", "drinks", "buffet"}` | Yes | **Yes** (Categorical feature) | Food order category (`Type_of_order` in the Kaggle dataset). |
| `vehicle_type` | `category` | `str` | `{"motorcycle", "scooter", "electric_scooter", "bicycle"}` | Yes | **Yes** (Categorical feature) | Delivery vehicle type (`Type_of_vehicle`). |
| `weather_condition` | `category` | `str` | `{"sunny", "cloudy", "windy", "fog", "stormy", "sandstorms"}` | Yes | **Yes** (Categorical feature) | Weather condition at order time (`Weatherconditions`). |
| `order_value` | `decimal` | `float64` | $> 0.0$ (up to `10000.0`) | Yes | **Yes** (Numeric feature) | Total monetary value of the order. |
| `estimated_prep_minutes` | `integer` | `int64` | Integer $\in [1, 180]$ | Yes | **Yes** (Numeric feature) | Estimated preparation duration at creation (minutes). |
| `estimated_delivery_minutes` | `integer` | `int64` | Integer $\in [1, 180]$ | Yes | **Yes** (Numeric feature) | Estimated delivery duration at creation (minutes). |
| `actual_prep_minutes` | `integer` | `int64` | Integer $\in [1, 360]$ | Yes* | **NO (Forbidden — Leakage)** | Observed actual preparation duration (minutes). |
| `actual_delivery_minutes` | `integer` | `int64` | Integer $\in [1, 360]$ | Yes* | **NO (Forbidden — Leakage)** | Observed actual delivery duration (minutes). |
| `is_late` | `boolean` | `bool` | `{True, False}` | Yes* | **Target ($y$)** | Binary delay label per $T_{\text{actual}} > T_{\text{promised}} + \tau$. |

*\*Note: `actual_prep_minutes`, `actual_delivery_minutes`, and `is_late` are required in historical datasets for analytics and supervised training/evaluation, but do NOT exist in online inference payloads (`POST /api/v1/ml/predict`).*

---

## 3. Derived Attributes (Feature Engineering & Analytics)

| Derived Attribute | Type | Derivation Rule | Domain | Allowed Usage |
|---|---|---|---|---|
| `hour_of_day` | `int` | `created_at.dt.hour` | $0 \dots 23$ | Operational analytics (`compare_groups`) and ML Feature ($X$). |
| `day_of_week` | `int` | `created_at.dt.day_of_week` (Monday = `0`, Sunday = `6`) | $0 \dots 6$ | Operational analytics and ML Feature ($X$). |
| `is_weekend` | `bool` | `day_of_week in {5, 6}` | `{True, False}` | Operational analytics and ML Feature ($X$). |
| `promised_total_minutes` | `int` | `estimated_prep_minutes + estimated_delivery_minutes` | $\ge 2$ | Operational analytics. |
| `actual_total_minutes` | `int` | `actual_prep_minutes + actual_delivery_minutes` | $\ge 2$ | Historical operational analytics **only** (Forbidden in $X$). |
| `delay_minutes` | `int` | `actual_total_minutes - promised_total_minutes` | $\mathbb{Z}$ | Historical operational analytics **only** (Forbidden in $X$). |

---

## 4. Strict Data Leakage Prevention Policy

> [!CAUTION]
> **ML Golden Rule:** Predictions run at instant $t_0$ (`created_at`). No post-event information generated at $t > t_0$ may enter the feature matrix $X$.

| Variable Group | Columns | Security Rule |
|---|---|---|
| **Allowed Input Features ($X$ — 10 features)** | `hour_of_day`, `day_of_week`, `is_weekend`, `region`, `order_category`, `vehicle_type`, `weather_condition`, `order_value`, `estimated_prep_minutes`, `estimated_delivery_minutes` | Validated by `OrderPredictionFeatures` during training and inference. |
| **Target Variable ($y$)** | `is_late` | Used strictly as supervised label vector. |
| **Blocked Columns (Post-Event / IDs)** | `order_id`, `created_at` (raw), `actual_prep_minutes`, `actual_delivery_minutes`, `actual_total_minutes`, `delay_minutes` | Dropped before `ColumnTransformer`. Unit tests prove mutating `actual_*` columns has zero effect on $X$. |

### Preprocessing Order
1. **Split First:** Stratified `70%` Train / `15%` Validation / `15%` Test split before any scaling or encoding.
2. **Fit on Train Only:** `StandardScaler` and `OneHotEncoder(handle_unknown="ignore")` fit exclusively on $X_{\text{train}}$.
3. **Transform Independently:** $X_{\text{val}}$ and $X_{\text{test}}$ only run `.transform()`.

---

## 5. Upload Security & Data Quality Rules (`data.ingestion` & `data.validation`)

0. **Level 0 — Pre-Disk Upload Hardening (`inspect_uploaded_csv_bytes`):**
   - Rejects path traversal, non-`.csv` extensions, disallowed MIME types, empty payloads, `\x00` null bytes, non-UTF-8 text, and disguised binary/script headers (`MZ`, `\x7fELF`, `PK\x03\x04`, `%PDF`, PNG/JPEG/GIF, HTML, `<script`, `<?php`, `#!/`).
   - Enforces `<= 50` columns, rejects duplicate headers, drops extra columns silently via `usecols`, and inspects all **12 official columns** (`<= 128` chars/cell, no HTML/`<script>`/`javascript:`, no formula prefixes in text fields, valid numeric values in numeric columns, and allowed booleans in `is_late`).
   - Caps streaming upload at **10 MB** / **10,000 rows** in cloud mode (`25 MB` / `100,000` local), truncating larger valid CSVs at the last complete `\n` with an explicit API/UI `warning`.
1. **Level 1 — Structural Check (Blocking):** UTF-8 readable CSV containing all **12 required columns**. Missing columns raise `INVALID_FILE_FORMAT`.
2. **Level 2 — Vectorized Row-Level Rules (6 checks):**
   - `missing_values`: `null`, `NaN`, or blank string in any required column.
   - `duplicate_order_id`: repeated `order_id`.
   - `invalid_datetime`: unparseable `created_at`.
   - `unknown_category`: invalid values in `region`, `order_category`, `vehicle_type`, or `weather_condition`.
   - `out_of_range`: `order_value <= 0`, estimated minutes $\notin [1, 180]$, actual minutes $\notin [1, 360]$.
   - `inconsistent_late_flag`: `is_late` inconsistent with $T_{\text{actual}} > T_{\text{promised}} + \tau$.
3. **Level 3 — Approval Threshold:** Requires $\ge 100$ valid records and $\le 20\%$ invalid rate.

---

## 6. Synthetic Data Generator & Kaggle ETL Adapter

- **Synthetic Generator (`src/ai_ops_copilot/data/generator/synthetic_generator.py`):** Deterministic via `numpy.random.default_rng(random_seed)`, modeling lunch/dinner peaks, weekend congestion, category prep profiles (`meal`, `snack`, `drinks`, `buffet`), vehicle speed shifts (`motorcycle`, `scooter`, `electric_scooter`, `bicycle`), and weather penalties (`sunny` through `stormy`/`sandstorms`).
- **Kaggle Real-World Adapter (`scripts/adapt_food_delivery_dataset.py`):** Converts the 45k Kaggle Food Delivery dataset (`43,862` valid records) into the official 12-column schema, deriving all 5 geographic regions (`central`, `north`, `south`, `east`, `west`) from each city's median `(lat, lon)` centroid extracted from `Delivery_person_ID`.
