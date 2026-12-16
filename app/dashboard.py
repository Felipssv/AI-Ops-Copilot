import os
from typing import Any

from dotenv import load_dotenv
import altair as alt
import httpx
import pandas as pd
import streamlit as st

load_dotenv()
DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000/api/v1")
DEPLOY_MODE = os.getenv("DEPLOY_MODE", "local").strip().lower()

_PROVIDER_OPTIONS: dict[str, tuple[str, str]] = {
    "Ollama (Local)": ("ollama", "qwen2.5:3b"),
    "Google Gemini (API Key)": ("gemini", "gemini-flash-latest"),
    "Anthropic Claude (API Key)": ("claude", "claude-3-5-haiku-latest"),
    "OpenAI (API Key)": ("openai", "gpt-4o-mini"),
    "Groq (API Key)": ("groq", "llama-3.3-70b-versatile"),
}

_CSV_TEMPLATE_SAMPLE = (
    "order_id,created_at,region,order_category,vehicle_type,weather_condition,order_value,"
    "estimated_prep_minutes,estimated_delivery_minutes,actual_prep_minutes,actual_delivery_minutes,is_late\n"
    "ORD-000001,2026-01-15T19:15:00,central,meal,motorcycle,sunny,120.00,20,25,22,24,False\n"
    "ORD-000002,2026-01-15T19:30:00,south,snack,scooter,stormy,45.50,12,20,18,32,True\n"
)

st.set_page_config(
    page_title="AI Ops Copilot",
    layout="wide",
)


def _request(
    method: str,
    base_url: str,
    path: str,
    timeout: float = 120.0,
    **kwargs: Any,
) -> dict[str, Any] | list[Any] | None:
    url = f"{base_url.rstrip('/')}{path}"
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.request(method, url, **kwargs)
        if resp.status_code >= 400:
            try:
                payload = resp.json()
            except ValueError:
                st.error(f"[{resp.status_code}] {resp.text[:300]}")
                return None
            if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
                err = payload["error"]
                details = err.get("details") if isinstance(err.get("details"), dict) else {}
                extra_parts: list[str] = []
                if details.get("status_code"):
                    extra_parts.append(f"HTTP {details['status_code']}")
                if details.get("reason"):
                    extra_parts.append(str(details["reason"])[:220])
                extra_suffix = f" ({' — '.join(extra_parts)})" if extra_parts else ""
                st.error(
                    f"[{err.get('code', resp.status_code)}] "
                    f"{err.get('message', resp.text[:300])}{extra_suffix}"
                )
            elif isinstance(payload, dict) and "detail" in payload:
                st.error(f"[{resp.status_code}] {payload['detail']}")
            else:
                st.error(f"[{resp.status_code}] {resp.text[:300]}")
            return None
        return resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        st.error(f"Erro de comunicação com a API ({url}): {exc}")
        return None


st.title("AI Ops Copilot — Operações de Entrega, ML & Agente IA")

with st.sidebar:
    st.header("Configuração")
    if DEPLOY_MODE == "cloud":
        api_url = DEFAULT_API_URL
        st.caption("Modo Cloud: API interna bloqueada para segurança.")
    else:
        api_url = st.text_input("URL da API", value=DEFAULT_API_URL)

    api_health = _request("GET", api_url, "/health")
    is_cloud_api = (
        DEPLOY_MODE == "cloud"
        or (isinstance(api_health, dict) and api_health.get("deploy_mode") == "cloud")
    )
    max_rows_limit = (
        int(api_health.get("max_upload_rows", 10000))
        if isinstance(api_health, dict)
        else (10000 if is_cloud_api else 100000)
    )
    max_mb_limit = (
        api_health.get("max_upload_mb", 10.0 if is_cloud_api else 25.0)
        if isinstance(api_health, dict)
        else (10.0 if is_cloud_api else 25.0)
    )
    has_active_model = bool(
        (isinstance(api_health, dict) and api_health.get("has_active_model"))
        or st.session_state.get("last_experiment")
    )

    if isinstance(api_health, dict):
        storage_label = (
            "PostgreSQL"
            if api_health.get("storage_backend") == "postgres"
            else "Memória da Sessão (Sem Banco)"
        )
        st.success(f"API FastAPI: Online ({storage_label})")
    else:
        st.warning("API FastAPI: Offline")

    st.divider()
    st.subheader("Provedor de IA (LLM)")
    provider_labels = list(_PROVIDER_OPTIONS.keys())
    default_provider_idx = 1 if is_cloud_api else 0
    selected_provider_label = st.selectbox(
        "Escolha como rodar o Agente",
        options=provider_labels,
        index=default_provider_idx,
        key="llm_provider_label",
    )
    provider_id, default_model = _PROVIDER_OPTIONS[selected_provider_label]
    if st.session_state.get("_last_provider_id") != provider_id or "llm_model_input" not in st.session_state:
        st.session_state["_last_provider_id"] = provider_id
        st.session_state["llm_model_input"] = default_model

    if provider_id == "ollama":
        llm_model = st.text_input("Modelo", key="llm_model_input")
        if is_cloud_api:
            st.warning(
                "Ollama local (localhost) não é acessível a partir do servidor em nuvem. "
                "Escolha Gemini, Claude, OpenAI ou Groq para testar online, ou rode o projeto localmente."
            )
        llm_headers: dict[str, str] = {
            "X-LLM-Provider": "ollama",
            "X-LLM-Model": llm_model.strip() or default_model,
        }
    else:
        active_session = st.session_state.get("llm_session")
        sess_status: dict[str, Any] | None = None
        is_connected = isinstance(active_session, dict) and active_session.get("provider") == provider_id
        if is_connected and isinstance(active_session, dict):
            raw_status = _request(
                "GET",
                api_url,
                "/llm/session",
                headers={"X-LLM-Session-Token": active_session["token"]},
                timeout=10.0,
            )
            if isinstance(raw_status, dict) and raw_status.get("active"):
                sess_status = raw_status
            else:
                st.session_state.pop("llm_session", None)
                active_session = None
                is_connected = False
                st.warning("Sua sessão BYOK expirou ou foi revogada. Conecte sua API Key novamente.")

        if is_connected and isinstance(active_session, dict):
            avail_models = active_session.get("available_models")
            if isinstance(avail_models, list) and avail_models:
                model_options = [str(m) for m in avail_models if str(m).strip()]
                current_m = str(active_session.get("model_name") or default_model)
                if current_m and current_m not in model_options:
                    model_options.insert(0, current_m)
                sel_key = f"llm_model_select_{provider_id}"
                if st.session_state.get(sel_key) not in model_options:
                    st.session_state[sel_key] = model_options[0]
                llm_model = st.selectbox("Modelo", options=model_options, key=sel_key)
            else:
                llm_model = st.text_input("Modelo", key="llm_model_input")
            rem_s = int((sess_status or {}).get("remaining_seconds", 0))
            ttl_label = f"{rem_s}s" if rem_s < 60 else f"~{max(1, round(rem_s / 60))} min"
            st.success(
                f"Conectado: {provider_id.upper()} ({active_session['key_hint']}) — expira em {ttl_label}"
            )
            st.caption(
                "API Key validada e selada com criptografia efêmera na RAM do servidor. "
                "O navegador mantém apenas um token opaco temporário."
            )
            if st.button("Desconectar / Revogar Chave", width="stretch"):
                _request(
                    "DELETE",
                    api_url,
                    "/llm/session",
                    headers={"X-LLM-Session-Token": active_session["token"]},
                    timeout=10.0,
                )
                st.session_state.pop("llm_session", None)
                st.rerun()
            llm_headers = {
                "X-LLM-Session-Token": active_session["token"],
                "X-LLM-Model": llm_model.strip() or active_session["model_name"],
            }
        else:
            if isinstance(active_session, dict) and active_session.get("provider"):
                st.caption(
                    f"Sessão anterior ativa em {str(active_session['provider']).upper()} "
                    f"({active_session.get('key_hint', '****')}). Conectar aqui substituirá a anterior."
                )
            with st.form("byok_connect_form", clear_on_submit=True):
                form_model = st.text_input(
                    "Modelo",
                    value=st.session_state.get("llm_model_input", default_model),
                )
                raw_api_key = st.text_input(
                    f"Sua API Key ({provider_id.upper()})",
                    type="password",
                    placeholder="Cole uma única vez para validar e gerar token",
                )
                connect_clicked = st.form_submit_button("Validar e Conectar", width="stretch")

            if connect_clicked:
                clean_key = raw_api_key.strip()
                clean_model = form_model.strip() or default_model
                if not clean_key:
                    st.warning("Informe uma API Key válida antes de conectar.")
                else:
                    if isinstance(active_session, dict) and active_session.get("token"):
                        _request(
                            "DELETE",
                            api_url,
                            "/llm/session",
                            headers={"X-LLM-Session-Token": active_session["token"]},
                            timeout=10.0,
                        )
                        st.session_state.pop("llm_session", None)
                    created_sess = _request(
                        "POST",
                        api_url,
                        "/llm/session",
                        timeout=20.0,
                        json={
                            "provider": provider_id,
                            "model_name": clean_model,
                            "api_key": clean_key,
                        },
                    )
                    if isinstance(created_sess, dict) and created_sess.get("session_token"):
                        st.session_state["llm_model_input"] = created_sess.get("model_name", clean_model)
                        st.session_state["llm_session"] = {
                            "token": created_sess["session_token"],
                            "provider": created_sess["provider"],
                            "model_name": created_sess["model_name"],
                            "available_models": created_sess.get("available_models", []),
                            "key_hint": created_sess["key_hint"],
                            "expires_at": created_sess["expires_at"],
                        }
                        st.rerun()
            st.caption(
                "Segurança (BYOK): sua chave é validada uma única vez, selada com criptografia efêmera na RAM do servidor "
                "(TTL automático) e removida imediatamente do navegador."
            )
            llm_headers = {
                "X-LLM-Provider": provider_id,
                "X-LLM-Model": st.session_state.get("llm_model_input", default_model),
            }

    agent_health = _request("GET", api_url, "/agent/health", headers=llm_headers)
    if isinstance(agent_health, dict) and agent_health.get("available"):
        st.success(f"IA ({agent_health.get('provider', provider_id)} / {agent_health.get('model_name')}): Pronta")
    elif isinstance(agent_health, dict):
        reason = agent_health.get("reason") or "Indisponível"
        st.warning(f"IA ({provider_id}): {reason}")

    st.divider()
    datasets = _request("GET", api_url, "/datasets") or []
    dataset_ids = [d["dataset_id"] for d in datasets] if isinstance(datasets, list) else []
    selected_dataset = st.selectbox(
        "Dataset Ativo",
        options=dataset_ids,
        index=0 if dataset_ids else None,
        placeholder="Nenhum dataset carregado",
    )
    selected_ds_meta = next(
        (d for d in datasets if isinstance(d, dict) and d.get("dataset_id") == selected_dataset),
        None,
    )
    is_selected_validated = bool(
        selected_ds_meta and selected_ds_meta.get("validation_status") == "validated"
    )

    if not is_cloud_api:
        st.divider()
        with st.expander("Telemetria & Concorrência", expanded=False):
            if st.button("Consultar telemetria", key="refresh_runtime_metrics", width="stretch"):
                snapshot = _request("GET", api_url, "/metrics/runtime", timeout=5.0)
                if isinstance(snapshot, dict):
                    st.session_state["runtime_metrics_snapshot"] = snapshot

            rt = st.session_state.get("runtime_metrics_snapshot")
            if isinstance(rt, dict):
                mem = rt.get("memory", {})
                conc = rt.get("concurrency", {})
                traffic = rt.get("traffic", {})
                lat = rt.get("latency_ms", {})
                res = rt.get("resources", {})
                rejections = traffic.get("rejection_reasons", {})
                total_429 = int(traffic.get("status_counts", {}).get("429", 0))

                limit_mb = mem.get("limit_mb")
                rss_line = f"{mem.get('rss_mb', 0.0):.1f} MB (pico {mem.get('peak_rss_mb', 0.0):.1f} MB)"
                if limit_mb:
                    rss_line += f" · {mem.get('utilization_pct', 0.0):.1f}% de {int(limit_mb)} MB"

                st.caption(f"RAM: {rss_line}")
                st.caption(
                    f"Concorrência: em voo {conc.get('in_flight_requests', 0)} "
                    f"(máx {conc.get('max_in_flight_requests', 0)}) | "
                    f"Treino {'ocupado' if conc.get('train_busy') else 'livre'} | "
                    f"Benchmark {'ocupado' if conc.get('benchmark_busy') else 'livre'}"
                )
                st.caption(
                    f"Recursos: sessões BYOK {res.get('active_byok_sessions', 0)} | "
                    f"datasets {res.get('datasets_in_store', 0)} | modelos {res.get('models_in_store', 0)}"
                )
                st.caption(
                    f"Resiliência: latência P95 {lat.get('p95', 0.0):.1f} ms | "
                    f"429 {total_429} (treino {rejections.get('train_busy', 0)}, "
                    f"bench {rejections.get('benchmark_busy', 0)}, rate {rejections.get('session_rate_limited', 0)}) | "
                    f"retries BYOK {traffic.get('llm_transient_retries', 0)}"
                )
            else:
                st.caption("Clique acima para consultar RAM, semáforos, latência P95 e rejeições 429 sob demanda.")

tab_data, tab_analytics, tab_ml, tab_agent, tab_bench = st.tabs(
    [
        "1. Datasets & Qualidade",
        "2. Analytics Operacional",
        "3. Machine Learning",
        "4. Copiloto (Agente IA)",
        "5. Benchmark (30 Perguntas)",
    ]
)

with tab_data:
    upload_notice = st.session_state.pop("last_upload_notice", None)
    if isinstance(upload_notice, dict):
        st.success(f"CSV importado: {upload_notice['dataset_id']} ({upload_notice['records']} registros)")
        if upload_notice.get("truncated") and upload_notice.get("warning"):
            st.warning(upload_notice["warning"])

    if not dataset_ids:
        st.warning(
            "Nenhum banco de dados ou dataset carregado ainda. "
            "Para utilizar o Analytics, o Machine Learning e o Copiloto IA, você precisa primeiro "
            "**enviar o seu arquivo CSV** ao lado, **gerar um dataset sintético** para testes "
            "ou configurar um **PostgreSQL (`POSTGRES_DSN`)** no ambiente.",
            icon=":material/database:",
        )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Gerar Dataset Sintético")
        n_orders = st.number_input(
            "Número de pedidos",
            min_value=100,
            max_value=max_rows_limit,
            value=min(2000, max_rows_limit),
            step=500,
        )
        seed = st.number_input("Random Seed", min_value=0, value=42, step=1)
        tolerance = st.number_input("Tolerância de atraso (min)", min_value=0, max_value=60, value=5)
        if st.button("Gerar Dataset", type="primary"):
            res = _request(
                "POST",
                api_url,
                "/datasets/generate",
                json={
                    "number_of_orders": int(n_orders),
                    "random_seed": int(seed),
                    "late_tolerance_minutes": int(tolerance),
                },
            )
            if res:
                st.success(f"Dataset criado: {res['dataset_id']} ({res['records']} registros)")
                st.rerun()

    with col2:
        if is_cloud_api:
            st.caption("Ambiente público de demonstração: não envie dados reais sensíveis ou confidenciais.")
        st.subheader("Importar CSV Externo")
        st.caption(
            f"Aceita apenas arquivos `.csv` UTF-8 válidos (limite de {float(max_mb_limit):g} MB e {max_rows_limit:,} linhas; "
            "arquivos maiores são cortados automaticamente com aviso), com verificação contra binários disfarçados e fórmulas maliciosas."
        )
        st.download_button(
            "Baixar Modelo CSV (12 colunas)",
            data=_CSV_TEMPLATE_SAMPLE,
            file_name="modelo_pedidos_ai_ops_copilot.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Escolha um arquivo CSV de pedidos", type=["csv"])
        if uploaded is not None and st.button("Enviar CSV"):
            read_limit = int(float(max_mb_limit) * 1024 * 1024) + 1024
            uploaded.seek(0)
            upload_payload = uploaded.read(read_limit)
            res = _request(
                "POST",
                api_url,
                "/datasets",
                files={"file": (uploaded.name, upload_payload, "text/csv")},
            )
            if isinstance(res, dict):
                st.session_state["last_upload_notice"] = {
                    "dataset_id": res["dataset_id"],
                    "records": res["records"],
                    "truncated": bool(res.get("truncated")),
                    "warning": res.get("warning"),
                }
                st.rerun()

    st.divider()
    if selected_dataset:
        st.subheader(f"Validação do Dataset `{selected_dataset}`")
        if st.button("Executar Validação de Qualidade"):
            report = _request("POST", api_url, f"/datasets/{selected_dataset}/validate")
            if report:
                st.json(report)
                st.rerun()
        ds_info = _request("GET", api_url, f"/datasets/{selected_dataset}")
        if isinstance(ds_info, dict):
            st.write(
                f"**Status:** `{ds_info['validation_status']}` | "
                f"**Total:** {ds_info['total_records']} | "
                f"**Válidos:** {ds_info['valid_records']} | "
                f"**Inválidos:** {ds_info['invalid_records']}"
            )

with tab_analytics:
    if not selected_dataset:
        st.info("Selecione ou gere um dataset validado na barra lateral.")
    elif not is_selected_validated:
        st.warning(
            "O dataset ativo ainda não foi validado. Acesse '1. Datasets & Qualidade' e clique em 'Executar Validação de Qualidade'."
        )
    else:
        overview = _request("GET", api_url, "/analytics/overview", params={"dataset_id": selected_dataset})
        if isinstance(overview, dict):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total de Pedidos", overview["total_orders"])
            m2.metric("Taxa de Atraso", f"{overview['late_rate'] * 100:.2f}%")
            m3.metric("Ticket Médio", f"R$ {overview['avg_order_value']:.2f}")
            m4.metric("Atraso Médio", f"{overview['avg_delay_minutes']:.2f} min")

            st.subheader("Comparação por Grupo")
            c1, c2 = st.columns(2)
            group_by = c1.selectbox(
                "Agrupar por",
                [
                    "region",
                    "order_category",
                    "vehicle_type",
                    "weather_condition",
                    "hour_of_day",
                    "day_of_week",
                    "is_weekend",
                ],
            )
            metric = c2.selectbox(
                "Métrica",
                [
                    "late_rate",
                    "order_count",
                    "avg_total_minutes",
                    "avg_delivery_minutes",
                    "avg_prep_minutes",
                    "avg_order_value",
                    "avg_delay_minutes",
                ],
            )
            cmp = _request(
                "GET",
                api_url,
                "/analytics/groups",
                params={"dataset_id": selected_dataset, "group_by": group_by, "metric": metric},
            )
            if isinstance(cmp, dict) and cmp.get("results"):
                df_cmp = pd.DataFrame(cmp["results"])
                st.bar_chart(df_cmp.set_index("group")["value"])
                st.dataframe(df_cmp, width="stretch")

with tab_ml:
    if not selected_dataset:
        st.info("Selecione e valide um dataset para treinar modelos de Machine Learning.")
    elif not is_selected_validated:
        st.warning(
            "O dataset ativo ainda não foi validado. Acesse '1. Datasets & Qualidade' e clique em 'Executar Validação de Qualidade'."
        )
    else:
        st.subheader("Treinamento Comparativo (Baseline vs. 6 Algoritmos)")
        c_seed1, c_seed2 = st.columns(2)
        with c_seed1:
            ml_seed = st.number_input("Seed do Experimento Único", min_value=0, value=42, step=1, key="ml_seed")
            if st.button("Treinar Modelos (1 Seed)", type="primary"):
                exp = _request(
                    "POST",
                    api_url,
                    "/ml/experiments",
                    json={"dataset_id": selected_dataset, "random_seed": int(ml_seed)},
                )
                if exp:
                    st.session_state["last_experiment"] = exp

        with c_seed2:
            seeds_text = st.text_input("Seeds para Estudo de Estabilidade (máx. 5, separadas por vírgula)", value="42, 7, 123")
            if st.button("Comparar Múltiplas Seeds"):
                parsed_seeds = [int(s.strip()) for s in seeds_text.split(",") if s.strip().isdigit()]
                if len(parsed_seeds) > 5:
                    st.warning("Limite máximo de 5 seeds por comparação; executando apenas as 5 primeiras.")
                    parsed_seeds = parsed_seeds[:5]
                multi_exps = []
                for s in parsed_seeds:
                    exp_s = _request(
                        "POST",
                        api_url,
                        "/ml/experiments",
                        json={"dataset_id": selected_dataset, "random_seed": s},
                    )
                    if exp_s:
                        multi_exps.append(exp_s)
                if multi_exps:
                    st.session_state["seed_experiments"] = multi_exps
                    st.session_state["last_experiment"] = multi_exps[-1]

        exp = st.session_state.get("last_experiment")
        if isinstance(exp, dict):
            st.success(f"Modelo Vencedor (Seed {exp['random_seed']}): `{exp['selected_model_name']}`")
            rows = []
            split_rows = []
            for ev in [exp["baseline_evaluation"], *exp["candidate_evaluations"]]:
                tr = ev["train_metrics"]
                va = ev["validation_metrics"]
                tm = ev["test_metrics"]
                rows.append(
                    {
                        "Modelo": ev["model_name"],
                        "PR-AUC (Val)": va["pr_auc"],
                        "F1 (Val)": va["f1_score"],
                        "Accuracy (Test)": tm["accuracy"],
                        "Precision (Test)": tm["precision"],
                        "Recall (Test)": tm["recall"],
                        "F1 (Test)": tm["f1_score"],
                        "PR-AUC (Test)": tm["pr_auc"],
                        "ROC-AUC (Test)": tm["roc_auc"],
                    }
                )
                for split_name, m_val in (("Treino", tr["f1_score"]), ("Validação", va["f1_score"]), ("Teste", tm["f1_score"])):
                    split_rows.append({"Modelo": ev["model_name"], "Partição": split_name, "F1-Score": m_val})

            df_models = pd.DataFrame(rows)
            st.dataframe(df_models, width="stretch")

            g1, g2 = st.columns(2)
            with g1:
                st.markdown("**Desempenho no Teste (F1 vs PR-AUC vs Recall)**")
                df_melt = df_models.melt(
                    id_vars=["Modelo"],
                    value_vars=["F1 (Test)", "PR-AUC (Test)", "Recall (Test)", "Precision (Test)"],
                    var_name="Métrica",
                    value_name="Valor",
                )
                chart_metrics = (
                    alt.Chart(df_melt)
                    .mark_bar()
                    .encode(
                        x=alt.X("Modelo:N", sort="-y"),
                        y=alt.Y("Valor:Q", scale=alt.Scale(domain=[0, 1])),
                        color="Métrica:N",
                        xOffset="Métrica:N",
                        tooltip=["Modelo", "Métrica", "Valor"],
                    )
                    .properties(height=320)
                )
                st.altair_chart(chart_metrics, width="stretch")

            with g2:
                st.markdown("**Diagnóstico de Overfitting (F1: Treino vs Validação vs Teste)**")
                df_splits = pd.DataFrame(split_rows)
                chart_splits = (
                    alt.Chart(df_splits)
                    .mark_bar()
                    .encode(
                        x=alt.X("Modelo:N"),
                        y=alt.Y("F1-Score:Q", scale=alt.Scale(domain=[0, 1])),
                        color="Partição:N",
                        xOffset="Partição:N",
                        tooltip=["Modelo", "Partição", "F1-Score"],
                    )
                    .properties(height=320)
                )
                st.altair_chart(chart_splits, width="stretch")

        seed_exps = st.session_state.get("seed_experiments")
        if isinstance(seed_exps, list) and len(seed_exps) > 1:
            st.divider()
            st.subheader("Comparação Multi-Seed (Estabilidade dos Algoritmos)")
            seed_rows = []
            for e in seed_exps:
                s_val = e["random_seed"]
                for ev in [e["baseline_evaluation"], *e["candidate_evaluations"]]:
                    seed_rows.append(
                        {
                            "Seed": str(s_val),
                            "Modelo": ev["model_name"],
                            "F1 (Test)": ev["test_metrics"]["f1_score"],
                            "PR-AUC (Test)": ev["test_metrics"]["pr_auc"],
                        }
                    )
            df_seeds = pd.DataFrame(seed_rows)

            sc_left, sc_right = st.columns(2)
            with sc_left:
                st.markdown("**Variação do PR-AUC por Seed**")
                chart_pr = (
                    alt.Chart(df_seeds)
                    .mark_line(point=True)
                    .encode(
                        x="Seed:O",
                        y=alt.Y("PR-AUC (Test):Q", scale=alt.Scale(zero=False)),
                        color="Modelo:N",
                        tooltip=["Modelo", "Seed", "PR-AUC (Test)", "F1 (Test)"],
                    )
                    .properties(height=300)
                )
                st.altair_chart(chart_pr, width="stretch")

            with sc_right:
                st.markdown("**Resumo Estatístico (Média e Desvio-Padrão entre Seeds)**")
                summary_df = (
                    df_seeds.groupby("Modelo")[["F1 (Test)", "PR-AUC (Test)"]]
                    .agg(["mean", "std"])
                    .round(4)
                )
                summary_df.columns = ["F1 Média", "F1 Desvio", "PR-AUC Média", "PR-AUC Desvio"]
                summary_df = summary_df.sort_values("PR-AUC Média", ascending=False)
                st.dataframe(summary_df, width="stretch")

                best_avg = summary_df.index[0]
                candidates_only = summary_df.drop(index=["dummy_baseline"], errors="ignore")
                most_stable = candidates_only["PR-AUC Desvio"].idxmin()
                st.info(
                    f"**Conclusão Multi-Seed:** Maior PR-AUC médio = `{best_avg}` ({summary_df.loc[best_avg, 'PR-AUC Média']:.4f}) | "
                    f"Mais estável (menor desvio) = `{most_stable}` (±{candidates_only.loc[most_stable, 'PR-AUC Desvio']:.4f})"
                )

        st.divider()
        st.subheader("Simulador de Risco de Atraso")
        if not has_active_model:
            st.info(
                "Treine um modelo acima ('Treinar Modelos (1 Seed)') para habilitar o simulador de risco de atraso."
            )
        sc1, sc2, sc3, sc4 = st.columns(4)
        hour = sc1.slider("Hora do dia", 0, 23, 19)
        dow = sc2.slider("Dia da semana (0=Seg..6=Dom)", 0, 6, 5)
        reg = sc3.selectbox("Região", ["central", "north", "south", "east", "west"])
        cat = sc4.selectbox("Categoria do Pedido", ["meal", "snack", "drinks", "buffet"])

        sc5, sc6, sc7, sc8, sc9 = st.columns(5)
        veh = sc5.selectbox(
            "Tipo de Veículo",
            ["motorcycle", "scooter", "electric_scooter", "bicycle"],
        )
        weather = sc6.selectbox(
            "Condição Climática",
            ["sunny", "cloudy", "windy", "fog", "stormy", "sandstorms"],
        )
        val = sc7.number_input("Valor do pedido (R$)", min_value=1.0, value=120.0)
        prep = sc8.number_input("Preparo estimado (min)", min_value=1, max_value=180, value=25)
        deliv = sc9.number_input("Entrega estimada (min)", min_value=1, max_value=180, value=25)

        if st.button("Prever Risco de Atraso"):
            pred = _request(
                "POST",
                api_url,
                "/ml/predict",
                json={
                    "features": {
                        "hour_of_day": int(hour),
                        "day_of_week": int(dow),
                        "region": reg,
                        "order_category": cat,
                        "vehicle_type": veh,
                        "weather_condition": weather,
                        "order_value": float(val),
                        "estimated_prep_minutes": int(prep),
                        "estimated_delivery_minutes": int(deliv),
                    }
                },
            )
            if isinstance(pred, dict):
                st.info(
                    f"**Vai atrasar?** `{pred['is_late']}` | "
                    f"**Probabilidade:** {pred['risk_probability'] * 100:.2f}% | "
                    f"**Nível de Risco:** `{pred['risk_level']}`"
                )

with tab_agent:
    if not selected_dataset:
        st.info("Selecione um dataset validado para conversar com o Copiloto.")
    elif not is_selected_validated:
        st.warning(
            "O dataset ativo ainda não foi validado. Acesse '1. Datasets & Qualidade' e clique em 'Executar Validação de Qualidade' antes de conversar com o Copiloto."
        )
    else:
        chat_key = f"chat_history_{selected_dataset}"
        if chat_key not in st.session_state:
            st.session_state[chat_key] = []

        col_title, col_clear = st.columns([4, 1])
        col_title.caption("Conversa com janela deslizante (últimas 6 mensagens mantidas no contexto local).")
        if col_clear.button("Limpar Conversa"):
            st.session_state[chat_key] = []
            st.rerun()

        for msg in st.session_state[chat_key]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    if msg.get("evidence"):
                        st.markdown("**Evidências:**")
                        for ev in msg["evidence"]:
                            ref = f" *(ref: `{ev['result_reference']}`)*" if ev.get("result_reference") else ""
                            st.markdown(f"- **[{ev['type']}]** {ev['statement']}{ref}")
                    if msg.get("limitations"):
                        st.markdown("**Limitações:**")
                        for lim in msg["limitations"]:
                            st.markdown(f"- {lim}")
                    if msg.get("tool_calls"):
                        with st.expander("Auditoria de Ferramentas (Tool Calls)"):
                            st.json(msg["tool_calls"])

        prompt = st.chat_input(
            "Pergunte algo sobre os pedidos (ex.: Qual região tem maior taxa de atraso?)",
            max_chars=2000,
        )
        if prompt and prompt.strip():
            history_payload = []
            for m in st.session_state[chat_key][-6:]:
                content = m["content"]
                if m["role"] == "assistant" and m.get("tool_calls"):
                    used = [
                        f"{tc['tool_name']}({tc.get('arguments', {})})"
                        for tc in m["tool_calls"]
                    ]
                    content = f"{content} [Ferramenta usada neste turno: {', '.join(used)}]"
                history_payload.append({"role": m["role"], "content": content[:4000]})
            with st.spinner("Consultando ferramentas e gerando resposta..."):
                resp = _request(
                    "POST",
                    api_url,
                    "/agent/chat",
                    headers=llm_headers,
                    timeout=120.0,
                    json={
                        "dataset_id": selected_dataset,
                        "question": prompt,
                        "history": history_payload,
                    },
                )
            if isinstance(resp, dict):
                st.session_state[chat_key].append({"role": "user", "content": prompt})
                st.session_state[chat_key].append(
                    {
                        "role": "assistant",
                        "content": resp["answer"],
                        "evidence": resp.get("evidence", []),
                        "limitations": resp.get("limitations", []),
                        "tool_calls": resp.get("tool_calls", []),
                    }
                )
                st.rerun()

def _render_benchmark_report(bench: dict[str, Any]) -> None:
    b1, b2, b3 = st.columns(3)
    b1.metric("Aprovação Global", f"{bench['pass_rate'] * 100:.1f}%")
    b2.metric("Latência Média", f"{bench['avg_duration_ms']:.1f} ms")
    b3.metric("Latência P95", f"{bench['p95_duration_ms']:.1f} ms")
    st.dataframe(
        pd.DataFrame.from_dict(bench["by_category"], orient="index"),
        width="stretch",
    )
    with st.expander("Detalhes por Pergunta (Ferramentas Usadas e Erros)"):
        st.dataframe(pd.DataFrame(bench["results"]), width="stretch")


@st.fragment(run_every=10)
def _poll_benchmark_job(base_url: str, job_id: str) -> None:
    job = _request("GET", base_url, f"/benchmarks/agent/jobs/{job_id}", timeout=15.0)
    if not isinstance(job, dict):
        st.session_state["active_benchmark_job_id"] = None
        st.rerun()
        return

    status = job.get("status")
    total = max(int(job.get("total", 1)), 1)
    completed = int(job.get("completed", 0))
    passed_so_far = int(job.get("passed_so_far", 0))
    current_q = job.get("current_question_id")

    if status == "running":
        ratio = min(completed / total, 1.0)
        suffix = f" | Última concluída: {current_q}" if current_q else ""
        st.progress(
            ratio,
            text=f"Executando benchmark ({completed}/{total}) — Aprovadas até agora: {passed_so_far}/{completed}{suffix}",
        )
        st.caption(
            "O benchmark está rodando em segundo plano no FastAPI. "
            "O progresso é atualizado automaticamente a cada 10 segundos sem risco de timeout."
        )
    elif status == "completed":
        st.session_state["last_benchmark_report"] = job.get("report")
        st.session_state["last_benchmark_error"] = None
        st.session_state["active_benchmark_job_id"] = None
        st.rerun()
    else:
        st.session_state["last_benchmark_error"] = job.get(
            "error", "Falha desconhecida durante a execução do benchmark."
        )
        st.session_state["active_benchmark_job_id"] = None
        st.rerun()


with tab_bench:
    if not selected_dataset:
        st.info("Selecione um dataset validado para executar o benchmark.")
    elif not is_selected_validated:
        st.warning(
            "O dataset ativo ainda não foi validado. Acesse '1. Datasets & Qualidade' e clique em 'Executar Validação de Qualidade' antes de rodar o benchmark."
        )
    else:
        if not has_active_model:
            st.warning(
                "Nenhum modelo de ML treinado está ativo nesta sessão. Vá à aba '3. Machine Learning' e clique em "
                "'Treinar Modelos (1 Seed)' antes de executar o benchmark para que as perguntas de predição de risco (`risk_prediction`) sejam avaliadas corretamente."
            )
        bench_mode = st.radio(
            "Modo de Execução",
            ["Teste Rápido (5 perguntas — 1 por categoria)", "Suíte Completa (30 perguntas)"],
            horizontal=True,
        )
        limit = 1 if "Rápido" in bench_mode else None
        active_job_id = st.session_state.get("active_benchmark_job_id")

        if st.button("Executar Benchmark", disabled=bool(active_job_id)):
            started = _request(
                "POST",
                api_url,
                "/benchmarks/agent/jobs",
                headers=llm_headers,
                timeout=30.0,
                json={"dataset_id": selected_dataset, "limit_per_category": limit},
            )
            if isinstance(started, dict) and started.get("job_id"):
                st.session_state["active_benchmark_job_id"] = started["job_id"]
                st.session_state["last_benchmark_error"] = None
                st.rerun()

        if active_job_id:
            _poll_benchmark_job(api_url, active_job_id)

        if st.session_state.get("last_benchmark_error"):
            st.error(f"Erro no benchmark: {st.session_state['last_benchmark_error']}")

        last_report = st.session_state.get("last_benchmark_report")
        if isinstance(last_report, dict):
            _render_benchmark_report(last_report)
