import os
from typing import Any

from dotenv import load_dotenv
import httpx
import pandas as pd
import streamlit as st

load_dotenv()
DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000/api/v1")

st.set_page_config(
    page_title="AI Ops Copilot",
    layout="wide",
)


def _request(
    method: str,
    base_url: str,
    path: str,
    **kwargs: Any,
) -> dict[str, Any] | list[Any] | None:
    url = f"{base_url.rstrip('/')}{path}"
    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.request(method, url, **kwargs)
        if resp.status_code >= 400:
            payload = resp.json()
            err = payload.get("error", {})
            st.error(f"[{err.get('code', resp.status_code)}] {err.get('message', resp.text)}")
            return None
        return resp.json()
    except httpx.HTTPError as exc:
        st.error(f"Erro de comunicação com a API ({url}): {exc}")
        return None


st.title("AI Ops Copilot — Operações de Entrega, ML & Agente Local")

with st.sidebar:
    st.header("Configuração")
    api_url = st.text_input("URL da API", value=DEFAULT_API_URL)

    api_health = _request("GET", api_url, "/health")
    agent_health = _request("GET", api_url, "/agent/health")
    if api_health:
        st.success("API FastAPI: Online")
    else:
        st.warning("API FastAPI: Offline")

    if isinstance(agent_health, dict) and agent_health.get("available"):
        st.success(f"Ollama ({agent_health.get('model_name')}): Online")
    elif isinstance(agent_health, dict):
        st.warning(f"Ollama ({agent_health.get('model_name')}): Indisponível")

    datasets = _request("GET", api_url, "/datasets") or []
    dataset_ids = [d["dataset_id"] for d in datasets] if isinstance(datasets, list) else []
    selected_dataset = st.selectbox(
        "Dataset Ativo",
        options=dataset_ids,
        index=0 if dataset_ids else None,
        placeholder="Gere ou importe um dataset",
    )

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
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Gerar Dataset Sintético")
        n_orders = st.number_input("Número de pedidos", min_value=100, max_value=100000, value=2000, step=500)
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
        st.subheader("Importar CSV Externo")
        uploaded = st.file_uploader("Escolha um arquivo CSV de pedidos", type=["csv"])
        if uploaded is not None and st.button("Enviar CSV"):
            res = _request(
                "POST",
                api_url,
                "/datasets",
                files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")},
            )
            if res:
                st.success(f"CSV importado: {res['dataset_id']} ({res['records']} registros)")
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
                ["region", "order_category", "hour_of_day", "day_of_week", "is_weekend"],
            )
            metric = c2.selectbox(
                "Métrica",
                ["late_rate", "order_count", "avg_delivery_minutes", "avg_prep_minutes", "avg_order_value", "avg_delay_minutes"],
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
                st.dataframe(df_cmp, use_container_width=True)

with tab_ml:
    if not selected_dataset:
        st.info("Selecione e valide um dataset para treinar modelos de Machine Learning.")
    else:
        st.subheader("Treinamento Comparativo (Baseline vs. Candidatos)")
        ml_seed = st.number_input("Seed do Experimento", min_value=0, value=42, step=1, key="ml_seed")
        if st.button("Treinar Modelos", type="primary"):
            exp = _request(
                "POST",
                api_url,
                "/ml/experiments",
                json={"dataset_id": selected_dataset, "random_seed": int(ml_seed)},
            )
            if exp:
                st.session_state["last_experiment"] = exp

        exp = st.session_state.get("last_experiment")
        if isinstance(exp, dict):
            st.success(f"Modelo Vencedor: `{exp['selected_model_name']}`")
            rows = []
            for ev in [exp["baseline_evaluation"], *exp["candidate_evaluations"]]:
                tm = ev["test_metrics"]
                rows.append(
                    {
                        "Modelo": ev["model_name"],
                        "F1 (Val)": ev["validation_metrics"]["f1_score"],
                        "Accuracy (Test)": tm["accuracy"],
                        "Precision (Test)": tm["precision"],
                        "Recall (Test)": tm["recall"],
                        "F1 (Test)": tm["f1_score"],
                        "PR-AUC (Test)": tm["pr_auc"],
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

        st.divider()
        st.subheader("Simulador de Risco de Atraso")
        sc1, sc2, sc3, sc4 = st.columns(4)
        hour = sc1.slider("Hora do dia", 0, 23, 19)
        dow = sc2.slider("Dia da semana (0=Seg..6=Dom)", 0, 6, 5)
        reg = sc3.selectbox("Região", ["central", "north", "south", "east", "west"])
        cat = sc4.selectbox("Categoria", ["restaurant", "fast_food", "market", "pharmacy", "bakery"])

        sc5, sc6, sc7 = st.columns(3)
        val = sc5.number_input("Valor do pedido (R$)", min_value=1.0, value=120.0)
        prep = sc6.number_input("Preparo estimado (min)", min_value=1, max_value=180, value=25)
        deliv = sc7.number_input("Entrega estimada (min)", min_value=1, max_value=180, value=25)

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

        prompt = st.chat_input("Pergunte algo sobre os pedidos (ex.: Qual região tem maior taxa de atraso?)")
        if prompt and prompt.strip():
            history_payload = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state[chat_key][-6:]
            ]
            st.session_state[chat_key].append({"role": "user", "content": prompt})

            resp = _request(
                "POST",
                api_url,
                "/agent/chat",
                json={
                    "dataset_id": selected_dataset,
                    "question": prompt,
                    "history": history_payload,
                },
            )
            if isinstance(resp, dict):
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

with tab_bench:
    if not selected_dataset:
        st.info("Selecione um dataset validado para executar o benchmark.")
    else:
        st.write("Executa as 30 perguntas oficiais nas 5 categorias usando o LLM configurado.")
        if st.button("Executar Benchmark de 30 Perguntas"):
            bench = _request(
                "POST",
                api_url,
                "/benchmarks/agent",
                json={"dataset_id": selected_dataset},
            )
            if isinstance(bench, dict):
                b1, b2, b3 = st.columns(3)
                b1.metric("Aprovação Global", f"{bench['pass_rate'] * 100:.1f}%")
                b2.metric("Latência Média", f"{bench['avg_duration_ms']:.1f} ms")
                b3.metric("Latência P95", f"{bench['p95_duration_ms']:.1f} ms")
                st.dataframe(pd.DataFrame.from_dict(bench["by_category"], orient="index"))
