import os
from typing import Any

from dotenv import load_dotenv
import altair as alt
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
    timeout: float = 120.0,
    **kwargs: Any,
) -> dict[str, Any] | list[Any] | None:
    url = f"{base_url.rstrip('/')}{path}"
    try:
        with httpx.Client(timeout=timeout) as client:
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
                st.dataframe(df_cmp, use_container_width=True)

with tab_ml:
    if not selected_dataset:
        st.info("Selecione e valide um dataset para treinar modelos de Machine Learning.")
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
            seeds_text = st.text_input("Seeds para Estudo de Estabilidade (separadas por vírgula)", value="42, 7, 123")
            if st.button("Comparar Múltiplas Seeds"):
                parsed_seeds = [int(s.strip()) for s in seeds_text.split(",") if s.strip().isdigit()]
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
            st.dataframe(df_models, use_container_width=True)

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
                st.altair_chart(chart_metrics, use_container_width=True)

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
                st.altair_chart(chart_splits, use_container_width=True)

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
                st.altair_chart(chart_pr, use_container_width=True)

            with sc_right:
                st.markdown("**Resumo Estatístico (Média e Desvio-Padrão entre Seeds)**")
                summary_df = (
                    df_seeds.groupby("Modelo")[["F1 (Test)", "PR-AUC (Test)"]]
                    .agg(["mean", "std"])
                    .round(4)
                )
                summary_df.columns = ["F1 Média", "F1 Desvio", "PR-AUC Média", "PR-AUC Desvio"]
                summary_df = summary_df.sort_values("PR-AUC Média", ascending=False)
                st.dataframe(summary_df, use_container_width=True)

                best_avg = summary_df.index[0]
                candidates_only = summary_df.drop(index=["dummy_baseline"], errors="ignore")
                most_stable = candidates_only["PR-AUC Desvio"].idxmin()
                st.info(
                    f"**Conclusão Multi-Seed:** Maior PR-AUC médio = `{best_avg}` ({summary_df.loc[best_avg, 'PR-AUC Média']:.4f}) | "
                    f"Mais estável (menor desvio) = `{most_stable}` (±{candidates_only.loc[most_stable, 'PR-AUC Desvio']:.4f})"
                )

        st.divider()
        st.subheader("Simulador de Risco de Atraso")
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
            history_payload = []
            for m in st.session_state[chat_key][-6:]:
                content = m["content"]
                if m["role"] == "assistant" and m.get("tool_calls"):
                    used = [
                        f"{tc['tool_name']}({tc.get('arguments', {})})"
                        for tc in m["tool_calls"]
                    ]
                    content = f"{content} [Ferramenta usada neste turno: {', '.join(used)}]"
                history_payload.append({"role": m["role"], "content": content})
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
    else:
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
