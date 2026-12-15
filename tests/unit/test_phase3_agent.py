from datetime import datetime

import json

import httpx
import pytest

from ai_ops_copilot.agent.orchestration import (
    AgentOrchestrator,
    apply_funnel_to_tool_request,
    build_query_funnel,
    resolve_question_context,
    resolve_time_expression,
    slice_tool_result_for_llm,
)
from ai_ops_copilot.agent.runtime import (
    ALLOWED_LLM_PROVIDERS,
    AnthropicAdapter,
    LLMSessionVault,
    MockLLMProvider,
    OpenAICompatibleAdapter,
    create_llm_provider,
    pick_best_available_model,
)
from ai_ops_copilot.agent.runtime.llm_provider import (
    _extract_json_payload,
    build_ollama_turn_json_schema,
)
from ai_ops_copilot.agent.tools import AgentExecutionContext, ToolRegistry
from ai_ops_copilot.data.generator import generate_synthetic_orders_df
from ai_ops_copilot.domain.agent import (
    AllowedToolName,
    ChatMessage,
    EvidenceItem,
    EvidenceType,
    LLMTurnResponse,
    ToolCallRequest,
)
from ai_ops_copilot.domain.datasets import SyntheticDatasetConfig
from ai_ops_copilot.domain.exceptions import DomainError, LLMUnavailableError
from ai_ops_copilot.ml.training import run_training_experiment


def _build_context() -> AgentExecutionContext:
    df = generate_synthetic_orders_df(
        SyntheticDatasetConfig(number_of_orders=300, random_seed=42)
    )
    return AgentExecutionContext(dataset_id="ds_agent", orders_df=df)


def test_ca_agent_01_and_02_tool_execution_and_evidence_traceability() -> None:
    ctx = _build_context()
    mock_llm = MockLLMProvider(
        responses=[
            LLMTurnResponse(
                action="call_tool",
                tool_call=ToolCallRequest(
                    tool_name="compare_groups",
                    arguments={"group_by": "region", "metric": "late_rate"},
                ),
            ),
            LLMTurnResponse(
                action="final_answer",
                answer="A região central possui a maior taxa de atraso no dataset analisado.",
                evidence=[
                    EvidenceItem(
                        type=EvidenceType.FACT,
                        statement="A região central registrou a maior taxa de atraso.",
                        result_reference="call_1",
                    ),
                    EvidenceItem(
                        type=EvidenceType.HYPOTHESIS,
                        statement="Maior concentração de trânsito em horários de pico pode elevar os atrasos.",
                    ),
                ],
                limitations=["Dados sintéticos gerados para simulação."],
            ),
        ]
    )

    orchestrator = AgentOrchestrator(llm_provider=mock_llm, tool_registry=ToolRegistry())
    response = orchestrator.run("Qual região tem mais atrasos?", ctx)

    assert response.status == "completed"
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].tool_name == AllowedToolName.COMPARE_GROUPS
    assert response.tool_calls[0].call_id == "call_1"
    assert response.evidence[0].result_reference == "call_1"


def test_ca_agent_01_blocks_forbidden_tool() -> None:
    ctx = _build_context()
    mock_llm = MockLLMProvider(
        responses=[
            LLMTurnResponse(
                action="call_tool",
                tool_call=ToolCallRequest(tool_name="execute_sql", arguments={}),
            )
        ]
    )
    orchestrator = AgentOrchestrator(llm_provider=mock_llm, tool_registry=ToolRegistry())

    with pytest.raises(DomainError) as exc_info:
        orchestrator.run("Execute um SQL no banco.", ctx)

    assert exc_info.value.code == "FORBIDDEN_TOOL"


def test_ca_agent_02_rejects_unreferenced_fact() -> None:
    ctx = _build_context()
    bad_turn = LLMTurnResponse(
        action="final_answer",
        answer="A taxa de atraso foi de 99%.",
        evidence=[
            EvidenceItem(
                type=EvidenceType.FACT,
                statement="A taxa foi 99%.",
                result_reference="call_inexistente",
            )
        ],
    )
    mock_llm = MockLLMProvider(responses=[bad_turn, bad_turn])
    orchestrator = AgentOrchestrator(llm_provider=mock_llm, tool_registry=ToolRegistry())

    with pytest.raises(DomainError) as exc_info:
        orchestrator.run("Qual a taxa de atraso?", ctx)

    assert exc_info.value.code == "INVALID_AGENT_EVIDENCE"


def test_ca_agent_03_unanswerable_schema_question_returns_limitation() -> None:
    ctx = _build_context()
    mock_llm = MockLLMProvider(
        responses=[
            LLMTurnResponse(
                action="final_answer",
                answer="Não é possível informar o nome do entregador porque essa coluna não existe no dataset.",
                evidence=[
                    EvidenceItem(
                        type=EvidenceType.LIMITATION,
                        statement="O schema não contém identificação de entregadores.",
                    )
                ],
                limitations=["Coluna 'driver_name' inexistente no schema."],
            )
        ]
    )
    orchestrator = AgentOrchestrator(llm_provider=mock_llm, tool_registry=ToolRegistry())
    response = orchestrator.run("Qual o nome do entregador que mais atrasou?", ctx)

    assert response.status == "completed"
    assert len(response.tool_calls) == 0
    assert len(response.limitations) >= 1


def test_ca_agent_04_llm_unavailable_raises_controlled_error() -> None:
    ctx = _build_context()
    down_llm = MockLLMProvider(responses=[], is_available=False)
    orchestrator = AgentOrchestrator(llm_provider=down_llm, tool_registry=ToolRegistry())

    assert down_llm.health_check() is False
    with pytest.raises(LLMUnavailableError) as exc_info:
        orchestrator.run("Qual a taxa de atraso?", ctx)

    assert exc_info.value.code == "LLM_UNAVAILABLE"


def test_agent_enforces_max_tool_calls_limit() -> None:
    ctx = _build_context()
    looping_turn = LLMTurnResponse(
        action="call_tool",
        tool_call=ToolCallRequest(tool_name="get_overview", arguments={}),
    )
    mock_llm = MockLLMProvider(responses=[looping_turn, looping_turn, looping_turn, looping_turn])
    orchestrator = AgentOrchestrator(
        llm_provider=mock_llm,
        tool_registry=ToolRegistry(),
        max_tool_calls=3,
    )
    response = orchestrator.run("Loop infinito", ctx)

    assert response.status == "failed"
    assert len(response.tool_calls) == 3


def test_agent_preserves_bounded_sliding_window_history() -> None:
    ctx = _build_context()
    mock_llm = MockLLMProvider(
        responses=[
            LLMTurnResponse(
                action="final_answer",
                answer="A região sul tem a menor taxa de atraso.",
                evidence=[
                    EvidenceItem(
                        type=EvidenceType.INTERPRETATION,
                        statement="Continuação baseada no contexto anterior.",
                    )
                ],
            )
        ]
    )
    orchestrator = AgentOrchestrator(
        llm_provider=mock_llm,
        tool_registry=ToolRegistry(),
        max_history_messages=2,
    )
    history = [
        ChatMessage(role="user", content="Pergunta antiga 1"),
        ChatMessage(role="assistant", content="Resposta antiga 1"),
        ChatMessage(role="user", content="Qual região tem maior taxa de atraso?"),
        ChatMessage(role="assistant", content="A região central tem a maior taxa."),
    ]
    response = orchestrator.run("e a menor?", ctx, history=history)

    assert response.status == "completed"
    sent_messages = mock_llm.received_messages[0]
    # 1 system + 2 últimas do histórico + 1 pergunta atual = 4 mensagens
    assert len(sent_messages) == 4
    assert sent_messages[1]["content"] == "Qual região tem maior taxa de atraso?"
    assert sent_messages[2]["content"] == "A região central tem a maior taxa."
    assert "e a menor?" in sent_messages[3]["content"]
    assert "Continuação da pergunta anterior" in sent_messages[3]["content"]


def test_context_resolver_rewrites_short_follow_ups() -> None:
    history = [
        ChatMessage(role="user", content="Qual região tem menor taxa de atraso?"),
        ChatMessage(role="assistant", content="A região south tem 0.4699."),
    ]
    resolved = resolve_question_context("e a maior?", history)
    assert "e a maior?" in resolved
    assert "Qual região tem menor taxa de atraso?" in resolved

    full_q = "Qual categoria tem o maior ticket médio no dataset inteiro?"
    assert resolve_question_context(full_q, history) == full_q


def test_time_resolver_and_tool_time_filtering() -> None:
    ref = datetime(2026, 1, 20, 14, 0, 0)  # Terça-feira

    ontem = resolve_time_expression("Como foi ontem?", reference_dt=ref)
    assert ontem.start_date == "2026-01-19" and ontem.end_date == "2026-01-19"

    anteontem = resolve_time_expression("E anteontem?", reference_dt=ref)
    assert anteontem.start_date == "2026-01-18" and anteontem.end_date == "2026-01-18"

    sem = resolve_time_expression("Qual região atrasou mais na semana passada?", reference_dt=ref)
    assert sem.start_date == "2026-01-12" and sem.end_date == "2026-01-18"

    mes = resolve_time_expression("Compare no último mês", reference_dt=ref)
    assert mes.start_date == "2025-12-01" and mes.end_date == "2025-12-31"

    ano = resolve_time_expression("E no ano passado?", reference_dt=ref)
    assert ano.start_date == "2025-01-01" and ano.end_date == "2025-12-31"

    explicit = resolve_time_expression("Pedidos de 01/01/2026 a 10/01/2026 das 18h às 22h", reference_dt=ref)
    assert explicit.start_date == "2026-01-01" and explicit.end_date == "2026-01-10"
    assert explicit.start_hour == 18 and explicit.end_hour == 22

    ctx = _build_context()
    reg = ToolRegistry()
    rec = reg.execute(
        ToolCallRequest(
            tool_name="get_overview",
            arguments={"start_date": "2026-01-01", "end_date": "2026-01-10", "start_hour": 18, "end_hour": 22},
        ),
        ctx,
        call_id="call_t1",
    )
    assert 0 < rec.result["total_orders"] < 300


def test_result_slicer_delivers_chewed_payload_to_llm() -> None:
    ctx = _build_context()
    reg = ToolRegistry()

    hourly_rec = reg.execute(
        ToolCallRequest(
            tool_name="compare_groups",
            arguments={"group_by": "hour_of_day", "metric": "late_rate"},
        ),
        ctx,
        call_id="call_h1",
    )
    assert len(hourly_rec.result["results"]) > 6

    sliced_high = slice_tool_result_for_llm(hourly_rec, "Qual horário tem mais atraso?")
    assert sliced_high["focus"] == "highest"
    assert sliced_high["answer_target"] == hourly_rec.result["results"][0]
    assert "results" not in sliced_high
    assert len(sliced_high["top_3_context"]) == 3

    sliced_low = slice_tool_result_for_llm(
        hourly_rec,
        "e o menor? [Continuação da pergunta anterior: 'Qual horário tem mais atraso?']",
    )
    assert sliced_low["focus"] == "lowest"
    assert sliced_low["answer_target"] == hourly_rec.result["results"][-1]
    assert "results" not in sliced_low

    ov_rec = reg.execute(
        ToolCallRequest(tool_name="get_overview", arguments={}),
        ctx,
        call_id="call_ov",
    )
    sliced_ticket = slice_tool_result_for_llm(ov_rec, "Qual é o ticket médio?")
    assert set(sliced_ticket.keys()) == {"dataset_id", "total_orders", "avg_order_value"}


def test_query_funnel_exact_hour_and_multi_metric_slicing() -> None:
    ctx = _build_context()
    reg = ToolRegistry()

    q = "qual região atrasa mais e qual o ticket médio às 11 horas?"
    funnel = build_query_funnel(q)
    assert funnel.time_range.start_hour == 11
    assert funnel.time_range.end_hour == 12
    assert funnel.requested_metrics == ["late_rate", "avg_order_value"]

    # Mesmo se o LLM esquecer end_hour e mandar só 1 métrica, o funil corrige ambos!
    raw_req = ToolCallRequest(
        tool_name="compare_groups",
        arguments={"group_by": "region", "metric": "late_rate", "start_hour": 11},
    )
    funneled_req = apply_funnel_to_tool_request(raw_req, funnel)
    assert funneled_req.arguments["start_hour"] == 11
    assert funneled_req.arguments["end_hour"] == 12
    assert funneled_req.arguments["metrics"] == ["late_rate", "avg_order_value"]

    rec = reg.execute(funneled_req, ctx, call_id="call_f1")
    assert "by_metric" in rec.result
    assert set(rec.result["by_metric"].keys()) == {"late_rate", "avg_order_value"}

    sliced = slice_tool_result_for_llm(rec, q)
    assert "answer_target" in sliced["by_metric"]["late_rate"]
    assert "answer_target" in sliced["by_metric"]["avg_order_value"]

    # Verifica intervalo semiaberto [8, 11) -> horas 8, 9, 10 (exclui 11!)
    range_funnel = build_query_funnel("qual horário atrasa mais das 8h às 11h?")
    assert range_funnel.time_range.start_hour == 8
    assert range_funnel.time_range.end_hour == 11
    range_req = apply_funnel_to_tool_request(
        ToolCallRequest(
            tool_name="compare_groups",
            arguments={"group_by": "hour_of_day", "metric": "late_rate"},
        ),
        range_funnel,
    )
    range_rec = reg.execute(range_req, ctx, call_id="call_r1")
    returned_hours = {int(item["group"]) for item in range_rec.result["results"]}
    assert returned_hours.issubset({8, 9, 10})
    assert 11 not in returned_hours


def test_predict_alias_normalization_and_invalid_args_recovery() -> None:
    df = generate_synthetic_orders_df(
        SyntheticDatasetConfig(number_of_orders=250, random_seed=42)
    )
    train_res = run_training_experiment(df, dataset_id="ds_p", random_seed=42)
    ctx = AgentExecutionContext(
        dataset_id="ds_p",
        orders_df=df,
        model_pipeline=train_res.best_pipeline,
    )
    reg = ToolRegistry()

    # 1. Testa normalização de aliases em português + unidades em strings + descarte de chaves extras
    pred_rec = reg.execute(
        ToolCallRequest(
            tool_name="predict_delay_risk",
            arguments={
                "dataset_id": "ds_p",
                "is_weekend": True,
                "hora": "19h",
                "day_of_week": "sábado",
                "region": "centro",
                "categoria": "refeição",
                "veiculo": "moto",
                "clima": "ensolarado",
                "valor": "R$ 120",
                "prep_minutes": "25 min",
                "delivery_minutes": "25 min",
            },
        ),
        ctx,
        call_id="call_pred_pt",
    )
    assert "risk_probability" in pred_rec.result

    # 1b. Verifica extração determinística completa da Q15 no QueryFunnel
    q15 = "Qual o risco de atraso para um pedido de meal às 19h de sábado na região central, de moto com clima ensolarado, valor 120, preparo 25 min e entrega 25 min?"
    f15 = build_query_funnel(q15)
    assert f15.is_prediction_intent is True
    assert f15.prediction_features == {
        "hour_of_day": 19,
        "day_of_week": 5,
        "region": "central",
        "order_category": "meal",
        "vehicle_type": "motorcycle",
        "weather_condition": "sunny",
        "order_value": 120.0,
        "estimated_prep_minutes": 25,
        "estimated_delivery_minutes": 25,
    }

    # 2. Testa recuperação automática de INVALID_TOOL_ARGUMENTS + alerta de schema (Q21)
    q21 = "Qual é o nome do entregador com mais atrasos?"
    assert build_query_funnel(q21).schema_warning is not None

    mock_llm = MockLLMProvider(
        responses=[
            LLMTurnResponse(
                action="call_tool",
                tool_call=ToolCallRequest(
                    tool_name="compare_groups",
                    arguments={"group_by": "entregador", "metric": "late_rate"},
                ),
            ),
            LLMTurnResponse(
                action="final_answer",
                answer="O dataset não possui coluna de entregador.",
                evidence=[
                    EvidenceItem(
                        type=EvidenceType.LIMITATION,
                        statement="Atributo entregador ausente no schema.",
                    )
                ],
                limitations=["Coluna de entregador inexistente."],
            ),
        ]
    )
    orchestrator = AgentOrchestrator(llm_provider=mock_llm, tool_registry=reg)
    resp = orchestrator.run(q21, ctx)
    assert resp.status == "completed"
    assert len(resp.tool_calls) == 0
    assert len(resp.limitations) == 1


def test_agent_recovers_from_premature_final_answer_and_generic_schema_checks() -> None:
    df = generate_synthetic_orders_df(
        SyntheticDatasetConfig(number_of_orders=250, random_seed=42)
    )
    train_res = run_training_experiment(df, dataset_id="ds_rec", random_seed=42)
    ctx = AgentExecutionContext(
        dataset_id="ds_rec",
        orders_df=df,
        model_pipeline=train_res.best_pipeline,
        experiment_report=train_res.report,
    )

    # 1. Autocorreção quando o LLM tenta final_answer com call_1 sem ter chamado ferramenta antes
    mock_llm = MockLLMProvider(
        responses=[
            LLMTurnResponse(
                action="final_answer",
                answer="O modelo vencedor teve Recall alto.",
                evidence=[
                    EvidenceItem(
                        type=EvidenceType.FACT,
                        statement="get_model_evaluation {}",
                        result_reference="call_1",
                    )
                ],
            ),
            LLMTurnResponse(
                action="call_tool",
                tool_call=ToolCallRequest(
                    tool_name="get_model_evaluation", arguments={}
                ),
            ),
            LLMTurnResponse(
                action="final_answer",
                answer=f"O modelo vencedor foi {train_res.report.selected_model_name}.",
                evidence=[
                    EvidenceItem(
                        type=EvidenceType.FACT,
                        statement="Métricas recuperadas da avaliação do experimento.",
                        result_reference="call_1",
                    )
                ],
            ),
        ]
    )
    orchestrator = AgentOrchestrator(llm_provider=mock_llm, tool_registry=ToolRegistry())
    resp = orchestrator.run("Qual foi o Recall do modelo vencedor?", ctx)

    assert resp.status == "completed"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].tool_name == AllowedToolName.GET_MODEL_EVALUATION

    # 2. Validações genéricas de domínio e faixa numérica (sem dependência de frases do benchmark)
    assert build_query_funnel("Preveja para a hora 35 do dia 2").schema_warning is not None
    assert build_query_funnel("Preveja para a hora 12 do dia -2").schema_warning is not None
    assert build_query_funnel("Compare a região 'marte' com 'venus'").schema_warning is not None
    assert build_query_funnel("Compare a categoria 'eletronicos'").schema_warning is not None
    assert build_query_funnel("Compare a região 'central' na hora 14").schema_warning is None

    # 3. Remoção de datas alucinadas quando a pergunta não pediu recorte temporal
    no_time_funnel = build_query_funnel("Qual categoria de pedido tem a maior taxa de atraso?")
    hallucinated_req = ToolCallRequest(
        tool_name="compare_groups",
        arguments={
            "group_by": "order_category",
            "metric": "late_rate",
            "start_date": "2023-01-01",
            "end_date": "2023-12-31",
        },
    )
    sanitized_req = apply_funnel_to_tool_request(hallucinated_req, no_time_funnel)
    assert "start_date" not in sanitized_req.arguments
    assert "end_date" not in sanitized_req.arguments

    # 4. Structured JSON Schema do Ollama impõe tipos estritos derivados do domínio
    schema = build_ollama_turn_json_schema()
    tool_call_schema = schema["properties"]["tool_call"]["anyOf"][0]
    assert set(tool_call_schema["properties"]["tool_name"]["enum"]) == {
        t.value for t in AllowedToolName
    }
    features_props = tool_call_schema["properties"]["arguments"]["properties"]["features"]["properties"]
    assert features_props["day_of_week"]["type"] == "integer"
    assert features_props["hour_of_day"]["type"] == "integer"
    assert features_props["order_value"]["type"] == "number"


def test_agent_catches_and_corrects_answer_target_label_swap() -> None:
    ctx = _build_context()
    reg = ToolRegistry()
    # Descobre quem realmente lidera weather_condition neste dataset sintético
    rec = reg.execute(
        ToolCallRequest(
            tool_name="compare_groups",
            arguments={"group_by": "weather_condition", "metric": "late_rate"},
        ),
        ctx,
        call_id="probe",
    )
    winner = rec.result["results"][0]["group"]
    runner_up = rec.result["results"][1]["group"]
    winner_val = rec.result["results"][0]["value"]

    mock_llm = MockLLMProvider(
        responses=[
            LLMTurnResponse(
                action="call_tool",
                tool_call=ToolCallRequest(
                    tool_name="compare_groups",
                    arguments={"group_by": "weather_condition", "metric": "late_rate"},
                ),
            ),
            # Turno errado: LLM troca o rótulo do vencedor pelo 2º colocado
            LLMTurnResponse(
                action="final_answer",
                answer=f"A condição climática com maior taxa de atraso é '{runner_up}' ({winner_val}).",
                evidence=[
                    EvidenceItem(
                        type=EvidenceType.FACT,
                        statement=f"{runner_up} teve {winner_val}.",
                        result_reference="call_1",
                    )
                ],
            ),
            # Turno corrigido após trava de fidelidade
            LLMTurnResponse(
                action="final_answer",
                answer=f"A condição climática com maior taxa de atraso é '{winner}' ({winner_val}).",
                evidence=[
                    EvidenceItem(
                        type=EvidenceType.FACT,
                        statement=f"{winner} teve {winner_val}.",
                        result_reference="call_1",
                    )
                ],
            ),
        ]
    )
    orchestrator = AgentOrchestrator(llm_provider=mock_llm, tool_registry=reg)
    resp = orchestrator.run("Qual condição climática tem a maior taxa de atraso?", ctx)

    assert resp.status == "completed"
    assert winner in resp.answer
    assert len(mock_llm.received_messages) == 3
    assert "Inconsistência factual detectada" in mock_llm.received_messages[2][-1]["content"]

    # Extração genérica de GROUP BY para todas as 7 dimensões vs pergunta global (None)
    assert build_query_funnel("Qual região tem o maior tempo médio de entrega real?").requested_group_by == "region"
    assert build_query_funnel("Qual categoria tem o maior ticket médio?").requested_group_by == "order_category"
    assert build_query_funnel("Qual tipo de veículo atrasa mais?").requested_group_by == "vehicle_type"
    assert build_query_funnel("Qual condição climática tem mais atrasos?").requested_group_by == "weather_condition"
    assert build_query_funnel("Em qual hora do dia a taxa de atraso é maior?").requested_group_by == "hour_of_day"
    assert build_query_funnel("Compare o atraso por dia da semana.").requested_group_by == "day_of_week"
    assert build_query_funnel("Finais de semana têm mais atraso que dias úteis?").requested_group_by == "is_weekend"
    assert build_query_funnel("Qual o tempo médio real de entrega em comparação ao estimado?").requested_group_by is None


def test_full_cycle_total_minutes_and_speed_polarity() -> None:
    ctx = _build_context()
    reg = ToolRegistry()

    fast_q = "qual o tipo de pedido mais rápido? desde seu preparo até sua entrega"
    fast_funnel = build_query_funnel(fast_q)
    assert fast_funnel.requested_group_by == "order_category"
    assert fast_funnel.requested_metrics == ["avg_total_minutes"]

    # Mesmo se o LLM enviar avg_delivery_minutes, o funil promove para avg_total_minutes
    raw_req = ToolCallRequest(
        tool_name="compare_groups",
        arguments={"group_by": "order_category", "metric": "avg_delivery_minutes"},
    )
    upgraded_req = apply_funnel_to_tool_request(raw_req, fast_funnel)
    assert upgraded_req.arguments["metric"] == "avg_total_minutes"

    rec = reg.execute(upgraded_req, ctx, call_id="call_fast")
    sliced_fast = slice_tool_result_for_llm(rec, fast_q)
    assert sliced_fast["focus"] == "lowest"
    assert sliced_fast["answer_target"] == rec.result["results"][-1]

    slow_q = "Qual tipo de pedido é mais lento no ciclo completo?"
    sliced_slow = slice_tool_result_for_llm(rec, slow_q)
    assert sliced_slow["focus"] == "highest"
    assert sliced_slow["answer_target"] == rec.result["results"][0]

    # Perguntas de etapa única preservam sua métrica individual (sem confundir com ciclo total)
    assert build_query_funnel("Qual categoria possui o maior tempo médio de preparo real?").requested_metrics == ["avg_prep_minutes"]
    assert build_query_funnel("Qual região tem o maior tempo médio de entrega real?").requested_metrics == ["avg_delivery_minutes"]
    assert build_query_funnel("Qual o tempo médio real de entrega em comparação ao tempo estimado?").requested_metrics == ["avg_delivery_minutes"]


def test_byok_adapters_and_provider_factory() -> None:
    assert set(ALLOWED_LLM_PROVIDERS) == {"ollama", "gemini", "claude", "openai", "groq"}

    # 1. OpenAI-compatible (Gemini / OpenAI / Groq) com httpx.MockTransport
    captured_auth: list[str] = []

    def _openai_handler(request: httpx.Request) -> httpx.Response:
        captured_auth.append(request.headers.get("Authorization", ""))
        turn_json = json.dumps(
            {
                "action": "call_tool",
                "tool_call": {"tool_name": "get_overview", "arguments": {}},
            }
        )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": turn_json}}]},
        )

    gemini_adapter = OpenAICompatibleAdapter(
        provider_name="gemini",
        api_key="AIza-secret-test-key",
        transport=httpx.MockTransport(_openai_handler),
    )
    assert gemini_adapter.health_check() is True
    turn = gemini_adapter.generate_turn([{"role": "user", "content": "Qual a taxa?"}])
    assert turn.action == "call_tool"
    assert turn.tool_call is not None and turn.tool_call.tool_name == "get_overview"
    assert captured_auth == ["Bearer AIza-secret-test-key"]

    # 2. Anthropic Claude com bloco de sistema separado e JSON dentro de fence Markdown
    captured_claude_payload: list[dict[str, object]] = []

    def _claude_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-api-key") == "sk-ant-secret-key"
        captured_claude_payload.append(json.loads(request.content.decode("utf-8")))
        turn_md = (
            "```json\n"
            + json.dumps(
                {
                    "action": "final_answer",
                    "answer": "Resumo concluído.",
                    "evidence": [
                        {
                            "type": "fact",
                            "statement": "Taxa de atraso apurada.",
                            "result_reference": "call_1",
                        }
                    ],
                    "limitations": [],
                }
            )
            + "\n```"
        )
        return httpx.Response(200, json={"content": [{"type": "text", "text": turn_md}]})

    claude_adapter = AnthropicAdapter(
        api_key="sk-ant-secret-key",
        transport=httpx.MockTransport(_claude_handler),
    )
    claude_turn = claude_adapter.generate_turn(
        [
            {"role": "system", "content": "Regras do sistema"},
            {"role": "user", "content": "Responda"},
        ]
    )
    assert claude_turn.action == "final_answer"
    assert claude_turn.answer == "Resumo concluído."
    assert "Regras do sistema" in str(captured_claude_payload[0]["system"])

    # 3. Erro HTTP sanitiza a API Key nos detalhes da exceção
    def _failing_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "invalid sk-ant-topsecret-999"})

    failing_claude = AnthropicAdapter(
        api_key="sk-ant-topsecret-999",
        transport=httpx.MockTransport(_failing_handler),
    )
    with pytest.raises(LLMUnavailableError) as exc_err:
        failing_claude.generate_turn([{"role": "user", "content": "Oi"}])
    assert "sk-ant-topsecret-999" not in str(exc_err.value.details)

    # 4. Factory valida allowlist, chave obrigatória e bloqueio de Ollama no modo cloud
    with pytest.raises(LLMUnavailableError):
        create_llm_provider("provedor_desconhecido")
    with pytest.raises(LLMUnavailableError):
        create_llm_provider("claude", api_key="")
    with pytest.raises(LLMUnavailableError):
        create_llm_provider("ollama", allow_local_ollama=False)

    created_groq = create_llm_provider("groq", api_key="gsk_test_123")
    assert isinstance(created_groq, OpenAICompatibleAdapter)
    assert created_groq.provider_name == "groq"


def test_byok_credential_verification_and_opaque_session_vault() -> None:
    # 1. Verificação leve de credenciais OpenAI-compatible (200 ok, 401 sanitizado)
    ok_openai = OpenAICompatibleAdapter(
        provider_name="openai",
        api_key="sk-valid-openai-1234",
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"data": []})),
    )
    ok_openai.verify_credentials()

    bad_openai = OpenAICompatibleAdapter(
        provider_name="openai",
        api_key="sk-bad-openai-secret",
        transport=httpx.MockTransport(
            lambda req: httpx.Response(401, json={"error": "bad key sk-bad-openai-secret"})
        ),
    )
    with pytest.raises(LLMUnavailableError) as err_openai:
        bad_openai.verify_credentials()
    assert "sk-bad-openai-secret" not in err_openai.value.message
    assert "sk-bad-openai-secret" not in str(err_openai.value.details)

    # 2. Verificação leve Anthropic Claude
    ok_claude = AnthropicAdapter(
        api_key="sk-ant-valid-9988",
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"data": []})
            if req.headers.get("x-api-key") == "sk-ant-valid-9988"
            else httpx.Response(403, json={"error": "forbidden"})
        ),
    )
    ok_claude.verify_credentials()

    bad_claude = AnthropicAdapter(
        api_key="sk-ant-forbidden-key",
        transport=httpx.MockTransport(lambda req: httpx.Response(403, json={"error": "forbidden"})),
    )
    with pytest.raises(LLMUnavailableError):
        bad_claude.verify_credentials()

    # 3. Cofre efêmero em RAM: criptografia Fernet, token opaco, TTL deslizante, FIFO e revogação
    now_holder = [1000.0]
    vault = LLMSessionVault(ttl_seconds=10.0, max_sessions=2, clock=lambda: now_holder[0])

    with pytest.raises(LLMUnavailableError):
        vault.create_session("ollama", "qwen2.5:3b", "anything")
    with pytest.raises(LLMUnavailableError):
        vault.create_session("openai", "gpt-4o-mini", "   ")

    s1 = vault.create_session("openai", "gpt-4o-mini", "sk-secret-value-9876")
    tok1 = s1["session_token"]
    assert "sk-secret-value-9876" not in tok1
    assert s1["key_hint"] == "...9876"
    assert b"sk-secret-value-9876" not in vault._sessions[tok1].encrypted_api_key

    status1 = vault.get_session_status(tok1)
    assert status1 is not None
    assert status1["active"] is True
    assert status1["key_hint"] == "...9876"
    assert vault.resolve_credentials(tok1, refresh_ttl=False) == (
        "openai",
        "gpt-4o-mini",
        "sk-secret-value-9876",
    )

    # TTL deslizante: avança 6s, usa com refresh, avança mais 6s (total 12s > 10s iniciais) -> ainda ativa
    now_holder[0] = 1006.0
    assert vault.resolve_credentials(tok1, refresh_ttl=True) is not None
    now_holder[0] = 1012.0
    assert vault.get_session_status(tok1) is not None

    # Avança além do TTL sem renovar -> expira e é removida automaticamente
    now_holder[0] = 1020.0
    assert vault.resolve_credentials(tok1) is None
    assert vault.get_session_status(tok1) is None
    assert vault.active_count() == 0

    # Evicção FIFO com max_sessions=2 e revogação manual
    t_a = vault.create_session("gemini", "gemini-2.5-flash", "AIza-first-0001")["session_token"]
    t_b = vault.create_session("claude", "claude-3-5-haiku-latest", "sk-ant-second-0002")["session_token"]
    t_c = vault.create_session("groq", "llama-3.3-70b-versatile", "gsk_third_0003")["session_token"]
    assert vault.get_session_status(t_a) is None
    assert vault.get_session_status(t_b) is not None
    assert vault.get_session_status(t_c) is not None

    assert vault.revoke_session(t_b) is True
    assert vault.revoke_session(t_b) is False
    assert vault.resolve_credentials(t_b) is None


def test_byok_adapters_extract_wrapped_json_merge_roles_and_surface_http_body() -> None:
    prose_wrapped = 'Claro, segue o JSON:\n{"action": "final_answer", "answer": "Ok", "evidence": [], "limitations": []}\nObrigado.'
    assert _extract_json_payload(prose_wrapped).startswith('{"action"')

    # Verifica fusão de mensagens consecutivas do mesmo papel e captura sanitizada de erro upstream
    captured_roles: list[list[str]] = []

    def _openai_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_roles.append([m["role"] for m in body["messages"]])
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": prose_wrapped}}]},
        )

    adapter = OpenAICompatibleAdapter(
        provider_name="gemini",
        api_key="AIza-merge-secret",
        transport=httpx.MockTransport(_openai_handler),
    )
    turn = adapter.generate_turn(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Pergunta 1"},
            {"role": "user", "content": "Detalhe extra"},
        ]
    )
    assert turn.answer == "Ok"
    assert captured_roles == [["system", "user"]]

    # Erro upstream 429 inclui motivo sem vazar a chave
    err_adapter = OpenAICompatibleAdapter(
        provider_name="openai",
        api_key="sk-secret-quota-123",
        max_retries=0,
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                429,
                json={"error": {"message": "Quota exceeded for key sk-secret-quota-123"}},
            )
        ),
    )
    with pytest.raises(LLMUnavailableError) as exc_quota:
        err_adapter.generate_turn([{"role": "user", "content": "Oi"}])
    reason = str(exc_quota.value.details.get("reason", ""))
    assert "Quota exceeded" in reason
    assert "sk-secret-quota-123" not in reason


def test_byok_gemini_list_error_parsing_and_model_discovery() -> None:
    # 1. Erro em formato de lista do endpoint Gemini extrai error.message limpo (sem URL Mozilla nem chave)
    err_gemini = OpenAICompatibleAdapter(
        provider_name="gemini",
        api_key="AIza-secret-gemini",
        model_name="gemini-2.5-flash",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                404,
                json=[
                    {
                        "error": {
                            "code": 404,
                            "message": "models/gemini-2.5-flash is not found for AIza-secret-gemini",
                            "status": "NOT_FOUND",
                        }
                    }
                ],
            )
        ),
    )
    with pytest.raises(LLMUnavailableError) as exc_404:
        err_gemini.generate_turn([{"role": "user", "content": "Oi"}])
    reason = str(exc_404.value.details.get("reason", ""))
    assert "models/gemini-2.5-flash is not found" in reason
    assert "developer.mozilla.org" not in reason
    assert "AIza-secret-gemini" not in reason

    # 2. verify_credentials extrai modelos de chat válidos (remove 'models/' e filtra embedding/imagen)
    ok_gemini = OpenAICompatibleAdapter(
        provider_name="gemini",
        api_key="AIza-list-key",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "models/embedding-001"},
                        {"id": "models/gemini-3.5-flash-lite"},
                        {"id": "models/gemini-flash-latest"},
                        {"id": "models/imagen-3.0-generate-002"},
                    ]
                },
            )
        ),
    )
    discovered = ok_gemini.verify_credentials()
    assert discovered == ["gemini-3.5-flash-lite", "gemini-flash-latest"]
    assert pick_best_available_model("gemini", "gemini-2.5-flash", discovered) == "gemini-flash-latest"
    assert pick_best_available_model("gemini", "gemini-3.5-flash-lite", discovered) == "gemini-3.5-flash-lite"


def test_byok_retry_on_503_and_no_retry_on_401() -> None:
    # 1. Pico transitório 503 na tentativa 1 seguido de 200 na tentativa 2 recupera automaticamente
    attempts = [0]
    waits: list[float] = []

    def _transient_503(_req: httpx.Request) -> httpx.Response:
        attempts[0] += 1
        if attempts[0] == 1:
            return httpx.Response(
                503,
                json={"error": {"message": "This model is currently experiencing high demand."}},
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "action": "final_answer",
                                    "answer": "Recuperado após pico 503.",
                                    "evidence": [],
                                    "limitations": [],
                                }
                            )
                        }
                    }
                ]
            },
        )

    retrying_gemini = OpenAICompatibleAdapter(
        provider_name="gemini",
        api_key="AIza-retry-key",
        transport=httpx.MockTransport(_transient_503),
        max_retries=2,
        sleep_fn=waits.append,
    )
    recovered = retrying_gemini.generate_turn([{"role": "user", "content": "Oi"}])
    assert recovered.answer == "Recuperado após pico 503."
    assert attempts[0] == 2
    assert waits == [1.5]

    # 2. Erro 401 falha imediatamente sem desperdicar tentativas de retry
    auth_attempts = [0]

    def _always_401(_req: httpx.Request) -> httpx.Response:
        auth_attempts[0] += 1
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    auth_adapter = OpenAICompatibleAdapter(
        provider_name="gemini",
        api_key="AIza-invalid",
        transport=httpx.MockTransport(_always_401),
        max_retries=2,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(LLMUnavailableError):
        auth_adapter.generate_turn([{"role": "user", "content": "Oi"}])
    assert auth_attempts[0] == 1

    # 3. 503 persistente após esgotar retries exibe mensagem específica de sobrecarga (não erro de API Key)
    persistent_adapter = OpenAICompatibleAdapter(
        provider_name="gemini",
        api_key="AIza-overloaded",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                503,
                json={"error": {"message": "This model is currently experiencing high demand."}},
            )
        ),
        max_retries=1,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(LLMUnavailableError) as exc_503:
        persistent_adapter.generate_turn([{"role": "user", "content": "Oi"}])
    assert "sobrecarregado" in exc_503.value.message.lower()
    assert exc_503.value.details["status_code"] == 503
