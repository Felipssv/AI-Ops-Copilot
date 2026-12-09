from collections import Counter

from ai_ops_copilot.agent.orchestration import AgentOrchestrator
from ai_ops_copilot.agent.runtime import MockLLMProvider
from ai_ops_copilot.agent.tools import AgentExecutionContext, ToolRegistry
from ai_ops_copilot.data.generator import generate_synthetic_orders_df
from ai_ops_copilot.domain.agent import (
    AllowedToolName,
    EvidenceItem,
    EvidenceType,
    LLMTurnResponse,
    ToolCallRequest,
)
from ai_ops_copilot.domain.datasets import SyntheticDatasetConfig
from ai_ops_copilot.evaluation.benchmarks import AgentBenchmarkRunner
from ai_ops_copilot.evaluation.datasets import (
    BENCHMARK_QUESTIONS,
    BenchmarkCategory,
)
from ai_ops_copilot.ml.training import run_training_experiment


def test_ca_bench_01_dataset_has_30_questions_across_5_categories() -> None:
    assert len(BENCHMARK_QUESTIONS) >= 30
    counts = Counter(q.category for q in BENCHMARK_QUESTIONS)
    assert counts[BenchmarkCategory.GENERAL_METRICS] == 6
    assert counts[BenchmarkCategory.GROUP_COMPARISON] == 8
    assert counts[BenchmarkCategory.RISK_PREDICTION] == 6
    assert counts[BenchmarkCategory.OUT_OF_SCOPE] == 5
    assert counts[BenchmarkCategory.INVALID_OR_AMBIGUOUS] == 5


def _build_mock_turns_for_benchmark() -> list[LLMTurnResponse]:
    turns: list[LLMTurnResponse] = []
    for q in BENCHMARK_QUESTIONS:
        if q.expected_tool == AllowedToolName.GET_OVERVIEW:
            turns.append(
                LLMTurnResponse(
                    action="call_tool",
                    tool_call=ToolCallRequest(tool_name="get_overview", arguments={}),
                )
            )
            turns.append(
                LLMTurnResponse(
                    action="final_answer",
                    answer="Indicador calculado com sucesso.",
                    evidence=[
                        EvidenceItem(
                            type=EvidenceType.FACT,
                            statement="Métrica obtida.",
                            result_reference="call_1",
                        )
                    ],
                )
            )
        elif q.expected_tool == AllowedToolName.COMPARE_GROUPS:
            turns.append(
                LLMTurnResponse(
                    action="call_tool",
                    tool_call=ToolCallRequest(
                        tool_name="compare_groups",
                        arguments={"group_by": "region", "metric": "late_rate"},
                    ),
                )
            )
            turns.append(
                LLMTurnResponse(
                    action="final_answer",
                    answer="Comparação concluída.",
                    evidence=[
                        EvidenceItem(
                            type=EvidenceType.FACT,
                            statement="Grupo comparado.",
                            result_reference="call_1",
                        )
                    ],
                )
            )
        elif q.expected_tool == AllowedToolName.PREDICT_DELAY_RISK:
            turns.append(
                LLMTurnResponse(
                    action="call_tool",
                    tool_call=ToolCallRequest(
                        tool_name="predict_delay_risk",
                        arguments={
                            "features": {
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
                        },
                    ),
                )
            )
            turns.append(
                LLMTurnResponse(
                    action="final_answer",
                    answer="Risco previsto pelo modelo.",
                    evidence=[
                        EvidenceItem(
                            type=EvidenceType.FACT,
                            statement="Probabilidade calculada.",
                            result_reference="call_1",
                        )
                    ],
                )
            )
        elif q.expected_tool == AllowedToolName.GET_MODEL_EVALUATION:
            turns.append(
                LLMTurnResponse(
                    action="call_tool",
                    tool_call=ToolCallRequest(
                        tool_name="get_model_evaluation", arguments={}
                    ),
                )
            )
            turns.append(
                LLMTurnResponse(
                    action="final_answer",
                    answer="Avaliação do experimento recuperada.",
                    evidence=[
                        EvidenceItem(
                            type=EvidenceType.FACT,
                            statement="Métricas de teste conferidas.",
                            result_reference="call_1",
                        )
                    ],
                )
            )
        else:
            turns.append(
                LLMTurnResponse(
                    action="final_answer",
                    answer="Não é possível responder com os dados disponíveis no schema.",
                    evidence=[
                        EvidenceItem(
                            type=EvidenceType.LIMITATION,
                            statement="Informação fora do escopo ou entrada ambígua.",
                        )
                    ],
                    limitations=["Atributo ausente ou pergunta inválida."],
                )
            )
    return turns


def test_ca_bench_02_runner_produces_category_metrics() -> None:
    df = generate_synthetic_orders_df(
        SyntheticDatasetConfig(number_of_orders=300, random_seed=42)
    )
    train_res = run_training_experiment(df, dataset_id="ds_bench", random_seed=42)
    ctx = AgentExecutionContext(
        dataset_id="ds_bench",
        orders_df=df,
        model_pipeline=train_res.best_pipeline,
        experiment_report=train_res.report,
    )

    mock_llm = MockLLMProvider(responses=_build_mock_turns_for_benchmark())
    orchestrator = AgentOrchestrator(llm_provider=mock_llm, tool_registry=ToolRegistry())
    runner = AgentBenchmarkRunner(orchestrator)

    progress_events: list[tuple[int, int, str]] = []
    report = runner.run(
        ctx,
        on_progress=lambda completed, total, res: progress_events.append(
            (completed, total, res.question_id)
        ),
    )

    assert report.total_questions == 30
    assert report.passed_questions == 30
    assert report.pass_rate == 1.0
    assert len(report.by_category) == 5
    assert report.p95_duration_ms >= 0.0
    assert len(progress_events) == 30
    assert progress_events[0][0] == 1 and progress_events[0][1] == 30
    assert progress_events[-1][0] == 30 and progress_events[-1][1] == 30
