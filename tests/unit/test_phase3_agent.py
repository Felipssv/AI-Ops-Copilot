import pytest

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
from ai_ops_copilot.domain.exceptions import DomainError, LLMUnavailableError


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
    mock_llm = MockLLMProvider(
        responses=[
            LLMTurnResponse(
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
        ]
    )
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
