"""Submódulo de orquestração do Agente."""

from ai_ops_copilot.agent.orchestration.context_resolver import (
    is_follow_up_question,
    resolve_question_context,
)
from ai_ops_copilot.agent.orchestration.orchestrator import AgentOrchestrator
from ai_ops_copilot.agent.orchestration.query_funnel import (
    QueryFunnelSpec,
    apply_funnel_to_tool_request,
    build_query_funnel,
)
from ai_ops_copilot.agent.orchestration.result_slicer import (
    detect_extreme_focus,
    slice_tool_result_for_llm,
)
from ai_ops_copilot.agent.orchestration.time_resolver import (
    ResolvedTimeRange,
    resolve_time_expression,
)

__all__ = [
    "AgentOrchestrator",
    "QueryFunnelSpec",
    "ResolvedTimeRange",
    "apply_funnel_to_tool_request",
    "build_query_funnel",
    "detect_extreme_focus",
    "is_follow_up_question",
    "resolve_question_context",
    "resolve_time_expression",
    "slice_tool_result_for_llm",
]
