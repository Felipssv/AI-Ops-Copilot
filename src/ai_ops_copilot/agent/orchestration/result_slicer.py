from typing import Any, Literal

from ai_ops_copilot.agent.orchestration.query_funnel import extract_requested_metrics
from ai_ops_copilot.domain.agent import AllowedToolName, ToolCallRecord

ExtremeFocus = Literal["highest", "lowest", "both"]

_HIGHEST_KEYWORDS = (
    "maior",
    "maiores",
    "mais",
    "pior",
    "piores",
    "critico",
    "crítico",
    "critica",
    "crítica",
    "pico",
    "maximo",
    "máximo",
    "topo",
    "lidera",
)

_LOWEST_KEYWORDS = (
    "menor",
    "menores",
    "menos",
    "melhor",
    "minimo",
    "mínimo",
    "baixa",
    "baixo",
)

_LOWEST_PHRASES = (
    "mais rápido",
    "mais rapido",
    "mais rápida",
    "mais rapida",
    "mais veloz",
    "mais ágil",
    "mais agil",
    "mais curto",
    "mais curta",
    "menos demorado",
    "menos demorada",
)

_HIGHEST_PHRASES = (
    "mais lento",
    "mais lenta",
    "mais demorado",
    "mais demorada",
    "mais longo",
    "mais longa",
)

_OVERVIEW_METRIC_FIELDS: dict[str, tuple[str, ...]] = {
    "late_rate": ("total_orders", "late_orders", "on_time_orders", "late_rate"),
    "avg_delay_minutes": ("avg_delay_minutes", "avg_promised_total_minutes", "avg_actual_total_minutes"),
    "avg_order_value": ("total_orders", "avg_order_value"),
    "avg_prep_minutes": ("avg_estimated_prep_minutes", "avg_actual_prep_minutes"),
    "avg_delivery_minutes": ("avg_estimated_delivery_minutes", "avg_actual_delivery_minutes"),
    "avg_total_minutes": (
        "avg_actual_total_minutes",
        "avg_promised_total_minutes",
        "avg_actual_prep_minutes",
        "avg_actual_delivery_minutes",
    ),
    "order_count": ("total_orders", "late_orders", "on_time_orders"),
}


def detect_extreme_focus(question: str) -> ExtremeFocus:
    """Detecta se a pergunta busca o maior valor, o menor valor ou uma comparação geral."""
    lowered = f" {' '.join(question.lower().split())} "
    primary_part = lowered.split("[continuação")[0]

    # Expressões compostas de velocidade/duração têm precedência sobre o token isolado 'mais'
    has_lowest_phrase = any(p in primary_part for p in _LOWEST_PHRASES)
    has_highest_phrase = any(p in primary_part for p in _HIGHEST_PHRASES)
    if has_lowest_phrase and not has_highest_phrase:
        return "lowest"
    if has_highest_phrase and not has_lowest_phrase:
        return "highest"

    wants_high = any(kw in primary_part for kw in _HIGHEST_KEYWORDS)
    wants_low = any(kw in primary_part for kw in _LOWEST_KEYWORDS)

    if wants_high and not wants_low:
        return "highest"
    if wants_low and not wants_high:
        return "lowest"
    return "both"


def _slice_single_ranking(
    results: list[dict[str, Any]], focus: ExtremeFocus
) -> dict[str, Any]:
    if not results:
        return {"results": []}
    if focus == "highest":
        return {
            "focus": "highest",
            "answer_target": results[0],
            "top_3_context": results[:3],
        }
    if focus == "lowest":
        return {
            "focus": "lowest",
            "answer_target": results[-1],
            "bottom_3_context": list(reversed(results[-3:])),
        }
    if len(results) <= 6:
        return {"highest": results[0], "lowest": results[-1], "results": results}
    return {
        "highest": results[0],
        "lowest": results[-1],
        "top_5": results[:5],
        "bottom_3": list(reversed(results[-3:])),
    }


def _slice_compare_groups(result: dict[str, Any], question: str) -> dict[str, Any]:
    focus = detect_extreme_focus(question)
    applied_filters = result.get("applied_filters") or {}

    if "by_metric" in result:
        sliced_by_metric = {
            m: _slice_single_ranking(m_payload.get("results", []), focus)
            for m, m_payload in result["by_metric"].items()
        }
        return {
            "dataset_id": result.get("dataset_id"),
            "group_by": result.get("group_by"),
            "applied_filters": applied_filters,
            "by_metric": sliced_by_metric,
        }

    results: list[dict[str, Any]] = result.get("results", [])
    base = {
        "dataset_id": result.get("dataset_id"),
        "group_by": result.get("group_by"),
        "metric": result.get("metric"),
        "applied_filters": applied_filters,
        "total_groups": len(results),
    }
    return {**base, **_slice_single_ranking(results, focus)}


def _slice_get_overview(result: dict[str, Any], question: str) -> dict[str, Any]:
    requested = extract_requested_metrics(question)
    selected: dict[str, Any] = {"dataset_id": result.get("dataset_id")}

    if requested:
        for m in requested:
            for field in _OVERVIEW_METRIC_FIELDS.get(m, ()):
                if field in result:
                    selected[field] = result[field]
        return selected

    for key in (
        "total_orders",
        "late_orders",
        "on_time_orders",
        "late_rate",
        "avg_delay_minutes",
        "avg_order_value",
        "avg_promised_total_minutes",
        "avg_actual_total_minutes",
    ):
        if key in result:
            selected[key] = result[key]
    return selected


def _slice_model_evaluation(result: dict[str, Any]) -> dict[str, Any]:
    selected_name = result.get("selected_model_name")
    baseline = result.get("baseline_evaluation", {})
    candidates: list[dict[str, Any]] = result.get("candidate_evaluations", [])

    winner = next(
        (c for c in candidates if c.get("model_name") == selected_name),
        candidates[0] if candidates else {},
    )
    winner_test = dict(winner.get("test_metrics", {}))
    winner_test.pop("confusion_matrix", None)

    base_test = dict(baseline.get("test_metrics", {}))
    base_test.pop("confusion_matrix", None)

    ranking = sorted(
        [
            {
                "model_name": c.get("model_name"),
                "test_pr_auc": c.get("test_metrics", {}).get("pr_auc"),
                "test_f1_score": c.get("test_metrics", {}).get("f1_score"),
            }
            for c in candidates
        ],
        key=lambda item: (item["test_pr_auc"] or 0.0),
        reverse=True,
    )

    return {
        "experiment_id": result.get("experiment_id"),
        "selected_model_name": selected_name,
        "winner_beats_baseline_pr_auc": (
            winner_test.get("pr_auc", 0.0) > base_test.get("pr_auc", 0.0)
        ),
        "winner_test_metrics": winner_test,
        "baseline_test_metrics": base_test,
        "candidates_ranking": ranking,
    }


def slice_tool_result_for_llm(record: ToolCallRecord, question: str) -> dict[str, Any]:
    """Projeta e enxuga o JSON retornado por uma ferramenta para entregar apenas o essencial ao LLM."""
    if record.tool_name == AllowedToolName.COMPARE_GROUPS:
        return _slice_compare_groups(record.result, question)
    if record.tool_name == AllowedToolName.GET_OVERVIEW:
        return _slice_get_overview(record.result, question)
    if record.tool_name == AllowedToolName.GET_MODEL_EVALUATION:
        return _slice_model_evaluation(record.result)
    return record.result
