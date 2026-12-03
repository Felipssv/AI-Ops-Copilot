from typing import Any, Literal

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


def detect_extreme_focus(question: str) -> ExtremeFocus:
    """Detecta se a pergunta busca o maior valor, o menor valor ou uma comparação geral."""
    lowered = f" {' '.join(question.lower().split())} "
    # Se for pergunta de continuação reescrita ("e a menor? [Continuação: '...maior...']"),
    # priorizamos a intenção antes do colchete de contexto!
    primary_part = lowered.split("[continuação")[0]

    wants_high = any(kw in primary_part for kw in _HIGHEST_KEYWORDS)
    wants_low = any(kw in primary_part for kw in _LOWEST_KEYWORDS)

    if wants_high and not wants_low:
        return "highest"
    if wants_low and not wants_high:
        return "lowest"
    return "both"


def _slice_compare_groups(result: dict[str, Any], question: str) -> dict[str, Any]:
    results: list[dict[str, Any]] = result.get("results", [])
    focus = detect_extreme_focus(question)
    base = {
        "dataset_id": result.get("dataset_id"),
        "group_by": result.get("group_by"),
        "metric": result.get("metric"),
        "total_groups": len(results),
    }
    if not results:
        return {**base, "results": []}

    if focus == "highest":
        return {
            **base,
            "focus": "highest",
            "answer_target": results[0],
            "top_3_context": results[:3],
        }

    if focus == "lowest":
        bottom_asc = list(reversed(results[-3:]))
        return {
            **base,
            "focus": "lowest",
            "answer_target": results[-1],
            "bottom_3_context": bottom_asc,
        }

    # Comparação aberta: se houver poucos grupos (ex.: 5 regiões ou 2 em is_weekend), envia todos;
    # se houver muitos (ex.: 17-24 horas), envia apenas extremos + top 5.
    if len(results) <= 6:
        return {
            **base,
            "highest": results[0],
            "lowest": results[-1],
            "results": results,
        }

    return {
        **base,
        "highest": results[0],
        "lowest": results[-1],
        "top_5": results[:5],
        "bottom_3": list(reversed(results[-3:])),
    }


def _slice_get_overview(result: dict[str, Any], question: str) -> dict[str, Any]:
    lowered = question.lower()
    base = {"dataset_id": result.get("dataset_id")}

    wants_ticket = any(k in lowered for k in ("ticket", "valor", "preço", "preco", "receita"))
    wants_prep = "preparo" in lowered
    wants_deliv = "entrega" in lowered and "atras" not in lowered
    wants_late = any(k in lowered for k in ("atras", "taxa", "prazo", "quantos", "total"))

    selected: dict[str, Any] = dict(base)
    if wants_ticket and not (wants_prep or wants_deliv or wants_late):
        selected["total_orders"] = result.get("total_orders")
        selected["avg_order_value"] = result.get("avg_order_value")
        return selected

    if wants_prep and not wants_deliv:
        selected["avg_estimated_prep_minutes"] = result.get("avg_estimated_prep_minutes")
        selected["avg_actual_prep_minutes"] = result.get("avg_actual_prep_minutes")
        return selected

    if wants_deliv and not wants_prep:
        selected["avg_estimated_delivery_minutes"] = result.get("avg_estimated_delivery_minutes")
        selected["avg_actual_delivery_minutes"] = result.get("avg_actual_delivery_minutes")
        return selected

    # Resumo enxuto padrão focado em volume e atraso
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
        "winner_beats_baseline_pr_auc": (winner_test.get("pr_auc", 0.0) > base_test.get("pr_auc", 0.0)),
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
