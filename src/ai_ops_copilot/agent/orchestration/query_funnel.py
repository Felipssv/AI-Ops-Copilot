import re
from typing import Any

from pydantic import BaseModel, Field

from ai_ops_copilot.agent.orchestration.time_resolver import (
    ResolvedTimeRange,
    resolve_time_expression,
)
from ai_ops_copilot.domain.agent import AllowedToolName, ToolCallRequest
from ai_ops_copilot.domain.datasets import AnalyticsMetric


class QueryFunnelSpec(BaseModel):
    """Especificação determinística de filtros e métricas extraídos da pergunta do usuário."""

    time_range: ResolvedTimeRange
    dimension_filters: dict[str, Any] = Field(default_factory=dict)
    requested_metrics: list[AnalyticsMetric] = Field(default_factory=list)


_REGION_ALIASES: tuple[tuple[str, str], ...] = (
    (r"\b(central|centro)\b", "central"),
    (r"\b(north|norte)\b", "north"),
    (r"\b(south|sul)\b", "south"),
    (r"\b(east|leste)\b", "east"),
    (r"\b(west|oeste)\b", "west"),
)

_CATEGORY_ALIASES: tuple[tuple[str, str], ...] = (
    (r"\b(fast[\s_-]?food|lanche|lanches)\b", "fast_food"),
    (r"\b(restaurant|restaurantes?)\b", "restaurant"),
    (r"\b(market|mercados?|supermercados?)\b", "market"),
    (r"\b(pharmacy|farmacias?|farmácias?)\b", "pharmacy"),
    (r"\b(bakery|padarias?)\b", "bakery"),
)

_WEEKDAY_ALIASES: tuple[tuple[str, int], ...] = (
    (r"\bsegunda(?:-feira)?\b", 0),
    (r"\bter[cç]a(?:-feira)?\b", 1),
    (r"\bquarta(?:-feira)?\b", 2),
    (r"\bquinta(?:-feira)?\b", 3),
    (r"\bsexta(?:-feira)?\b", 4),
    (r"\bs[aá]bados?\b", 5),
    (r"\bdomingos?\b", 6),
)


def extract_requested_metrics(question: str) -> list[AnalyticsMetric]:
    """Identifica todas as métricas operacionais mencionadas na pergunta."""
    lowered = question.split("[Continuação")[0].lower()
    metrics: list[AnalyticsMetric] = []

    if any(k in lowered for k in ("minutos de atraso", "atraso médio", "atraso medio", "tempo de atraso")):
        metrics.append("avg_delay_minutes")
    if any(
        k in lowered
        for k in ("taxa de atraso", "percentual de atraso", "atrasa mais", "atrasa menos", "mais atraso", "menos atraso", "mais atrasos", "menos atrasos")
    ):
        metrics.append("late_rate")
    if any(k in lowered for k in ("ticket", "valor médio", "valor medio", "preço", "preco", "valor dos pedidos")):
        metrics.append("avg_order_value")
    if any(k in lowered for k in ("preparo", "preparação", "preparacao")):
        metrics.append("avg_prep_minutes")
    if any(k in lowered for k in ("tempo de entrega", "tempo médio de entrega", "tempo medio de entrega", "duração da entrega")):
        metrics.append("avg_delivery_minutes")
    if any(k in lowered for k in ("volume", "quantidade de pedidos", "quantos pedidos", "total de pedidos", "contagem")):
        metrics.append("order_count")

    return metrics


def extract_dimension_filters(question: str) -> dict[str, Any]:
    """Extrai filtros explícitos de região, categoria, dia da semana e fim de semana."""
    lowered = question.split("[Continuação")[0].lower()
    filters: dict[str, Any] = {}

    matched_regions = [
        val for pattern, val in _REGION_ALIASES if re.search(pattern, lowered)
    ]
    if len(matched_regions) == 1:
        filters["region"] = matched_regions[0]

    matched_cats = [
        val for pattern, val in _CATEGORY_ALIASES if re.search(pattern, lowered)
    ]
    if len(matched_cats) == 1:
        filters["order_category"] = matched_cats[0]

    matched_days = [
        val for pattern, val in _WEEKDAY_ALIASES if re.search(pattern, lowered)
    ]
    if len(matched_days) == 1:
        filters["day_of_week"] = matched_days[0]
    elif any(k in lowered for k in ("fim de semana", "finais de semana", "final de semana")):
        if not any(k in lowered for k in ("dias úteis", "dias uteis", "dia útil", "dia util")):
            filters["is_weekend"] = True
    elif any(k in lowered for k in ("dias úteis", "dias uteis", "dia útil", "dia util")):
        filters["is_weekend"] = False

    return filters


def build_query_funnel(question: str) -> QueryFunnelSpec:
    """Constrói o funil completo de tempo, dimensões e métricas a partir da pergunta."""
    return QueryFunnelSpec(
        time_range=resolve_time_expression(question),
        dimension_filters=extract_dimension_filters(question),
        requested_metrics=extract_requested_metrics(question),
    )


def apply_funnel_to_tool_request(
    request: ToolCallRequest,
    funnel: QueryFunnelSpec,
) -> ToolCallRequest:
    """Injeta filtros determinísticos e múltiplas métricas nas chamadas analíticas do LLM."""
    if request.tool_name not in (
        AllowedToolName.GET_OVERVIEW.value,
        AllowedToolName.COMPARE_GROUPS.value,
    ):
        return request

    args = dict(request.arguments)
    tr = funnel.time_range

    # Garante aplicação exata do recorte temporal (ex.: 'às 11 horas' -> start_hour=11 E end_hour=11)
    if tr.start_date is not None:
        args["start_date"] = tr.start_date
    if tr.end_date is not None:
        args["end_date"] = tr.end_date
    if tr.start_hour is not None:
        args["start_hour"] = tr.start_hour
    if tr.end_hour is not None:
        args["end_hour"] = tr.end_hour

    if request.tool_name == AllowedToolName.COMPARE_GROUPS.value:
        group_by = args.get("group_by")
        merged_filters = dict(args.get("filters") or {})
        for col, val in funnel.dimension_filters.items():
            # Não filtra pela própria dimensão que está sendo agrupada/comparada!
            if col != group_by and col not in merged_filters:
                merged_filters[col] = val
        if merged_filters:
            args["filters"] = merged_filters

        if len(funnel.requested_metrics) > 1 and not args.get("metrics"):
            args["metrics"] = list(funnel.requested_metrics)

    elif request.tool_name == AllowedToolName.GET_OVERVIEW.value:
        if funnel.dimension_filters and not args.get("filters"):
            args["filters"] = dict(funnel.dimension_filters)

    return ToolCallRequest(tool_name=request.tool_name, arguments=args)
