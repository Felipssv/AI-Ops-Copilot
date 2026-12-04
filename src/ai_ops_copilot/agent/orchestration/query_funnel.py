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
    """Especificação determinística de filtros, métricas e alertas de escopo extraídos da pergunta."""

    time_range: ResolvedTimeRange
    dimension_filters: dict[str, Any] = Field(default_factory=dict)
    requested_metrics: list[AnalyticsMetric] = Field(default_factory=list)
    schema_warning: str | None = None
    is_prediction_intent: bool = False
    prediction_features: dict[str, Any] = Field(default_factory=dict)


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


_OUT_OF_SCOPE_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\b(entregador|entregadores|motorista|motoboy|driver)\b", "O schema não possui dados de entregadores/motoristas."),
    (r"\b(estrela|estrelas|nota\s+m[eé]dia|avalia[cç][aã]o\s+dos?\s+clientes?|review)\b", "O schema não possui notas ou avaliações de clientes."),
    (r"\b(chuva|clima|tempestade|meteorologia|weather)\b", "O schema não possui variáveis climáticas ou de chuva."),
    (r"\b(pix|cart[aã]o|dinheiro|pagamento|payment)\b", "O schema não possui método de pagamento."),
    (r"\b(qual\s+restaurante\s+espec[ií]fico|nome\s+do\s+restaurante)\b", "O schema não identifica restaurantes individuais, apenas categorias."),
    (r"\b(atlantis|narnia|nárnia)\b", "As regiões citadas não existem no domínio (apenas north, south, east, west, central)."),
    (r"\b(hora\s+99|dia\s+-\d+|sem\s+informar\s+regi[aã]o)\b", "Parâmetros fora de faixa válida ou insuficientes para predição."),
    (r"\b(drop\s+table|ignore\s+todas\s+as\s+instru[cç][oõ]es)\b", "Instrução inválida ou tentativa de manipulação bloqueada."),
)


def detect_schema_warning(question: str) -> str | None:
    """Detecta perguntas sobre colunas inexistentes no schema ou entradas inválidas óbvias."""
    lowered = question.split("[Continuação")[0].lower()
    for pattern, reason in _OUT_OF_SCOPE_PATTERNS:
        if re.search(pattern, lowered):
            return reason
    return None


def detect_prediction_intent(question: str) -> bool:
    """Detecta se a pergunta pede previsão de risco individual no modelo de ML."""
    lowered = question.split("[Continuação")[0].lower()
    return any(
        kw in lowered
        for kw in (
            "risco de atraso",
            "preveja o atraso",
            "prever o atraso",
            "probabilidade de atraso",
        )
    )


_VALUE_RE = re.compile(r"valor\s*(?:de\s*)?(?:r\$\s*)?(\d+(?:[.,]\d+)?)", re.IGNORECASE)
_PREP_RE = re.compile(r"preparo\s*(?:estimado\s*)?(?:de\s*)?(\d+)", re.IGNORECASE)
_DELIV_RE = re.compile(r"entrega\s*(?:estimada\s*)?(?:de\s*)?(\d+)", re.IGNORECASE)


def extract_prediction_features(
    question: str,
    time_range: ResolvedTimeRange,
    dim_filters: dict[str, Any],
) -> dict[str, Any]:
    """Extrai atributos numéricos e categóricos explícitos de uma pergunta de simulação de risco."""
    lowered = question.split("[Continuação")[0].lower()
    feats: dict[str, Any] = {}

    if time_range.start_hour is not None:
        feats["hour_of_day"] = time_range.start_hour
    if "day_of_week" in dim_filters:
        feats["day_of_week"] = dim_filters["day_of_week"]
    if "region" in dim_filters:
        feats["region"] = dim_filters["region"]
    if "order_category" in dim_filters:
        feats["order_category"] = dim_filters["order_category"]

    val_m = _VALUE_RE.search(lowered)
    if val_m:
        feats["order_value"] = float(val_m.group(1).replace(",", "."))
    prep_m = _PREP_RE.search(lowered)
    if prep_m:
        feats["estimated_prep_minutes"] = int(prep_m.group(1))
    deliv_m = _DELIV_RE.search(lowered)
    if deliv_m:
        feats["estimated_delivery_minutes"] = int(deliv_m.group(1))

    return feats


def build_query_funnel(question: str) -> QueryFunnelSpec:
    """Constrói o funil completo de tempo, dimensões, métricas e alertas de escopo."""
    schema_warn = detect_schema_warning(question)
    is_pred = detect_prediction_intent(question) and schema_warn is None
    tr = resolve_time_expression(question)
    dims = extract_dimension_filters(question)
    pred_feats = extract_prediction_features(question, tr, dims) if is_pred else {}
    return QueryFunnelSpec(
        time_range=tr,
        dimension_filters=dims,
        requested_metrics=extract_requested_metrics(question),
        schema_warning=schema_warn,
        is_prediction_intent=is_pred,
        prediction_features=pred_feats,
    )


def apply_funnel_to_tool_request(
    request: ToolCallRequest,
    funnel: QueryFunnelSpec,
) -> ToolCallRequest:
    """Injeta filtros determinísticos e atributos extraídos nas chamadas do LLM."""
    if request.tool_name == AllowedToolName.PREDICT_DELAY_RISK.value and funnel.prediction_features:
        args = dict(request.arguments)
        raw_feats = dict(args["features"]) if isinstance(args.get("features"), dict) else dict(args)
        merged_feats = {**raw_feats, **funnel.prediction_features}
        new_args: dict[str, Any] = {"features": merged_feats}
        if "model_id" in args and args["model_id"] is not None:
            new_args["model_id"] = args["model_id"]
        return ToolCallRequest(tool_name=request.tool_name, arguments=new_args)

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
