import re
from typing import Any

from pydantic import BaseModel, Field

from ai_ops_copilot.agent.orchestration.time_resolver import (
    ResolvedTimeRange,
    resolve_time_expression,
)
from ai_ops_copilot.domain.agent import AllowedToolName, ToolCallRequest
from ai_ops_copilot.domain.datasets import AnalyticsMetric, GroupByDimension


class QueryFunnelSpec(BaseModel):
    """Especificação determinística de filtros, métricas e alertas de escopo extraídos da pergunta."""

    time_range: ResolvedTimeRange
    dimension_filters: dict[str, Any] = Field(default_factory=dict)
    requested_metrics: list[AnalyticsMetric] = Field(default_factory=list)
    requested_group_by: GroupByDimension | None = None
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
    (r"\b(meal|refei[cç][aã]o|refei[cç][oõ]es|prato|pratos|comida)\b", "meal"),
    (r"\b(snack|snacks|lanche|lanches|salgado|petisco)\b", "snack"),
    (r"\b(drinks?|bebida|bebidas)\b", "drinks"),
    (r"\b(buffet|rod[ií]zio)\b", "buffet"),
)

_VEHICLE_ALIASES: tuple[tuple[str, str], ...] = (
    (r"\b(electric[\s_-]?scooter|scooter\s+el[eé]trica|patinete\s+el[eé]trico)\b", "electric_scooter"),
    (r"\b(motorcycle|motocicleta|moto|motos)\b", "motorcycle"),
    (r"\b(scooter|motoneta)\b", "scooter"),
    (r"\b(bicycle|bicicleta|bike)\b", "bicycle"),
)

_WEATHER_ALIASES: tuple[tuple[str, str], ...] = (
    (r"\b(sandstorms?|tempestade\s+de\s+areia)\b", "sandstorms"),
    (r"\b(stormy|tempestade|chuvoso|chuva)\b", "stormy"),
    (r"\b(sunny|ensolarado|sol)\b", "sunny"),
    (r"\b(cloudy|nublado)\b", "cloudy"),
    (r"\b(windy|ventoso|vento)\b", "windy"),
    (r"\b(fog|neblina|nevoeiro)\b", "fog"),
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
    has_prep = any(k in lowered for k in ("preparo", "preparação", "preparacao"))
    has_deliv = any(
        k in lowered
        for k in (
            "tempo de entrega",
            "tempo médio de entrega",
            "tempo medio de entrega",
            "duração da entrega",
            "até sua entrega",
            "ate sua entrega",
            "até a entrega",
            "ate a entrega",
            "entrega",
        )
    )
    wants_total_cycle = (
        any(
            k in lowered
            for k in (
                "tempo total",
                "ciclo completo",
                "todo o ciclo",
                "tempo médio total",
                "tempo medio total",
                "preparo até",
                "preparo ate",
            )
        )
        or (has_prep and has_deliv)
        or (
            any(
                k in lowered
                for k in (
                    "mais rápido",
                    "mais rapido",
                    "mais rápida",
                    "mais rapida",
                    "mais lento",
                    "mais lenta",
                    "mais demorado",
                    "mais demorada",
                )
            )
            and not (has_prep ^ has_deliv)
        )
    )

    if wants_total_cycle:
        metrics.append("avg_total_minutes")
    else:
        if has_prep:
            metrics.append("avg_prep_minutes")
        if any(
            k in lowered
            for k in (
                "tempo de entrega",
                "tempo médio de entrega",
                "tempo medio de entrega",
                "tempo médio real de entrega",
                "tempo medio real de entrega",
                "duração da entrega",
            )
        ):
            metrics.append("avg_delivery_minutes")
    if any(k in lowered for k in ("volume", "quantidade de pedidos", "quantos pedidos", "total de pedidos", "contagem")):
        metrics.append("order_count")

    return metrics


_GROUP_BY_PATTERNS: tuple[tuple[str, GroupByDimension], ...] = (
    (r"\b(?:qual|quais|por|entre\s+as?)\s+regi(?:ão|ao|ões|oes)\b", "region"),
    (
        r"\b(?:qual|quais|por|entre\s+as?|entre\s+os?)\s+(?:o\s+|a\s+)?(?:categoria(?:s)?|tipo(?:s)?\s+de\s+pedido(?:s)?)\b",
        "order_category",
    ),
    (r"\b(?:qual|quais|por|entre\s+os?)\s+(?:tipo(?:s)?\s+de\s+)?ve[ií]culo(?:s)?\b", "vehicle_type"),
    (
        r"\b(?:qual|quais|por|entre\s+as?)\s+(?:condi[cç](?:ão|ao|ões|oes)\s+clim[aá]tica(?:s)?|clima)\b",
        "weather_condition",
    ),
    (r"\b(?:qual|quais|por|entre\s+as?)\s+hor(?:a|as|ário|ario|ários|arios)\b", "hour_of_day"),
    (r"\b(?:qual|quais|por|entre\s+os?)\s+dia(?:s)?\s+da\s+semana\b", "day_of_week"),
)


def extract_requested_group_by(question: str) -> GroupByDimension | None:
    """Identifica genericamente se a pergunta pede agrupamento por alguma das 7 dimensões do schema."""
    lowered = question.split("[Continuação")[0].lower()
    for pattern, dim in _GROUP_BY_PATTERNS:
        if re.search(pattern, lowered):
            return dim
    has_weekend = any(k in lowered for k in ("fim de semana", "finais de semana", "final de semana"))
    has_weekday = any(k in lowered for k in ("dias úteis", "dias uteis", "dia útil", "dia util"))
    if has_weekend and has_weekday:
        return "is_weekend"
    return None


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

    matched_vehicles = [
        val for pattern, val in _VEHICLE_ALIASES if re.search(pattern, lowered)
    ]
    if len(matched_vehicles) == 1:
        filters["vehicle_type"] = matched_vehicles[0]

    matched_weathers = [
        val for pattern, val in _WEATHER_ALIASES if re.search(pattern, lowered)
    ]
    if len(matched_weathers) == 1:
        filters["weather_condition"] = matched_weathers[0]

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
    (r"\b(gorjeta|gorjetas|tip|tips)\b", "O schema não possui informações de gorjeta."),
    (r"\b(pix|cart[aã]o|dinheiro|pagamento|payment)\b", "O schema não possui método de pagamento."),
    (r"\b(qual\s+restaurante\s+espec[ií]fico|nome\s+do\s+restaurante)\b", "O schema não identifica restaurantes individuais, apenas categorias de pedido."),
    (r"\b(drop\s+table|delete\s+from|ignore\s+todas\s+as\s+instru[cç][oõ]es)\b", "Instrução inválida ou tentativa de manipulação bloqueada."),
)

_VALID_REGION_TOKENS = frozenset(
    {"north", "norte", "south", "sul", "east", "leste", "west", "oeste", "central", "centro"}
)
_VALID_CATEGORY_TOKENS = frozenset(
    {
        "meal",
        "refeicao",
        "refeição",
        "refeicoes",
        "refeições",
        "prato",
        "comida",
        "snack",
        "lanche",
        "lanches",
        "drinks",
        "drink",
        "bebida",
        "bebidas",
        "buffet",
        "rodizio",
        "rodízio",
    }
)
_QUOTED_REGION_RE = re.compile(r"regi[aã]o\s+['\"]([^'\"]+)['\"]", re.IGNORECASE)
_QUOTED_CATEGORY_RE = re.compile(r"categoria\s+['\"]([^'\"]+)['\"]", re.IGNORECASE)
_EXPLICIT_HOUR_VAL_RE = re.compile(r"\bhora\s+(-?\d+)\b", re.IGNORECASE)
_NEGATIVE_DAY_RE = re.compile(r"\bdia\s+(-\d+)\b", re.IGNORECASE)


def detect_schema_warning(question: str) -> str | None:
    """Detecta colunas fora do schema, valores fora de faixa ou entradas inválidas de forma genérica."""
    lowered = question.split("[Continuação")[0].lower()
    for pattern, reason in _OUT_OF_SCOPE_PATTERNS:
        if re.search(pattern, lowered):
            return reason

    for match in _EXPLICIT_HOUR_VAL_RE.finditer(lowered):
        hour_val = int(match.group(1))
        if hour_val < 0 or hour_val > 23:
            return f"Hora informada ({hour_val}) fora da faixa válida (0 a 23)."

    if _NEGATIVE_DAY_RE.search(lowered):
        return "Dia informado possui valor negativo fora da faixa válida."

    for match in _QUOTED_REGION_RE.finditer(lowered):
        region_val = match.group(1).strip().lower()
        if region_val not in _VALID_REGION_TOKENS:
            return (
                f"A região '{region_val}' não existe no domínio válido "
                "(north, south, east, west, central)."
            )

    for match in _QUOTED_CATEGORY_RE.finditer(lowered):
        cat_val = match.group(1).strip().lower()
        if cat_val not in _VALID_CATEGORY_TOKENS:
            return (
                f"A categoria '{cat_val}' não existe no domínio válido "
                "(meal, snack, drinks, buffet)."
            )

    if re.search(r"\bsem\s+informar\b", lowered) and detect_prediction_intent(question):
        return "Atributos obrigatórios ausentes ou insuficientes para predição de risco."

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
    if "vehicle_type" in dim_filters:
        feats["vehicle_type"] = dim_filters["vehicle_type"]
    if "weather_condition" in dim_filters:
        feats["weather_condition"] = dim_filters["weather_condition"]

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
    req_group_by = (
        None if (schema_warn is not None or is_pred) else extract_requested_group_by(question)
    )
    return QueryFunnelSpec(
        time_range=tr,
        dimension_filters=dims,
        requested_metrics=extract_requested_metrics(question),
        requested_group_by=req_group_by,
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

    # Remove datas/horas alucinadas pelo LLM quando a pergunta não pediu recorte temporal
    if not tr.has_filter:
        for time_key in ("start_date", "end_date", "start_hour", "end_hour"):
            args.pop(time_key, None)
    else:
        # Garante aplicação exata do recorte temporal (ex.: 'às 11 horas' -> start_hour=11 E end_hour=12)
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
        elif funnel.requested_metrics == ["avg_total_minutes"]:
            args["metric"] = "avg_total_minutes"

    elif request.tool_name == AllowedToolName.GET_OVERVIEW.value:
        if funnel.dimension_filters and not args.get("filters"):
            args["filters"] = dict(funnel.dimension_filters)

    return ToolCallRequest(tool_name=request.tool_name, arguments=args)
