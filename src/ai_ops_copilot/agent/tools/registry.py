from dataclasses import dataclass
import re
import time
from typing import Any, Callable

import pandas as pd
from pydantic import BaseModel, ValidationError
from sklearn.pipeline import Pipeline

from ai_ops_copilot.data.analytics import (
    compare_groups,
    compute_overview_metrics,
    enrich_orders_features,
)
from ai_ops_copilot.domain.agent import (
    AllowedToolName,
    ToolCallRecord,
    ToolCallRequest,
)
from ai_ops_copilot.domain.datasets import AnalyticsMetric, GroupByDimension
from ai_ops_copilot.domain.exceptions import DomainError
from ai_ops_copilot.domain.ml import ExperimentReport
from ai_ops_copilot.domain.orders import OrderPredictionFeatures
from ai_ops_copilot.ml.inference import predict_order_delay_risk

_FILTERABLE_COLUMNS = frozenset(
    {
        "region",
        "order_category",
        "vehicle_type",
        "weather_condition",
        "is_weekend",
        "day_of_week",
        "hour_of_day",
    }
)

_PT_REGION_MAP = {
    "centro": "central",
    "central": "central",
    "norte": "north",
    "north": "north",
    "sul": "south",
    "south": "south",
    "leste": "east",
    "east": "east",
    "oeste": "west",
    "west": "west",
}

_PT_CATEGORY_MAP = {
    "meal": "meal",
    "refeicao": "meal",
    "refeição": "meal",
    "refeicoes": "meal",
    "refeições": "meal",
    "prato": "meal",
    "comida": "meal",
    "snack": "snack",
    "lanche": "snack",
    "lanches": "snack",
    "salgado": "snack",
    "petisco": "snack",
    "drinks": "drinks",
    "drink": "drinks",
    "bebida": "drinks",
    "bebidas": "drinks",
    "buffet": "buffet",
    "rodizio": "buffet",
    "rodízio": "buffet",
}

_PT_VEHICLE_MAP = {
    "motorcycle": "motorcycle",
    "moto": "motorcycle",
    "motocicleta": "motorcycle",
    "scooter": "scooter",
    "motoneta": "scooter",
    "electric_scooter": "electric_scooter",
    "electric scooter": "electric_scooter",
    "scooter eletrica": "electric_scooter",
    "scooter elétrica": "electric_scooter",
    "patinete eletrico": "electric_scooter",
    "patinete elétrico": "electric_scooter",
    "bicycle": "bicycle",
    "bicicleta": "bicycle",
    "bike": "bicycle",
}

_PT_WEATHER_MAP = {
    "sunny": "sunny",
    "sol": "sunny",
    "ensolarado": "sunny",
    "cloudy": "cloudy",
    "nublado": "cloudy",
    "windy": "windy",
    "vento": "windy",
    "ventoso": "windy",
    "fog": "fog",
    "neblina": "fog",
    "nevoeiro": "fog",
    "stormy": "stormy",
    "tempestade": "stormy",
    "chuva": "stormy",
    "chuvoso": "stormy",
    "sandstorms": "sandstorms",
    "tempestade de areia": "sandstorms",
    "areia": "sandstorms",
}

_PT_DAY_MAP = {
    "segunda": 0,
    "segunda-feira": 0,
    "terca": 1,
    "terça": 1,
    "terça-feira": 1,
    "quarta": 2,
    "quarta-feira": 2,
    "quinta": 3,
    "quinta-feira": 3,
    "sexta": 4,
    "sexta-feira": 4,
    "sabado": 5,
    "sábado": 5,
    "domingo": 6,
}

_FEATURE_KEY_ALIASES = {
    "hour": "hour_of_day",
    "hora": "hour_of_day",
    "weekday": "day_of_week",
    "dia": "day_of_week",
    "category": "order_category",
    "categoria": "order_category",
    "vehicle": "vehicle_type",
    "veiculo": "vehicle_type",
    "veículo": "vehicle_type",
    "tipo_veiculo": "vehicle_type",
    "weather": "weather_condition",
    "clima": "weather_condition",
    "condicao_climatica": "weather_condition",
    "regiao": "region",
    "região": "region",
    "value": "order_value",
    "valor": "order_value",
    "prep_minutes": "estimated_prep_minutes",
    "prep_time": "estimated_prep_minutes",
    "preparo": "estimated_prep_minutes",
    "delivery_minutes": "estimated_delivery_minutes",
    "delivery_time": "estimated_delivery_minutes",
    "entrega": "estimated_delivery_minutes",
}

_ALLOWED_FEATURE_INPUT_KEYS = frozenset(
    {
        "hour_of_day",
        "day_of_week",
        "region",
        "order_category",
        "vehicle_type",
        "weather_condition",
        "order_value",
        "estimated_prep_minutes",
        "estimated_delivery_minutes",
    }
)


class GetOverviewArgs(BaseModel):
    dataset_id: str | None = None
    filters: dict[str, Any] | None = None
    start_date: str | None = None
    end_date: str | None = None
    start_hour: int | None = None
    end_hour: int | None = None


class CompareGroupsArgs(BaseModel):
    dataset_id: str | None = None
    group_by: GroupByDimension
    metric: AnalyticsMetric = "late_rate"
    metrics: list[AnalyticsMetric] | None = None
    filters: dict[str, Any] | None = None
    start_date: str | None = None
    end_date: str | None = None
    start_hour: int | None = None
    end_hour: int | None = None


class PredictDelayRiskArgs(BaseModel):
    model_id: str | None = None
    features: OrderPredictionFeatures


class GetModelEvaluationArgs(BaseModel):
    model_id: str | None = None
    experiment_id: str | None = None


@dataclass(frozen=True)
class AgentExecutionContext:
    """Contexto determinístico de dados e modelo ativo para execução das ferramentas."""

    dataset_id: str
    orders_df: pd.DataFrame
    model_pipeline: Pipeline | None = None
    model_id: str = "active_model"
    model_version: str = "1.0.0"
    experiment_report: ExperimentReport | None = None


class ToolRegistry:
    """Catálogo fechado das 4 ferramentas permitidas ao agente."""

    def __init__(self) -> None:
        self._handlers: dict[
            AllowedToolName,
            Callable[[dict[str, Any], AgentExecutionContext], dict[str, Any]],
        ] = {
            AllowedToolName.GET_OVERVIEW: self._run_get_overview,
            AllowedToolName.COMPARE_GROUPS: self._run_compare_groups,
            AllowedToolName.PREDICT_DELAY_RISK: self._run_predict_delay_risk,
            AllowedToolName.GET_MODEL_EVALUATION: self._run_get_model_evaluation,
        }

    def describe_tools(self) -> list[dict[str, Any]]:
        """Retorna a especificação enxuta das 4 ferramentas para economizar tokens e focar a atenção do LLM."""
        return [
            {
                "name": AllowedToolName.GET_OVERVIEW.value,
                "description": (
                    "Métricas agregadas globais do dataset (total_orders, late_rate, avg_order_value, "
                    "tempos médios reais e estimados). Use para indicadores gerais ou comparação entre "
                    "métricas globais sem dimensão de agrupamento."
                ),
                "arguments": {
                    "start_date": "YYYY-MM-DD (opcional)",
                    "end_date": "YYYY-MM-DD (opcional)",
                    "start_hour": "0..23 inclusivo (opcional)",
                    "end_hour": "1..24 exclusivo, ex.: 8 e 11 = 08:00..10:59 (opcional)",
                },
            },
            {
                "name": AllowedToolName.COMPARE_GROUPS.value,
                "description": (
                    "Compara grupos segmentados por uma dimensão (region, order_category, vehicle_type, "
                    "weather_condition, hour_of_day, day_of_week, is_weekend). Use SOMENTE quando houver "
                    "agrupamento por uma dessas dimensões."
                ),
                "arguments": {
                    "group_by": "region | order_category | vehicle_type | weather_condition | hour_of_day | day_of_week | is_weekend (obrigatório)",
                    "metric": "late_rate | order_count | avg_delivery_minutes | avg_prep_minutes | avg_total_minutes (ciclo preparo+entrega) | avg_order_value | avg_delay_minutes",
                    "metrics": "lista opcional de métricas quando o usuário pedir mais de uma métrica na mesma pergunta",
                    "filters": "dict opcional ex.: {'region': 'central', 'order_category': 'meal', 'vehicle_type': 'motorcycle', 'weather_condition': 'sunny'}",
                    "start_date": "YYYY-MM-DD (opcional)",
                    "end_date": "YYYY-MM-DD (opcional)",
                    "start_hour": "0..23 inclusivo (opcional)",
                    "end_hour": "1..24 exclusivo, ex.: 8 e 11 = 08:00..10:59 (opcional)",
                },
            },
            {
                "name": AllowedToolName.PREDICT_DELAY_RISK.value,
                "description": (
                    "Prevê risco de atraso de 1 pedido no modelo de ML ativo. "
                    "Envie valores puros sem texto extra: hour_of_day (0..23), day_of_week (0=seg..6=dom), "
                    "region (north|south|east|west|central), order_category (meal|snack|drinks|buffet), "
                    "vehicle_type (motorcycle|scooter|electric_scooter|bicycle), "
                    "weather_condition (sunny|cloudy|windy|fog|stormy|sandstorms), "
                    "order_value (>0), estimated_prep_minutes (1..180), estimated_delivery_minutes (1..180)."
                ),
                "arguments": {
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
            },
            {
                "name": AllowedToolName.GET_MODEL_EVALUATION.value,
                "description": (
                    "Retorna o modelo de ML vencedor e suas métricas de avaliação no conjunto de teste "
                    "(PR-AUC, F1-score, Precision, Recall, ROC-AUC) vs baseline."
                ),
                "arguments": {},
            },
        ]

    def execute(
        self,
        request: ToolCallRequest,
        context: AgentExecutionContext,
        call_id: str,
    ) -> ToolCallRecord:
        try:
            tool_enum = AllowedToolName(request.tool_name)
        except ValueError as exc:
            raise DomainError(
                code="FORBIDDEN_TOOL",
                message=f"Ferramenta '{request.tool_name}' não pertence à allowlist permitida.",
                details={"tool_name": request.tool_name},
            ) from exc

        handler = self._handlers[tool_enum]
        start = time.perf_counter()
        result = handler(request.arguments, context)
        duration_ms = int((time.perf_counter() - start) * 1000)

        return ToolCallRecord(
            call_id=call_id,
            tool_name=tool_enum,
            arguments=request.arguments,
            result=result,
            duration_ms=duration_ms,
        )

    def _validate_args(
        self, schema_cls: type[BaseModel], raw_args: dict[str, Any]
    ) -> BaseModel:
        try:
            return schema_cls.model_validate(raw_args)
        except ValidationError as exc:
            raise DomainError(
                code="INVALID_TOOL_ARGUMENTS",
                message="Argumentos inválidos para a ferramenta solicitada.",
                details={"errors": exc.errors()},
            ) from exc

    def _apply_time_filters(
        self,
        df: pd.DataFrame,
        start_date: str | None,
        end_date: str | None,
        start_hour: int | None,
        end_hour: int | None,
    ) -> pd.DataFrame:
        if not any(v is not None for v in (start_date, end_date, start_hour, end_hour)):
            return df

        filtered = enrich_orders_features(df)
        dt_series = pd.to_datetime(filtered["created_at"])

        if start_date is not None:
            filtered = filtered.loc[dt_series.dt.date >= pd.to_datetime(start_date).date()]
            dt_series = pd.to_datetime(filtered["created_at"])
        if end_date is not None:
            filtered = filtered.loc[dt_series.dt.date <= pd.to_datetime(end_date).date()]
        if start_hour is not None:
            filtered = filtered.loc[filtered["hour_of_day"] >= start_hour]
        if end_hour is not None:
            filtered = filtered.loc[filtered["hour_of_day"] < end_hour]

        if filtered.empty:
            raise DomainError(
                code="NO_DATA_FOR_PERIOD",
                message="Não há registros no dataset para o período de tempo informado.",
                details={
                    "start_date": start_date,
                    "end_date": end_date,
                    "start_hour": start_hour,
                    "end_hour": end_hour,
                },
            )
        return filtered

    def _apply_dimension_filters(
        self, df: pd.DataFrame, filters: dict[str, Any] | None
    ) -> pd.DataFrame:
        if not filters:
            return df
        filtered = enrich_orders_features(df)
        for col, val in filters.items():
            if col not in _FILTERABLE_COLUMNS:
                raise DomainError(
                    code="INVALID_TOOL_ARGUMENTS",
                    message=f"Filtro '{col}' não permitido.",
                    details={"allowed_filters": sorted(_FILTERABLE_COLUMNS)},
                )
            filtered = filtered.loc[filtered[col] == val]
        if filtered.empty:
            raise DomainError(
                code="NO_DATA_FOR_PERIOD",
                message="Não há registros no dataset para os filtros informados.",
                details={"filters": filters},
            )
        return filtered

    def _run_get_overview(
        self, raw_args: dict[str, Any], context: AgentExecutionContext
    ) -> dict[str, Any]:
        args: GetOverviewArgs = self._validate_args(GetOverviewArgs, raw_args)  # type: ignore[assignment]
        target_id = args.dataset_id or context.dataset_id
        df = self._apply_time_filters(
            context.orders_df,
            args.start_date,
            args.end_date,
            args.start_hour,
            args.end_hour,
        )
        df = self._apply_dimension_filters(df, args.filters)
        overview = compute_overview_metrics(df, dataset_id=target_id)
        return overview.model_dump()

    def _run_compare_groups(
        self, raw_args: dict[str, Any], context: AgentExecutionContext
    ) -> dict[str, Any]:
        args: CompareGroupsArgs = self._validate_args(CompareGroupsArgs, raw_args)  # type: ignore[assignment]
        target_id = args.dataset_id or context.dataset_id
        df = self._apply_time_filters(
            context.orders_df,
            args.start_date,
            args.end_date,
            args.start_hour,
            args.end_hour,
        )
        df = self._apply_dimension_filters(df, args.filters)

        metric_list = list(dict.fromkeys(args.metrics)) if args.metrics else [args.metric]
        applied_filters = {
            k: v
            for k, v in {
                "filters": args.filters,
                "start_date": args.start_date,
                "end_date": args.end_date,
                "start_hour": args.start_hour,
                "end_hour": args.end_hour,
            }.items()
            if v is not None
        }

        if len(metric_list) == 1:
            single_metric = metric_list[0]
            comparison = compare_groups(
                df,
                dataset_id=target_id,
                group_by=args.group_by,
                metric=single_metric,
            )
            raw_payload = comparison.model_dump()
            results = raw_payload.get("results", [])
            summary = (
                {
                    "highest": results[0],
                    "lowest": results[-1],
                    "highest_text": f"{results[0]['group']} ({results[0]['value']})",
                    "lowest_text": f"{results[-1]['group']} ({results[-1]['value']})",
                }
                if results
                else {}
            )
            return {
                "dataset_id": raw_payload["dataset_id"],
                "group_by": raw_payload["group_by"],
                "metric": raw_payload["metric"],
                "applied_filters": applied_filters,
                "summary": summary,
                "results": results,
            }

        by_metric: dict[str, Any] = {}
        for m in metric_list:
            comp = compare_groups(df, dataset_id=target_id, group_by=args.group_by, metric=m)
            res_list = comp.model_dump().get("results", [])
            by_metric[m] = {
                "summary": (
                    {"highest": res_list[0], "lowest": res_list[-1]} if res_list else {}
                ),
                "results": res_list,
            }
        return {
            "dataset_id": target_id,
            "group_by": args.group_by,
            "metrics": metric_list,
            "applied_filters": applied_filters,
            "by_metric": by_metric,
        }

    def _run_predict_delay_risk(
        self, raw_args: dict[str, Any], context: AgentExecutionContext
    ) -> dict[str, Any]:
        if context.model_pipeline is None:
            raise DomainError(
                code="MODEL_NOT_AVAILABLE",
                message="Nenhum modelo de ML treinado está carregado no contexto.",
            )
        raw_features = (
            dict(raw_args["features"])
            if isinstance(raw_args.get("features"), dict)
            else dict(raw_args)
        )
        remapped: dict[str, Any] = {}
        for k, v in raw_features.items():
            canonical_k = _FEATURE_KEY_ALIASES.get(k.strip().lower(), k)
            if canonical_k in _ALLOWED_FEATURE_INPUT_KEYS:
                remapped[canonical_k] = v

        cleaned_features = remapped
        if isinstance(cleaned_features.get("region"), str):
            reg_key = cleaned_features["region"].strip().lower()
            cleaned_features["region"] = _PT_REGION_MAP.get(reg_key, reg_key)
        if isinstance(cleaned_features.get("order_category"), str):
            cat_key = cleaned_features["order_category"].strip().lower()
            cleaned_features["order_category"] = _PT_CATEGORY_MAP.get(cat_key, cat_key)
        if isinstance(cleaned_features.get("vehicle_type"), str):
            veh_key = cleaned_features["vehicle_type"].strip().lower()
            cleaned_features["vehicle_type"] = _PT_VEHICLE_MAP.get(veh_key, veh_key)
        if isinstance(cleaned_features.get("weather_condition"), str):
            w_key = cleaned_features["weather_condition"].strip().lower()
            cleaned_features["weather_condition"] = _PT_WEATHER_MAP.get(w_key, w_key)
        if isinstance(cleaned_features.get("day_of_week"), str):
            day_key = cleaned_features["day_of_week"].strip().lower()
            if day_key.isdigit():
                cleaned_features["day_of_week"] = int(day_key)
            elif day_key in _PT_DAY_MAP:
                cleaned_features["day_of_week"] = _PT_DAY_MAP[day_key]

        for num_key, caster in (
            ("hour_of_day", int),
            ("estimated_prep_minutes", int),
            ("estimated_delivery_minutes", int),
            ("order_value", float),
        ):
            val = cleaned_features.get(num_key)
            if isinstance(val, str):
                m = re.search(r"-?\d+(?:[.,]\d+)?", val)
                if m:
                    num_str = m.group(0).replace(",", ".")
                    cleaned_features[num_key] = caster(float(num_str))

        normalized_args: dict[str, Any] = {"features": cleaned_features}
        if "model_id" in raw_args and raw_args["model_id"] is not None:
            normalized_args["model_id"] = raw_args["model_id"]

        args: PredictDelayRiskArgs = self._validate_args(PredictDelayRiskArgs, normalized_args)  # type: ignore[assignment]
        prediction = predict_order_delay_risk(
            pipeline=context.model_pipeline,
            features=args.features,
            model_id=args.model_id or context.model_id,
            model_version=context.model_version,
        )
        return prediction.model_dump(mode="json")

    def _run_get_model_evaluation(
        self, raw_args: dict[str, Any], context: AgentExecutionContext
    ) -> dict[str, Any]:
        self._validate_args(GetModelEvaluationArgs, raw_args)
        if context.experiment_report is None:
            raise DomainError(
                code="MODEL_NOT_AVAILABLE",
                message="Nenhum relatório de avaliação de modelo está disponível no contexto.",
            )
        return context.experiment_report.model_dump()
