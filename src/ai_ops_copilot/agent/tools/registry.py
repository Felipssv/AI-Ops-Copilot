from dataclasses import dataclass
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
    {"region", "order_category", "is_weekend", "day_of_week", "hour_of_day"}
)


class GetOverviewArgs(BaseModel):
    dataset_id: str | None = None


class CompareGroupsArgs(BaseModel):
    dataset_id: str | None = None
    group_by: GroupByDimension
    metric: AnalyticsMetric
    filters: dict[str, Any] | None = None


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
        """Retorna a especificação das 4 ferramentas para injetar no prompt do LLM."""
        return [
            {
                "name": AllowedToolName.GET_OVERVIEW.value,
                "description": "Retorna métricas globais do dataset (total de pedidos, taxa de atraso, ticket médio e tempos médios).",
                "arguments_schema": GetOverviewArgs.model_json_schema(),
            },
            {
                "name": AllowedToolName.COMPARE_GROUPS.value,
                "description": "Compara grupos do dataset por dimensão (region, order_category, hour_of_day, day_of_week, is_weekend) e métrica.",
                "arguments_schema": CompareGroupsArgs.model_json_schema(),
            },
            {
                "name": AllowedToolName.PREDICT_DELAY_RISK.value,
                "description": "Prevê a probabilidade e nível de risco de atraso para um pedido usando o modelo de ML treinado.",
                "arguments_schema": PredictDelayRiskArgs.model_json_schema(),
            },
            {
                "name": AllowedToolName.GET_MODEL_EVALUATION.value,
                "description": "Retorna as métricas do experimento de ML (baseline vs candidatos, Precision, Recall, F1, PR-AUC).",
                "arguments_schema": GetModelEvaluationArgs.model_json_schema(),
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

    def _run_get_overview(
        self, raw_args: dict[str, Any], context: AgentExecutionContext
    ) -> dict[str, Any]:
        args: GetOverviewArgs = self._validate_args(GetOverviewArgs, raw_args)  # type: ignore[assignment]
        target_id = args.dataset_id or context.dataset_id
        overview = compute_overview_metrics(context.orders_df, dataset_id=target_id)
        return overview.model_dump()

    def _run_compare_groups(
        self, raw_args: dict[str, Any], context: AgentExecutionContext
    ) -> dict[str, Any]:
        args: CompareGroupsArgs = self._validate_args(CompareGroupsArgs, raw_args)  # type: ignore[assignment]
        target_id = args.dataset_id or context.dataset_id
        df = context.orders_df

        if args.filters:
            df = enrich_orders_features(df)
            for col, val in args.filters.items():
                if col not in _FILTERABLE_COLUMNS:
                    raise DomainError(
                        code="INVALID_TOOL_ARGUMENTS",
                        message=f"Filtro '{col}' não permitido.",
                        details={"allowed_filters": sorted(_FILTERABLE_COLUMNS)},
                    )
                df = df.loc[df[col] == val]

        comparison = compare_groups(
            df,
            dataset_id=target_id,
            group_by=args.group_by,
            metric=args.metric,
        )
        return comparison.model_dump()

    def _run_predict_delay_risk(
        self, raw_args: dict[str, Any], context: AgentExecutionContext
    ) -> dict[str, Any]:
        if context.model_pipeline is None:
            raise DomainError(
                code="MODEL_NOT_AVAILABLE",
                message="Nenhum modelo de ML treinado está carregado no contexto.",
            )
        args: PredictDelayRiskArgs = self._validate_args(PredictDelayRiskArgs, raw_args)  # type: ignore[assignment]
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
