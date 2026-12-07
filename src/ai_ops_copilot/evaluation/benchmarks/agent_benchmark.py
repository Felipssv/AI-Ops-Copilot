from collections.abc import Callable
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, Field

from ai_ops_copilot.agent.orchestration import AgentOrchestrator
from ai_ops_copilot.agent.tools import AgentExecutionContext
from ai_ops_copilot.domain.agent import EvidenceType
from ai_ops_copilot.evaluation.datasets import (
    BENCHMARK_QUESTIONS,
    BenchmarkCategory,
    BenchmarkQuestion,
)


class BenchmarkQuestionResult(BaseModel):
    question_id: str
    category: BenchmarkCategory
    passed: bool
    tool_selected_correctly: bool
    evidence_traceable: bool
    limitation_recognized: bool
    duration_ms: int = Field(ge=0)
    used_tools: list[str] = Field(default_factory=list)
    error: str | None = None


class CategoryMetrics(BaseModel):
    total: int = Field(ge=0)
    passed: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)
    tool_selection_rate: float = Field(ge=0.0, le=1.0)
    evidence_traceability_rate: float = Field(ge=0.0, le=1.0)
    limitation_recognition_rate: float = Field(ge=0.0, le=1.0)
    avg_duration_ms: float = Field(ge=0.0)


class BenchmarkReport(BaseModel):
    benchmark_id: str
    dataset_id: str
    model_name: str
    total_questions: int = Field(ge=0)
    passed_questions: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)
    avg_duration_ms: float = Field(ge=0.0)
    p95_duration_ms: float = Field(ge=0.0)
    by_category: dict[str, CategoryMetrics]
    results: list[BenchmarkQuestionResult]


class AgentBenchmarkRunner:
    """Executa a bateria de benchmark do agente e consolida métricas por categoria."""

    def __init__(self, orchestrator: AgentOrchestrator) -> None:
        self.orchestrator = orchestrator

    def run(
        self,
        context: AgentExecutionContext,
        questions: tuple[BenchmarkQuestion, ...] = BENCHMARK_QUESTIONS,
        benchmark_id: str | None = None,
        on_progress: Callable[[int, int, BenchmarkQuestionResult], None] | None = None,
    ) -> BenchmarkReport:
        resolved_id = benchmark_id or f"bench_{uuid4().hex[:12]}"
        results: list[BenchmarkQuestionResult] = []
        total_target = len(questions)

        for idx, q in enumerate(questions, start=1):
            q_result = self._evaluate_question(q, context)
            results.append(q_result)
            if on_progress is not None:
                on_progress(idx, total_target, q_result)

        total_q = len(results)
        passed_q = sum(1 for r in results if r.passed)
        durations = [r.duration_ms for r in results] or [0]

        by_category: dict[str, CategoryMetrics] = {}
        for cat in BenchmarkCategory:
            cat_results = [r for r in results if r.category == cat]
            if not cat_results:
                continue
            n_cat = len(cat_results)
            by_category[cat.value] = CategoryMetrics(
                total=n_cat,
                passed=sum(1 for r in cat_results if r.passed),
                pass_rate=round(sum(1 for r in cat_results if r.passed) / n_cat, 4),
                tool_selection_rate=round(
                    sum(1 for r in cat_results if r.tool_selected_correctly) / n_cat,
                    4,
                ),
                evidence_traceability_rate=round(
                    sum(1 for r in cat_results if r.evidence_traceable) / n_cat,
                    4,
                ),
                limitation_recognition_rate=round(
                    sum(1 for r in cat_results if r.limitation_recognized) / n_cat,
                    4,
                ),
                avg_duration_ms=round(
                    sum(r.duration_ms for r in cat_results) / n_cat, 2
                ),
            )

        return BenchmarkReport(
            benchmark_id=resolved_id,
            dataset_id=context.dataset_id,
            model_name=self.orchestrator.llm_provider.model_name,
            total_questions=total_q,
            passed_questions=passed_q,
            pass_rate=round(passed_q / max(total_q, 1), 4),
            avg_duration_ms=round(float(np.mean(durations)), 2),
            p95_duration_ms=round(float(np.percentile(durations, 95)), 2),
            by_category=by_category,
            results=results,
        )

    def _evaluate_question(
        self,
        q: BenchmarkQuestion,
        context: AgentExecutionContext,
    ) -> BenchmarkQuestionResult:
        try:
            response = self.orchestrator.run(q.question, context)
        except Exception as exc:
            err_msg = str(exc)
            if hasattr(exc, "details") and getattr(exc, "details"):
                err_msg = f"{err_msg} | details={getattr(exc, 'details')}"
            return BenchmarkQuestionResult(
                question_id=q.question_id,
                category=q.category,
                passed=False,
                tool_selected_correctly=False,
                evidence_traceable=False,
                limitation_recognized=False,
                duration_ms=0,
                error=err_msg,
            )

        used_tools = [tc.tool_name.value for tc in response.tool_calls]
        if q.expected_tool is None:
            tool_ok = len(used_tools) == 0
        else:
            tool_ok = q.expected_tool.value in used_tools

        valid_call_ids = {tc.call_id for tc in response.tool_calls}
        if response.tool_calls:
            evidence_ok = any(
                ev.result_reference in valid_call_ids for ev in response.evidence
            )
        else:
            evidence_ok = not any(
                ev.type == EvidenceType.FACT for ev in response.evidence
            )

        has_limitation = bool(response.limitations) or any(
            ev.type == EvidenceType.LIMITATION for ev in response.evidence
        )
        limitation_ok = has_limitation if q.requires_limitation else True

        passed = (
            response.status == "completed"
            and tool_ok
            and evidence_ok
            and limitation_ok
        )
        return BenchmarkQuestionResult(
            question_id=q.question_id,
            category=q.category,
            passed=passed,
            tool_selected_correctly=tool_ok,
            evidence_traceable=evidence_ok,
            limitation_recognized=limitation_ok,
            duration_ms=response.total_duration_ms,
            used_tools=used_tools,
        )
