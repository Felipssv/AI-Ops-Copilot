from datetime import datetime, timezone
import os
from pathlib import Path
import threading
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, File, Request, UploadFile

load_dotenv()
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ai_ops_copilot.agent.orchestration import AgentOrchestrator
from ai_ops_copilot.agent.runtime import LLMProvider, OllamaAdapter
from ai_ops_copilot.agent.tools import AgentExecutionContext, ToolRegistry
from ai_ops_copilot.data.analytics import (
    compare_groups,
    compute_late_rate_summary,
    compute_overview_metrics,
)
from ai_ops_copilot.data.generator import generate_synthetic_dataset
from ai_ops_copilot.data.ingestion import compute_file_sha256, load_orders_csv
from ai_ops_copilot.data.validation import validate_orders_dataframe
from ai_ops_copilot.domain.agent import AgentResponse, ChatMessage
from ai_ops_copilot.domain.datasets import (
    AnalyticsMetric,
    DatasetGenerationResult,
    DatasetQualityReport,
    DatasetSourceType,
    DatasetValidationStatus,
    GroupByDimension,
    GroupComparisonResponse,
    LateRateSummary,
    OverviewMetrics,
    SyntheticDatasetConfig,
)
from ai_ops_copilot.domain.exceptions import (
    DatasetNotFoundError,
    DatasetNotValidatedError,
    DomainError,
    InvalidFeaturesError,
    InvalidFileFormatError,
    LLMUnavailableError,
)
from ai_ops_copilot.domain.ml import DelayPredictionResponse, ExperimentReport
from ai_ops_copilot.domain.orders import OrderPredictionFeatures
from ai_ops_copilot.evaluation.benchmarks import (
    AgentBenchmarkRunner,
    BenchmarkQuestionResult,
    BenchmarkReport,
)
from ai_ops_copilot.evaluation.datasets import (
    BENCHMARK_QUESTIONS,
    BenchmarkCategory,
    BenchmarkQuestion,
)
from ai_ops_copilot.ml.artifacts import load_model_pipeline, save_model_pipeline
from ai_ops_copilot.ml.inference import predict_order_delay_risk
from ai_ops_copilot.ml.training import run_training_experiment
from ai_ops_copilot.persistence.database import PostgresStore


class TrainExperimentRequest(BaseModel):
    dataset_id: str
    random_seed: int = 42


class PredictRequest(BaseModel):
    features: OrderPredictionFeatures
    model_id: str | None = None


class AgentChatRequest(BaseModel):
    dataset_id: str
    question: str
    model_id: str | None = None
    history: list[ChatMessage] = Field(default_factory=list)


class BenchmarkRequest(BaseModel):
    dataset_id: str
    limit_per_category: int | None = None


class BenchmarkJobStatus(BaseModel):
    job_id: str
    dataset_id: str
    status: str
    total: int = Field(ge=0)
    completed: int = Field(ge=0)
    passed_so_far: int = Field(ge=0)
    current_question_id: str | None = None
    started_at: str
    finished_at: str | None = None
    report: BenchmarkReport | None = None
    error: str | None = None


def _map_domain_error_status(exc: DomainError) -> int:
    if isinstance(exc, DatasetNotFoundError) or exc.code.endswith("_NOT_FOUND"):
        return 404
    if isinstance(exc, LLMUnavailableError):
        return 503
    if isinstance(exc, (InvalidFileFormatError, InvalidFeaturesError, DatasetNotValidatedError)):
        return 400
    return 400


def create_app(
    store: Any | None = None,
    llm_provider: LLMProvider | None = None,
    data_dir: Path | str | None = None,
    artifacts_dir: Path | str | None = None,
) -> FastAPI:
    app = FastAPI(
        title="AI Ops Copilot API",
        version="1.0.0",
        description="API REST para dados operacionais, ML supervisionado e Agente de IA local.",
    )

    resolved_data_dir = Path(data_dir or os.getenv("DATA_DIR", "data"))
    resolved_artifacts_dir = Path(artifacts_dir or os.getenv("ARTIFACTS_DIR", "artifacts"))

    app.state.store = store
    app.state.llm_provider = llm_provider or OllamaAdapter(
        model_name=os.getenv("OLLAMA_MODEL_NAME", "qwen2.5:3b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        timeout_seconds=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")),
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "4096")),
        num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", "512")),
        keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "30m"),
    )
    app.state.tool_registry = ToolRegistry()
    app.state.benchmark_jobs: dict[str, dict[str, Any]] = {}
    app.state.benchmark_jobs_lock = threading.Lock()
    app.state.validated_df_cache: dict[tuple[str, str], Any] = {}
    app.state.model_pipeline_cache: dict[str, Any] = {}
    app.state.cache_lock = threading.Lock()

    def get_store() -> Any:
        if app.state.store is None:
            app.state.store = PostgresStore()
        return app.state.store

    def load_validated_df(dataset_id: str):
        db = get_store()
        ds = db.get_dataset(dataset_id)
        if ds["validation_status"] != DatasetValidationStatus.VALIDATED.value:
            raise DatasetNotValidatedError(
                dataset_id, reason=f"Status atual: {ds['validation_status']}"
            )
        cache_key = (dataset_id, str(ds.get("file_hash") or ds["file_path"]))
        with app.state.cache_lock:
            cached_df = app.state.validated_df_cache.get(cache_key)
        if cached_df is not None:
            return cached_df
        raw_df = load_orders_csv(ds["file_path"])
        valid_df = validate_orders_dataframe(raw_df, dataset_id=dataset_id).valid_df
        with app.state.cache_lock:
            app.state.validated_df_cache[cache_key] = valid_df
        return valid_df

    def load_cached_pipeline(artifact_path: str):
        with app.state.cache_lock:
            cached = app.state.model_pipeline_cache.get(artifact_path)
        if cached is not None:
            return cached
        pipeline = load_model_pipeline(artifact_path)
        with app.state.cache_lock:
            app.state.model_pipeline_cache[artifact_path] = pipeline
        return pipeline

    @app.exception_handler(DomainError)
    async def domain_error_handler(_: Request, exc: DomainError) -> JSONResponse:
        return JSONResponse(
            status_code=_map_domain_error_status(exc),
            content=exc.to_error_payload(),
        )

    @app.get("/api/v1/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/v1/datasets/generate", status_code=201, response_model=DatasetGenerationResult)
    def generate_dataset(config: SyntheticDatasetConfig) -> DatasetGenerationResult:
        db = get_store()
        result = generate_synthetic_dataset(
            config=config,
            output_dir=resolved_data_dir / "generated",
        )
        db.save_dataset(
            dataset_id=result.dataset_id,
            source_type=DatasetSourceType.SYNTHETIC,
            file_path=result.file_path or "",
            file_hash=result.file_hash or "",
            total_records=result.records,
        )
        return result

    @app.post("/api/v1/datasets", status_code=201)
    async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
        db = get_store()
        dataset_id = f"ds_{uuid4().hex[:12]}"
        upload_dir = resolved_data_dir / "samples"
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest_path = upload_dir / f"{dataset_id}.csv"

        content = await file.read()
        dest_path.write_bytes(content)

        try:
            df = load_orders_csv(dest_path)
        except DomainError:
            dest_path.unlink(missing_ok=True)
            raise

        file_hash = compute_file_sha256(dest_path)
        db.save_dataset(
            dataset_id=dataset_id,
            source_type=DatasetSourceType.IMPORTED,
            file_path=str(dest_path),
            file_hash=file_hash,
            total_records=len(df),
        )
        return {
            "dataset_id": dataset_id,
            "status": "created",
            "records": len(df),
            "file_hash": file_hash,
        }

    @app.get("/api/v1/datasets")
    def list_datasets() -> list[dict[str, Any]]:
        return get_store().list_datasets()

    @app.get("/api/v1/datasets/{dataset_id}")
    def get_dataset(dataset_id: str) -> dict[str, Any]:
        return get_store().get_dataset(dataset_id)

    @app.post("/api/v1/datasets/{dataset_id}/validate", response_model=DatasetQualityReport)
    def validate_dataset(dataset_id: str) -> DatasetQualityReport:
        db = get_store()
        ds = db.get_dataset(dataset_id)
        df = load_orders_csv(ds["file_path"])
        outcome = validate_orders_dataframe(df, dataset_id=dataset_id)
        db.update_dataset_validation(dataset_id, outcome.report)
        return outcome.report

    @app.get("/api/v1/datasets/{dataset_id}/quality")
    def get_dataset_quality(dataset_id: str) -> dict[str, Any]:
        ds = get_store().get_dataset(dataset_id)
        if ds["quality_report"] is None:
            raise DatasetNotValidatedError(dataset_id, reason="Validação ainda não executada.")
        return ds["quality_report"]

    @app.get("/api/v1/analytics/overview", response_model=OverviewMetrics)
    def analytics_overview(dataset_id: str) -> OverviewMetrics:
        valid_df = load_validated_df(dataset_id)
        return compute_overview_metrics(valid_df, dataset_id=dataset_id)

    @app.get("/api/v1/analytics/late-rate", response_model=LateRateSummary)
    def analytics_late_rate(dataset_id: str) -> LateRateSummary:
        valid_df = load_validated_df(dataset_id)
        return compute_late_rate_summary(valid_df, dataset_id=dataset_id)

    @app.get("/api/v1/analytics/groups", response_model=GroupComparisonResponse)
    def analytics_groups(
        dataset_id: str,
        group_by: GroupByDimension,
        metric: AnalyticsMetric,
    ) -> GroupComparisonResponse:
        valid_df = load_validated_df(dataset_id)
        return compare_groups(
            valid_df,
            dataset_id=dataset_id,
            group_by=group_by,
            metric=metric,
        )

    @app.post("/api/v1/ml/experiments", status_code=201, response_model=ExperimentReport)
    def train_experiment(req: TrainExperimentRequest) -> ExperimentReport:
        db = get_store()
        valid_df = load_validated_df(req.dataset_id)
        result = run_training_experiment(
            valid_df,
            dataset_id=req.dataset_id,
            random_seed=req.random_seed,
        )
        model_id = f"mdl_{uuid4().hex[:12]}"
        artifact_path = save_model_pipeline(
            result.best_pipeline,
            output_dir=resolved_artifacts_dir / "models",
            model_id=model_id,
        )
        report = result.report.model_copy(
            update={"model_artifact_path": str(artifact_path)}
        )
        db.save_experiment(report, model_id=model_id, artifact_path=str(artifact_path))
        return report

    @app.get("/api/v1/ml/experiments/{experiment_id}", response_model=ExperimentReport)
    def get_experiment(experiment_id: str) -> ExperimentReport:
        report = get_store().get_experiment(experiment_id)
        if report is None:
            raise DatasetNotFoundError(experiment_id)
        return report

    @app.post("/api/v1/ml/predict", response_model=DelayPredictionResponse)
    def predict_delay(req: PredictRequest) -> DelayPredictionResponse:
        db = get_store()
        model_meta = (
            db.get_model(req.model_id) if req.model_id else db.get_active_model()
        )
        if model_meta is None:
            raise DomainError(
                code="MODEL_NOT_AVAILABLE",
                message="Nenhum modelo treinado disponível para inferência.",
            )
        pipeline = load_cached_pipeline(model_meta["artifact_path"])
        return predict_order_delay_risk(
            pipeline=pipeline,
            features=req.features,
            model_id=model_meta["model_id"],
            model_version=model_meta["model_version"],
        )

    @app.get("/api/v1/agent/health")
    def agent_health() -> dict[str, Any]:
        provider: LLMProvider = app.state.llm_provider
        return {
            "available": provider.health_check(),
            "model_name": provider.model_name,
        }

    @app.post("/api/v1/agent/chat", response_model=AgentResponse)
    def agent_chat(req: AgentChatRequest) -> AgentResponse:
        db = get_store()
        valid_df = load_validated_df(req.dataset_id)
        model_meta = (
            db.get_model(req.model_id) if req.model_id else db.get_active_model()
        )
        pipeline = (
            load_cached_pipeline(model_meta["artifact_path"]) if model_meta else None
        )
        exp_report = (
            db.get_experiment(model_meta["experiment_id"]) if model_meta else None
        )

        ctx = AgentExecutionContext(
            dataset_id=req.dataset_id,
            orders_df=valid_df,
            model_pipeline=pipeline,
            model_id=model_meta["model_id"] if model_meta else "active_model",
            model_version=model_meta["model_version"] if model_meta else "1.0.0",
            experiment_report=exp_report,
        )
        orchestrator = AgentOrchestrator(
            llm_provider=app.state.llm_provider,
            tool_registry=app.state.tool_registry,
        )
        response = orchestrator.run(req.question, ctx, history=req.history)
        db.save_agent_run(response)
        return response

    @app.get("/api/v1/agent/runs")
    def list_agent_runs() -> list[dict[str, Any]]:
        return get_store().list_agent_runs()

    def _build_benchmark_context(dataset_id: str) -> AgentExecutionContext:
        db = get_store()
        valid_df = load_validated_df(dataset_id)
        model_meta = db.get_active_model()
        pipeline = (
            load_cached_pipeline(model_meta["artifact_path"]) if model_meta else None
        )
        exp_report = (
            db.get_experiment(model_meta["experiment_id"]) if model_meta else None
        )
        return AgentExecutionContext(
            dataset_id=dataset_id,
            orders_df=valid_df,
            model_pipeline=pipeline,
            model_id=model_meta["model_id"] if model_meta else "active_model",
            model_version=model_meta["model_version"] if model_meta else "1.0.0",
            experiment_report=exp_report,
        )

    def _select_benchmark_questions(
        limit_per_category: int | None,
    ) -> tuple[BenchmarkQuestion, ...]:
        if limit_per_category is not None and limit_per_category > 0:
            limited: list[BenchmarkQuestion] = []
            for cat in BenchmarkCategory:
                cat_qs = [q for q in BENCHMARK_QUESTIONS if q.category == cat]
                limited.extend(cat_qs[:limit_per_category])
            return tuple(limited)
        return BENCHMARK_QUESTIONS

    @app.post("/api/v1/benchmarks/agent", response_model=BenchmarkReport)
    def run_agent_benchmark(req: BenchmarkRequest) -> BenchmarkReport:
        db = get_store()
        ctx = _build_benchmark_context(req.dataset_id)
        orchestrator = AgentOrchestrator(
            llm_provider=app.state.llm_provider,
            tool_registry=app.state.tool_registry,
        )
        selected_questions = _select_benchmark_questions(req.limit_per_category)

        runner = AgentBenchmarkRunner(orchestrator)
        report = runner.run(ctx, questions=selected_questions)
        db.save_benchmark_run(
            benchmark_id=report.benchmark_id,
            dataset_id=report.dataset_id,
            model_name=report.model_name,
            total_questions=report.total_questions,
            passed_questions=report.passed_questions,
            report_payload=report.model_dump(),
        )
        return report

    @app.post(
        "/api/v1/benchmarks/agent/jobs",
        status_code=202,
        response_model=BenchmarkJobStatus,
    )
    def start_agent_benchmark_job(req: BenchmarkRequest) -> BenchmarkJobStatus:
        db = get_store()
        ctx = _build_benchmark_context(req.dataset_id)
        selected_questions = _select_benchmark_questions(req.limit_per_category)

        job_id = f"bjob_{uuid4().hex[:12]}"
        started_at = datetime.now(timezone.utc).isoformat()
        initial_state: dict[str, Any] = {
            "job_id": job_id,
            "dataset_id": req.dataset_id,
            "status": "running",
            "total": len(selected_questions),
            "completed": 0,
            "passed_so_far": 0,
            "current_question_id": None,
            "started_at": started_at,
            "finished_at": None,
            "report": None,
            "error": None,
        }
        with app.state.benchmark_jobs_lock:
            app.state.benchmark_jobs[job_id] = initial_state

        def _on_progress(
            completed: int,
            _total: int,
            q_result: BenchmarkQuestionResult,
        ) -> None:
            with app.state.benchmark_jobs_lock:
                job = app.state.benchmark_jobs[job_id]
                job["completed"] = completed
                job["current_question_id"] = q_result.question_id
                if q_result.passed:
                    job["passed_so_far"] += 1

        def _worker() -> None:
            try:
                orchestrator = AgentOrchestrator(
                    llm_provider=app.state.llm_provider,
                    tool_registry=app.state.tool_registry,
                )
                runner = AgentBenchmarkRunner(orchestrator)
                report = runner.run(
                    ctx,
                    questions=selected_questions,
                    on_progress=_on_progress,
                )
                db.save_benchmark_run(
                    benchmark_id=report.benchmark_id,
                    dataset_id=report.dataset_id,
                    model_name=report.model_name,
                    total_questions=report.total_questions,
                    passed_questions=report.passed_questions,
                    report_payload=report.model_dump(),
                )
                with app.state.benchmark_jobs_lock:
                    job = app.state.benchmark_jobs[job_id]
                    job["status"] = "completed"
                    job["report"] = report
                    job["finished_at"] = datetime.now(timezone.utc).isoformat()
            except Exception as exc:
                with app.state.benchmark_jobs_lock:
                    job = app.state.benchmark_jobs[job_id]
                    job["status"] = "failed"
                    job["error"] = str(exc)
                    job["finished_at"] = datetime.now(timezone.utc).isoformat()

        worker = threading.Thread(
            target=_worker,
            daemon=True,
            name=f"benchmark-{job_id}",
        )
        worker.start()

        return BenchmarkJobStatus(**initial_state)

    @app.get(
        "/api/v1/benchmarks/agent/jobs/{job_id}",
        response_model=BenchmarkJobStatus,
    )
    def get_agent_benchmark_job(job_id: str) -> BenchmarkJobStatus:
        with app.state.benchmark_jobs_lock:
            job = app.state.benchmark_jobs.get(job_id)
            if job is None:
                raise DomainError(
                    code="BENCHMARK_JOB_NOT_FOUND",
                    message=f"Job de benchmark '{job_id}' não encontrado.",
                )
            snapshot = dict(job)
        return BenchmarkJobStatus(**snapshot)

    return app


app = create_app()
