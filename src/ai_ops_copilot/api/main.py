from collections import OrderedDict
from datetime import datetime, timezone
import os
from pathlib import Path
import secrets
import threading
import time
from typing import Any, Callable
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ai_ops_copilot.agent.orchestration import AgentOrchestrator
from ai_ops_copilot.agent.runtime import (
    AnthropicAdapter,
    LLMProvider,
    LLMSessionVault,
    OllamaAdapter,
    OpenAICompatibleAdapter,
    create_llm_provider,
    pick_best_available_model,
)
from ai_ops_copilot.agent.tools import AgentExecutionContext, ToolRegistry
from ai_ops_copilot.data.analytics import (
    compare_groups,
    compute_late_rate_summary,
    compute_overview_metrics,
)
from ai_ops_copilot.data.generator import generate_synthetic_dataset
from ai_ops_copilot.data.ingestion import (
    compute_file_sha256,
    inspect_uploaded_csv_bytes,
    load_orders_csv,
)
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
from ai_ops_copilot.domain.orders import OrderPredictionFeatures, REQUIRED_ORDER_COLUMNS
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
from ai_ops_copilot.observability import (
    RuntimeMetricsCollector,
    configure_json_logger,
    emit_http_access_log,
    emit_runtime_summary_log,
    get_process_rss_mb,
)
from ai_ops_copilot.persistence.database import InMemoryStore, PostgresStore

load_dotenv()


class TrainExperimentRequest(BaseModel):
    dataset_id: str
    random_seed: int = 42


class PredictRequest(BaseModel):
    features: OrderPredictionFeatures
    model_id: str | None = None


class AgentChatRequest(BaseModel):
    dataset_id: str
    question: str = Field(..., min_length=1, max_length=2000)
    model_id: str | None = None
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)


class BenchmarkRequest(BaseModel):
    dataset_id: str
    limit_per_category: int | None = None


class LLMSessionCreateRequest(BaseModel):
    provider: str = Field(..., min_length=1, max_length=32)
    model_name: str | None = Field(default=None, max_length=128)
    api_key: str = Field(..., min_length=1, max_length=512)


class LLMSessionCreateResponse(BaseModel):
    session_token: str
    provider: str
    model_name: str
    available_models: list[str] = Field(default_factory=list)
    key_hint: str
    expires_at: str
    ttl_seconds: int = Field(ge=1)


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
    if exc.code == "TOO_MANY_REQUESTS":
        return 429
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
    deploy_mode: str | None = None,
    credential_verifier: Callable[[LLMProvider], Any] | None = None,
    admin_metrics_token: str | None = None,
) -> FastAPI:
    resolved_deploy_mode = (deploy_mode or os.getenv("DEPLOY_MODE", "local")).strip().lower()
    is_cloud = resolved_deploy_mode == "cloud"
    resolved_admin_token = (
        admin_metrics_token
        if admin_metrics_token is not None
        else os.getenv("ADMIN_METRICS_TOKEN", "")
    ).strip()
    max_upload_bytes = 10 * 1024 * 1024 if is_cloud else 25 * 1024 * 1024
    max_upload_rows = 10_000 if is_cloud else 100_000
    max_cached_dfs = 3 if is_cloud else 5
    max_cached_models = 2 if is_cloud else 3
    max_benchmark_jobs = 20

    app = FastAPI(
        title="AI Ops Copilot API",
        version="1.0.0",
        description="API REST para dados operacionais, ML supervisionado e Agente de IA local/BYOK.",
        docs_url=None if is_cloud else "/docs",
        redoc_url=None if is_cloud else "/redoc",
        openapi_url=None if is_cloud else "/openapi.json",
    )

    resolved_data_dir = Path(data_dir or os.getenv("DATA_DIR", "data"))
    resolved_artifacts_dir = Path(artifacts_dir or os.getenv("ARTIFACTS_DIR", "artifacts"))

    app.state.store = store
    app.state.storage_backend = "custom" if store is not None else "uninitialized"
    app.state.llm_provider = llm_provider or OllamaAdapter(
        model_name=os.getenv("OLLAMA_MODEL_NAME", "qwen2.5:3b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        timeout_seconds=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")),
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "4096")),
        num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", "512")),
        keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "30m"),
    )
    app.state.tool_registry = ToolRegistry()
    session_ttl = max(10, min(int(os.getenv("LLM_SESSION_TTL_SECONDS", "1200")), 7200))
    app.state.llm_session_vault = LLMSessionVault(ttl_seconds=session_ttl, max_sessions=200)
    benchmark_jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()
    app.state.benchmark_jobs = benchmark_jobs
    app.state.benchmark_jobs_lock = threading.Lock()
    validated_df_cache: OrderedDict[tuple[str, str], Any] = OrderedDict()
    app.state.validated_df_cache = validated_df_cache
    model_pipeline_cache: OrderedDict[str, Any] = OrderedDict()
    app.state.model_pipeline_cache = model_pipeline_cache
    app.state.store_lock = threading.Lock()
    app.state.cache_lock = threading.Lock()
    app.state.session_rate_lock = threading.Lock()
    session_rate_buckets: OrderedDict[str, list[float]] = OrderedDict()
    app.state.session_rate_buckets = session_rate_buckets
    app.state.train_semaphore = threading.Semaphore(1 if is_cloud else 2)
    app.state.benchmark_semaphore = threading.Semaphore(1 if is_cloud else 2)
    app.state.concurrency_lock = threading.Lock()
    app.state.active_trains = 0
    app.state.active_benchmarks = 0
    app.state.metrics = RuntimeMetricsCollector()
    app.state.access_logger = configure_json_logger()

    def get_store() -> Any:
        if app.state.store is None:
            with app.state.store_lock:
                if app.state.store is None:
                    backend = os.getenv("STORAGE_BACKEND", "auto").strip().lower()
                    configured_dsn = os.getenv("POSTGRES_DSN", "").strip()
                    mem_datasets = 5 if is_cloud else 20
                    mem_models = 3 if is_cloud else 10
                    if backend == "memory" or (backend == "auto" and is_cloud and not configured_dsn):
                        app.state.store = InMemoryStore(max_datasets=mem_datasets, max_models=mem_models)
                        app.state.storage_backend = "memory"
                    elif backend == "postgres":
                        app.state.store = PostgresStore()
                        app.state.storage_backend = "postgres"
                    else:
                        try:
                            app.state.store = PostgresStore()
                            app.state.storage_backend = "postgres"
                        except Exception:
                            app.state.store = InMemoryStore(max_datasets=mem_datasets, max_models=mem_models)
                            app.state.storage_backend = "memory"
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
            while len(app.state.validated_df_cache) >= max_cached_dfs:
                app.state.validated_df_cache.popitem(last=False)
            app.state.validated_df_cache[cache_key] = valid_df
        return valid_df

    def load_cached_pipeline(artifact_path: str):
        with app.state.cache_lock:
            cached = app.state.model_pipeline_cache.get(artifact_path)
        if cached is not None:
            return cached
        pipeline = load_model_pipeline(
            artifact_path,
            allowed_dir=resolved_artifacts_dir / "models",
        )
        with app.state.cache_lock:
            while len(app.state.model_pipeline_cache) >= max_cached_models:
                app.state.model_pipeline_cache.popitem(last=False)
            app.state.model_pipeline_cache[artifact_path] = pipeline
        return pipeline

    def resolve_request_llm_provider(
        request: Request,
        *,
        refresh_ttl: bool = True,
    ) -> LLMProvider:
        session_token = (request.headers.get("X-LLM-Session-Token") or "").strip()
        header_model = (request.headers.get("X-LLM-Model") or "").strip() or None
        if session_token:
            resolved = app.state.llm_session_vault.resolve_credentials(
                session_token,
                refresh_ttl=refresh_ttl,
            )
            if resolved is None:
                raise LLMUnavailableError(
                    message="Sessão de IA expirada ou revogada. Reconecte sua API Key na barra lateral.",
                    details={"reason": "session_expired"},
                )
            session_provider, stored_model, session_key = resolved
            return create_llm_provider(
                provider_name=session_provider,
                model_name=header_model or stored_model,
                api_key=session_key,
                allow_local_ollama=False,
                on_retry=app.state.metrics.record_llm_retry,
            )

        header_provider = (request.headers.get("X-LLM-Provider") or "").strip().lower()
        header_api_key = (request.headers.get("X-LLM-API-Key") or "").strip() or None

        if not header_provider:
            if is_cloud and isinstance(app.state.llm_provider, OllamaAdapter):
                raise LLMUnavailableError(
                    message="Em ambiente cloud, selecione um provedor de IA (Gemini, Claude, OpenAI ou Groq) e conecte sua API Key na barra lateral.",
                    details={"deploy_mode": resolved_deploy_mode},
                )
            return app.state.llm_provider

        return create_llm_provider(
            provider_name=header_provider,
            model_name=header_model,
            api_key=header_api_key,
            allow_local_ollama=not is_cloud,
            ollama_fallback=app.state.llm_provider,
            on_retry=app.state.metrics.record_llm_retry,
        )

    def _build_runtime_snapshot() -> dict[str, Any]:
        db = get_store()
        if hasattr(db, "stats"):
            store_stats = db.stats()
            datasets_in_store = int(store_stats.get("datasets", 0))
            models_in_store = int(store_stats.get("models", 0))
        else:
            datasets_in_store = len(db.list_datasets())
            models_in_store = 1 if db.get_active_model() is not None else 0

        with app.state.cache_lock:
            cached_dfs = len(app.state.validated_df_cache)
            cached_models = len(app.state.model_pipeline_cache)
        with app.state.benchmark_jobs_lock:
            running_jobs = sum(
                1 for job in app.state.benchmark_jobs.values() if job.get("status") == "running"
            )
        with app.state.concurrency_lock:
            active_trains = app.state.active_trains
            active_benchmarks = app.state.active_benchmarks

        return app.state.metrics.snapshot(
            deploy_mode=resolved_deploy_mode,
            storage_backend=app.state.storage_backend,
            active_trains=active_trains,
            active_benchmarks=active_benchmarks,
            running_benchmark_jobs=running_jobs,
            active_byok_sessions=app.state.llm_session_vault.active_count(),
            datasets_in_store=datasets_in_store,
            models_in_store=models_in_store,
            cached_dataframes=cached_dfs,
            cached_models=cached_models,
            memory_limit_mb=512.0 if is_cloud else None,
        )

    @app.middleware("http")
    async def telemetry_middleware(request: Request, call_next: Any) -> Any:
        raw_path = request.url.path
        is_probe = app.state.metrics.on_request_start(raw_path)
        started = time.perf_counter()
        status_code = 500
        response = None
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            duration_ms = (time.perf_counter() - started) * 1000.0
            meta = app.state.metrics.on_request_end(
                raw_path,
                status_code,
                duration_ms,
                is_probe=is_probe,
            )
            if response is not None:
                response.headers["X-Response-Time-Ms"] = f"{duration_ms:.2f}"
            if not is_probe or status_code >= 400:
                emit_http_access_log(
                    app.state.access_logger,
                    method=request.method,
                    path=raw_path,
                    normalized_path=meta["normalized_path"],
                    status_code=status_code,
                    duration_ms=duration_ms,
                    in_flight=meta["in_flight"],
                    rss_mb=meta["rss_mb"],
                )
                summary_trigger: str | None = None
                if status_code == 429:
                    summary_trigger = "status_429"
                elif status_code == 503:
                    summary_trigger = "status_503"
                elif status_code >= 500:
                    summary_trigger = "status_5xx"
                elif not is_probe and meta.get("total_requests", 0) > 0 and meta["total_requests"] % 25 == 0:
                    summary_trigger = "periodic_25"
                if summary_trigger is not None:
                    try:
                        emit_runtime_summary_log(
                            app.state.access_logger,
                            trigger=summary_trigger,
                            snapshot=_build_runtime_snapshot(),
                        )
                    except Exception:
                        pass

    @app.exception_handler(DomainError)
    async def domain_error_handler(_: Request, exc: DomainError) -> JSONResponse:
        return JSONResponse(
            status_code=_map_domain_error_status(exc),
            content=exc.to_error_payload(),
        )

    @app.exception_handler(Exception)
    async def unexpected_error_handler(_: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "INTERNAL_SERVER_ERROR",
                    "message": "Erro interno inesperado ao processar a solicitação.",
                    "details": {},
                }
            },
        )

    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        db = get_store()
        payload: dict[str, Any] = {
            "status": "ok",
            "deploy_mode": resolved_deploy_mode,
            "storage_backend": app.state.storage_backend,
            "max_upload_mb": round(max_upload_bytes / (1024 * 1024), 1),
            "max_upload_rows": max_upload_rows,
            "has_active_model": db.get_active_model() is not None,
        }
        if not is_cloud:
            payload["rss_mb"] = get_process_rss_mb()
            payload["in_flight_requests"] = app.state.metrics.in_flight_count()
        return payload

    @app.get("/api/v1/metrics/runtime", response_model=None)
    def runtime_metrics(request: Request) -> dict[str, Any] | JSONResponse:
        if is_cloud:
            if not resolved_admin_token:
                return JSONResponse(
                    status_code=404,
                    content={
                        "error": {
                            "code": "NOT_FOUND",
                            "message": "Endpoint não disponível neste ambiente.",
                            "details": {},
                        }
                    },
                )
            provided = (request.headers.get("X-Admin-Token") or "").strip()
            if not provided or not secrets.compare_digest(provided, resolved_admin_token):
                return JSONResponse(
                    status_code=403,
                    content={
                        "error": {
                            "code": "FORBIDDEN",
                            "message": "Token administrativo inválido ou ausente.",
                            "details": {},
                        }
                    },
                )
        return _build_runtime_snapshot()

    @app.post("/api/v1/datasets/generate", status_code=201, response_model=DatasetGenerationResult)
    def generate_dataset(config: SyntheticDatasetConfig) -> DatasetGenerationResult:
        if is_cloud and config.number_of_orders > max_upload_rows:
            raise InvalidFeaturesError(
                message=f"No modo cloud, a geração sintética é limitada a {max_upload_rows} registros.",
                details={"requested": config.number_of_orders, "max_rows": max_upload_rows},
            )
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
        chunks: list[bytes] = []
        total_read = 0
        chunk_size = 256 * 1024
        read_cap = max_upload_bytes + 1
        while total_read < read_cap:
            chunk = await file.read(min(chunk_size, read_cap - total_read))
            if not chunk:
                break
            chunks.append(chunk)
            total_read += len(chunk)
        content = b"".join(chunks)

        df, truncated_by_bytes, truncated_by_rows = inspect_uploaded_csv_bytes(
            content=content,
            filename=file.filename,
            content_type=file.content_type,
            max_bytes=max_upload_bytes,
            max_rows=max_upload_rows,
            truncate_excess=True,
        )

        dataset_id = f"ds_{uuid4().hex[:12]}"
        upload_dir = resolved_data_dir / "samples"
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest_path = upload_dir / f"{dataset_id}.csv"
        df[list(REQUIRED_ORDER_COLUMNS)].to_csv(dest_path, index=False, encoding="utf-8")

        file_hash = compute_file_sha256(dest_path)
        db.save_dataset(
            dataset_id=dataset_id,
            source_type=DatasetSourceType.IMPORTED,
            file_path=str(dest_path),
            file_hash=file_hash,
            total_records=len(df),
        )
        truncated = truncated_by_bytes or truncated_by_rows
        warning_msg: str | None = None
        if truncated:
            reasons: list[str] = []
            if truncated_by_bytes:
                reasons.append(f"tamanho ({max_upload_bytes // (1024 * 1024)} MB)")
            if truncated_by_rows:
                reasons.append(f"registros ({max_upload_rows:,} linhas)")
            warning_msg = (
                f"Arquivo maior que o limite de {' e '.join(reasons)} para este ambiente: "
                f"o CSV foi cortado automaticamente e apenas os primeiros {len(df):,} registros válidos foram mantidos."
            )
        return {
            "dataset_id": dataset_id,
            "status": "created",
            "records": len(df),
            "file_hash": file_hash,
            "truncated": truncated,
            "truncated_by_bytes": truncated_by_bytes,
            "truncated_by_rows": truncated_by_rows,
            "warning": warning_msg,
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
        if not app.state.train_semaphore.acquire(blocking=False):
            app.state.metrics.record_rejection("train_busy")
            raise DomainError(
                code="TOO_MANY_REQUESTS",
                message="Já existe um treinamento de ML em andamento. Aguarde a conclusão para iniciar outro.",
            )
        with app.state.concurrency_lock:
            app.state.active_trains += 1
        try:
            db = get_store()
            valid_df = load_validated_df(req.dataset_id)
            result = run_training_experiment(
                valid_df,
                dataset_id=req.dataset_id,
                random_seed=req.random_seed,
                n_jobs=1 if is_cloud else -1,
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
        finally:
            with app.state.concurrency_lock:
                app.state.active_trains = max(0, app.state.active_trains - 1)
            app.state.train_semaphore.release()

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

    @app.post(
        "/api/v1/llm/session",
        status_code=201,
        response_model=LLMSessionCreateResponse,
    )
    def create_llm_session(req: LLMSessionCreateRequest, request: Request) -> LLMSessionCreateResponse:
        client_host = request.client.host if request.client else "unknown"
        now_ts = time.monotonic()
        max_attempts = 15 if is_cloud else 60
        with app.state.session_rate_lock:
            bucket = [
                t for t in app.state.session_rate_buckets.get(client_host, []) if now_ts - t < 60.0
            ]
            if len(bucket) >= max_attempts:
                app.state.session_rate_buckets[client_host] = bucket
                app.state.metrics.record_rejection("session_rate_limited")
                raise DomainError(
                    code="TOO_MANY_REQUESTS",
                    message="Muitas tentativas de conexão BYOK em sequência. Aguarde 1 minuto e tente novamente.",
                )
            bucket.append(now_ts)
            app.state.session_rate_buckets[client_host] = bucket
            if len(app.state.session_rate_buckets) > 200:
                app.state.session_rate_buckets.popitem(last=False)

        provider_id = req.provider.strip().lower()
        if provider_id == "ollama":
            raise LLMUnavailableError(
                message="Ollama local não utiliza sessão BYOK com API Key.",
                details={"provider": "ollama"},
            )
        provider = create_llm_provider(
            provider_name=provider_id,
            model_name=req.model_name,
            api_key=req.api_key,
            allow_local_ollama=False,
        )
        available_models: list[str] = []
        if credential_verifier is not None:
            verified = credential_verifier(provider)
            if isinstance(verified, list):
                available_models = verified
        elif isinstance(provider, (OpenAICompatibleAdapter, AnthropicAdapter)):
            available_models = provider.verify_credentials()

        effective_model = pick_best_available_model(
            provider_name=provider_id,
            requested_model=provider.model_name,
            available_models=available_models,
        )
        created = app.state.llm_session_vault.create_session(
            provider=provider_id,
            model_name=effective_model,
            api_key=req.api_key,
        )
        return LLMSessionCreateResponse(**created, available_models=available_models)

    @app.get("/api/v1/llm/session")
    def get_llm_session(request: Request) -> dict[str, Any]:
        token = (request.headers.get("X-LLM-Session-Token") or "").strip()
        if not token:
            return {"active": False}
        status = app.state.llm_session_vault.get_session_status(token)
        if status is None:
            return {"active": False}
        return status

    @app.delete("/api/v1/llm/session")
    def delete_llm_session(request: Request) -> dict[str, bool]:
        token = (request.headers.get("X-LLM-Session-Token") or "").strip()
        revoked = app.state.llm_session_vault.revoke_session(token) if token else False
        return {"revoked": revoked}

    @app.get("/api/v1/agent/health")
    def agent_health(request: Request) -> dict[str, Any]:
        header_provider = (request.headers.get("X-LLM-Provider") or "").strip().lower()
        try:
            provider = resolve_request_llm_provider(request, refresh_ttl=False)
            return {
                "available": provider.health_check(),
                "model_name": provider.model_name,
                "provider": getattr(provider, "provider_name", header_provider or "ollama"),
            }
        except DomainError as exc:
            return {
                "available": False,
                "model_name": (request.headers.get("X-LLM-Model") or "").strip() or "unconfigured",
                "provider": header_provider or ("byok" if is_cloud else "ollama"),
                "reason": exc.message,
            }

    @app.post("/api/v1/agent/chat", response_model=AgentResponse)
    def agent_chat(req: AgentChatRequest, request: Request) -> AgentResponse:
        provider = resolve_request_llm_provider(request)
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
            llm_provider=provider,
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
    def run_agent_benchmark(req: BenchmarkRequest, request: Request) -> BenchmarkReport:
        if not app.state.benchmark_semaphore.acquire(blocking=False):
            app.state.metrics.record_rejection("benchmark_busy")
            raise DomainError(
                code="TOO_MANY_REQUESTS",
                message="Já existe um benchmark em execução. Aguarde o término para iniciar outro.",
            )
        with app.state.concurrency_lock:
            app.state.active_benchmarks += 1
        try:
            provider = resolve_request_llm_provider(request)
            db = get_store()
            ctx = _build_benchmark_context(req.dataset_id)
            orchestrator = AgentOrchestrator(
                llm_provider=provider,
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
        finally:
            with app.state.concurrency_lock:
                app.state.active_benchmarks = max(0, app.state.active_benchmarks - 1)
            app.state.benchmark_semaphore.release()

    @app.post(
        "/api/v1/benchmarks/agent/jobs",
        status_code=202,
        response_model=BenchmarkJobStatus,
    )
    def start_agent_benchmark_job(
        req: BenchmarkRequest, request: Request
    ) -> BenchmarkJobStatus:
        if not app.state.benchmark_semaphore.acquire(blocking=False):
            app.state.metrics.record_rejection("benchmark_busy")
            raise DomainError(
                code="TOO_MANY_REQUESTS",
                message="Já existe um benchmark em execução. Aguarde o término para iniciar outro.",
            )
        with app.state.concurrency_lock:
            app.state.active_benchmarks += 1
        worker_started = False
        try:
            provider = resolve_request_llm_provider(request)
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
                while len(app.state.benchmark_jobs) >= max_benchmark_jobs:
                    app.state.benchmark_jobs.popitem(last=False)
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
                        llm_provider=provider,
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
                    safe_err = (
                        exc.message
                        if isinstance(exc, DomainError)
                        else "Falha interna durante a execução do benchmark."
                    )
                    with app.state.benchmark_jobs_lock:
                        job = app.state.benchmark_jobs[job_id]
                        job["status"] = "failed"
                        job["error"] = safe_err
                        job["finished_at"] = datetime.now(timezone.utc).isoformat()
                finally:
                    with app.state.concurrency_lock:
                        app.state.active_benchmarks = max(0, app.state.active_benchmarks - 1)
                    app.state.benchmark_semaphore.release()

            worker = threading.Thread(
                target=_worker,
                daemon=True,
                name=f"benchmark-{job_id}",
            )
            worker.start()
            worker_started = True
            return BenchmarkJobStatus(**initial_state)
        finally:
            if not worker_started:
                with app.state.concurrency_lock:
                    app.state.active_benchmarks = max(0, app.state.active_benchmarks - 1)
                app.state.benchmark_semaphore.release()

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
