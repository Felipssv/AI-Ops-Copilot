from concurrent.futures import ThreadPoolExecutor
import io
import json
import logging
from pathlib import Path
import threading
from typing import Any

from fastapi.testclient import TestClient
import httpx

from ai_ops_copilot.agent.runtime import MockLLMProvider, OpenAICompatibleAdapter
from ai_ops_copilot.api import create_app
from ai_ops_copilot.domain.agent import (
    EvidenceItem,
    EvidenceType,
    LLMTurnResponse,
    ToolCallRequest,
)
from ai_ops_copilot.domain.ml import (
    ClassificationMetrics,
    ConfusionMatrixSummary,
    ExperimentReport,
    ModelSplitEvaluation,
)
from ai_ops_copilot.observability import (
    RuntimeMetricsCollector,
    emit_http_access_log,
    emit_runtime_summary_log,
    get_process_rss_mb,
    normalize_route_path,
)
from ai_ops_copilot.persistence.database import InMemoryStore


def test_normalize_route_path_and_rss() -> None:
    assert normalize_route_path("/api/v1/datasets/generate") == "/api/v1/datasets/generate"
    assert normalize_route_path("/api/v1/datasets/ds_abc123") == "/api/v1/datasets/{id}"
    assert (
        normalize_route_path("/api/v1/datasets/ds_abc123/validate?foo=bar")
        == "/api/v1/datasets/{id}/validate"
    )
    assert (
        normalize_route_path("/api/v1/datasets/ds_abc123/quality")
        == "/api/v1/datasets/{id}/quality"
    )
    assert normalize_route_path("/api/v1/ml/experiments/exp_999") == "/api/v1/ml/experiments/{id}"
    assert (
        normalize_route_path("/api/v1/benchmarks/agent/jobs/bjob_42")
        == "/api/v1/benchmarks/agent/jobs/{id}"
    )
    assert normalize_route_path("/api/v1/health") == "/api/v1/health"
    assert get_process_rss_mb() > 0.0


def test_runtime_metrics_collector_thread_safety_and_p95() -> None:
    collector = RuntimeMetricsCollector(max_latency_samples=100, max_routes=10, max_route_samples=50)

    def _worker(idx: int) -> None:
        is_probe = collector.on_request_start("/api/v1/analytics/overview")
        assert is_probe is False
        collector.on_request_end(
            f"/api/v1/datasets/ds_{idx % 5}/quality",
            200,
            float(10 + idx),
            is_probe=is_probe,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(40)))

    probe = collector.on_request_start("/api/v1/health")
    assert probe is True
    collector.on_request_end("/api/v1/health", 200, 2.0, is_probe=probe)

    collector.record_rejection("train_busy")
    collector.record_llm_retry("gemini", "http_503")

    snap = collector.snapshot(
        deploy_mode="cloud",
        storage_backend="memory",
        active_trains=0,
        active_benchmarks=0,
        running_benchmark_jobs=0,
        active_byok_sessions=2,
        datasets_in_store=1,
        models_in_store=1,
        cached_dataframes=1,
        cached_models=1,
        memory_limit_mb=512.0,
    )
    assert snap["concurrency"]["in_flight_requests"] == 0
    assert snap["concurrency"]["max_in_flight_requests"] >= 1
    assert snap["traffic"]["total_requests"] == 40
    assert snap["traffic"]["probe_requests"] == 1
    assert snap["traffic"]["status_counts"]["2xx"] == 40
    assert snap["traffic"]["rejection_reasons"]["train_busy"] == 1
    assert snap["traffic"]["llm_transient_retries"] == 1
    assert snap["latency_ms"]["p95"] >= snap["latency_ms"]["avg"] > 0.0
    assert snap["memory"]["limit_mb"] == 512.0
    assert len(snap["routes"]) == 1
    assert snap["routes"][0]["route"] == "/api/v1/datasets/{id}/quality"


def test_emit_http_access_log_outputs_clean_json_without_secrets(monkeypatch: Any) -> None:
    monkeypatch.setenv("API_ACCESS_LOG", "1")
    buf = io.StringIO()
    logger = logging.getLogger("test_access_logger_isolated")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(logging.StreamHandler(buf))

    record = emit_http_access_log(
        logger,
        method="get",
        path="/api/v1/datasets/ds_123?api_key=SECRET_DO_NOT_LOG",
        normalized_path="/api/v1/datasets/{id}",
        status_code=200,
        duration_ms=12.3456,
        in_flight=1,
        rss_mb=145.678,
    )
    raw_line = buf.getvalue().strip()
    parsed = json.loads(raw_line)
    assert parsed["event"] == "http_request"
    assert parsed["method"] == "GET"
    assert parsed["path"] == "/api/v1/datasets/ds_123"
    assert parsed["normalized_path"] == "/api/v1/datasets/{id}"
    assert parsed["status_code"] == 200
    assert parsed["duration_ms"] == 12.35
    assert parsed["rss_mb"] == 145.68
    assert "SECRET_DO_NOT_LOG" not in raw_line
    assert record["path"] == "/api/v1/datasets/ds_123"


def test_emit_runtime_summary_log_contains_metrics(monkeypatch: Any) -> None:
    monkeypatch.setenv("API_ACCESS_LOG", "1")
    buf = io.StringIO()
    logger = logging.getLogger("test_summary_logger_isolated")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(logging.StreamHandler(buf))

    snapshot = {
        "uptime_seconds": 12.5,
        "memory": {"rss_mb": 180.0, "peak_rss_mb": 210.0, "limit_mb": 512.0, "utilization_pct": 35.2},
        "concurrency": {"in_flight_requests": 1, "max_in_flight_requests": 3, "train_busy": False, "benchmark_busy": False},
        "traffic": {"total_requests": 25, "rejection_reasons": {"train_busy": 1}},
        "latency_ms": {"avg": 15.0, "p95": 42.0, "sample_size": 25},
        "resources": {"active_byok_sessions": 1, "datasets_in_store": 1, "models_in_store": 1},
    }
    record = emit_runtime_summary_log(logger, trigger="periodic_25", snapshot=snapshot)
    parsed = json.loads(buf.getvalue().strip())
    assert parsed["event"] == "runtime_summary"
    assert parsed["trigger"] == "periodic_25"
    assert parsed["memory"]["peak_rss_mb"] == 210.0
    assert parsed["traffic"]["rejection_reasons"]["train_busy"] == 1
    assert record["event"] == "runtime_summary"


def _dummy_experiment_report(dataset_id: str) -> Any:
    from ai_ops_copilot.ml.training.trainer import TrainingResult

    metrics = ClassificationMetrics(
        accuracy=0.8,
        precision=0.75,
        recall=0.7,
        f1_score=0.72,
        pr_auc=0.78,
        roc_auc=0.82,
        confusion_matrix=ConfusionMatrixSummary(
            true_negatives=10,
            false_positives=2,
            false_negatives=3,
            true_positives=7,
        ),
    )
    baseline = ModelSplitEvaluation(
        model_name="dummy_baseline",
        train_metrics=metrics,
        validation_metrics=metrics,
        test_metrics=metrics,
    )
    candidate = ModelSplitEvaluation(
        model_name="logistic_regression",
        train_metrics=metrics,
        validation_metrics=metrics,
        test_metrics=metrics,
    )
    report = ExperimentReport(
        experiment_id="exp_mock_conc",
        dataset_id=dataset_id,
        random_seed=42,
        selected_model_name="logistic_regression",
        baseline_evaluation=baseline,
        candidate_evaluations=[candidate],
        feature_columns=["hour_of_day"],
    )
    return TrainingResult(report=report, best_pipeline={"mock": True})


def test_api_runtime_metrics_and_semaphore_concurrency_in_cloud(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    app = create_app(
        store=InMemoryStore(max_datasets=5, max_models=3),
        llm_provider=MockLLMProvider([]),
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        deploy_mode="cloud",
        credential_verifier=lambda _provider: ["gemini-flash-latest"],
        admin_metrics_token="secret-admin-tok",
    )
    log_buf = io.StringIO()
    log_handler = logging.StreamHandler(log_buf)
    app.state.access_logger.addHandler(log_handler)
    client = TestClient(app)
    try:
        health_resp = client.get("/api/v1/health")
        assert health_resp.status_code == 200
        assert "X-Response-Time-Ms" in health_resp.headers
        health_data = health_resp.json()
        assert "rss_mb" not in health_data
        assert "in_flight_requests" not in health_data

        # Sem token ou token invalido em modo cloud -> 403
        assert client.get("/api/v1/metrics/runtime").status_code == 403
        assert (
            client.get(
                "/api/v1/metrics/runtime",
                headers={"X-Admin-Token": "wrong-token"},
            ).status_code
            == 403
        )

        gen_resp = client.post(
            "/api/v1/datasets/generate",
            json={"number_of_orders": 250, "random_seed": 42, "late_tolerance_minutes": 5},
        )
        assert gen_resp.status_code == 201
        dataset_id = gen_resp.json()["dataset_id"]
        assert client.post(f"/api/v1/datasets/{dataset_id}/validate").status_code == 200

        # Rajada paralela de leituras em analytics
        def _fetch_overview(_: int) -> int:
            return client.get("/api/v1/analytics/overview", params={"dataset_id": dataset_id}).status_code

        with ThreadPoolExecutor(max_workers=8) as pool:
            overview_statuses = list(pool.map(_fetch_overview, range(8)))
        assert all(code == 200 for code in overview_statuses)

        # Concorrencia de treinamento com barreira deterministica
        entered_train = threading.Event()
        release_train = threading.Event()

        def _blocking_train(valid_df: Any, *, dataset_id: str, random_seed: int, n_jobs: int) -> Any:  # noqa: ARG001
            entered_train.set()
            assert release_train.wait(timeout=5.0)
            return _dummy_experiment_report(dataset_id)

        monkeypatch.setattr("ai_ops_copilot.api.main.run_training_experiment", _blocking_train)
        monkeypatch.setattr(
            "ai_ops_copilot.api.main.save_model_pipeline",
            lambda _pipe, *, output_dir, model_id: output_dir / f"{model_id}.joblib",
        )

        first_result: list[int] = []

        def _run_first_train() -> None:
            r = client.post("/api/v1/ml/experiments", json={"dataset_id": dataset_id, "random_seed": 42})
            first_result.append(r.status_code)

        t1 = threading.Thread(target=_run_first_train)
        t1.start()
        try:
            assert entered_train.wait(timeout=5.0)
            second_train = client.post(
                "/api/v1/ml/experiments",
                json={"dataset_id": dataset_id, "random_seed": 43},
            )
            assert second_train.status_code == 429
        finally:
            release_train.set()
            t1.join(timeout=5.0)

        assert first_result == [201]

        # Semaforo de benchmark ocupado -> 429 + incremento de benchmark_busy
        assert app.state.benchmark_semaphore.acquire(blocking=False)
        try:
            busy_bench = client.post(
                "/api/v1/benchmarks/agent/jobs",
                json={"dataset_id": dataset_id, "limit_per_category": 1},
            )
            assert busy_bench.status_code == 429
        finally:
            app.state.benchmark_semaphore.release()

        # Rate limit de sessao BYOK (15/min em cloud -> 16a falha com 429)
        for _ in range(15):
            ok_sess = client.post(
                "/api/v1/llm/session",
                json={"provider": "gemini", "api_key": "AIzaFakeSecretKey001"},
            )
            assert ok_sess.status_code == 201
        rate_limited_sess = client.post(
            "/api/v1/llm/session",
            json={"provider": "gemini", "api_key": "AIzaFakeSecretKey001"},
        )
        assert rate_limited_sess.status_code == 429
        session_token = ok_sess.json()["session_token"]

        # Retry transitorio 503 em BYOK propagado para runtime metrics via on_retry
        adapter = OpenAICompatibleAdapter(
            provider_name="gemini",
            api_key="AIzaRetryKey001",
            transport=httpx.MockTransport(
                lambda _req, calls=[0]: (
                    calls.__setitem__(0, calls[0] + 1)
                    or (
                        httpx.Response(503, json={"error": {"message": "high demand"}})
                        if calls[0] == 1
                        else httpx.Response(
                            200,
                            json={
                                "choices": [
                                    {
                                        "message": {
                                            "content": LLMTurnResponse(
                                                action="call_tool",
                                                tool_call=ToolCallRequest(
                                                    tool_name="get_overview", arguments={}
                                                ),
                                            ).model_dump_json()
                                        }
                                    }
                                ]
                            },
                        )
                    )
                )
            ),
            sleep_fn=lambda _s: None,
            on_retry=app.state.metrics.record_llm_retry,
        )
        turn = adapter.generate_turn([{"role": "user", "content": "Qual a taxa de atraso?"}])
        assert turn.action == "call_tool"

        admin_headers = {"X-Admin-Token": "secret-admin-tok"}
        snap_before = client.get("/api/v1/metrics/runtime", headers=admin_headers).json()
        snap_after = client.get("/api/v1/metrics/runtime", headers=admin_headers).json()

        assert snap_after["traffic"]["total_requests"] == snap_before["traffic"]["total_requests"]
        assert snap_after["traffic"]["probe_requests"] == snap_before["traffic"]["probe_requests"] + 1
        assert snap_after["concurrency"]["active_trains"] == 0
        assert snap_after["concurrency"]["active_benchmarks"] == 0
        assert snap_after["traffic"]["rejection_reasons"]["train_busy"] == 1
        assert snap_after["traffic"]["rejection_reasons"]["benchmark_busy"] == 1
        assert snap_after["traffic"]["rejection_reasons"]["session_rate_limited"] == 1
        assert snap_after["traffic"]["status_counts"]["429"] == 3
        assert snap_after["traffic"]["llm_transient_retries"] == 1
        assert snap_after["resources"]["active_byok_sessions"] >= 1
        assert snap_after["resources"]["datasets_in_store"] == 1
        assert snap_after["resources"]["models_in_store"] == 1
        assert snap_after["memory"]["limit_mb"] == 512.0

        log_lines = [json.loads(line) for line in log_buf.getvalue().splitlines() if line.strip()]
        summary_events = [entry for entry in log_lines if entry.get("event") == "runtime_summary"]
        assert any(entry.get("trigger") == "status_429" for entry in summary_events)
        assert "secret-admin-tok" not in log_buf.getvalue()

        assert client.delete(
            "/api/v1/llm/session",
            headers={"X-LLM-Session-Token": session_token},
        ).status_code == 200
    finally:
        app.state.access_logger.removeHandler(log_handler)


def test_cloud_fail_closed_and_local_runtime_metrics(tmp_path: Path) -> None:
    cloud_app = create_app(
        store=InMemoryStore(max_datasets=5, max_models=3),
        llm_provider=MockLLMProvider([]),
        data_dir=tmp_path / "cloud_data",
        artifacts_dir=tmp_path / "cloud_artifacts",
        deploy_mode="cloud",
        admin_metrics_token="",
    )
    cloud_client = TestClient(cloud_app)
    cloud_health = cloud_client.get("/api/v1/health")
    assert cloud_health.status_code == 200
    assert "rss_mb" not in cloud_health.json()
    assert cloud_client.get("/api/v1/metrics/runtime").status_code == 404

    local_app = create_app(
        store=InMemoryStore(max_datasets=5, max_models=3),
        llm_provider=MockLLMProvider([]),
        data_dir=tmp_path / "local_data",
        artifacts_dir=tmp_path / "local_artifacts",
        deploy_mode="local",
    )
    local_client = TestClient(local_app)
    local_health = local_client.get("/api/v1/health")
    assert local_health.status_code == 200
    assert "rss_mb" in local_health.json()
    assert "in_flight_requests" in local_health.json()
    local_metrics = local_client.get("/api/v1/metrics/runtime")
    assert local_metrics.status_code == 200
    assert local_metrics.json()["deploy_mode"] == "local"
