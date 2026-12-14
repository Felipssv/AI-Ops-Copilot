from pathlib import Path
import time
from typing import Any

from fastapi.testclient import TestClient
import pytest

from ai_ops_copilot.agent.runtime import MockLLMProvider
from ai_ops_copilot.api import create_app
from ai_ops_copilot.domain.agent import (
    AgentResponse,
    EvidenceItem,
    EvidenceType,
    LLMTurnResponse,
    ToolCallRequest,
)
from ai_ops_copilot.domain.datasets import (
    DatasetQualityReport,
    DatasetSourceType,
    DatasetValidationStatus,
)
from ai_ops_copilot.domain.exceptions import DatasetNotFoundError, LLMUnavailableError
from ai_ops_copilot.domain.ml import ExperimentReport
from ai_ops_copilot.persistence.database import InMemoryStore


class _InMemoryStore:
    """Fake de PostgresStore em memória para testar toda a API ponta a ponta."""

    def __init__(self) -> None:
        self.datasets: dict[str, dict[str, Any]] = {}
        self.experiments: dict[str, ExperimentReport] = {}
        self.models: dict[str, dict[str, Any]] = {}
        self.agent_runs: list[AgentResponse] = []
        self.benchmarks: list[dict[str, Any]] = []

    def save_dataset(
        self,
        dataset_id: str,
        source_type: DatasetSourceType,
        file_path: str,
        file_hash: str,
        total_records: int,
        validation_status: DatasetValidationStatus = DatasetValidationStatus.CREATED,
    ) -> None:
        self.datasets[dataset_id] = {
            "dataset_id": dataset_id,
            "source_type": source_type.value,
            "file_path": file_path,
            "file_hash": file_hash,
            "total_records": total_records,
            "valid_records": 0,
            "invalid_records": 0,
            "validation_status": validation_status.value,
            "quality_report": None,
        }

    def update_dataset_validation(self, dataset_id: str, report: DatasetQualityReport) -> None:
        if dataset_id not in self.datasets:
            raise DatasetNotFoundError(dataset_id)
        self.datasets[dataset_id]["valid_records"] = report.valid_records
        self.datasets[dataset_id]["invalid_records"] = report.invalid_records
        self.datasets[dataset_id]["validation_status"] = (
            DatasetValidationStatus.VALIDATED.value
            if report.status == "completed"
            else DatasetValidationStatus.INVALID.value
        )
        self.datasets[dataset_id]["quality_report"] = report.model_dump()

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        if dataset_id not in self.datasets:
            raise DatasetNotFoundError(dataset_id)
        return self.datasets[dataset_id]

    def list_datasets(self) -> list[dict[str, Any]]:
        return list(self.datasets.values())

    def save_experiment(
        self,
        report: ExperimentReport,
        model_id: str,
        artifact_path: str,
        model_version: str = "1.0.0",
    ) -> None:
        self.experiments[report.experiment_id] = report
        for m in self.models.values():
            m["is_active"] = False
        self.models[model_id] = {
            "model_id": model_id,
            "experiment_id": report.experiment_id,
            "model_name": report.selected_model_name,
            "model_version": model_version,
            "artifact_path": artifact_path,
            "is_active": True,
        }

    def get_experiment(self, experiment_id: str) -> ExperimentReport | None:
        return self.experiments.get(experiment_id)

    def get_active_model(self) -> dict[str, Any] | None:
        for m in self.models.values():
            if m["is_active"]:
                return m
        return None

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        return self.models.get(model_id)

    def save_agent_run(self, response: AgentResponse) -> None:
        self.agent_runs.append(response)

    def list_agent_runs(self) -> list[dict[str, Any]]:
        return [r.model_dump() for r in self.agent_runs]

    def save_benchmark_run(self, **kwargs: Any) -> None:
        self.benchmarks.append(kwargs)


def test_full_api_end_to_end_flow(tmp_path: Path) -> None:
    store = _InMemoryStore()
    mock_llm = MockLLMProvider(
        responses=[
            LLMTurnResponse(
                action="call_tool",
                tool_call=ToolCallRequest(
                    tool_name="compare_groups",
                    arguments={"group_by": "region", "metric": "late_rate"},
                ),
            ),
            LLMTurnResponse(
                action="final_answer",
                answer="A região central possui maior taxa de atraso.",
                evidence=[
                    EvidenceItem(
                        type=EvidenceType.FACT,
                        statement="Região central analisada.",
                        result_reference="call_1",
                    )
                ],
            ),
        ]
    )
    app = create_app(
        store=store,
        llm_provider=mock_llm,
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
    )
    client = TestClient(app)

    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/agent/health").json()["available"] is True

    # 1. Gerar dataset
    gen_resp = client.post(
        "/api/v1/datasets/generate",
        json={"number_of_orders": 250, "random_seed": 42},
    )
    assert gen_resp.status_code == 201
    dataset_id = gen_resp.json()["dataset_id"]

    # 2. Tentar analytics antes da validação deve retornar 400 DATASET_NOT_VALIDATED
    unvalidated = client.get(f"/api/v1/analytics/overview?dataset_id={dataset_id}")
    assert unvalidated.status_code == 400
    assert unvalidated.json()["error"]["code"] == "DATASET_NOT_VALIDATED"

    # 3. Validar dataset
    val_resp = client.post(f"/api/v1/datasets/{dataset_id}/validate")
    assert val_resp.status_code == 200
    assert val_resp.json()["status"] == "completed"

    # 4. Analytics
    ov_resp = client.get(f"/api/v1/analytics/overview?dataset_id={dataset_id}")
    assert ov_resp.status_code == 200
    assert ov_resp.json()["total_orders"] == 250

    # 5. Treinar modelo de ML
    exp_resp = client.post(
        "/api/v1/ml/experiments",
        json={"dataset_id": dataset_id, "random_seed": 42},
    )
    assert exp_resp.status_code == 201
    assert exp_resp.json()["selected_model_name"] in {
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
        "knn",
        "xgboost",
        "catboost",
    }

    # 6. Prever risco de atraso
    pred_resp = client.post(
        "/api/v1/ml/predict",
        json={
            "features": {
                "hour_of_day": 19,
                "day_of_week": 5,
                "region": "central",
                "order_category": "meal",
                "vehicle_type": "motorcycle",
                "weather_condition": "sunny",
                "order_value": 140.0,
                "estimated_prep_minutes": 25,
                "estimated_delivery_minutes": 25,
            }
        },
    )
    assert pred_resp.status_code == 200
    assert 0.0 <= pred_resp.json()["risk_probability"] <= 1.0

    # 7. Conversar com o agente
    chat_resp = client.post(
        "/api/v1/agent/chat",
        json={"dataset_id": dataset_id, "question": "Qual região atrasa mais?"},
    )
    assert chat_resp.status_code == 200
    assert chat_resp.json()["status"] == "completed"
    assert len(chat_resp.json()["tool_calls"]) == 1


def test_async_benchmark_job_lifecycle(tmp_path: Path) -> None:
    store = _InMemoryStore()
    mock_llm = MockLLMProvider(
        responses=[
            LLMTurnResponse(
                action="call_tool",
                tool_call=ToolCallRequest(tool_name="get_overview", arguments={}),
            ),
            LLMTurnResponse(
                action="final_answer",
                answer="Visão geral calculada.",
                evidence=[
                    EvidenceItem(
                        type=EvidenceType.FACT,
                        statement="Métricas obtidas.",
                        result_reference="call_1",
                    )
                ],
            ),
            LLMTurnResponse(
                action="call_tool",
                tool_call=ToolCallRequest(
                    tool_name="compare_groups",
                    arguments={"group_by": "region", "metric": "late_rate"},
                ),
            ),
            LLMTurnResponse(
                action="final_answer",
                answer="Comparação concluída.",
                evidence=[
                    EvidenceItem(
                        type=EvidenceType.FACT,
                        statement="Regiões comparadas.",
                        result_reference="call_1",
                    )
                ],
            ),
            LLMTurnResponse(
                action="call_tool",
                tool_call=ToolCallRequest(
                    tool_name="predict_delay_risk",
                    arguments={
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
                ),
            ),
            LLMTurnResponse(
                action="final_answer",
                answer="Risco previsto.",
                evidence=[
                    EvidenceItem(
                        type=EvidenceType.FACT,
                        statement="Probabilidade calculada.",
                        result_reference="call_1",
                    )
                ],
            ),
            LLMTurnResponse(
                action="final_answer",
                answer="Não temos dados sobre esse tema.",
                evidence=[
                    EvidenceItem(
                        type=EvidenceType.LIMITATION,
                        statement="Fora do escopo.",
                    )
                ],
                limitations=["Atributo ausente no schema."],
            ),
            LLMTurnResponse(
                action="final_answer",
                answer="Pergunta ambígua.",
                evidence=[
                    EvidenceItem(
                        type=EvidenceType.LIMITATION,
                        statement="Entrada ambígua.",
                    )
                ],
                limitations=["Pergunta ambígua."],
            ),
        ]
    )
    app = create_app(
        store=store,
        llm_provider=mock_llm,
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
    )
    client = TestClient(app)

    # Job inexistente retorna 404
    missing = client.get("/api/v1/benchmarks/agent/jobs/bjob_inexistente")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "BENCHMARK_JOB_NOT_FOUND"

    # Preparar dataset validado + modelo treinado
    gen_resp = client.post(
        "/api/v1/datasets/generate",
        json={"number_of_orders": 200, "random_seed": 42},
    )
    dataset_id = gen_resp.json()["dataset_id"]
    assert client.post(f"/api/v1/datasets/{dataset_id}/validate").status_code == 200
    assert (
        client.post(
            "/api/v1/ml/experiments",
            json={"dataset_id": dataset_id, "random_seed": 42},
        ).status_code
        == 201
    )

    # Iniciar job assíncrono (1 pergunta por categoria = 5 perguntas)
    start_resp = client.post(
        "/api/v1/benchmarks/agent/jobs",
        json={"dataset_id": dataset_id, "limit_per_category": 1},
    )
    assert start_resp.status_code == 202
    job_data = start_resp.json()
    job_id = job_data["job_id"]
    assert job_data["total"] == 5

    # Polling até completar
    final_job: dict[str, Any] = job_data
    for _ in range(50):
        poll_resp = client.get(f"/api/v1/benchmarks/agent/jobs/{job_id}")
        assert poll_resp.status_code == 200
        final_job = poll_resp.json()
        if final_job["status"] != "running":
            break
        time.sleep(0.05)

    assert final_job["status"] == "completed"
    assert final_job["completed"] == 5
    assert final_job["passed_so_far"] == 5
    assert final_job["report"] is not None
    assert final_job["report"]["total_questions"] == 5
    assert final_job["report"]["pass_rate"] == 1.0
    assert len(store.benchmarks) == 1


def test_cloud_mode_empty_onboarding_csv_security_and_byok_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("POSTGRES_DSN", raising=False)
    monkeypatch.delenv("STORAGE_BACKEND", raising=False)

    app = create_app(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        deploy_mode="cloud",
    )
    client = TestClient(app)

    # 1. Cloud mode inicia sem banco Postgres e com lista de datasets vazia (sem dados pré-carregados)
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["deploy_mode"] == "cloud"
    assert health.json()["storage_backend"] == "memory"
    assert health.json()["max_upload_mb"] == 10.0
    assert health.json()["has_active_model"] is False
    assert client.get("/api/v1/datasets").json() == []

    # 2. Sem BYOK configurado, /agent/health em cloud reporta indisponível e Ollama local é bloqueado
    h_empty = client.get("/api/v1/agent/health")
    assert h_empty.status_code == 200
    assert h_empty.json()["available"] is False

    h_ollama = client.get("/api/v1/agent/health", headers={"X-LLM-Provider": "ollama"})
    assert h_ollama.status_code == 200
    assert h_ollama.json()["available"] is False

    # 3. Upload malicioso é rejeitado ANTES de gravar arquivo em disco
    bad_upload = client.post(
        "/api/v1/datasets",
        files={"file": ("evil.csv", b"MZ\x90\x00fake-binary", "text/csv")},
    )
    assert bad_upload.status_code == 400
    assert bad_upload.json()["error"]["code"] == "INVALID_FILE_FORMAT"
    samples_dir = tmp_path / "data" / "samples"
    assert not samples_dir.exists() or list(samples_dir.iterdir()) == []

    # 4. Geração sintética acima de 10.000 linhas é bloqueada no modo cloud
    too_big_gen = client.post(
        "/api/v1/datasets/generate",
        json={"number_of_orders": 15000, "random_seed": 42},
    )
    assert too_big_gen.status_code == 400
    assert too_big_gen.json()["error"]["code"] == "INVALID_FEATURES"

    # 5. Usuário com BYOK (Gemini/Claude/Groq) tem health disponível sem contaminar app.state global
    h_byok = client.get(
        "/api/v1/agent/health",
        headers={
            "X-LLM-Provider": "claude",
            "X-LLM-Model": "claude-3-5-haiku-latest",
            "X-LLM-API-Key": "sk-ant-visitor-key",
        },
    )
    assert h_byok.status_code == 200
    assert h_byok.json()["available"] is True
    assert h_byok.json()["provider"] == "claude"
    # Outro visitante sem chave continua sem acesso à chave do visitante anterior!
    assert client.get("/api/v1/agent/health").json()["available"] is False

    # 6. Swagger/OpenAPI desabilitados no modo cloud (404)
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404

    # 7. Upload com 13ª coluna extra maliciosa grava apenas as 12 colunas oficiais em disco
    extra_col_csv = (
        "order_id,created_at,region,order_category,vehicle_type,weather_condition,order_value,"
        "estimated_prep_minutes,estimated_delivery_minutes,actual_prep_minutes,actual_delivery_minutes,is_late,extra_evil\n"
        "ORD-1,2026-01-01T12:00:00,central,meal,motorcycle,sunny,100.0,15,20,16,21,False,=CMD|'/C calc'!A0\n"
    ).encode("utf-8")
    up_ok = client.post(
        "/api/v1/datasets",
        files={"file": ("with_extra.csv", extra_col_csv, "text/csv")},
    )
    assert up_ok.status_code == 201
    saved_id = up_ok.json()["dataset_id"]
    saved_csv_text = Path(client.get(f"/api/v1/datasets/{saved_id}").json()["file_path"]).read_text(encoding="utf-8")
    assert "extra_evil" not in saved_csv_text
    assert "=CMD" not in saved_csv_text

    # 8. Payload de chat acima do limite (max_length=2000) é rejeitado com HTTP 422
    huge_chat = client.post(
        "/api/v1/agent/chat",
        json={"dataset_id": saved_id, "question": "A" * 2500},
    )
    assert huge_chat.status_code == 422

    # 9. InMemoryStore aplica evicção FIFO de artefatos .joblib antigos do disco
    mem = InMemoryStore(max_datasets=5, max_models=2)
    dummy_report = ExperimentReport(
        experiment_id="exp_1",
        dataset_id="ds_1",
        random_seed=42,
        selected_model_name="logistic_regression",
        baseline_evaluation={
            "model_name": "dummy_baseline",
            "train_metrics": {"accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1_score": 0.5, "pr_auc": 0.5, "roc_auc": 0.5, "confusion_matrix": {"true_negatives": 1, "false_positives": 1, "false_negatives": 1, "true_positives": 1}},
            "validation_metrics": {"accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1_score": 0.5, "pr_auc": 0.5, "roc_auc": 0.5, "confusion_matrix": {"true_negatives": 1, "false_positives": 1, "false_negatives": 1, "true_positives": 1}},
            "test_metrics": {"accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1_score": 0.5, "pr_auc": 0.5, "roc_auc": 0.5, "confusion_matrix": {"true_negatives": 1, "false_positives": 1, "false_negatives": 1, "true_positives": 1}},
        },
        candidate_evaluations=[],
        feature_columns=["region"],
    )
    p1 = tmp_path / "m1.joblib"
    p2 = tmp_path / "m2.joblib"
    p3 = tmp_path / "m3.joblib"
    for p in (p1, p2, p3):
        p.write_bytes(b"fake")
    mem.save_experiment(dummy_report, "m1", str(p1))
    mem.save_experiment(dummy_report.model_copy(update={"experiment_id": "exp_2"}), "m2", str(p2))
    mem.save_experiment(dummy_report.model_copy(update={"experiment_id": "exp_3"}), "m3", str(p3))
    assert not p1.exists()
    assert p2.exists() and p3.exists()
    assert mem.get_experiment("exp_1") is None
    assert mem.get_experiment("exp_2") is not None

    # 10. Upload CSV válido acima de 10.000 linhas em modo cloud é cortado automaticamente e retorna aviso explícito
    header_csv = (
        "order_id,created_at,region,order_category,vehicle_type,weather_condition,order_value,"
        "estimated_prep_minutes,estimated_delivery_minutes,actual_prep_minutes,actual_delivery_minutes,is_late\n"
    )
    big_valid_csv = (
        header_csv
        + ("ORD-BIG,2026-01-01T12:00:00,central,meal,motorcycle,sunny,100.0,15,20,16,21,False\n" * 10005)
    ).encode("utf-8")
    cut_resp = client.post(
        "/api/v1/datasets",
        files={"file": ("big_valid.csv", big_valid_csv, "text/csv")},
    )
    assert cut_resp.status_code == 201
    cut_body = cut_resp.json()
    assert cut_body["records"] == 10000
    assert cut_body["truncated"] is True
    assert cut_body["truncated_by_rows"] is True
    assert cut_body["warning"]


def test_byok_opaque_session_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("POSTGRES_DSN", raising=False)
    monkeypatch.delenv("STORAGE_BACKEND", raising=False)

    now_holder = [5000.0]

    def _verifier(provider: Any) -> list[str]:
        if getattr(provider, "_api_key", "") == "sk-bad-key":
            raise LLMUnavailableError(
                message="API Key inválida ou sem permissão.",
                details={"status_code": 401},
            )
        if getattr(provider, "provider_name", "") == "gemini":
            return ["gemini-3.5-flash-lite", "gemini-flash-latest"]
        return []

    app = create_app(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        deploy_mode="cloud",
        credential_verifier=_verifier,
    )
    app.state.llm_session_vault._clock = lambda: now_holder[0]
    client = TestClient(app)

    # 1. Ollama local é rejeitado na criação de sessão BYOK
    r_ollama = client.post(
        "/api/v1/llm/session",
        json={"provider": "ollama", "model_name": "qwen2.5:3b", "api_key": "local"},
    )
    assert r_ollama.status_code == 503

    # 2. Chave rejeitada pelo provedor não cria token nem entra no cofre
    r_bad = client.post(
        "/api/v1/llm/session",
        json={"provider": "openai", "model_name": "gpt-4o-mini", "api_key": "sk-bad-key"},
    )
    assert r_bad.status_code == 503
    assert app.state.llm_session_vault.active_count() == 0

    # 3. Chave válida cria token opaco sem nunca devolver a API Key na resposta
    secret_key = "sk-ant-valid-secret-5544"
    r_ok = client.post(
        "/api/v1/llm/session",
        json={
            "provider": "claude",
            "model_name": "claude-3-5-haiku-latest",
            "api_key": secret_key,
        },
    )
    assert r_ok.status_code == 201
    assert secret_key not in r_ok.text
    payload = r_ok.json()
    token = payload["session_token"]
    assert payload["provider"] == "claude"
    assert payload["key_hint"] == "...5544"
    assert secret_key not in token

    # 4. Consulta de status e health check funcionam via X-LLM-Session-Token com isolamento
    r_status = client.get("/api/v1/llm/session", headers={"X-LLM-Session-Token": token})
    assert r_status.status_code == 200
    assert r_status.json()["active"] is True
    assert secret_key not in r_status.text

    r_health = client.get(
        "/api/v1/agent/health",
        headers={"X-LLM-Session-Token": token, "X-LLM-Model": "claude-3-7-sonnet-latest"},
    )
    assert r_health.status_code == 200
    assert r_health.json()["available"] is True
    assert r_health.json()["provider"] == "claude"
    assert r_health.json()["model_name"] == "claude-3-7-sonnet-latest"

    # Visitante sem token não herda acesso
    assert client.get("/api/v1/agent/health").json()["available"] is False

    # 5. Revogação explícita invalida imediatamente
    r_del = client.delete("/api/v1/llm/session", headers={"X-LLM-Session-Token": token})
    assert r_del.status_code == 200
    assert r_del.json()["revoked"] is True
    assert client.get("/api/v1/llm/session", headers={"X-LLM-Session-Token": token}).json()["active"] is False

    r_health_revoked = client.get("/api/v1/agent/health", headers={"X-LLM-Session-Token": token})
    assert r_health_revoked.json()["available"] is False
    assert "expirada ou revogada" in r_health_revoked.json()["reason"].lower()

    # 6. Auto-seleção de modelo disponível + Expiração por TTL invalida sessão automaticamente
    r_ok2 = client.post(
        "/api/v1/llm/session",
        json={"provider": "gemini", "model_name": "gemini-2.5-flash", "api_key": "AIza-valid-9911"},
    )
    assert r_ok2.status_code == 201
    ok2_body = r_ok2.json()
    assert ok2_body["model_name"] == "gemini-flash-latest"
    assert ok2_body["available_models"] == ["gemini-3.5-flash-lite", "gemini-flash-latest"]
    tok2 = ok2_body["session_token"]
    now_holder[0] += 5000.0
    assert client.get("/api/v1/llm/session", headers={"X-LLM-Session-Token": tok2}).json()["active"] is False
    assert client.get("/api/v1/agent/health", headers={"X-LLM-Session-Token": tok2}).json()["available"] is False

    # 7. Rate limiting em POST /api/v1/llm/session bloqueia rajadas (> 15/min em cloud -> HTTP 429)
    hit_429 = False
    for idx in range(15):
        resp_rl = client.post(
            "/api/v1/llm/session",
            json={"provider": "openai", "model_name": "gpt-4o-mini", "api_key": f"sk-rl-{idx}"},
        )
        if resp_rl.status_code == 429:
            hit_429 = True
            assert resp_rl.json()["error"]["code"] == "TOO_MANY_REQUESTS"
            break
    assert hit_429 is True
