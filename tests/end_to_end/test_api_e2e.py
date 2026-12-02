from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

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
from ai_ops_copilot.domain.exceptions import DatasetNotFoundError
from ai_ops_copilot.domain.ml import ExperimentReport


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
                "order_category": "restaurant",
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
