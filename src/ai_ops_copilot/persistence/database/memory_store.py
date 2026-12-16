from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Any

from ai_ops_copilot.domain.agent import AgentResponse
from ai_ops_copilot.domain.datasets import (
    DatasetQualityReport,
    DatasetSourceType,
    DatasetValidationStatus,
)
from ai_ops_copilot.domain.exceptions import DatasetNotFoundError
from ai_ops_copilot.domain.ml import ExperimentReport


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class InMemoryStore:
    """Repositório efêmero em memória para execuções sem PostgreSQL (ex.: demo cloud no Render)."""

    def __init__(self, max_datasets: int = 10, max_models: int = 5) -> None:
        self._lock = threading.Lock()
        self._max_datasets = max_datasets
        self._max_models = max_models
        self._datasets: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._experiments: OrderedDict[str, ExperimentReport] = OrderedDict()
        self._models: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._agent_runs: list[AgentResponse] = []
        self._benchmarks: list[dict[str, Any]] = []

    def save_dataset(
        self,
        dataset_id: str,
        source_type: DatasetSourceType,
        file_path: str,
        file_hash: str,
        total_records: int,
        validation_status: DatasetValidationStatus = DatasetValidationStatus.CREATED,
    ) -> None:
        with self._lock:
            while len(self._datasets) >= self._max_datasets:
                _, evicted = self._datasets.popitem(last=False)
                evicted_path = evicted.get("file_path")
                if evicted_path:
                    Path(evicted_path).unlink(missing_ok=True)
            self._datasets[dataset_id] = {
                "dataset_id": dataset_id,
                "source_type": source_type.value,
                "file_path": file_path,
                "file_hash": file_hash,
                "total_records": total_records,
                "valid_records": 0,
                "invalid_records": 0,
                "validation_status": validation_status.value,
                "quality_report": None,
                "created_at": _utc_now_iso(),
            }

    def update_dataset_validation(
        self,
        dataset_id: str,
        report: DatasetQualityReport,
    ) -> None:
        status = (
            DatasetValidationStatus.VALIDATED
            if report.status == "completed"
            else DatasetValidationStatus.INVALID
        )
        with self._lock:
            ds = self._datasets.get(dataset_id)
            if ds is None:
                raise DatasetNotFoundError(dataset_id)
            ds["valid_records"] = report.valid_records
            ds["invalid_records"] = report.invalid_records
            ds["validation_status"] = status.value
            ds["quality_report"] = report.model_dump()

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        with self._lock:
            ds = self._datasets.get(dataset_id)
            if ds is None:
                raise DatasetNotFoundError(dataset_id)
            return dict(ds)

    def list_datasets(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in reversed(self._datasets.values())]

    def save_experiment(
        self,
        report: ExperimentReport,
        model_id: str,
        artifact_path: str,
        model_version: str = "1.0.0",
    ) -> None:
        now = _utc_now_iso()
        max_experiments = max(self._max_models * 2, 10)
        with self._lock:
            self._experiments[report.experiment_id] = report
            self._experiments.move_to_end(report.experiment_id)
            while len(self._experiments) > max_experiments:
                self._experiments.popitem(last=False)
            for m in self._models.values():
                m["is_active"] = False
            while len(self._models) >= self._max_models:
                _, evicted_model = self._models.popitem(last=False)
                evicted_artifact = evicted_model.get("artifact_path")
                if evicted_artifact:
                    Path(evicted_artifact).unlink(missing_ok=True)
                evicted_exp_id = evicted_model.get("experiment_id")
                if evicted_exp_id and all(
                    m.get("experiment_id") != evicted_exp_id for m in self._models.values()
                ):
                    self._experiments.pop(evicted_exp_id, None)
            self._models[model_id] = {
                "model_id": model_id,
                "experiment_id": report.experiment_id,
                "model_name": report.selected_model_name,
                "model_version": model_version,
                "artifact_path": artifact_path,
                "is_active": True,
                "created_at": now,
            }

    def get_experiment(self, experiment_id: str) -> ExperimentReport | None:
        with self._lock:
            return self._experiments.get(experiment_id)

    def get_active_model(self) -> dict[str, Any] | None:
        with self._lock:
            for m in reversed(list(self._models.values())):
                if m["is_active"]:
                    return dict(m)
            return None

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        with self._lock:
            m = self._models.get(model_id)
            return dict(m) if m is not None else None

    def save_agent_run(self, response: AgentResponse) -> None:
        with self._lock:
            self._agent_runs.append(response)
            if len(self._agent_runs) > 200:
                self._agent_runs = self._agent_runs[-200:]

    def get_agent_run(self, run_id: str) -> AgentResponse | None:
        with self._lock:
            for run in self._agent_runs:
                if run.run_id == run_id:
                    return run
            return None

    def list_agent_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "run_id": r.run_id,
                    "dataset_id": r.dataset_id,
                    "question": r.question,
                    "status": r.status,
                    "model_name": r.model_name,
                    "total_duration_ms": r.total_duration_ms,
                }
                for r in reversed(self._agent_runs)
            ]

    def save_benchmark_run(
        self,
        benchmark_id: str,
        dataset_id: str,
        model_name: str,
        total_questions: int,
        passed_questions: int,
        report_payload: dict[str, Any],
    ) -> None:
        with self._lock:
            self._benchmarks.append(
                {
                    "benchmark_id": benchmark_id,
                    "dataset_id": dataset_id,
                    "model_name": model_name,
                    "total_questions": total_questions,
                    "passed_questions": passed_questions,
                    "report_payload": report_payload,
                    "created_at": _utc_now_iso(),
                }
            )
            if len(self._benchmarks) > 50:
                self._benchmarks = self._benchmarks[-50:]

    def list_benchmark_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(reversed(self._benchmarks))

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "datasets": len(self._datasets),
                "models": len(self._models),
                "experiments": len(self._experiments),
            }
