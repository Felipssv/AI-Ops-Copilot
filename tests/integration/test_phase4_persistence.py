import json
from typing import Any

import pytest

from ai_ops_copilot.domain.agent import (
    AgentResponse,
    AllowedToolName,
    EvidenceItem,
    EvidenceType,
    ToolCallRecord,
)
from ai_ops_copilot.domain.datasets import (
    DatasetQualityReport,
    DatasetSourceType,
    DatasetValidationStatus,
)
from ai_ops_copilot.domain.exceptions import DatasetNotFoundError
from ai_ops_copilot.persistence.database import PostgresStore


class _FakeCursor:
    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state
        self.rowcount = 0
        self._result_rows: list[dict[str, Any]] = []

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> None:
        normalized = " ".join(query.strip().split())
        self.state["queries"].append(normalized)
        self._result_rows = []
        self.rowcount = 0

        if normalized.startswith("INSERT INTO datasets"):
            ds_id, src, path, fhash, total, status, created_at = params
            self.state["datasets"][ds_id] = {
                "dataset_id": ds_id,
                "source_type": src,
                "file_path": path,
                "file_hash": fhash,
                "total_records": total,
                "valid_records": 0,
                "invalid_records": 0,
                "validation_status": status,
                "quality_report_json": None,
                "created_at": created_at,
            }
            self.rowcount = 1
        elif normalized.startswith("UPDATE datasets"):
            valid_rec, invalid_rec, status, report_json, ds_id = params
            if ds_id in self.state["datasets"]:
                row = self.state["datasets"][ds_id]
                row["valid_records"] = valid_rec
                row["invalid_records"] = invalid_rec
                row["validation_status"] = status
                row["quality_report_json"] = json.loads(report_json)
                self.rowcount = 1
        elif normalized.startswith("SELECT * FROM datasets WHERE dataset_id"):
            ds_id = params[0]
            if ds_id in self.state["datasets"]:
                self._result_rows = [self.state["datasets"][ds_id]]
        elif normalized.startswith("INSERT INTO agent_runs"):
            run_id, ds_id, q, st, mdl, dur, resp_json, created_at = params
            self.state["agent_runs"][run_id] = {
                "run_id": run_id,
                "dataset_id": ds_id,
                "question": q,
                "status": st,
                "model_name": mdl,
                "total_duration_ms": dur,
                "response_json": json.loads(resp_json),
                "created_at": created_at,
            }
            self.rowcount = 1
        elif normalized.startswith("INSERT INTO agent_tool_calls"):
            self.state["tool_calls"].append(params)
            self.rowcount = 1
        elif normalized.startswith("SELECT response_json FROM agent_runs"):
            run_id = params[0]
            if run_id in self.state["agent_runs"]:
                self._result_rows = [self.state["agent_runs"][run_id]]

    def fetchone(self) -> dict[str, Any] | None:
        return self._result_rows[0] if self._result_rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._result_rows)


class _FakeConnection:
    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state
        self.committed = False

    def __enter__(self) -> "_FakeConnection":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self.state)

    def commit(self) -> None:
        self.committed = True


def test_postgres_store_contract_and_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    state: dict[str, Any] = {
        "queries": [],
        "datasets": {},
        "agent_runs": {},
        "tool_calls": [],
    }
    monkeypatch.setattr(
        "ai_ops_copilot.persistence.database.postgres_store.psycopg.connect",
        lambda dsn, row_factory=None: _FakeConnection(state),
    )

    store = PostgresStore(dsn="postgresql://postgres:postgres@127.0.0.1:5432/test_db")
    assert any("CREATE TABLE IF NOT EXISTS datasets" in q for q in state["queries"])

    store.save_dataset(
        dataset_id="ds_pg",
        source_type=DatasetSourceType.SYNTHETIC,
        file_path="data/generated/ds_pg.csv",
        file_hash="abc123",
        total_records=200,
    )
    report = DatasetQualityReport(
        dataset_id="ds_pg",
        total_records=200,
        valid_records=195,
        invalid_records=5,
        warnings=[],
        status="completed",
    )
    store.update_dataset_validation("ds_pg", report)

    ds = store.get_dataset("ds_pg")
    assert ds["validation_status"] == DatasetValidationStatus.VALIDATED.value
    assert ds["valid_records"] == 195
    assert ds["quality_report"]["valid_records"] == 195

    agent_resp = AgentResponse(
        run_id="run_pg_1",
        question="Qual a taxa de atraso?",
        dataset_id="ds_pg",
        answer="Taxa medida.",
        evidence=[
            EvidenceItem(
                type=EvidenceType.FACT,
                statement="Taxa registrada.",
                result_reference="call_1",
            )
        ],
        tool_calls=[
            ToolCallRecord(
                call_id="call_1",
                tool_name=AllowedToolName.GET_OVERVIEW,
                arguments={},
                result={"total_orders": 195},
                duration_ms=3,
            )
        ],
        model_name="qwen2.5:3b",
        total_duration_ms=12,
    )
    store.save_agent_run(agent_resp)

    loaded = store.get_agent_run("run_pg_1")
    assert loaded is not None
    assert loaded.run_id == "run_pg_1"
    assert len(state["tool_calls"]) == 1

    with pytest.raises(DatasetNotFoundError):
        store.get_dataset("ds_inexistente")

