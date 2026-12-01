from datetime import datetime, timezone
import json
import os
from typing import Any

import psycopg
from psycopg.rows import dict_row

from ai_ops_copilot.domain.agent import AgentResponse
from ai_ops_copilot.domain.datasets import (
    DatasetQualityReport,
    DatasetSourceType,
    DatasetValidationStatus,
)
from ai_ops_copilot.domain.exceptions import DatasetNotFoundError
from ai_ops_copilot.domain.ml import ExperimentReport

DEFAULT_POSTGRES_DSN = "postgresql://postgres:postgres@127.0.0.1:5432/ai_ops_copilot"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class PostgresStore:
    """Repositório transacional PostgreSQL para datasets, experimentos, modelos e execuções do agente."""

    def __init__(
        self,
        dsn: str | None = None,
        auto_init: bool = True,
    ) -> None:
        self.dsn = dsn or os.getenv("POSTGRES_DSN", DEFAULT_POSTGRES_DSN)
        if auto_init:
            self.init_schema()

    def _connect(self) -> psycopg.Connection[dict[str, Any]]:
        return psycopg.connect(self.dsn, row_factory=dict_row)

    def init_schema(self) -> None:
        """Cria as tabelas do banco no PostgreSQL se ainda não existirem."""
        ddl_statements = (
            """
            CREATE TABLE IF NOT EXISTS datasets (
                dataset_id TEXT PRIMARY KEY,
                source_type TEXT NOT NULL,
                file_path TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                total_records INTEGER NOT NULL,
                valid_records INTEGER NOT NULL DEFAULT 0,
                invalid_records INTEGER NOT NULL DEFAULT 0,
                validation_status TEXT NOT NULL,
                quality_report_json JSONB,
                created_at TIMESTAMPTZ NOT NULL
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS ml_experiments (
                experiment_id TEXT PRIMARY KEY,
                dataset_id TEXT NOT NULL REFERENCES datasets(dataset_id),
                random_seed INTEGER NOT NULL,
                selected_model_name TEXT NOT NULL,
                report_json JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS ml_models (
                model_id TEXT PRIMARY KEY,
                experiment_id TEXT NOT NULL REFERENCES ml_experiments(experiment_id),
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                artifact_path TEXT NOT NULL,
                is_active BOOLEAN NOT NULL DEFAULT TRUE,
                created_at TIMESTAMPTZ NOT NULL
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS agent_runs (
                run_id TEXT PRIMARY KEY,
                dataset_id TEXT NOT NULL REFERENCES datasets(dataset_id),
                question TEXT NOT NULL,
                status TEXT NOT NULL,
                model_name TEXT NOT NULL,
                total_duration_ms INTEGER NOT NULL,
                response_json JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS agent_tool_calls (
                call_id TEXT NOT NULL,
                run_id TEXT NOT NULL REFERENCES agent_runs(run_id),
                tool_name TEXT NOT NULL,
                arguments_json JSONB NOT NULL,
                result_json JSONB NOT NULL,
                duration_ms INTEGER NOT NULL,
                PRIMARY KEY (run_id, call_id)
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS benchmark_runs (
                benchmark_id TEXT PRIMARY KEY,
                dataset_id TEXT NOT NULL REFERENCES datasets(dataset_id),
                model_name TEXT NOT NULL,
                total_questions INTEGER NOT NULL,
                passed_questions INTEGER NOT NULL,
                report_json JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL
            );
            """,
        )
        with self._connect() as conn:
            with conn.cursor() as cur:
                for stmt in ddl_statements:
                    cur.execute(stmt)
            conn.commit()

    def save_dataset(
        self,
        dataset_id: str,
        source_type: DatasetSourceType,
        file_path: str,
        file_hash: str,
        total_records: int,
        validation_status: DatasetValidationStatus = DatasetValidationStatus.CREATED,
    ) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO datasets (
                        dataset_id, source_type, file_path, file_hash,
                        total_records, validation_status, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        dataset_id,
                        source_type.value,
                        file_path,
                        file_hash,
                        total_records,
                        validation_status.value,
                        _utc_now(),
                    ),
                )
            conn.commit()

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
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE datasets
                    SET valid_records = %s,
                        invalid_records = %s,
                        validation_status = %s,
                        quality_report_json = %s::jsonb
                    WHERE dataset_id = %s
                    """,
                    (
                        report.valid_records,
                        report.invalid_records,
                        status.value,
                        report.model_dump_json(),
                        dataset_id,
                    ),
                )
                if cur.rowcount == 0:
                    raise DatasetNotFoundError(dataset_id)
            conn.commit()

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM datasets WHERE dataset_id = %s",
                    (dataset_id,),
                )
                row = cur.fetchone()
        if row is None:
            raise DatasetNotFoundError(dataset_id)
        item = dict(row)
        raw_report = item.get("quality_report_json")
        if isinstance(raw_report, str):
            item["quality_report"] = json.loads(raw_report)
        else:
            item["quality_report"] = raw_report
        return item

    def list_datasets(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM datasets ORDER BY created_at DESC")
                rows = cur.fetchall()
        return [dict(r) for r in rows]

    def save_experiment(
        self,
        report: ExperimentReport,
        model_id: str,
        artifact_path: str,
        model_version: str = "1.0.0",
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO ml_experiments (
                        experiment_id, dataset_id, random_seed,
                        selected_model_name, report_json, created_at
                    ) VALUES (%s, %s, %s, %s, %s::jsonb, %s)
                    """,
                    (
                        report.experiment_id,
                        report.dataset_id,
                        report.random_seed,
                        report.selected_model_name,
                        report.model_dump_json(),
                        now,
                    ),
                )
                cur.execute("UPDATE ml_models SET is_active = FALSE")
                cur.execute(
                    """
                    INSERT INTO ml_models (
                        model_id, experiment_id, model_name,
                        model_version, artifact_path, is_active, created_at
                    ) VALUES (%s, %s, %s, %s, %s, TRUE, %s)
                    """,
                    (
                        model_id,
                        report.experiment_id,
                        report.selected_model_name,
                        model_version,
                        artifact_path,
                        now,
                    ),
                )
            conn.commit()

    def get_experiment(self, experiment_id: str) -> ExperimentReport | None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT report_json FROM ml_experiments WHERE experiment_id = %s",
                    (experiment_id,),
                )
                row = cur.fetchone()
        if row is None:
            return None
        payload = row["report_json"]
        if isinstance(payload, dict):
            return ExperimentReport.model_validate(payload)
        return ExperimentReport.model_validate_json(payload)

    def get_active_model(self) -> dict[str, Any] | None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM ml_models WHERE is_active = TRUE ORDER BY created_at DESC LIMIT 1"
                )
                row = cur.fetchone()
        return dict(row) if row is not None else None

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM ml_models WHERE model_id = %s",
                    (model_id,),
                )
                row = cur.fetchone()
        return dict(row) if row is not None else None

    def save_agent_run(self, response: AgentResponse) -> None:
        now = _utc_now()
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO agent_runs (
                        run_id, dataset_id, question, status,
                        model_name, total_duration_ms, response_json, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                    """,
                    (
                        response.run_id,
                        response.dataset_id,
                        response.question,
                        response.status,
                        response.model_name,
                        response.total_duration_ms,
                        response.model_dump_json(),
                        now,
                    ),
                )
                for tc in response.tool_calls:
                    cur.execute(
                        """
                        INSERT INTO agent_tool_calls (
                            call_id, run_id, tool_name, arguments_json, result_json, duration_ms
                        ) VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s)
                        """,
                        (
                            tc.call_id,
                            response.run_id,
                            tc.tool_name.value,
                            json.dumps(tc.arguments, ensure_ascii=False),
                            json.dumps(tc.result, ensure_ascii=False),
                            tc.duration_ms,
                        ),
                    )
            conn.commit()

    def get_agent_run(self, run_id: str) -> AgentResponse | None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT response_json FROM agent_runs WHERE run_id = %s",
                    (run_id,),
                )
                row = cur.fetchone()
        if row is None:
            return None
        payload = row["response_json"]
        if isinstance(payload, dict):
            return AgentResponse.model_validate(payload)
        return AgentResponse.model_validate_json(payload)

    def list_agent_runs(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT run_id, dataset_id, question, status, model_name, total_duration_ms, created_at
                    FROM agent_runs
                    ORDER BY created_at DESC
                    """
                )
                rows = cur.fetchall()
        return [dict(r) for r in rows]

    def save_benchmark_run(
        self,
        benchmark_id: str,
        dataset_id: str,
        model_name: str,
        total_questions: int,
        passed_questions: int,
        report_payload: dict[str, Any],
    ) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO benchmark_runs (
                        benchmark_id, dataset_id, model_name,
                        total_questions, passed_questions, report_json, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s)
                    """,
                    (
                        benchmark_id,
                        dataset_id,
                        model_name,
                        total_questions,
                        passed_questions,
                        json.dumps(report_payload, ensure_ascii=False),
                        _utc_now(),
                    ),
                )
            conn.commit()

    def list_benchmark_runs(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM benchmark_runs ORDER BY created_at DESC"
                )
                rows = cur.fetchall()
        return [dict(r) for r in rows]
