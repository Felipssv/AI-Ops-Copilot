from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
import sys
from typing import Any


def configure_json_logger(name: str = "ai_ops_copilot.api") -> logging.Logger:
    """Configura logger JSON para stdout de forma idempotente."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    has_stdout_handler = any(
        isinstance(handler, logging.StreamHandler) and getattr(handler, "stream", None) is sys.stdout
        for handler in logger.handlers
    )
    if not has_stdout_handler:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    return logger


def emit_http_access_log(
    logger: logging.Logger,
    *,
    method: str,
    path: str,
    normalized_path: str,
    status_code: int,
    duration_ms: float,
    in_flight: int,
    rss_mb: float,
) -> dict[str, Any]:
    """Emite linha JSON sanitizada de acesso HTTP sem headers, tokens, payloads ou query strings."""
    clean_path = path.split("?", 1)[0]
    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "http_request",
        "method": method.upper(),
        "path": clean_path,
        "normalized_path": normalized_path,
        "status_code": int(status_code),
        "duration_ms": round(float(duration_ms), 2),
        "in_flight": int(in_flight),
        "rss_mb": round(float(rss_mb), 2),
    }
    if os.getenv("API_ACCESS_LOG", "1").strip() != "0":
        logger.info(json.dumps(record, ensure_ascii=False))
    return record


def emit_runtime_summary_log(
    logger: logging.Logger,
    *,
    trigger: str,
    snapshot: dict[str, Any],
) -> dict[str, Any]:
    """Emite resumo estruturado de concorrência e memória para os logs privados (ex.: Render)."""
    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "runtime_summary",
        "trigger": trigger,
        "uptime_seconds": snapshot.get("uptime_seconds", 0.0),
        "memory": snapshot.get("memory", {}),
        "concurrency": snapshot.get("concurrency", {}),
        "traffic": snapshot.get("traffic", {}),
        "latency_ms": snapshot.get("latency_ms", {}),
        "resources": snapshot.get("resources", {}),
    }
    if os.getenv("API_ACCESS_LOG", "1").strip() != "0":
        logger.info(json.dumps(record, ensure_ascii=False))
    return record
