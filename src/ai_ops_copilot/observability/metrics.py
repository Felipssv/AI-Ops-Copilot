from __future__ import annotations

from collections import OrderedDict, deque
import ctypes
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

PROBE_PATHS = frozenset({"/api/v1/health", "/api/v1/metrics/runtime"})

_DATASET_PATH_RE = re.compile(r"^/api/v1/datasets/[^/]+(/(?:validate|quality))?$")
_EXPERIMENT_PATH_RE = re.compile(r"^/api/v1/ml/experiments/[^/]+$")
_BENCHMARK_JOB_PATH_RE = re.compile(r"^/api/v1/benchmarks/agent/jobs/[^/]+$")


def normalize_route_path(path: str) -> str:
    """Normaliza IDs dinâmicos em rotas REST para manter baixa cardinalidade nas métricas."""
    clean = path.split("?", 1)[0].rstrip("/") or "/"
    if clean == "/api/v1/datasets/generate":
        return clean
    ds_match = _DATASET_PATH_RE.match(clean)
    if ds_match:
        suffix = ds_match.group(1) or ""
        return f"/api/v1/datasets/{{id}}{suffix}"
    if _EXPERIMENT_PATH_RE.match(clean):
        return "/api/v1/ml/experiments/{id}"
    if _BENCHMARK_JOB_PATH_RE.match(clean):
        return "/api/v1/benchmarks/agent/jobs/{id}"
    return clean


def _get_windows_rss_mb() -> float:
    from ctypes import wintypes

    class _ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    get_mem_info = getattr(kernel32, "K32GetProcessMemoryInfo", None)
    if get_mem_info is None:
        psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
        get_mem_info = psapi.GetProcessMemoryInfo
    get_mem_info.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    get_mem_info.restype = wintypes.BOOL

    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
    handle = kernel32.GetCurrentProcess()
    if not get_mem_info(handle, ctypes.byref(counters), counters.cb):
        return 0.0
    return float(counters.WorkingSetSize) / (1024.0 * 1024.0)


def _get_posix_rss_mb() -> float:
    proc_status = Path("/proc/self/status")
    if proc_status.exists():
        for line in proc_status.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    kb = float(parts[1])
                    return kb / 1024.0

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(usage) / (1024.0 * 1024.0)
    return float(usage) / 1024.0


def get_process_rss_mb() -> float:
    """Retorna a memória residente (RSS) atual do processo em MB de forma segura."""
    try:
        if os.name == "nt":
            value = _get_windows_rss_mb()
        else:
            value = _get_posix_rss_mb()
        return round(max(0.0, value), 2)
    except Exception:
        return 0.0


def _compute_p95(samples: list[float]) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 2)


def _compute_avg(samples: list[float]) -> float:
    if not samples:
        return 0.0
    return round(sum(samples) / len(samples), 2)


class RuntimeMetricsCollector:
    """Coletor thread-safe e com memória limitada de concorrência, latência e uso de RAM."""

    def __init__(
        self,
        *,
        max_latency_samples: int = 200,
        max_routes: int = 30,
        max_route_samples: int = 50,
    ) -> None:
        self._lock = threading.Lock()
        self._started_at_mono = time.monotonic()
        self._max_routes = max_routes
        self._max_route_samples = max_route_samples

        self._in_flight_requests = 0
        self._max_in_flight_requests = 0
        self._total_requests = 0
        self._probe_requests = 0

        self._status_counts: dict[str, int] = {
            "2xx": 0,
            "4xx": 0,
            "429": 0,
            "503": 0,
            "5xx": 0,
        }
        self._rejection_reasons: dict[str, int] = {
            "train_busy": 0,
            "benchmark_busy": 0,
            "session_rate_limited": 0,
        }
        self._llm_transient_retries = 0
        self._peak_rss_mb = get_process_rss_mb()

        self._global_latencies: deque[float] = deque(maxlen=max_latency_samples)
        self._route_latencies: OrderedDict[str, deque[float]] = OrderedDict()

    def on_request_start(self, path: str) -> bool:
        clean = path.split("?", 1)[0].rstrip("/") or "/"
        is_probe = clean in PROBE_PATHS
        with self._lock:
            if not is_probe:
                self._in_flight_requests += 1
                if self._in_flight_requests > self._max_in_flight_requests:
                    self._max_in_flight_requests = self._in_flight_requests
        return is_probe

    def on_request_end(
        self,
        path: str,
        status_code: int,
        duration_ms: float,
        *,
        is_probe: bool,
    ) -> dict[str, Any]:
        normalized_path = normalize_route_path(path)
        rss_mb = get_process_rss_mb()
        safe_duration = max(0.0, float(duration_ms))

        with self._lock:
            if rss_mb > self._peak_rss_mb:
                self._peak_rss_mb = rss_mb

            if is_probe:
                self._probe_requests += 1
                if status_code >= 500:
                    self._status_counts["5xx"] += 1
                elif status_code >= 400:
                    self._status_counts["4xx"] += 1
                in_flight_now = self._in_flight_requests
                return {
                    "normalized_path": normalized_path,
                    "in_flight": in_flight_now,
                    "rss_mb": rss_mb,
                    "total_requests": self._total_requests,
                }

            self._in_flight_requests = max(0, self._in_flight_requests - 1)
            self._total_requests += 1

            if 200 <= status_code < 300:
                self._status_counts["2xx"] += 1
            elif status_code == 429:
                self._status_counts["4xx"] += 1
                self._status_counts["429"] += 1
            elif 400 <= status_code < 500:
                self._status_counts["4xx"] += 1
            elif status_code == 503:
                self._status_counts["5xx"] += 1
                self._status_counts["503"] += 1
            elif status_code >= 500:
                self._status_counts["5xx"] += 1

            self._global_latencies.append(safe_duration)
            bucket = self._route_latencies.get(normalized_path)
            if bucket is None:
                while len(self._route_latencies) >= self._max_routes:
                    self._route_latencies.popitem(last=False)
                bucket = deque(maxlen=self._max_route_samples)
                self._route_latencies[normalized_path] = bucket
            else:
                self._route_latencies.move_to_end(normalized_path)
            bucket.append(safe_duration)
            in_flight_now = self._in_flight_requests

            total_now = self._total_requests

        return {
            "normalized_path": normalized_path,
            "in_flight": in_flight_now,
            "rss_mb": rss_mb,
            "total_requests": total_now,
        }

    def record_rejection(self, reason: str) -> None:
        clean = (reason or "").strip()
        if not clean:
            return
        with self._lock:
            self._rejection_reasons[clean] = self._rejection_reasons.get(clean, 0) + 1

    def record_llm_retry(self, provider: str, reason: str) -> None:  # noqa: ARG002
        with self._lock:
            self._llm_transient_retries += 1

    def in_flight_count(self) -> int:
        with self._lock:
            return self._in_flight_requests

    def snapshot(
        self,
        *,
        deploy_mode: str,
        storage_backend: str,
        active_trains: int,
        active_benchmarks: int,
        running_benchmark_jobs: int,
        active_byok_sessions: int,
        datasets_in_store: int,
        models_in_store: int,
        cached_dataframes: int,
        cached_models: int,
        memory_limit_mb: float | None = None,
    ) -> dict[str, Any]:
        rss_mb = get_process_rss_mb()
        with self._lock:
            if rss_mb > self._peak_rss_mb:
                self._peak_rss_mb = rss_mb
            peak_rss = self._peak_rss_mb
            lat_samples = list(self._global_latencies)
            route_stats = []
            for route, samples in self._route_latencies.items():
                vals = list(samples)
                route_stats.append(
                    {
                        "route": route,
                        "count": len(vals),
                        "avg_ms": _compute_avg(vals),
                        "p95_ms": _compute_p95(vals),
                    }
                )
            route_stats.sort(key=lambda item: item["p95_ms"], reverse=True)

            utilization_pct = (
                round((rss_mb / memory_limit_mb) * 100.0, 1)
                if memory_limit_mb and memory_limit_mb > 0
                else None
            )

            return {
                "uptime_seconds": round(max(0.0, time.monotonic() - self._started_at_mono), 1),
                "deploy_mode": deploy_mode,
                "storage_backend": storage_backend,
                "memory": {
                    "rss_mb": rss_mb,
                    "peak_rss_mb": peak_rss,
                    "limit_mb": memory_limit_mb,
                    "utilization_pct": utilization_pct,
                },
                "concurrency": {
                    "in_flight_requests": self._in_flight_requests,
                    "max_in_flight_requests": self._max_in_flight_requests,
                    "train_busy": active_trains > 0,
                    "benchmark_busy": active_benchmarks > 0,
                    "active_trains": active_trains,
                    "active_benchmarks": active_benchmarks,
                    "running_benchmark_jobs": running_benchmark_jobs,
                },
                "traffic": {
                    "total_requests": self._total_requests,
                    "probe_requests": self._probe_requests,
                    "status_counts": dict(self._status_counts),
                    "rejection_reasons": dict(self._rejection_reasons),
                    "llm_transient_retries": self._llm_transient_retries,
                },
                "latency_ms": {
                    "avg": _compute_avg(lat_samples),
                    "p95": _compute_p95(lat_samples),
                    "sample_size": len(lat_samples),
                },
                "resources": {
                    "active_byok_sessions": active_byok_sessions,
                    "datasets_in_store": datasets_in_store,
                    "models_in_store": models_in_store,
                    "cached_dataframes": cached_dataframes,
                    "cached_models": cached_models,
                },
                "routes": route_stats[:10],
            }
