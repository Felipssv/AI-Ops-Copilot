"""Teste reproduzivel de concorrencia e telemetria para AI Ops Copilot (local ou Docker 512 MB).

Uso:
    python scripts/test_concurrency.py --base-url http://127.0.0.1:8000/api/v1 --orders 2000
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
from typing import Any

import httpx


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Valida concorrencia de semaforos (429), leitura paralela e uso de RAM via /metrics/runtime."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000/api/v1",
        help="URL base da API FastAPI (padrao: http://127.0.0.1:8000/api/v1).",
    )
    parser.add_argument(
        "--orders",
        type=int,
        default=2000,
        help="Quantidade de pedidos sinteticos gerados para o teste (padrao: 2000).",
    )
    parser.add_argument(
        "--admin-token",
        default=os.getenv("ADMIN_METRICS_TOKEN", ""),
        help="Token opcional enviado em X-Admin-Token caso a API esteja em DEPLOY_MODE=cloud.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    base = args.base_url.rstrip("/")

    with httpx.Client(timeout=120.0) as client:
        health_resp = client.get(f"{base}/health")
        health_resp.raise_for_status()
        health = health_resp.json()
        deploy_mode = health.get("deploy_mode", "local")
        print(f"[1/5] API online | deploy_mode={deploy_mode} | storage={health.get('storage_backend')}")

        gen_resp = client.post(
            f"{base}/datasets/generate",
            json={"number_of_orders": args.orders, "random_seed": 42, "late_tolerance_minutes": 5},
        )
        gen_resp.raise_for_status()
        dataset_id = gen_resp.json()["dataset_id"]

        val_resp = client.post(f"{base}/datasets/{dataset_id}/validate")
        val_resp.raise_for_status()
        print(f"[2/5] Dataset gerado e validado: {dataset_id} ({args.orders} registros)")

    def _run_train(seed: int) -> tuple[int, float]:
        t0 = time.perf_counter()
        with httpx.Client(timeout=180.0) as c:
            resp = c.post(
                f"{base}/ml/experiments",
                json={"dataset_id": dataset_id, "random_seed": seed},
            )
            return resp.status_code, (time.perf_counter() - t0) * 1000.0

    print("[3/5] Disparando 2 treinamentos simultaneos (verificacao do train_semaphore)...")
    with ThreadPoolExecutor(max_workers=2) as pool:
        train_results = list(pool.map(_run_train, [42, 43]))
    train_statuses = sorted(status for status, _ in train_results)
    print(f"      Status recebidos: {train_statuses} (latencias ms: {[round(ms, 1) for _, ms in train_results]})")

    if deploy_mode == "cloud" and train_statuses != [201, 429]:
        print(
            f"AVISO: Em modo cloud era esperado [201, 429], obtido {train_statuses}.",
            file=sys.stderr,
        )

    predict_payload = {
        "features": {
            "hour_of_day": 19,
            "day_of_week": 5,
            "region": "central",
            "order_category": "meal",
            "vehicle_type": "motorcycle",
            "weather_condition": "sunny",
            "order_value": 85.0,
            "estimated_prep_minutes": 20,
            "estimated_delivery_minutes": 30,
        }
    }

    def _run_read_or_predict(idx: int) -> tuple[int, float]:
        t0 = time.perf_counter()
        with httpx.Client(timeout=30.0) as c:
            if idx % 3 == 0:
                resp = c.get(f"{base}/analytics/overview", params={"dataset_id": dataset_id})
            elif idx % 3 == 1:
                resp = c.get(
                    f"{base}/analytics/groups",
                    params={"dataset_id": dataset_id, "group_by": "region", "metric": "late_rate"},
                )
            else:
                resp = c.post(f"{base}/ml/predict", json=predict_payload)
            return resp.status_code, (time.perf_counter() - t0) * 1000.0

    print("[4/5] Disparando 10 requisicoes paralelas de Analytics + Inferencia ML...")
    with ThreadPoolExecutor(max_workers=10) as pool:
        burst_results = list(pool.map(_run_read_or_predict, range(10)))
    burst_ok = sum(1 for status, _ in burst_results if status == 200)
    burst_max_ms = max(ms for _, ms in burst_results)
    print(f"      Sucesso: {burst_ok}/10 (HTTP 200) | Maior latencia da rajada: {burst_max_ms:.1f} ms")
    if burst_ok != 10:
        print("ERRO: Nem todas as requisicoes da rajada retornaram HTTP 200.", file=sys.stderr)
        return 1

    metrics_headers = (
        {"X-Admin-Token": args.admin_token.strip()} if args.admin_token.strip() else {}
    )
    with httpx.Client(timeout=10.0) as client:
        metrics_resp = client.get(f"{base}/metrics/runtime", headers=metrics_headers)
        if metrics_resp.status_code in (403, 404):
            print(
                f"[5/5] /metrics/runtime protegido no modo cloud (HTTP {metrics_resp.status_code}). "
                "Consulte os logs JSON ('runtime_summary') no stdout/Render ou informe --admin-token / ADMIN_METRICS_TOKEN."
            )
            return 0
        metrics_resp.raise_for_status()
        snapshot: dict[str, Any] = metrics_resp.json()

    print("[5/5] Snapshot /api/v1/metrics/runtime:")
    print(json.dumps(snapshot, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
