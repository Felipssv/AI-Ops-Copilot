import json
from typing import Any, Protocol

import httpx

from ai_ops_copilot.domain.agent import AllowedToolName, EvidenceType, LLMTurnResponse
from ai_ops_copilot.domain.exceptions import LLMUnavailableError
from ai_ops_copilot.domain.orders import OrderCategory, Region, VehicleType, WeatherCondition

_ALLOWED_LOCAL_PREFIXES = ("http://127.0.0.1", "http://localhost")


def build_ollama_turn_json_schema() -> dict[str, Any]:
    """Constrói o JSON Schema estruturado para o decodificador do Ollama a partir dos contratos de domínio."""
    return {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["call_tool", "final_answer"],
            },
            "tool_call": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {
                            "tool_name": {
                                "type": "string",
                                "enum": [t.value for t in AllowedToolName],
                            },
                            "arguments": {
                                "type": "object",
                                "properties": {
                                    "group_by": {
                                        "type": "string",
                                        "enum": [
                                            "region",
                                            "order_category",
                                            "vehicle_type",
                                            "weather_condition",
                                            "hour_of_day",
                                            "day_of_week",
                                            "is_weekend",
                                        ],
                                    },
                                    "metric": {
                                        "type": "string",
                                        "enum": [
                                            "late_rate",
                                            "order_count",
                                            "avg_delivery_minutes",
                                            "avg_prep_minutes",
                                            "avg_total_minutes",
                                            "avg_order_value",
                                            "avg_delay_minutes",
                                        ],
                                    },
                                    "metrics": {
                                        "type": "array",
                                        "items": {
                                            "type": "string",
                                            "enum": [
                                                "late_rate",
                                                "order_count",
                                                "avg_delivery_minutes",
                                                "avg_prep_minutes",
                                                "avg_total_minutes",
                                                "avg_order_value",
                                                "avg_delay_minutes",
                                            ],
                                        },
                                    },
                                    "start_date": {"type": "string"},
                                    "end_date": {"type": "string"},
                                    "start_hour": {"type": "integer"},
                                    "end_hour": {"type": "integer"},
                                    "filters": {
                                        "type": "object",
                                        "properties": {
                                            "region": {
                                                "type": "string",
                                                "enum": [r.value for r in Region],
                                            },
                                            "order_category": {
                                                "type": "string",
                                                "enum": [c.value for c in OrderCategory],
                                            },
                                            "vehicle_type": {
                                                "type": "string",
                                                "enum": [v.value for v in VehicleType],
                                            },
                                            "weather_condition": {
                                                "type": "string",
                                                "enum": [w.value for w in WeatherCondition],
                                            },
                                            "is_weekend": {"type": "boolean"},
                                            "day_of_week": {"type": "integer"},
                                            "hour_of_day": {"type": "integer"},
                                        },
                                        "additionalProperties": False,
                                    },
                                    "features": {
                                        "type": "object",
                                        "properties": {
                                            "hour_of_day": {"type": "integer"},
                                            "day_of_week": {"type": "integer"},
                                            "region": {
                                                "type": "string",
                                                "enum": [r.value for r in Region],
                                            },
                                            "order_category": {
                                                "type": "string",
                                                "enum": [c.value for c in OrderCategory],
                                            },
                                            "vehicle_type": {
                                                "type": "string",
                                                "enum": [v.value for v in VehicleType],
                                            },
                                            "weather_condition": {
                                                "type": "string",
                                                "enum": [w.value for w in WeatherCondition],
                                            },
                                            "order_value": {"type": "number"},
                                            "estimated_prep_minutes": {"type": "integer"},
                                            "estimated_delivery_minutes": {"type": "integer"},
                                        },
                                        "required": [
                                            "hour_of_day",
                                            "day_of_week",
                                            "region",
                                            "order_category",
                                            "order_value",
                                            "estimated_prep_minutes",
                                            "estimated_delivery_minutes",
                                        ],
                                        "additionalProperties": False,
                                    },
                                },
                                "additionalProperties": False,
                            },
                        },
                        "required": ["tool_name", "arguments"],
                        "additionalProperties": False,
                    },
                    {"type": "null"},
                ]
            },
            "answer": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
            },
            "evidence": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {
                            "type": "string",
                            "enum": [e.value for e in EvidenceType],
                        },
                        "statement": {"type": "string"},
                        "result_reference": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                        },
                    },
                    "required": ["type", "statement"],
                    "additionalProperties": False,
                },
            },
            "limitations": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": ["action"],
        "additionalProperties": False,
    }


_OLLAMA_TURN_JSON_SCHEMA = build_ollama_turn_json_schema()


class LLMProvider(Protocol):
    """Contrato abstrato para qualquer provedor de LLM (real ou mock)."""

    model_name: str

    def health_check(self) -> bool:
        """Verifica se o runtime do LLM está acessível."""
        ...

    def generate_turn(self, messages: list[dict[str, str]]) -> LLMTurnResponse:
        """Executa um turno de raciocínio e retorna a ação estruturada."""
        ...


class OllamaAdapter:
    """Adaptador HTTP local para o servidor Ollama (sem fallback externo)."""

    def __init__(
        self,
        model_name: str = "qwen2.5:3b",
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: float = 120.0,
        num_ctx: int = 4096,
        num_predict: int = 512,
        keep_alive: str = "30m",
    ) -> None:
        normalized_url = base_url.rstrip("/")
        if not normalized_url.startswith(_ALLOWED_LOCAL_PREFIXES):
            raise ValueError(
                f"Endpoint '{base_url}' não permitido. Apenas endpoints locais (localhost/127.0.0.1) são aceitos."
            )
        self.model_name = model_name
        self.base_url = normalized_url
        self.timeout_seconds = timeout_seconds
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.keep_alive = keep_alive
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout_seconds,
        )

    def health_check(self) -> bool:
        try:
            resp = self._client.get("/api/tags", timeout=2.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def generate_turn(self, messages: list[dict[str, str]]) -> LLMTurnResponse:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "keep_alive": self.keep_alive,
            "format": _OLLAMA_TURN_JSON_SCHEMA,
            "options": {
                "temperature": 0.0,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
        }
        try:
            resp = self._client.post("/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(
                message="Serviço Ollama local indisponível.",
                details={"base_url": self.base_url, "reason": str(exc)},
            ) from exc

        try:
            content = data["message"]["content"]
            return LLMTurnResponse.model_validate_json(content)
        except Exception as exc:
            raise LLMUnavailableError(
                message="Resposta inválida do modelo local Ollama.",
                details={"base_url": self.base_url, "reason": str(exc)},
            ) from exc


class MockLLMProvider:
    """Provedor determinístico em memória para testes automatizados."""

    def __init__(
        self,
        responses: list[LLMTurnResponse],
        model_name: str = "mock-llm",
        is_available: bool = True,
    ) -> None:
        self._responses = list(responses)
        self.model_name = model_name
        self._is_available = is_available
        self.received_messages: list[list[dict[str, str]]] = []

    def health_check(self) -> bool:
        return self._is_available

    def generate_turn(self, messages: list[dict[str, str]]) -> LLMTurnResponse:
        if not self._is_available:
            raise LLMUnavailableError(
                message="Mock LLM configurado como indisponível.",
                details={"model_name": self.model_name},
            )
        self.received_messages.append(messages)
        if not self._responses:
            raise RuntimeError("MockLLMProvider sem respostas restantes na fila.")
        return self._responses.pop(0)
