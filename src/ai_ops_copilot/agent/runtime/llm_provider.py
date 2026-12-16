import json
import re
import time
from typing import Any, Callable, Protocol

import httpx

from ai_ops_copilot.domain.agent import AllowedToolName, EvidenceType, LLMTurnResponse
from ai_ops_copilot.domain.exceptions import LLMUnavailableError
from ai_ops_copilot.domain.orders import OrderCategory, Region, VehicleType, WeatherCondition

_ALLOWED_LOCAL_PREFIXES = ("http://127.0.0.1", "http://localhost")

ALLOWED_LLM_PROVIDERS: tuple[str, ...] = ("ollama", "gemini", "claude", "openai", "groq")

DEFAULT_PROVIDER_MODELS: dict[str, str] = {
    "ollama": "qwen2.5:3b",
    "gemini": "gemini-flash-latest",
    "claude": "claude-3-5-haiku-latest",
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
}

_OPENAI_COMPAT_ENDPOINTS: dict[str, str] = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
}

_OPENAI_COMPAT_MODELS_ENDPOINTS: dict[str, str] = {
    "openai": "https://api.openai.com/v1/models",
    "groq": "https://api.groq.com/openai/v1/models",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/models",
}

_ANTHROPIC_ENDPOINT = "https://api.anthropic.com/v1/messages"
_ANTHROPIC_MODELS_ENDPOINT = "https://api.anthropic.com/v1/models"

_NON_CHAT_MODEL_TOKENS = (
    "embedding",
    "embed",
    "imagen",
    "veo",
    "whisper",
    "tts",
    "audio",
    "dall-e",
    "moderation",
    "aqa",
    "babbage",
    "davinci",
    "sora",
    "realtime",
    "transcribe",
    "guard",
)

_PROVIDER_MODEL_PREFERENCES: dict[str, tuple[str, ...]] = {
    "gemini": ("flash-latest", "flash-lite", "flash", "gemini"),
    "openai": ("gpt-4o-mini", "gpt-4.1-mini", "gpt-4o", "gpt-"),
    "claude": ("haiku", "sonnet", "claude-"),
    "groq": ("llama-3.3-70b", "llama-3.1-8b", "llama"),
}


def _extract_upstream_error_message(resp: httpx.Response) -> str:
    """Extrai a mensagem de erro real de payloads JSON (dict ou lista Gemini) sem ruído do httpx."""
    try:
        parsed: Any = resp.json()
        if isinstance(parsed, list) and parsed:
            parsed = parsed[0]
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"]).strip()[:280]
            if isinstance(err, str) and err.strip():
                return err.strip()[:280]
            if parsed.get("message"):
                return str(parsed["message"]).strip()[:280]
    except ValueError:
        pass
    return " ".join(resp.text.split())[:280]


def _extract_available_models(resp: httpx.Response) -> list[str]:
    """Extrai IDs de modelos de chat retornados por GET .../models (máx. 40)."""
    try:
        payload = resp.json()
    except ValueError:
        return []
    raw_items = payload.get("data", []) if isinstance(payload, dict) else []
    if not isinstance(raw_items, list):
        return []

    raw_models: list[str] = []
    chat_models: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw_id = item.get("id")
        if not isinstance(raw_id, str):
            continue
        model_id = raw_id.strip()
        if model_id.startswith("models/"):
            model_id = model_id[len("models/"):]
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        raw_models.append(model_id)
        lowered = model_id.lower()
        if not any(tok in lowered for tok in _NON_CHAT_MODEL_TOKENS):
            chat_models.append(model_id)

    selected = chat_models or raw_models
    return selected[:40]


def pick_best_available_model(
    provider_name: str,
    requested_model: str,
    available_models: list[str],
) -> str:
    """Mantém o modelo solicitado se disponível; caso contrário escolhe o melhor modelo compatível."""
    clean_requested = (requested_model or "").strip()
    if not available_models:
        return clean_requested
    if clean_requested in available_models:
        return clean_requested
    prefs = _PROVIDER_MODEL_PREFERENCES.get(provider_name.strip().lower(), ())
    for pref in prefs:
        for candidate in available_models:
            if pref in candidate.lower():
                return candidate
    return available_models[0]


def _verify_http_credentials(
    provider_name: str,
    url: str,
    headers: dict[str, str],
    api_key: str,
    timeout_seconds: float,
    transport: httpx.BaseTransport | None,
) -> list[str]:
    """Valida a API Key via endpoint leve de listagem de modelos e retorna os IDs disponíveis."""
    try:
        with httpx.Client(timeout=min(timeout_seconds, 10.0), transport=transport) as client:
            resp = client.get(url, headers=headers)
    except httpx.HTTPError as exc:
        raise LLMUnavailableError(
            message=f"Falha ao conectar com '{provider_name}' para validar a API Key.",
            details={
                "provider": provider_name,
                "reason": _sanitize_error_reason(exc, api_key),
            },
        ) from exc

    if resp.status_code in (401, 403):
        raise LLMUnavailableError(
            message=f"API Key inválida ou sem permissão para '{provider_name}'.",
            details={"provider": provider_name, "status_code": resp.status_code},
        )
    if resp.status_code >= 400:
        raise LLMUnavailableError(
            message=f"Não foi possível validar a API Key em '{provider_name}' (HTTP {resp.status_code}).",
            details={
                "provider": provider_name,
                "status_code": resp.status_code,
                "reason": _sanitize_error_reason(
                    RuntimeError(_extract_upstream_error_message(resp)),
                    api_key,
                ),
            },
        )
    return _extract_available_models(resp)


def _extract_json_payload(raw_text: str) -> str:
    """Remove cercas Markdown ou texto ao redor caso o modelo retorne JSON envelopado."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    if not (cleaned.startswith("{") and cleaned.endswith("}")):
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            return cleaned[first_brace : last_brace + 1].strip()
    return cleaned


def _merge_consecutive_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Agrupa mensagens consecutivas de mesmo papel para cumprir alternância estrita em APIs externas."""
    merged: list[dict[str, str]] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if merged and merged[-1]["role"] == role:
            merged[-1] = {
                "role": role,
                "content": f"{merged[-1]['content']}\n\n{content}".strip(),
            }
        else:
            merged.append({"role": role, "content": content})
    return merged


def _sanitize_error_reason(exc: Exception, secret: str) -> str:
    msg = str(exc)
    if secret and secret in msg:
        msg = msg.replace(secret, "***")
    return msg


def _http_error_reason(exc: httpx.HTTPError, secret: str) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        raw = _extract_upstream_error_message(exc.response) or str(exc)
    else:
        raw = str(exc)
    return _sanitize_error_reason(RuntimeError(raw), secret)


_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_TRANSIENT_HTTP_ERRORS = (
    httpx.TimeoutException,
    httpx.ConnectError,
    httpx.RemoteProtocolError,
)


def _format_provider_http_error_message(provider_name: str, status_code: int | None) -> str:
    if status_code == 503:
        return (
            f"O provedor '{provider_name}' está temporariamente sobrecarregado (HTTP 503). "
            "Tente novamente em instantes ou selecione outro modelo no menu lateral."
        )
    if status_code == 429:
        return (
            f"Limite de requisições ou cota atingido em '{provider_name}' (HTTP 429). "
            "Aguarde alguns segundos ou troque de modelo."
        )
    return f"Falha ao consultar o provedor '{provider_name}'. Verifique sua API Key e cota."


def _post_json_with_retry(
    *,
    provider_name: str,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    api_key: str,
    timeout_seconds: float,
    transport: httpx.BaseTransport | None,
    max_retries: int = 2,
    base_backoff_seconds: float = 1.5,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_retry: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """Executa POST JSON com retry curto em picos transitórios (503/429/timeout)."""
    attempts = max(0, int(max_retries)) + 1
    with httpx.Client(timeout=timeout_seconds, transport=transport) as client:
        for attempt in range(attempts):
            try:
                resp = client.post(url, json=payload, headers=headers)
                if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < attempts - 1:
                    if on_retry is not None:
                        try:
                            on_retry(provider_name, f"http_{resp.status_code}")
                        except Exception:
                            pass
                    sleep_fn(base_backoff_seconds * (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp.json()
            except _TRANSIENT_HTTP_ERRORS as exc:
                if attempt < attempts - 1:
                    if on_retry is not None:
                        try:
                            on_retry(provider_name, type(exc).__name__)
                        except Exception:
                            pass
                    sleep_fn(base_backoff_seconds * (attempt + 1))
                    continue
                raise LLMUnavailableError(
                    message=f"Falha temporária de conexão ao consultar '{provider_name}'. Tente novamente.",
                    details={
                        "provider": provider_name,
                        "status_code": None,
                        "reason": _http_error_reason(exc, api_key),
                    },
                ) from exc
            except httpx.HTTPError as exc:
                status_code = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                raise LLMUnavailableError(
                    message=_format_provider_http_error_message(provider_name, status_code),
                    details={
                        "provider": provider_name,
                        "status_code": status_code,
                        "reason": _http_error_reason(exc, api_key),
                    },
                ) from exc
    raise RuntimeError("Loop de retry encerrado inesperadamente.")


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


class OpenAICompatibleAdapter:
    """Adaptador BYOK efêmero para APIs compatíveis com OpenAI Chat Completions (Gemini, OpenAI, Groq)."""

    def __init__(
        self,
        provider_name: str,
        api_key: str,
        model_name: str | None = None,
        timeout_seconds: float = 60.0,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 2,
        sleep_fn: Callable[[float], None] = time.sleep,
        on_retry: Callable[[str, str], None] | None = None,
    ) -> None:
        normalized_provider = provider_name.strip().lower()
        if normalized_provider not in _OPENAI_COMPAT_ENDPOINTS:
            raise LLMUnavailableError(
                message=f"Provedor compatível não permitido: '{provider_name}'.",
                details={"allowed_providers": sorted(_OPENAI_COMPAT_ENDPOINTS)},
            )
        clean_key = (api_key or "").strip()
        if not clean_key:
            raise LLMUnavailableError(
                message=f"Informe uma API Key válida para utilizar o provedor '{normalized_provider}'.",
                details={"provider": normalized_provider},
            )
        self.provider_name = normalized_provider
        self.endpoint_url = _OPENAI_COMPAT_ENDPOINTS[normalized_provider]
        self.model_name = (model_name or "").strip() or DEFAULT_PROVIDER_MODELS[normalized_provider]
        self._api_key = clean_key
        self._timeout_seconds = timeout_seconds
        self._transport = transport
        self._max_retries = max_retries
        self._sleep_fn = sleep_fn
        self._on_retry = on_retry

    def health_check(self) -> bool:
        return bool(self._api_key)

    def verify_credentials(self) -> list[str]:
        return _verify_http_credentials(
            provider_name=self.provider_name,
            url=_OPENAI_COMPAT_MODELS_ENDPOINTS[self.provider_name],
            headers={"Authorization": f"Bearer {self._api_key}"},
            api_key=self._api_key,
            timeout_seconds=self._timeout_seconds,
            transport=self._transport,
        )

    def generate_turn(self, messages: list[dict[str, str]]) -> LLMTurnResponse:
        normalized_messages = _merge_consecutive_messages(messages)
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": normalized_messages,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            data = _post_json_with_retry(
                provider_name=self.provider_name,
                url=self.endpoint_url,
                payload=payload,
                headers=headers,
                api_key=self._api_key,
                timeout_seconds=self._timeout_seconds,
                transport=self._transport,
                max_retries=self._max_retries,
                sleep_fn=self._sleep_fn,
                on_retry=self._on_retry,
            )
            raw_content = data["choices"][0]["message"]["content"]
            return LLMTurnResponse.model_validate_json(_extract_json_payload(raw_content))
        except LLMUnavailableError:
            raise
        except Exception as exc:
            raise LLMUnavailableError(
                message=f"Resposta inválida retornada por '{self.provider_name}'.",
                details={
                    "provider": self.provider_name,
                    "reason": _sanitize_error_reason(exc, self._api_key),
                },
            ) from exc


class AnthropicAdapter:
    """Adaptador BYOK efêmero para Anthropic Claude (/v1/messages)."""

    def __init__(
        self,
        api_key: str,
        model_name: str | None = None,
        timeout_seconds: float = 60.0,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 2,
        sleep_fn: Callable[[float], None] = time.sleep,
        on_retry: Callable[[str, str], None] | None = None,
    ) -> None:
        clean_key = (api_key or "").strip()
        if not clean_key:
            raise LLMUnavailableError(
                message="Informe uma API Key válida para utilizar o provedor 'claude'.",
                details={"provider": "claude"},
            )
        self.provider_name = "claude"
        self.endpoint_url = _ANTHROPIC_ENDPOINT
        self.model_name = (model_name or "").strip() or DEFAULT_PROVIDER_MODELS["claude"]
        self._api_key = clean_key
        self._timeout_seconds = timeout_seconds
        self._transport = transport
        self._max_retries = max_retries
        self._sleep_fn = sleep_fn
        self._on_retry = on_retry

    def health_check(self) -> bool:
        return bool(self._api_key)

    def verify_credentials(self) -> list[str]:
        return _verify_http_credentials(
            provider_name=self.provider_name,
            url=_ANTHROPIC_MODELS_ENDPOINT,
            headers={
                "x-api-key": self._api_key,
                "anthropic-version": "2023-06-01",
            },
            api_key=self._api_key,
            timeout_seconds=self._timeout_seconds,
            transport=self._transport,
        )

    def generate_turn(self, messages: list[dict[str, str]]) -> LLMTurnResponse:
        system_parts: list[str] = []
        chat_messages: list[dict[str, str]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                system_parts.append(content)
            else:
                chat_messages.append({"role": role, "content": content})

        system_prompt = "\n\n".join(system_parts)
        if system_prompt:
            system_prompt = (
                f"{system_prompt}\n\n"
                "Responda EXCLUSIVAMENTE com um objeto JSON válido seguindo LLMTurnResponse, sem texto fora do JSON."
            )
        chat_messages = _merge_consecutive_messages(chat_messages)
        if not chat_messages:
            chat_messages.append({"role": "user", "content": "Responda em JSON."})

        payload: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": 1024,
            "temperature": 0.0,
            "messages": chat_messages,
        }
        if system_prompt:
            payload["system"] = system_prompt

        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        try:
            data = _post_json_with_retry(
                provider_name="claude",
                url=self.endpoint_url,
                payload=payload,
                headers=headers,
                api_key=self._api_key,
                timeout_seconds=self._timeout_seconds,
                transport=self._transport,
                max_retries=self._max_retries,
                sleep_fn=self._sleep_fn,
                on_retry=self._on_retry,
            )
            blocks = data.get("content", [])
            text_block = next(
                (b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"),
                "",
            )
            return LLMTurnResponse.model_validate_json(_extract_json_payload(text_block))
        except LLMUnavailableError:
            raise
        except Exception as exc:
            raise LLMUnavailableError(
                message="Resposta inválida retornada por 'claude'.",
                details={
                    "provider": "claude",
                    "reason": _sanitize_error_reason(exc, self._api_key),
                },
            ) from exc


def create_llm_provider(
    provider_name: str,
    model_name: str | None = None,
    api_key: str | None = None,
    *,
    allow_local_ollama: bool = True,
    ollama_fallback: LLMProvider | None = None,
    on_retry: Callable[[str, str], None] | None = None,
) -> LLMProvider:
    """Instancia o provedor de LLM autorizado pela allowlist (local Ollama ou BYOK em nuvem)."""
    normalized = (provider_name or "").strip().lower()
    if normalized not in ALLOWED_LLM_PROVIDERS:
        raise LLMUnavailableError(
            message=f"Provedor de IA '{provider_name}' não permitido.",
            details={"allowed_providers": list(ALLOWED_LLM_PROVIDERS)},
        )

    resolved_model = (model_name or "").strip() or DEFAULT_PROVIDER_MODELS[normalized]
    if normalized == "ollama":
        if not allow_local_ollama:
            raise LLMUnavailableError(
                message="Ollama local não está acessível a partir do servidor em nuvem. Selecione um provedor com API Key (Gemini, Claude, OpenAI ou Groq) ou execute o projeto localmente.",
                details={"provider": "ollama"},
            )
        if ollama_fallback is not None and ollama_fallback.model_name == resolved_model:
            return ollama_fallback
        return OllamaAdapter(model_name=resolved_model)

    if normalized == "claude":
        return AnthropicAdapter(
            api_key=api_key or "",
            model_name=resolved_model,
            on_retry=on_retry,
        )

    return OpenAICompatibleAdapter(
        provider_name=normalized,
        api_key=api_key or "",
        model_name=resolved_model,
        on_retry=on_retry,
    )
