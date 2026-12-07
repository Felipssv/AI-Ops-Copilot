import json
import urllib.error
import urllib.request
from typing import Protocol

from ai_ops_copilot.domain.agent import LLMTurnResponse
from ai_ops_copilot.domain.exceptions import LLMUnavailableError

_ALLOWED_LOCAL_PREFIXES = ("http://127.0.0.1", "http://localhost")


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
        timeout_seconds: float = 30.0,
    ) -> None:
        normalized_url = base_url.rstrip("/")
        if not normalized_url.startswith(_ALLOWED_LOCAL_PREFIXES):
            raise ValueError(
                f"Endpoint '{base_url}' não permitido. Apenas endpoints locais (localhost/127.0.0.1) são aceitos."
            )
        self.model_name = model_name
        self.base_url = normalized_url
        self.timeout_seconds = timeout_seconds

    def health_check(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=2.0) as resp:
                return resp.status == 200
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    def generate_turn(self, messages: list[dict[str, str]]) -> LLMTurnResponse:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0, "num_ctx": 8192, "num_predict": 512},
        }
        req = urllib.request.Request(
            url=f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw_body = resp.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMUnavailableError(
                message="Serviço Ollama local indisponível.",
                details={"base_url": self.base_url, "reason": str(exc)},
            ) from exc

        try:
            data = json.loads(raw_body)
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
