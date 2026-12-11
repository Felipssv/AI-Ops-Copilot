from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import secrets
import threading
import time
from typing import Any, Callable

from cryptography.fernet import Fernet, InvalidToken

from ai_ops_copilot.agent.runtime.llm_provider import ALLOWED_LLM_PROVIDERS
from ai_ops_copilot.domain.exceptions import LLMUnavailableError


@dataclass
class _SealedSession:
    provider: str
    model_name: str
    encrypted_api_key: bytes
    key_hint: str
    expires_at_mono: float


def _mask_key(api_key: str) -> str:
    clean = api_key.strip()
    if len(clean) >= 8:
        return f"...{clean[-4:]}"
    return "****"


class LLMSessionVault:
    """Cofre efêmero em RAM para API Keys BYOK com criptografia Fernet, token opaco e TTL deslizante."""

    def __init__(
        self,
        ttl_seconds: float = 1200.0,
        max_sessions: int = 200,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds deve ser maior que zero.")
        if max_sessions <= 0:
            raise ValueError("max_sessions deve ser maior que zero.")
        self._ttl_seconds = float(ttl_seconds)
        self._max_sessions = int(max_sessions)
        self._clock = clock or time.monotonic
        self._fernet = Fernet(Fernet.generate_key())
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, _SealedSession] = OrderedDict()

    def _purge_expired_locked(self, now: float) -> None:
        expired_tokens = [
            tok for tok, entry in self._sessions.items() if entry.expires_at_mono <= now
        ]
        for tok in expired_tokens:
            self._sessions.pop(tok, None)

    def _format_expires_at(self, remaining_seconds: float) -> str:
        target = datetime.now(timezone.utc) + timedelta(seconds=max(remaining_seconds, 0.0))
        return target.isoformat()

    def create_session(
        self,
        provider: str,
        model_name: str,
        api_key: str,
    ) -> dict[str, Any]:
        normalized_provider = (provider or "").strip().lower()
        if normalized_provider not in ALLOWED_LLM_PROVIDERS or normalized_provider == "ollama":
            raise LLMUnavailableError(
                message=f"Sessões BYOK aceitam apenas provedores em nuvem ({', '.join(p for p in ALLOWED_LLM_PROVIDERS if p != 'ollama')}).",
                details={"provider": provider},
            )
        clean_key = (api_key or "").strip()
        if not clean_key or len(clean_key) > 512:
            raise LLMUnavailableError(
                message="Informe uma API Key válida (entre 1 e 512 caracteres).",
                details={"provider": normalized_provider},
            )
        clean_model = (model_name or "").strip()
        if not clean_model:
            raise LLMUnavailableError(
                message="Informe um modelo válido para iniciar a sessão.",
                details={"provider": normalized_provider},
            )

        encrypted = self._fernet.encrypt(clean_key.encode("utf-8"))
        token = secrets.token_urlsafe(32)
        key_hint = _mask_key(clean_key)
        now = self._clock()
        expires_at_mono = now + self._ttl_seconds

        with self._lock:
            self._purge_expired_locked(now)
            while len(self._sessions) >= self._max_sessions:
                self._sessions.popitem(last=False)
            self._sessions[token] = _SealedSession(
                provider=normalized_provider,
                model_name=clean_model,
                encrypted_api_key=encrypted,
                key_hint=key_hint,
                expires_at_mono=expires_at_mono,
            )

        return {
            "session_token": token,
            "provider": normalized_provider,
            "model_name": clean_model,
            "key_hint": key_hint,
            "expires_at": self._format_expires_at(self._ttl_seconds),
            "ttl_seconds": int(round(self._ttl_seconds)),
        }

    def resolve_credentials(
        self,
        token: str,
        *,
        refresh_ttl: bool = True,
    ) -> tuple[str, str, str] | None:
        clean_token = (token or "").strip()
        if not clean_token:
            return None

        now = self._clock()
        with self._lock:
            self._purge_expired_locked(now)
            entry = self._sessions.get(clean_token)
            if entry is None:
                return None
            if refresh_ttl:
                entry.expires_at_mono = now + self._ttl_seconds
                self._sessions.move_to_end(clean_token)
            encrypted = entry.encrypted_api_key
            provider = entry.provider
            model_name = entry.model_name

        try:
            plaintext_key = self._fernet.decrypt(encrypted).decode("utf-8")
        except InvalidToken:
            self.revoke_session(clean_token)
            return None
        return provider, model_name, plaintext_key

    def get_session_status(self, token: str) -> dict[str, Any] | None:
        clean_token = (token or "").strip()
        if not clean_token:
            return None

        now = self._clock()
        with self._lock:
            self._purge_expired_locked(now)
            entry = self._sessions.get(clean_token)
            if entry is None:
                return None
            remaining = max(entry.expires_at_mono - now, 0.0)
            return {
                "active": True,
                "provider": entry.provider,
                "model_name": entry.model_name,
                "key_hint": entry.key_hint,
                "expires_at": self._format_expires_at(remaining),
                "remaining_seconds": int(round(remaining)),
            }

    def revoke_session(self, token: str) -> bool:
        clean_token = (token or "").strip()
        if not clean_token:
            return False
        with self._lock:
            return self._sessions.pop(clean_token, None) is not None

    def active_count(self) -> int:
        now = self._clock()
        with self._lock:
            self._purge_expired_locked(now)
            return len(self._sessions)
