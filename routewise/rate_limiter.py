from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, Optional, Tuple

from routewise.schemas import ErrorType, ProviderName, ProviderResponse, QuotaStatus


@dataclass(frozen=True)
class ProviderLimits:
    rpm: int
    tpm: int
    tight_ratio: float = 0.80  # Mark TIGHT at >= 80% utilization
    default_cooldown_seconds: float = 30.0


# Conservative free-tier defaults; adjust to match your actual API tier
DEFAULT_PROVIDER_LIMITS: Dict[ProviderName, ProviderLimits] = {
    ProviderName.GROQ: ProviderLimits(rpm=25, tpm=5500),
    ProviderName.OPENROUTER: ProviderLimits(rpm=18, tpm=10000),
    ProviderName.OLLAMA: ProviderLimits(rpm=10_000, tpm=10_000_000),
}


class SlidingWindowRateLimiter:
    """Thread-safe 60-second sliding-window quota tracker per provider."""

    def __init__(
        self,
        limits: Optional[Dict[ProviderName, ProviderLimits]] = None,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limits = limits or dict(DEFAULT_PROVIDER_LIMITS)
        self.window_seconds = window_seconds
        self._clock = clock
        self._lock = threading.RLock()

        # provider -> deque of (timestamp, total_tokens)
        self._events: Dict[ProviderName, Deque[Tuple[float, int]]] = {}
        # provider -> monotonic timestamp when 429 cooldown expires
        self._cooldown_until: Dict[ProviderName, float] = {}
        # provider -> (observed_at, remaining_requests, remaining_tokens)
        self._server_hints: Dict[ProviderName, Tuple[float, Optional[int], Optional[int]]] = {}

    def _prune(self, provider: ProviderName, now: float) -> Deque[Tuple[float, int]]:
        q = self._events.setdefault(provider, deque())
        cutoff = now - self.window_seconds
        while q and q[0][0] <= cutoff:
            q.popleft()
        return q

    def record_response(self, response: ProviderResponse) -> None:
        """Update sliding window, cooldowns, and server header hints after a call."""
        now = self._clock()
        provider = response.provider
        total_tokens = (response.prompt_tokens or 0) + (response.completion_tokens or 0)

        with self._lock:
            q = self._prune(provider, now)
            q.append((now, total_tokens))

            if response.error_type == ErrorType.RATE_LIMIT:
                limit_cfg = self.limits.get(provider, ProviderLimits(rpm=20, tpm=5000))
                cooldown = response.rate_limit_reset_seconds or limit_cfg.default_cooldown_seconds
                self._cooldown_until[provider] = max(
                    self._cooldown_until.get(provider, 0.0),
                    now + max(1.0, cooldown),
                )

            if (
                response.rate_limit_remaining_requests is not None
                or response.rate_limit_remaining_tokens is not None
            ):
                self._server_hints[provider] = (
                    now,
                    response.rate_limit_remaining_requests,
                    response.rate_limit_remaining_tokens,
                )

    def get_status(self, provider: ProviderName) -> QuotaStatus:
        """Return HEALTHY, TIGHT, or EXHAUSTED for a provider."""
        if provider == ProviderName.OLLAMA:
            return QuotaStatus.HEALTHY

        now = self._clock()
        limit_cfg = self.limits.get(provider)
        if not limit_cfg:
            return QuotaStatus.HEALTHY

        with self._lock:
            if self._cooldown_until.get(provider, 0.0) > now:
                return QuotaStatus.EXHAUSTED

            q = self._prune(provider, now)
            used_req = len(q)
            used_tok = sum(tok for _, tok in q)

            # Check recent server headers (valid within the current window)
            hint = self._server_hints.get(provider)
            if hint and (now - hint[0]) < self.window_seconds:
                _, rem_req, rem_tok = hint
                if (rem_req is not None and rem_req <= 0) or (
                    rem_tok is not None and rem_tok <= 0
                ):
                    return QuotaStatus.EXHAUSTED
                if (rem_req is not None and rem_req <= max(2, int(limit_cfg.rpm * 0.2))) or (
                    rem_tok is not None and rem_tok <= max(500, int(limit_cfg.tpm * 0.2))
                ):
                    return QuotaStatus.TIGHT

            if used_req >= limit_cfg.rpm or used_tok >= limit_cfg.tpm:
                return QuotaStatus.EXHAUSTED

            req_ratio = used_req / limit_cfg.rpm
            tok_ratio = used_tok / limit_cfg.tpm
            if max(req_ratio, tok_ratio) >= limit_cfg.tight_ratio:
                return QuotaStatus.TIGHT

            return QuotaStatus.HEALTHY

    def can_use(self, provider: ProviderName) -> bool:
        return self.get_status(provider) != QuotaStatus.EXHAUSTED

    def get_snapshot(self, provider: ProviderName) -> Dict[str, object]:
        """Lightweight debug/telemetry view of current quota state."""
        now = self._clock()
        with self._lock:
            q = self._prune(provider, now)
            cooldown_rem = max(0.0, self._cooldown_until.get(provider, 0.0) - now)
            return {
                "provider": provider.value,
                "status": self.get_status(provider).value,
                "used_requests_60s": len(q),
                "used_tokens_60s": sum(tok for _, tok in q),
                "cooldown_remaining_s": round(cooldown_rem, 2),
            }