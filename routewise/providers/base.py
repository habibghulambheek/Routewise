from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Optional

import httpx

from routewise.schemas import CompletionRequest, ErrorType, ProviderName, ProviderResponse


def estimate_tokens(text: Optional[str]) -> int:
    """Rough ~4 chars/token fallback when a provider omits usage metadata."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def classify_http_error(status_code: int) -> ErrorType:
    if status_code == 429:
        return ErrorType.RATE_LIMIT
    if status_code in (401, 403):
        return ErrorType.AUTH
    if status_code >= 500:
        return ErrorType.SERVER_ERROR
    return ErrorType.UNKNOWN


def parse_reset_seconds(value: Optional[str]) -> Optional[float]:
    """Parse values like '12', '12.5s', '1m30s', or '450ms' into seconds."""
    if not value:
        return None
    raw = value.strip().lower()
    try:
        return float(raw)
    except ValueError:
        pass

    total = 0.0
    matched = False
    for amount, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", raw):
        matched = True
        num = float(amount)
        if unit == "ms":
            total += num / 1000.0
        elif unit == "s":
            total += num
        elif unit == "m":
            total += num * 60.0
        elif unit == "h":
            total += num * 3600.0
    return total if matched else None


def parse_int_header(headers: httpx.Headers, *names: str) -> Optional[int]:
    for name in names:
        val = headers.get(name)
        if val is not None:
            try:
                return int(val)
            except ValueError:
                continue
    return None


class BaseLLMClient(ABC):
    provider: ProviderName
    model: str

    @abstractmethod
    def complete(self, request: CompletionRequest) -> ProviderResponse:
        """Execute a completion and always return a normalized ProviderResponse."""
        raise NotImplementedError