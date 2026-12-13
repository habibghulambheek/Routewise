from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class ProviderName(str, Enum):
    OLLAMA = "ollama"
    GROQ = "groq"
    OPENROUTER = "openrouter"


class RouteType(str, Enum):
    LOCAL_HIT = "local_hit"              # Answered locally and accepted
    DIRECT_CLOUD = "direct_cloud"        # Stage 1 skipped local, went straight to cloud
    LOCAL_THEN_CLOUD = "local_then_cloud"  # Local drafted, Stage 2 escalated to cloud
    DEGRADED_LOCAL = "degraded_local"    # Wanted cloud, held local due to rate limits
    FAILED = "failed"                    # All attempts failed


class QuotaStatus(str, Enum):
    HEALTHY = "healthy"
    TIGHT = "tight"
    EXHAUSTED = "exhausted"


class ErrorType(str, Enum):
    NONE = "none"
    RATE_LIMIT = "rate_limit"            # HTTP 429
    TIMEOUT = "timeout"
    AUTH = "auth"                        # HTTP 401 / 403
    SERVER_ERROR = "server_error"        # HTTP 5xx
    CONNECTION_ERROR = "connection_error"
    UNKNOWN = "unknown"


class CompletionRequest(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid4()))
    run_id: Optional[str] = None
    prompt: str = Field(..., min_length=1)
    system_prompt: Optional[str] = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=8192)
    expected_format: Literal["text", "json", "code"] = "text"


class ProviderResponse(BaseModel):
    provider: ProviderName
    model: str
    text: Optional[str] = None
    latency_ms: float = Field(..., ge=0.0)
    prompt_tokens: Optional[int] = Field(default=None, ge=0)
    completion_tokens: Optional[int] = Field(default=None, ge=0)
    tokens_estimated: bool = False
    status_code: Optional[int] = None
    error_type: ErrorType = ErrorType.NONE
    error_message: Optional[str] = None

    # Rate-limit headers parsed from cloud responses (if present)
    rate_limit_remaining_requests: Optional[int] = None
    rate_limit_remaining_tokens: Optional[int] = None
    rate_limit_reset_seconds: Optional[float] = None

    @property
    def ok(self) -> bool:
        return self.error_type == ErrorType.NONE and bool(self.text and self.text.strip())


class RoutingDecision(BaseModel):
    route_type: RouteType
    reason: str
    stage1_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    stage2_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    is_fallback: bool = False
    quota_status: Optional[QuotaStatus] = None


class TelemetryEvent(BaseModel):
    """Flat, SQLite-friendly record of a single provider execution attempt."""
    event_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    run_id: Optional[str] = None
    request_id: str
    attempt_number: int = Field(default=1, ge=1)

    provider: ProviderName
    model: str
    route_type: RouteType
    route_reason: str
    is_fallback: bool = False

    stage1_confidence: Optional[float] = None
    stage2_confidence: Optional[float] = None

    latency_ms: float
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    tokens_estimated: bool = False

    status_code: Optional[int] = None
    error_type: ErrorType = ErrorType.NONE
    error_message: Optional[str] = None