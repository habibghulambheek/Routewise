from __future__ import annotations

from pathlib import Path

from routewise.engine import RouteWiseEngine
from routewise.providers.base import BaseLLMClient
from routewise.rate_limiter import ProviderLimits, SlidingWindowRateLimiter
from routewise.router import RouterPolicy, StageDecision
from routewise.schemas import (
    CompletionRequest,
    ErrorType,
    ProviderName,
    ProviderResponse,
    QuotaStatus,
    RouteType,
)
from routewise.storage import TelemetryStore


class MockClient(BaseLLMClient):
    def __init__(
        self,
        provider: ProviderName,
        text: str = "ok",
        error_type: ErrorType = ErrorType.NONE,
        status_code: int = 200,
    ) -> None:
        self.provider = provider
        self.model = f"mock-{provider.value}"
        self._text = text
        self._error_type = error_type
        self._status_code = status_code

    def complete(self, request: CompletionRequest) -> ProviderResponse:
        return ProviderResponse(
            provider=self.provider,
            model=self.model,
            text=None if self._error_type != ErrorType.NONE else self._text,
            latency_ms=15.0,
            prompt_tokens=10,
            completion_tokens=12,
            status_code=self._status_code,
            error_type=self._error_type,
        )


class StubPolicy(RouterPolicy):
    name = "stub"

    def __init__(self, s1_escalate: bool, s2_escalate: bool = False) -> None:
        self._s1 = s1_escalate
        self._s2 = s2_escalate

    def decide_stage1(self, request: CompletionRequest, cloud_quota: QuotaStatus = QuotaStatus.HEALTHY) -> StageDecision:
        return StageDecision(self._s1, 0.2 if self._s1 else 0.9, 0.5, "stub_s1")

    def decide_stage2(
        self,
        request: CompletionRequest,
        local_response: ProviderResponse,
        stage1_confidence: float,
        cloud_quota: QuotaStatus = QuotaStatus.HEALTHY,
    ) -> StageDecision:
        return StageDecision(self._s2, 0.2 if self._s2 else 0.9, 0.5, "stub_s2")


def test_engine_local_hit_logs_to_sqlite(tmp_path: Path) -> None:
    store = TelemetryStore(tmp_path / "test.db")
    engine = RouteWiseEngine(
        local_client=MockClient(ProviderName.OLLAMA, "local answer"),
        cloud_clients=[MockClient(ProviderName.GROQ, "cloud answer")],
        policy=StubPolicy(s1_escalate=False, s2_escalate=False),
        rate_limiter=SlidingWindowRateLimiter(),
        store=store,
    )
    res = engine.execute(CompletionRequest(run_id="t_local", prompt="Capital of France?"))
    assert res.decision.route_type == RouteType.LOCAL_HIT
    assert res.response.text == "local answer"
    assert len(res.attempts) == 1
    assert store.get_run_summary("t_local")[0]["total_calls"] == 1


def test_engine_direct_cloud_and_secondary_failover() -> None:
    engine = RouteWiseEngine(
        local_client=MockClient(ProviderName.OLLAMA, "local answer"),
        cloud_clients=[
            MockClient(ProviderName.GROQ, error_type=ErrorType.RATE_LIMIT, status_code=429),
            MockClient(ProviderName.OPENROUTER, "openrouter rescue"),
        ],
        policy=StubPolicy(s1_escalate=True),
        rate_limiter=SlidingWindowRateLimiter(),
    )
    res = engine.execute(CompletionRequest(prompt="Hard reasoning prompt"))
    assert res.decision.route_type == RouteType.DIRECT_CLOUD
    assert res.decision.is_fallback is True
    assert res.response.provider == ProviderName.OPENROUTER
    assert res.response.text == "openrouter rescue"
    assert len(res.attempts) == 2


def test_engine_local_then_cloud_escalation(tmp_path: Path) -> None:
    store = TelemetryStore(tmp_path / "test.db")
    engine = RouteWiseEngine(
        local_client=MockClient(ProviderName.OLLAMA, "weak draft"),
        cloud_clients=[MockClient(ProviderName.GROQ, "strong cloud answer")],
        policy=StubPolicy(s1_escalate=False, s2_escalate=True),
        rate_limiter=SlidingWindowRateLimiter(),
        store=store,
    )
    res = engine.execute(CompletionRequest(run_id="t_escalate", prompt="Tricky prompt"))
    assert res.decision.route_type == RouteType.LOCAL_THEN_CLOUD
    assert res.response.text == "strong cloud answer"
    assert len(res.attempts) == 2
    assert sum(r["total_calls"] for r in store.get_run_summary("t_escalate")) == 2


def test_engine_degrades_to_local_when_cloud_exhausted() -> None:
    rl = SlidingWindowRateLimiter(limits={ProviderName.GROQ: ProviderLimits(rpm=1, tpm=100)})
    rl.record_response(
        ProviderResponse(
            provider=ProviderName.GROQ,
            model="mock-groq",
            text=None,
            latency_ms=5.0,
            status_code=429,
            error_type=ErrorType.RATE_LIMIT,
            rate_limit_reset_seconds=60.0,
        )
    )
    engine = RouteWiseEngine(
        local_client=MockClient(ProviderName.OLLAMA, "degraded local answer"),
        cloud_clients=[MockClient(ProviderName.GROQ, "unreachable")],
        policy=StubPolicy(s1_escalate=True),
        rate_limiter=rl,
    )
    res = engine.execute(CompletionRequest(prompt="Hard prompt under 429"))
    assert res.decision.route_type == RouteType.DEGRADED_LOCAL
    assert res.decision.is_fallback is True
    assert res.response.text == "degraded local answer"
    assert len(res.attempts) == 1
