from __future__ import annotations

import time
from typing import List, Optional, Tuple

from pydantic import BaseModel

from routewise.providers.base import BaseLLMClient
from routewise.rate_limiter import SlidingWindowRateLimiter
from routewise.router import RouterPolicy
from routewise.schemas import (
    CompletionRequest,
    ProviderResponse,
    QuotaStatus,
    RouteType,
    RoutingDecision,
    TelemetryEvent,
)
from routewise.storage import TelemetryStore


class ExecutionResult(BaseModel):
    request_id: str
    response: ProviderResponse
    decision: RoutingDecision
    attempts: List[ProviderResponse]
    total_latency_ms: float


class RouteWiseEngine:
    """Orchestrates two-stage routing, cloud failover, graceful degradation, and telemetry."""

    def __init__(
        self,
        local_client: BaseLLMClient,
        cloud_clients: List[BaseLLMClient],
        policy: RouterPolicy,
        rate_limiter: SlidingWindowRateLimiter,
        store: Optional[TelemetryStore] = None,
    ) -> None:
        self.local_client = local_client
        self.cloud_clients = cloud_clients
        self.policy = policy
        self.rate_limiter = rate_limiter
        self.store = store

    def _best_cloud_status(self) -> QuotaStatus:
        if not self.cloud_clients:
            return QuotaStatus.EXHAUSTED
        statuses = [self.rate_limiter.get_status(c.provider) for c in self.cloud_clients]
        if QuotaStatus.HEALTHY in statuses:
            return QuotaStatus.HEALTHY
        if QuotaStatus.TIGHT in statuses:
            return QuotaStatus.TIGHT
        return QuotaStatus.EXHAUSTED

    def _log(
        self,
        request: CompletionRequest,
        attempt_number: int,
        resp: ProviderResponse,
        decision: RoutingDecision,
    ) -> None:
        if self.store is None:
            return
        self.store.log_event(
            TelemetryEvent(
                run_id=request.run_id,
                request_id=request.request_id,
                attempt_number=attempt_number,
                provider=resp.provider,
                model=resp.model,
                route_type=decision.route_type,
                route_reason=decision.reason,
                is_fallback=decision.is_fallback,
                stage1_confidence=decision.stage1_confidence,
                stage2_confidence=decision.stage2_confidence,
                latency_ms=resp.latency_ms,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                tokens_estimated=resp.tokens_estimated,
                status_code=resp.status_code,
                error_type=resp.error_type,
                error_message=resp.error_message,
            )
        )

    def _try_cloud_clients(
        self,
        request: CompletionRequest,
        attempts: List[ProviderResponse],
    ) -> Tuple[Optional[ProviderResponse], List[ProviderResponse]]:
        """Try available cloud providers in priority order; return (winner, failed_attempts)."""
        failed: List[ProviderResponse] = []
        for client in self.cloud_clients:
            if not self.rate_limiter.can_use(client.provider):
                continue
            resp = client.complete(request)
            self.rate_limiter.record_response(resp)
            attempts.append(resp)
            if resp.ok:
                return resp, failed
            failed.append(resp)
        return None, failed

    def execute(self, request: CompletionRequest) -> ExecutionResult:
        t0 = time.perf_counter()
        attempts: List[ProviderResponse] = []
        cloud_quota = self._best_cloud_status()

        s1 = self.policy.decide_stage1(request, cloud_quota=cloud_quota)

        # --- Path A: Stage 1 Direct Cloud Escalation ---
        if s1.should_escalate and cloud_quota != QuotaStatus.EXHAUSTED:
            cloud_resp, cloud_failures = self._try_cloud_clients(request, attempts)
            if cloud_resp is not None:
                decision = RoutingDecision(
                    route_type=RouteType.DIRECT_CLOUD,
                    reason=s1.reason,
                    stage1_confidence=s1.confidence,
                    is_fallback=len(cloud_failures) > 0,
                    quota_status=cloud_quota,
                )
                for idx, att in enumerate(attempts, start=1):
                    self._log(request, idx, att, decision)
                return ExecutionResult(
                    request_id=request.request_id,
                    response=cloud_resp,
                    decision=decision,
                    attempts=attempts,
                    total_latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            # All cloud providers failed unexpectedly -> degrade to local
            local_resp = self.local_client.complete(request)
            self.rate_limiter.record_response(local_resp)
            attempts.append(local_resp)
            route = RouteType.DEGRADED_LOCAL if local_resp.ok else RouteType.FAILED
            decision = RoutingDecision(
                route_type=route,
                reason=f"{s1.reason}|cloud_failed_degraded_local",
                stage1_confidence=s1.confidence,
                is_fallback=True,
                quota_status=self._best_cloud_status(),
            )
            for idx, att in enumerate(attempts, start=1):
                self._log(request, idx, att, decision)
            return ExecutionResult(
                request_id=request.request_id,
                response=local_resp,
                decision=decision,
                attempts=attempts,
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # --- Path B: Local Execution (Normal or Cloud Exhausted) ---
        local_resp = self.local_client.complete(request)
        self.rate_limiter.record_response(local_resp)
        attempts.append(local_resp)

        # Stage 1 wanted cloud, but cloud was already EXHAUSTED
        if s1.should_escalate and cloud_quota == QuotaStatus.EXHAUSTED:
            route = RouteType.DEGRADED_LOCAL if local_resp.ok else RouteType.FAILED
            decision = RoutingDecision(
                route_type=route,
                reason=f"{s1.reason}|cloud_exhausted_degraded_local",
                stage1_confidence=s1.confidence,
                is_fallback=True,
                quota_status=QuotaStatus.EXHAUSTED,
            )
            self._log(request, 1, local_resp, decision)
            return ExecutionResult(
                request_id=request.request_id,
                response=local_resp,
                decision=decision,
                attempts=attempts,
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # --- Stage 2: Post-Generation Verification ---
        cloud_quota_s2 = self._best_cloud_status()
        s2 = self.policy.decide_stage2(
            request=request,
            local_response=local_resp,
            stage1_confidence=s1.confidence,
            cloud_quota=cloud_quota_s2,
        )

        if not s2.should_escalate:
            decision = RoutingDecision(
                route_type=RouteType.LOCAL_HIT,
                reason=s2.reason,
                stage1_confidence=s1.confidence,
                stage2_confidence=s2.confidence,
                is_fallback=False,
                quota_status=cloud_quota_s2,
            )
            self._log(request, 1, local_resp, decision)
            return ExecutionResult(
                request_id=request.request_id,
                response=local_resp,
                decision=decision,
                attempts=attempts,
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Stage 2 wants escalation -> try cloud if quota allows
        if cloud_quota_s2 != QuotaStatus.EXHAUSTED:
            cloud_resp, _ = self._try_cloud_clients(request, attempts)
            if cloud_resp is not None:
                decision = RoutingDecision(
                    route_type=RouteType.LOCAL_THEN_CLOUD,
                    reason=s2.reason,
                    stage1_confidence=s1.confidence,
                    stage2_confidence=s2.confidence,
                    is_fallback=True,
                    quota_status=cloud_quota_s2,
                )
                for idx, att in enumerate(attempts, start=1):
                    self._log(request, idx, att, decision)
                return ExecutionResult(
                    request_id=request.request_id,
                    response=cloud_resp,
                    decision=decision,
                    attempts=attempts,
                    total_latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        # Cloud exhausted or failed -> degrade gracefully to local draft if usable
        route = RouteType.DEGRADED_LOCAL if local_resp.ok else RouteType.FAILED
        decision = RoutingDecision(
            route_type=route,
            reason=f"{s2.reason}|cloud_unavailable_degraded_local",
            stage1_confidence=s1.confidence,
            stage2_confidence=s2.confidence,
            is_fallback=True,
            quota_status=self._best_cloud_status(),
        )
        for idx, att in enumerate(attempts, start=1):
            self._log(request, idx, att, decision)
        return ExecutionResult(
            request_id=request.request_id,
            response=local_resp,
            decision=decision,
            attempts=attempts,
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
