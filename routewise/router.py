from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

from routewise.features import (
    STAGE1_FEATURE_NAMES,
    extract_stage2_features,
    stage1_feature_vector,
    stage2_feature_vector,
)
from routewise.schemas import CompletionRequest, ProviderResponse, QuotaStatus


@dataclass(frozen=True)
class StageDecision:
    should_escalate: bool
    confidence: float
    threshold: float
    reason: str


class RouterPolicy(ABC):
    name: str

    @abstractmethod
    def decide_stage1(
        self,
        request: CompletionRequest,
        cloud_quota: QuotaStatus = QuotaStatus.HEALTHY,
    ) -> StageDecision:
        """Pre-routing decision before calling the local model."""
        raise NotImplementedError

    @abstractmethod
    def decide_stage2(
        self,
        request: CompletionRequest,
        local_response: ProviderResponse,
        stage1_confidence: float,
        cloud_quota: QuotaStatus = QuotaStatus.HEALTHY,
    ) -> StageDecision:
        """Post-verification decision after the local model responds."""
        raise NotImplementedError


class HeuristicPolicy(RouterPolicy):
    """Domain-tuned baseline using prompt markers and response structural checks."""

    name = "heuristic"

    def __init__(
        self,
        tau_stage1: float = 0.45,
        tau_stage2: float = 0.50,
        tight_shift: float = 0.10,
    ) -> None:
        self.tau_stage1 = tau_stage1
        self.tau_stage2 = tau_stage2
        self.tight_shift = tight_shift

    def _effective_tau(self, base_tau: float, cloud_quota: QuotaStatus) -> float:
        if cloud_quota == QuotaStatus.TIGHT:
            return max(0.05, base_tau - self.tight_shift)
        return base_tau

    def decide_stage1(
        self,
        request: CompletionRequest,
        cloud_quota: QuotaStatus = QuotaStatus.HEALTHY,
    ) -> StageDecision:
        feats = dict(
            zip(
                STAGE1_FEATURE_NAMES,
                stage1_feature_vector(request.prompt, request.expected_format),
            )
        )
        risk = (
            0.5 * feats["has_code_markers"]
            + 0.4 * feats["has_mcq_options"]
            + min(1.0, feats["char_len"] / 800.0) * 0.3
        )
        confidence = max(0.0, min(1.0, 1.0 - risk))
        tau = self._effective_tau(self.tau_stage1, cloud_quota)
        escalate = confidence < tau
        reason = (
            f"heuristic_s1_escalate(conf={confidence:.3f}<{tau:.3f})"
            if escalate
            else f"heuristic_s1_local(conf={confidence:.3f}>={tau:.3f})"
        )
        return StageDecision(
            should_escalate=escalate,
            confidence=confidence,
            threshold=tau,
            reason=reason,
        )

    def decide_stage2(
        self,
        request: CompletionRequest,
        local_response: ProviderResponse,
        stage1_confidence: float,
        cloud_quota: QuotaStatus = QuotaStatus.HEALTHY,
    ) -> StageDecision:
        tau = self._effective_tau(self.tau_stage2, cloud_quota)
        if not local_response.ok:
            return StageDecision(
                should_escalate=True,
                confidence=0.0,
                threshold=tau,
                reason=f"heuristic_s2_local_failed({local_response.error_type.value})",
            )

        s2 = extract_stage2_features(
            prompt=request.prompt,
            response_text=local_response.text,
            expected_format=request.expected_format,
            stage1_prob=stage1_confidence,
            completion_tokens=local_response.completion_tokens,
        )
        penalty = (
            0.5 * s2["json_format_failed"]
            + 0.5 * s2["python_syntax_failed"]
            + 0.25 * s2["has_hedging"]
        )
        confidence = max(0.0, min(1.0, stage1_confidence - penalty))
        escalate = confidence < tau
        reason = (
            f"heuristic_s2_escalate(conf={confidence:.3f}<{tau:.3f})"
            if escalate
            else f"heuristic_s2_accept(conf={confidence:.3f}>={tau:.3f})"
        )
        return StageDecision(
            should_escalate=escalate,
            confidence=confidence,
            threshold=tau,
            reason=reason,
        )


class CalibratedHybridPolicy(RouterPolicy):
    """Two-stage calibrated scikit-learn policy loaded from router_v1.joblib."""

    name = "calibrated_hybrid"

    def __init__(
        self,
        artifact_path: str | Path = "artifacts/router_v1.joblib",
        tau_stage1: Optional[float] = None,
        tau_stage2: Optional[float] = None,
        tight_shift: float = 0.10,
    ) -> None:
        self.artifact_path = Path(artifact_path)
        if not self.artifact_path.exists():
            raise FileNotFoundError(f"Router artifact not found: {self.artifact_path}")

        bundle: Dict[str, Any] = joblib.load(self.artifact_path)
        self.version: str = str(bundle.get("version", "unknown"))
        self._tfidf = bundle["stage1_tfidf"]
        self._scaler1 = bundle["stage1_scaler"]
        self._clf1 = bundle["stage1_clf"]
        self._scaler2 = bundle["stage2_scaler"]
        self._clf2 = bundle["stage2_clf"]

        self.tau_stage1 = (
            float(tau_stage1) if tau_stage1 is not None else float(bundle["tau_stage1"])
        )
        self.tau_stage2 = (
            float(tau_stage2) if tau_stage2 is not None else float(bundle["tau_stage2"])
        )
        self.tight_shift = tight_shift

    def _effective_tau(self, base_tau: float, cloud_quota: QuotaStatus) -> float:
        if cloud_quota == QuotaStatus.TIGHT:
            return max(0.05, base_tau - self.tight_shift)
        return base_tau

    def decide_stage1(
        self,
        request: CompletionRequest,
        cloud_quota: QuotaStatus = QuotaStatus.HEALTHY,
    ) -> StageDecision:
        x_text = self._tfidf.transform([request.prompt])
        x_num = self._scaler1.transform(
            np.asarray(
                [stage1_feature_vector(request.prompt, request.expected_format)],
                dtype=np.float64,
            )
        )
        x_combined = hstack([x_text, csr_matrix(x_num)]).tocsr()
        prob = float(self._clf1.predict_proba(x_combined)[0, 1])

        tau = self._effective_tau(self.tau_stage1, cloud_quota)
        escalate = prob < tau
        reason = (
            f"hybrid_s1_escalate(p={prob:.3f}<{tau:.3f},quota={cloud_quota.value})"
            if escalate
            else f"hybrid_s1_local(p={prob:.3f}>={tau:.3f},quota={cloud_quota.value})"
        )
        return StageDecision(
            should_escalate=escalate,
            confidence=prob,
            threshold=tau,
            reason=reason,
        )

    def decide_stage2(
        self,
        request: CompletionRequest,
        local_response: ProviderResponse,
        stage1_confidence: float,
        cloud_quota: QuotaStatus = QuotaStatus.HEALTHY,
    ) -> StageDecision:
        tau = self._effective_tau(self.tau_stage2, cloud_quota)
        if not local_response.ok:
            return StageDecision(
                should_escalate=True,
                confidence=0.0,
                threshold=tau,
                reason=f"hybrid_s2_local_failed({local_response.error_type.value})",
            )

        s2_feats = extract_stage2_features(
            prompt=request.prompt,
            response_text=local_response.text,
            expected_format=request.expected_format,
            stage1_prob=stage1_confidence,
            completion_tokens=local_response.completion_tokens,
        )
        if s2_feats["json_format_failed"] == 1.0 or s2_feats["python_syntax_failed"] == 1.0:
            return StageDecision(
                should_escalate=True,
                confidence=0.0,
                threshold=tau,
                reason="hybrid_s2_hard_format_fail",
            )

        vec = stage2_feature_vector(
            prompt=request.prompt,
            response_text=local_response.text,
            expected_format=request.expected_format,
            stage1_prob=stage1_confidence,
            completion_tokens=local_response.completion_tokens,
        )
        x2 = self._scaler2.transform(np.asarray([vec], dtype=np.float64))
        prob = float(self._clf2.predict_proba(x2)[0, 1])

        escalate = prob < tau
        reason = (
            f"hybrid_s2_escalate(p={prob:.3f}<{tau:.3f},quota={cloud_quota.value})"
            if escalate
            else f"hybrid_s2_accept(p={prob:.3f}>={tau:.3f},quota={cloud_quota.value})"
        )
        return StageDecision(
            should_escalate=escalate,
            confidence=prob,
            threshold=tau,
            reason=reason,
        )
