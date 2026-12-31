from __future__ import annotations

from routewise.features import extract_stage1_features, extract_stage2_features
from routewise.graders import grade_response
from routewise.rate_limiter import ProviderLimits, SlidingWindowRateLimiter
from routewise.router import CalibratedHybridPolicy, HeuristicPolicy
from routewise.schemas import (
    CompletionRequest,
    ErrorType,
    ProviderName,
    ProviderResponse,
    QuotaStatus,
)


def test_graders_positive_and_negative() -> None:
    assert grade_response("factual_qa", "The answer is B.", {"letter": "B"}).is_correct
    assert not grade_response("factual_qa", "The answer is C.", {"letter": "B"}).is_correct

    assert grade_response("math_reasoning", "Steps...\n#### 42", {"answer": "42"}).is_correct
    assert not grade_response("math_reasoning", "#### 41", {"answer": "42"}).is_correct

    good_code = "```python\ndef add(a, b):\n    return a + b\n```"
    bad_code = "```python\ndef add(a, b):\n    return a - b\n```"
    assert grade_response("code_reasoning", good_code, {"test_list": ["assert add(2, 3) == 5"]}).is_correct
    assert not grade_response("code_reasoning", bad_code, {"test_list": ["assert add(2, 3) == 5"]}).is_correct

    gt_json = {"instruction_id_list": ["detectable_format:json_format"], "kwargs": [{}]}
    assert grade_response("strict_format", '{"ok": true}', gt_json).is_correct
    assert not grade_response("strict_format", "{broken", gt_json).is_correct


def test_feature_extractors_catch_structural_failures() -> None:
    s1 = extract_stage1_features("Write a Python function to sort a list.", expected_format="code")
    assert s1["has_code_markers"] == 1.0
    assert s1["expected_is_code"] == 1.0

    s2_bad_code = extract_stage2_features(
        prompt="Write code",
        response_text="```python\ndef broken(:\n```",
        expected_format="code",
        stage1_prob=0.8,
    )
    assert s2_bad_code["python_syntax_failed"] == 1.0

    s2_bad_json = extract_stage2_features(
        prompt="Return JSON",
        response_text="{not valid json",
        expected_format="json",
        stage1_prob=0.8,
    )
    assert s2_bad_json["json_format_failed"] == 1.0


def test_rate_limiter_transitions_and_429_cooldown() -> None:
    limits = {ProviderName.GROQ: ProviderLimits(rpm=5, tpm=1000)}
    rl = SlidingWindowRateLimiter(limits=limits)

    assert rl.get_status(ProviderName.GROQ) == QuotaStatus.HEALTHY
    assert rl.can_use(ProviderName.GROQ)

    # Push usage into TIGHT (>= 80% default tight_ratio of rpm=5 -> 4 requests)
    for _ in range(4):
        rl.record_response(
            ProviderResponse(
                provider=ProviderName.GROQ,
                model="test",
                text="ok",
                latency_ms=10.0,
                prompt_tokens=10,
                completion_tokens=10,
            )
        )
    assert rl.get_status(ProviderName.GROQ) == QuotaStatus.TIGHT

    # Explicit 429 forces EXHAUSTED cooldown
    rl.record_response(
        ProviderResponse(
            provider=ProviderName.GROQ,
            model="test",
            text=None,
            latency_ms=10.0,
            status_code=429,
            error_type=ErrorType.RATE_LIMIT,
            rate_limit_reset_seconds=30.0,
        )
    )
    assert rl.get_status(ProviderName.GROQ) == QuotaStatus.EXHAUSTED
    assert not rl.can_use(ProviderName.GROQ)


def test_calibrated_policy_threshold_shift_and_hard_fail() -> None:
    policy = CalibratedHybridPolicy("artifacts/router_v1.joblib")
    req = CompletionRequest(prompt="Write a Python function to reverse a list.", expected_format="code")

    d_healthy = policy.decide_stage1(req, QuotaStatus.HEALTHY)
    d_tight = policy.decide_stage1(req, QuotaStatus.TIGHT)
    assert d_tight.threshold < d_healthy.threshold

    bad_local = ProviderResponse(
        provider=ProviderName.OLLAMA,
        model="qwen3:1.7b",
        text="```python\ndef broken(:\n```",
        latency_ms=50.0,
        completion_tokens=8,
    )
    d2 = policy.decide_stage2(req, bad_local, stage1_confidence=0.95, cloud_quota=QuotaStatus.HEALTHY)
    assert d2.should_escalate is True
    assert d2.reason == "hybrid_s2_hard_format_fail"


def test_heuristic_policy_escalates_on_failed_local() -> None:
    policy = HeuristicPolicy()
    req = CompletionRequest(prompt="Hello", expected_format="text")
    failed = ProviderResponse(
        provider=ProviderName.OLLAMA,
        model="qwen3:1.7b",
        text=None,
        latency_ms=20.0,
        error_type=ErrorType.CONNECTION_ERROR,
    )
    d2 = policy.decide_stage2(req, failed, stage1_confidence=0.9)
    assert d2.should_escalate is True
