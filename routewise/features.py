from __future__ import annotations

import ast
import json
import re
from typing import Dict, List, Optional

STAGE1_FEATURE_NAMES: List[str] = [
    "char_len",
    "word_count",
    "line_count",
    "avg_word_len",
    "digit_ratio",
    "question_mark_count",
    "has_mcq_options",
    "has_code_markers",
    "has_math_markers",
    "has_constraint_markers",
    "expected_is_code",
    "expected_is_json",
]

STAGE2_FEATURE_NAMES: List[str] = [
    "stage1_prob",
    "is_empty_response",
    "resp_char_len",
    "resp_word_count",
    "resp_to_prompt_ratio",
    "completion_tokens",
    "has_hedging",
    "has_code_block",
    "json_format_failed",
    "python_syntax_failed",
    "has_final_answer_marker",
]

_MCQ_RE = re.compile(r"(?m)^\s*[A-D][\.\)]\s+")
_CODE_RE = re.compile(
    r"\b(python|function|def|class|code|algorithm|assert|return|list|string|array)\b|```",
    flags=re.IGNORECASE,
)
_MATH_RE = re.compile(
    r"\b(solve|calculate|total|cost|percent|average|sum|equation|how many|how much)\b|[+\-*/=%$]|####",
    flags=re.IGNORECASE,
)
_CONSTRAINT_RE = re.compile(
    r"\b(at least|less than|no more than|forbidden|without|json|paragraphs?|sentences?|words?|bullets?|lowercase|uppercase)\b",
    flags=re.IGNORECASE,
)
_HEDGING_RE = re.compile(
    r"\b(i'?m not sure|i am not sure|i don'?t know|cannot|can'?t|might be|may be|unclear|apologize|as an ai)\b",
    flags=re.IGNORECASE,
)
_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)


def _extract_code_block(text: str) -> str:
    match = _CODE_BLOCK_RE.search(text)
    return match.group(1).strip() if match else text.strip()


def extract_stage1_features(
    prompt: str,
    expected_format: str = "text",
) -> Dict[str, float]:
    """Fast, prompt-only structural features for Stage 1 pre-routing."""
    text = prompt or ""
    words = re.findall(r"\b\w+\b", text)
    char_len = len(text)
    word_count = len(words)
    line_count = text.count("\n") + 1 if text else 0
    avg_word_len = (sum(len(w) for w in words) / word_count) if word_count else 0.0
    digit_count = sum(ch.isdigit() for ch in text)
    digit_ratio = (digit_count / char_len) if char_len else 0.0

    mcq_hits = len(_MCQ_RE.findall(text))

    return {
        "char_len": float(char_len),
        "word_count": float(word_count),
        "line_count": float(line_count),
        "avg_word_len": float(avg_word_len),
        "digit_ratio": float(digit_ratio),
        "question_mark_count": float(text.count("?")),
        "has_mcq_options": 1.0 if mcq_hits >= 2 else 0.0,
        "has_code_markers": 1.0 if _CODE_RE.search(text) else 0.0,
        "has_math_markers": 1.0 if _MATH_RE.search(text) else 0.0,
        "has_constraint_markers": 1.0 if _CONSTRAINT_RE.search(text) else 0.0,
        "expected_is_code": 1.0 if expected_format == "code" else 0.0,
        "expected_is_json": 1.0 if expected_format == "json" else 0.0,
    }


def extract_stage2_features(
    prompt: str,
    response_text: Optional[str],
    expected_format: str = "text",
    stage1_prob: float = 0.5,
    completion_tokens: Optional[int] = None,
) -> Dict[str, float]:
    """Post-generation verification features combining Stage 1 prob + local output signals."""
    resp = (response_text or "").strip()
    is_empty = 1.0 if not resp else 0.0
    resp_char_len = len(resp)
    resp_word_count = len(re.findall(r"\b\w+\b", resp))
    prompt_len = max(1, len(prompt or ""))
    resp_to_prompt_ratio = resp_char_len / prompt_len

    est_tokens = completion_tokens if completion_tokens is not None else max(0, resp_char_len // 4)
    has_code_block = 1.0 if "```" in resp else 0.0

    json_format_failed = 0.0
    if expected_format == "json":
        if not resp:
            json_format_failed = 1.0
        else:
            try:
                json.loads(_extract_code_block(resp))
            except Exception:
                json_format_failed = 1.0

    python_syntax_failed = 0.0
    if expected_format == "code":
        if not resp:
            python_syntax_failed = 1.0
        else:
            try:
                ast.parse(_extract_code_block(resp))
            except SyntaxError:
                python_syntax_failed = 1.0

    return {
        "stage1_prob": float(stage1_prob),
        "is_empty_response": is_empty,
        "resp_char_len": float(resp_char_len),
        "resp_word_count": float(resp_word_count),
        "resp_to_prompt_ratio": float(resp_to_prompt_ratio),
        "completion_tokens": float(est_tokens),
        "has_hedging": 1.0 if _HEDGING_RE.search(resp) else 0.0,
        "has_code_block": has_code_block,
        "json_format_failed": json_format_failed,
        "python_syntax_failed": python_syntax_failed,
        "has_final_answer_marker": 1.0 if "####" in resp else 0.0,
    }


def stage1_feature_vector(prompt: str, expected_format: str = "text") -> List[float]:
    feats = extract_stage1_features(prompt, expected_format=expected_format)
    return [feats[name] for name in STAGE1_FEATURE_NAMES]


def stage2_feature_vector(
    prompt: str,
    response_text: Optional[str],
    expected_format: str = "text",
    stage1_prob: float = 0.5,
    completion_tokens: Optional[int] = None,
) -> List[float]:
    feats = extract_stage2_features(
        prompt=prompt,
        response_text=response_text,
        expected_format=expected_format,
        stage1_prob=stage1_prob,
        completion_tokens=completion_tokens,
    )
    return [feats[name] for name in STAGE2_FEATURE_NAMES]
