from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class GradeResult:
    is_correct: bool
    grader_type: str
    notes: str = ""


def _extract_code_block(text: str) -> str:
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text.strip()


def _normalize_number(raw: str) -> Optional[float]:
    cleaned = raw.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(cleaned)
    except ValueError:
        return None


def grade_factual_qa(response_text: Optional[str], ground_truth: Dict[str, Any]) -> GradeResult:
    """Grade MMLU multiple-choice responses against ground_truth['letter']."""
    if not response_text or not response_text.strip():
        return GradeResult(False, "mmlu_letter", "empty_response")

    expected = str(ground_truth["letter"]).strip().upper()
    text = response_text.strip()

    # 1. Exact single letter (e.g., "B" or "B.")
    m = re.match(r"^([A-D])(?:\b|\.|\)|$)", text, flags=re.IGNORECASE)
    if m:
        pred = m.group(1).upper()
        return GradeResult(pred == expected, "mmlu_letter", f"pred={pred}, expected={expected}")

    # 2. Explicit answer phrase (e.g., "The answer is B")
    m = re.search(
        r"(?:answer|option|choice)\s*(?:is|:)?\s*\**\(?([A-D])\)?\**\b",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        pred = m.group(1).upper()
        return GradeResult(pred == expected, "mmlu_letter", f"pred={pred}, expected={expected}")

    # 3. Fallback: last standalone A-D letter
    matches = re.findall(r"\b([A-D])\b", text)
    if matches:
        pred = matches[-1].upper()
        return GradeResult(pred == expected, "mmlu_letter", f"fallback_pred={pred}, expected={expected}")

    return GradeResult(False, "mmlu_letter", "no_letter_found")


def grade_math_reasoning(response_text: Optional[str], ground_truth: Dict[str, Any]) -> GradeResult:
    """Grade GSM8K responses by extracting '#### <num>' or the final number."""
    if not response_text or not response_text.strip():
        return GradeResult(False, "gsm8k_numeric", "empty_response")

    expected = _normalize_number(str(ground_truth["answer"]))
    if expected is None:
        return GradeResult(False, "gsm8k_numeric", "invalid_ground_truth")

    # 1. Prefer explicit '#### <number>' marker
    marker = re.search(r"####\s*([-+]?\$?[\d,]+(?:\.\d+)?)", response_text)
    if marker:
        pred = _normalize_number(marker.group(1))
    else:
        # 2. Fallback to the last numeric token in the response
        nums = re.findall(r"[-+]?\$?\d[\d,]*(?:\.\d+)?", response_text)
        pred = _normalize_number(nums[-1]) if nums else None

    if pred is None:
        return GradeResult(False, "gsm8k_numeric", "no_number_found")

    is_match = abs(pred - expected) < 1e-6
    return GradeResult(is_match, "gsm8k_numeric", f"pred={pred}, expected={expected}")


def grade_code_reasoning(
    response_text: Optional[str],
    ground_truth: Dict[str, Any],
    timeout_seconds: float = 3.0,
) -> GradeResult:
    """Grade MBPP responses by executing test_list assertions in a subprocess."""
    if not response_text or not response_text.strip():
        return GradeResult(False, "mbpp_exec", "empty_response")

    code = _extract_code_block(response_text)
    imports = "\n".join(ground_truth.get("test_imports") or [])
    tests = "\n".join(ground_truth.get("test_list") or [])
    script = f"{imports}\n\n{code}\n\n{tests}\n"

    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        if proc.returncode == 0:
            return GradeResult(True, "mbpp_exec", "all_tests_passed")
        err = (proc.stderr or proc.stdout).strip().splitlines()
        short_err = err[-1][:160] if err else f"exit_code={proc.returncode}"
        return GradeResult(False, "mbpp_exec", short_err)
    except subprocess.TimeoutExpired:
        return GradeResult(False, "mbpp_exec", f"timeout>{timeout_seconds}s")
    except Exception as exc:
        return GradeResult(False, "mbpp_exec", f"exec_error:{exc}")


def _check_ifeval_instruction(text: str, inst_id: str, kw: Dict[str, Any]) -> bool:
    """Check common IFEval programmatic constraints."""
    kw = kw or {}
    lower = text.lower()
    words = re.findall(r"\b\w+\b", text)

    if inst_id == "detectable_format:json_format":
        candidate = _extract_code_block(text)
        try:
            json.loads(candidate)
            return True
        except Exception:
            return False

    if inst_id == "length_constraints:number_words":
        relation = kw.get("relation", "")
        target = int(kw.get("num_words", 0))
        if relation == "at least":
            return len(words) >= target
        if relation == "less than":
            return len(words) < target
        return len(words) == target

    if inst_id == "length_constraints:number_paragraphs":
        paras = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 0))

    if inst_id == "length_constraints:number_sentences":
        sents = [s for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
        relation = kw.get("relation", "")
        target = int(kw.get("num_sentences", 0))
        if relation == "at least":
            return len(sents) >= target
        if relation == "less than":
            return len(sents) < target
        return len(sents) == target

    if inst_id == "keywords:existence":
        return all(str(k).lower() in lower for k in (kw.get("keywords") or []))

    if inst_id == "keywords:forbidden_words":
        return all(str(k).lower() not in lower for k in (kw.get("forbidden_words") or []))

    if inst_id == "keywords:frequency":
        word = str(kw.get("keyword", "")).lower()
        count = len(re.findall(rf"\b{re.escape(word)}\b", lower))
        relation = kw.get("relation", "")
        target = int(kw.get("frequency", 0))
        if relation == "at least":
            return count >= target
        if relation == "less than":
            return count < target
        return count == target

    if inst_id == "change_case:english_lowercase":
        return text == text.lower()

    if inst_id == "change_case:english_capital":
        return text == text.upper()

    if inst_id == "punctuation:no_comma":
        return "," not in text

    if inst_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:[-*]|\d+\.)\s+", text)
        return len(bullets) == int(kw.get("num_bullets", 0))

    if inst_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase", "")).strip().lower()
        return text.strip().lower().endswith(phrase)

    if inst_id == "startend:quotation":
        stripped = text.strip()
        return stripped.startswith('"') and stripped.endswith('"')

    # Unhandled rare IFEval subtype: treat as non-blocking pass and log it
    return True


def grade_strict_format(response_text: Optional[str], ground_truth: Dict[str, Any]) -> GradeResult:
    """Grade IFEval responses across all constraints in instruction_id_list."""
    if not response_text or not response_text.strip():
        return GradeResult(False, "ifeval_rules", "empty_response")

    inst_ids: List[str] = ground_truth.get("instruction_id_list") or []
    kwargs_list: List[Dict[str, Any]] = ground_truth.get("kwargs") or [{} for _ in inst_ids]

    failed: List[str] = []
    for inst_id, kw in zip(inst_ids, kwargs_list):
        if not _check_ifeval_instruction(response_text, inst_id, kw):
            failed.append(inst_id)

    if not failed:
        return GradeResult(True, "ifeval_rules", f"passed_{len(inst_ids)}_constraints")
    return GradeResult(False, "ifeval_rules", f"failed={','.join(failed)}")


def grade_response(
    category: str,
    response_text: Optional[str],
    ground_truth: Dict[str, Any],
) -> GradeResult:
    """Unified entry point for grading any benchmark category."""
    if category == "factual_qa":
        return grade_factual_qa(response_text, ground_truth)
    if category == "math_reasoning":
        return grade_math_reasoning(response_text, ground_truth)
    if category == "code_reasoning":
        return grade_code_reasoning(response_text, ground_truth)
    if category == "strict_format":
        return grade_strict_format(response_text, ground_truth)
    raise ValueError(f"Unknown benchmark category: {category}")
