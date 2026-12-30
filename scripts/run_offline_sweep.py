from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Set

from dotenv import load_dotenv

from routewise.graders import grade_response
from routewise.providers import OllamaClient, create_groq_client
from routewise.rate_limiter import SlidingWindowRateLimiter
from routewise.schemas import CompletionRequest, ErrorType, ProviderName


def load_completed_ids(output_path: Path) -> Set[str]:
    if not output_path.exists():
        return set()
    completed: Set[str] = set()
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                completed.add(json.loads(line)["prompt_id"])
            except Exception:
                continue
    return completed


def call_cloud_with_retry(
    client: Any,
    limiter: SlidingWindowRateLimiter,
    req: CompletionRequest,
    max_retries: int = 2,
) -> Any:
    for attempt in range(max_retries + 1):
        resp = client.complete(req)
        limiter.record_response(resp)
        if resp.error_type != ErrorType.RATE_LIMIT or attempt == max_retries:
            return resp
        if (resp.rate_limit_reset_seconds or 0.0) > 60.0 or "per day" in (resp.error_message or "").lower():
            return resp
        wait_s = min(60.0, (resp.rate_limit_reset_seconds or 15.0) + 1.0)
        print(f"  [429] Rate limited on {req.request_id}; sleeping {wait_s:.1f}s...")
        time.sleep(wait_s)
    return resp


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run 400-prompt offline benchmark sweep.")
    parser.add_argument("--prompts", default="artifacts/benchmark_prompts.jsonl")
    parser.add_argument("--output", default="artifacts/benchmark_traces.jsonl")
    parser.add_argument("--cloud-delay", type=float, default=2.5, help="Seconds between cloud calls")
    parser.add_argument(
        "--cloud-max-tokens",
        type=int,
        default=2048,
        help="max_tokens for cloud requests (higher for reasoning models)",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for quick test runs")
    args = parser.parse_args()

    prompts_path = Path(args.prompts)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ollama_client = OllamaClient(
        model=os.getenv("OLLAMA_MODEL", "qwen3:1.7b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        timeout_seconds=60.0,
    )
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_key or groq_key == "your_groq_key_here":
        raise RuntimeError("GROQ_API_KEY is not set.")

    groq_client = create_groq_client(
        api_key=groq_key,
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    )
    limiter = SlidingWindowRateLimiter()

    with prompts_path.open("r", encoding="utf-8") as f:
        prompts = [json.loads(line) for line in f if line.strip()]

    completed = load_completed_ids(output_path)
    pending = [p for p in prompts if p["prompt_id"] not in completed]
    if args.limit > 0:
        pending = pending[: args.limit]

    print(
        f"Loaded {len(prompts)} prompts | Already done: {len(completed)} | "
        f"Running now: {len(pending)}"
    )

    with output_path.open("a", encoding="utf-8") as out_f:
        for idx, item in enumerate(pending, start=1):
            pid = item["prompt_id"]
            category = item["category"]
            expected_fmt = item.get("expected_format", "text")
            gt = item["ground_truth"]

            req_local = CompletionRequest(
                request_id=f"{pid}_local",
                run_id="offline_sweep_v1",
                prompt=item["prompt"],
                expected_format=expected_fmt,
                max_tokens=512,
                temperature=0.0,
            )
            local_resp = ollama_client.complete(req_local)
            local_grade = grade_response(category, local_resp.text, gt)

            req_cloud = CompletionRequest(
                request_id=f"{pid}_cloud",
                run_id="offline_sweep_v1",
                prompt=item["prompt"],
                expected_format=expected_fmt,
                max_tokens=args.cloud_max_tokens,
                temperature=0.0,
            )
            cloud_resp = call_cloud_with_retry(groq_client, limiter, req_cloud)
            cloud_grade = grade_response(category, cloud_resp.text, gt)

            record: Dict[str, Any] = {
                "prompt_id": pid,
                "category": category,
                "source": item.get("source"),
                "prompt": item["prompt"],
                "expected_format": expected_fmt,
                "local_model": local_resp.model,
                "local_text": local_resp.text,
                "local_ok": local_resp.ok,
                "local_error": local_resp.error_type.value,
                "local_latency_ms_gpu": round(local_resp.latency_ms, 2),
                "local_prompt_tokens": local_resp.prompt_tokens,
                "local_completion_tokens": local_resp.completion_tokens,
                "local_correct": local_grade.is_correct,
                "local_grade_notes": local_grade.notes,
                "cloud_model": cloud_resp.model,
                "cloud_text": cloud_resp.text,
                "cloud_ok": cloud_resp.ok,
                "cloud_error": cloud_resp.error_type.value,
                "cloud_latency_ms": round(cloud_resp.latency_ms, 2),
                "cloud_prompt_tokens": cloud_resp.prompt_tokens,
                "cloud_completion_tokens": cloud_resp.completion_tokens,
                "cloud_correct": cloud_grade.is_correct,
                "cloud_grade_notes": cloud_grade.notes,
            }

            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()

            if idx % 10 == 0 or idx == len(pending):
                print(
                    f"[{idx}/{len(pending)}] {pid} | "
                    f"local={int(local_grade.is_correct)} | cloud={int(cloud_grade.is_correct)}"
                )

            time.sleep(args.cloud_delay)

    print(f"Sweep complete. Traces saved to {output_path}")


if __name__ == "__main__":
    main()
