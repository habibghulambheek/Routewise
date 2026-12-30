from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv

from routewise.graders import grade_response
from routewise.providers import create_groq_client
from routewise.rate_limiter import SlidingWindowRateLimiter
from routewise.schemas import CompletionRequest, ErrorType
from scripts.run_offline_sweep import call_cloud_with_retry, load_completed_ids


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Backfill cloud_* fields for failed cloud rows while preserving local_* traces."
    )
    parser.add_argument("--traces", default="artifacts/benchmark_traces.jsonl")
    parser.add_argument("--prompts", default="artifacts/benchmark_prompts.jsonl")
    parser.add_argument("--output", default="artifacts/benchmark_traces_backfilled.jsonl")
    parser.add_argument("--cloud-delay", type=float, default=2.5, help="Seconds between cloud calls")
    parser.add_argument(
        "--cloud-max-tokens",
        type=int,
        default=2048,
        help="max_tokens for cloud requests (higher for reasoning models)",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for quick test runs")
    args = parser.parse_args()

    traces_path = Path(args.traces)
    prompts_path = Path(args.prompts)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not groq_key or groq_key == "your_groq_key_here":
        raise RuntimeError("GROQ_API_KEY is not set.")

    groq_client = create_groq_client(
        api_key=groq_key,
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    )
    limiter = SlidingWindowRateLimiter()

    with prompts_path.open("r", encoding="utf-8") as f:
        prompts_by_id: Dict[str, Dict[str, Any]] = {
            row["prompt_id"]: row for row in (json.loads(line) for line in f if line.strip())
        }

    with traces_path.open("r", encoding="utf-8") as f:
        traces = [json.loads(line) for line in f if line.strip()]

    completed = load_completed_ids(output_path)
    pending = [row for row in traces if row["prompt_id"] not in completed]
    if args.limit > 0:
        pending = pending[: args.limit]

    print(
        f"Loaded {len(traces)} traces | Already written: {len(completed)} | "
        f"Processing now: {len(pending)} | Model: {groq_client.model}"
    )

    with output_path.open("a", encoding="utf-8") as out_f:
        for idx, row in enumerate(pending, start=1):
            pid = row["prompt_id"]

            if row.get("cloud_ok") is True:
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()
                continue

            if pid not in prompts_by_id:
                raise KeyError(f"prompt_id {pid!r} not found in {prompts_path}")

            gt = prompts_by_id[pid]["ground_truth"]
            category = row["category"]
            expected_fmt = row.get("expected_format", "text")

            req_cloud = CompletionRequest(
                request_id=f"{pid}_cloud",
                run_id="offline_sweep_v1",
                prompt=row["prompt"],
                expected_format=expected_fmt,
                max_tokens=args.cloud_max_tokens,
                temperature=0.0,
            )
            cloud_resp = call_cloud_with_retry(groq_client, limiter, req_cloud)
            if cloud_resp.error_type == ErrorType.RATE_LIMIT and (
                (cloud_resp.rate_limit_reset_seconds or 0.0) > 60.0
                or "per day" in (cloud_resp.error_message or "").lower()
            ):
                msg = (cloud_resp.error_message or "")[:240]
                print(
                    f"[STOP] Daily rate limit hit on {pid} "
                    f"(reset_s={cloud_resp.rate_limit_reset_seconds}). "
                    f"Not writing failed row; resume later. Error: {msg}"
                )
                break
            cloud_grade = grade_response(category, cloud_resp.text, gt)

            updated = dict(row)
            updated.update(
                {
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
            )

            out_f.write(json.dumps(updated, ensure_ascii=False) + "\n")
            out_f.flush()

            if idx % 10 == 0 or idx == len(pending):
                print(
                    f"[{idx}/{len(pending)}] {pid} | "
                    f"local={int(updated.get('local_correct', False))} | "
                    f"cloud={int(cloud_grade.is_correct)} | ok={cloud_resp.ok}"
                )

            time.sleep(args.cloud_delay)

    print(f"Backfill complete. Traces saved to {output_path}")


if __name__ == "__main__":
    main()
