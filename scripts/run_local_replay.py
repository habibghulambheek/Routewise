from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

from routewise.engine import RouteWiseEngine
from routewise.graders import grade_response
from routewise.providers import (
    BaseLLMClient,
    OllamaClient,
    create_groq_client,
    create_openrouter_client,
)
from routewise.rate_limiter import (
    DEFAULT_PROVIDER_LIMITS,
    ProviderLimits,
    SlidingWindowRateLimiter,
)
from routewise.router import CalibratedHybridPolicy, HeuristicPolicy
from routewise.schemas import CompletionRequest, ProviderName
from routewise.storage import TelemetryStore

SEED = 42
TRACES_PATH = Path("artifacts/benchmark_traces.parquet")
PROMPTS_PATH = Path("artifacts/benchmark_prompts.jsonl")


def load_held_out_test_set() -> List[Dict[str, Any]]:
    """Reproduce the exact 80-row held-out test split from train_router.py."""
    df = pd.read_parquet(TRACES_PATH).reset_index(drop=True)
    df["local_correct"] = df["local_correct"].astype(int)
    df["strat_key"] = df["category"].astype(str) + "_" + df["local_correct"].astype(str)

    _, test_df = train_test_split(
        df, test_size=0.20, random_state=SEED, stratify=df["strat_key"]
    )

    with PROMPTS_PATH.open("r", encoding="utf-8") as f:
        gt_by_id = {
            row["prompt_id"]: row["ground_truth"]
            for row in (json.loads(line) for line in f if line.strip())
        }

    records: List[Dict[str, Any]] = []
    for row in test_df.to_dict(orient="records"):
        pid = row["prompt_id"]
        records.append(
            {
                "prompt_id": pid,
                "category": row["category"],
                "prompt": row["prompt"],
                "expected_format": row["expected_format"],
                "ground_truth": gt_by_id[pid],
                "offline_local_correct": int(row["local_correct"]),
                "offline_cloud_correct": int(row["cloud_correct"]),
            }
        )
    return records


def build_cloud_clients() -> List[BaseLLMClient]:
    clients: List[BaseLLMClient] = []
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key and groq_key != "your_groq_key_here":
        clients.append(
            create_groq_client(
                api_key=groq_key,
                model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            )
        )
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if openrouter_key and openrouter_key != "your_openrouter_key_here":
        clients.append(
            create_openrouter_client(
                api_key=openrouter_key,
                model=os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"),
            )
        )
    return clients


def percentiles(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "p50_ms": round(float(np.percentile(arr, 50)), 1),
        "p95_ms": round(float(np.percentile(arr, 95)), 1),
        "mean_ms": round(float(arr.mean()), 1),
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Local Windows 11 hardware replay benchmark.")
    parser.add_argument("--run-id", default="local_replay_v1")
    parser.add_argument("--policy", choices=["calibrated_hybrid", "heuristic"], default="calibrated_hybrid")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for quick sanity runs")
    parser.add_argument("--cloud-delay", type=float, default=2.0, help="Delay after cloud calls (s)")
    parser.add_argument("--rpm-cap", type=int, default=0, help="Override cloud RPM cap for stress drills")
    parser.add_argument("--output", default="artifacts/local_replay_summary.json")
    args = parser.parse_args()

    local_client = OllamaClient(
        model=os.getenv("OLLAMA_MODEL", "qwen3:1.7b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        timeout_seconds=90.0,
    )
    cloud_clients = build_cloud_clients()
    if not cloud_clients:
        raise RuntimeError("No cloud API keys configured in .env")

    limits = dict(DEFAULT_PROVIDER_LIMITS)
    if args.rpm_cap > 0:
        for c in cloud_clients:
            limits[c.provider] = ProviderLimits(rpm=args.rpm_cap, tpm=2000)

    rate_limiter = SlidingWindowRateLimiter(limits=limits)
    store = TelemetryStore(os.getenv("SQLITE_DB_PATH", "artifacts/routewise.db"))
    policy = (
        CalibratedHybridPolicy(os.getenv("ROUTER_ARTIFACT_PATH", "artifacts/router_v1.joblib"))
        if args.policy == "calibrated_hybrid"
        else HeuristicPolicy()
    )
    engine = RouteWiseEngine(
        local_client=local_client,
        cloud_clients=cloud_clients,
        policy=policy,
        rate_limiter=rate_limiter,
        store=store,
    )

    # --- Step 1: Warm up Ollama (unlogged) ---
    print("Warming up Ollama locally...")
    warm = local_client.complete(CompletionRequest(prompt="Reply with OK only.", max_tokens=16))
    if not warm.ok:
        raise RuntimeError(f"Ollama warm-up failed: {warm.error_type.value} - {warm.error_message}")
    print(f"Ollama warm ({warm.latency_ms:.1f} ms). Starting replay run_id={args.run_id}\n")

    test_rows = load_held_out_test_set()
    if args.limit > 0:
        test_rows = test_rows[: args.limit]

    route_counts: Counter[str] = Counter()
    latencies_by_route: Dict[str, List[float]] = defaultdict(list)
    all_latencies: List[float] = []
    correct_flags: List[int] = []
    cloud_calls = 0

    for idx, item in enumerate(test_rows, start=1):
        req = CompletionRequest(
            request_id=f"{args.run_id}_{item['prompt_id']}",
            run_id=args.run_id,
            prompt=item["prompt"],
            expected_format=item["expected_format"],
            max_tokens=512,
            temperature=0.0,
        )
        res = engine.execute(req)
        grade = grade_response(item["category"], res.response.text, item["ground_truth"])

        store.log_grade(
            request_id=req.request_id,
            run_id=args.run_id,
            dataset_name=item["category"],
            is_correct=grade.is_correct,
            grader_type=grade.grader_type,
            notes=grade.notes,
        )

        route = res.decision.route_type.value
        route_counts[route] += 1
        latencies_by_route[route].append(res.total_latency_ms)
        all_latencies.append(res.total_latency_ms)
        correct_flags.append(int(grade.is_correct))

        hit_cloud = any(att.provider != ProviderName.OLLAMA for att in res.attempts)
        if hit_cloud:
            cloud_calls += 1

        if idx % 10 == 0 or idx == len(test_rows):
            print(
                f"[{idx:2d}/{len(test_rows)}] {item['prompt_id']:19s} | "
                f"route={route:16s} | ok={int(grade.is_correct)} | "
                f"{res.total_latency_ms:7.1f} ms"
            )

        if hit_cloud and args.cloud_delay > 0:
            time.sleep(args.cloud_delay)

    n = len(test_rows)
    summary = {
        "run_id": args.run_id,
        "policy": args.policy,
        "n_prompts": n,
        "live_accuracy": round(float(np.mean(correct_flags)), 4),
        "offline_always_local_acc": round(
            float(np.mean([r["offline_local_correct"] for r in test_rows])), 4
        ),
        "offline_always_cloud_acc": round(
            float(np.mean([r["offline_cloud_correct"] for r in test_rows])), 4
        ),
        "cloud_calls": cloud_calls,
        "cloud_calls_saved_pct": round((1.0 - (cloud_calls / n)) * 100.0, 2),
        "route_counts": dict(route_counts),
        "overall_latency": percentiles(all_latencies),
        "latency_by_route": {
            route: percentiles(vals) for route, vals in sorted(latencies_by_route.items())
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Local Replay Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved summary to {out_path}")


if __name__ == "__main__":
    main()
