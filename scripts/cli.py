from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv

from routewise.engine import RouteWiseEngine
from routewise.providers import (
    BaseLLMClient,
    OllamaClient,
    create_groq_client,
    create_openrouter_client,
)
from routewise.rate_limiter import SlidingWindowRateLimiter
from routewise.router import CalibratedHybridPolicy, HeuristicPolicy
from routewise.schemas import CompletionRequest
from routewise.storage import TelemetryStore


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="RouteWise CLI")
    parser.add_argument("prompt", help="Prompt text to route and execute")
    parser.add_argument("--format", dest="expected_format", choices=["text", "json", "code"], default="text")
    parser.add_argument("--policy", choices=["calibrated_hybrid", "heuristic"], default="calibrated_hybrid")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--run-id", default="cli_manual")
    args = parser.parse_args()

    local_client = OllamaClient(
        model=os.getenv("OLLAMA_MODEL", "qwen3:1.7b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )
    cloud_clients: list[BaseLLMClient] = []
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key and groq_key != "your_groq_key_here":
        cloud_clients.append(
            create_groq_client(
                api_key=groq_key,
                model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            )
        )
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if openrouter_key and openrouter_key != "your_openrouter_key_here":
        cloud_clients.append(
            create_openrouter_client(
                api_key=openrouter_key,
                model=os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"),
            )
        )

    policy = (
        CalibratedHybridPolicy(os.getenv("ROUTER_ARTIFACT_PATH", "artifacts/router_v1.joblib"))
        if args.policy == "calibrated_hybrid"
        else HeuristicPolicy()
    )
    store = TelemetryStore(os.getenv("SQLITE_DB_PATH", "artifacts/routewise.db"))
    engine = RouteWiseEngine(
        local_client=local_client,
        cloud_clients=cloud_clients,
        policy=policy,
        rate_limiter=SlidingWindowRateLimiter(),
        store=store,
    )

    req = CompletionRequest(
        run_id=args.run_id,
        prompt=args.prompt,
        expected_format=args.expected_format,
        max_tokens=args.max_tokens,
    )
    res = engine.execute(req)

    print(f"Route     : {res.decision.route_type.value} ({res.response.provider.value}/{res.response.model})")
    print(f"Reason    : {res.decision.reason}")
    print(f"Attempts  : {len(res.attempts)} | Latency: {res.total_latency_ms:.1f} ms")
    print("-" * 60)
    print(res.response.text or f"[ERROR] {res.response.error_message}")


if __name__ == "__main__":
    main()
