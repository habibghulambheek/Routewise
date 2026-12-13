from __future__ import annotations

import os
from uuid import uuid4

from dotenv import load_dotenv

from routewise.providers import (
    BaseLLMClient,
    OllamaClient,
    create_groq_client,
    create_openrouter_client,
)
from routewise.rate_limiter import SlidingWindowRateLimiter
from routewise.schemas import CompletionRequest, ProviderName, RouteType, TelemetryEvent
from routewise.storage import TelemetryStore

SAMPLE_PROMPTS = [
    ("easy_qa", "What is the capital of France? Reply in one word."),
    ("reasoning", "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How much does the ball cost?"),
    ("json_format", 'Return a JSON object with keys "language" and "year" for Python. Output JSON only.'),
    ("code", "Write a 3-line Python function to check if a string is a palindrome."),
    ("short_fact", "Name three planets in our solar system, separated by commas."),
]


def build_clients() -> list[BaseLLMClient]:
    clients: list[BaseLLMClient] = [
        OllamaClient(
            model=os.getenv("OLLAMA_MODEL", "qwen3:1.7b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    ]
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key and groq_key != "your_groq_key_here":
        clients.append(
            create_groq_client(
                api_key=groq_key,
                model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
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


def main() -> None:
    load_dotenv()
    db_path = os.getenv("SQLITE_DB_PATH", "artifacts/routewise.db")
    store = TelemetryStore(db_path=db_path)
    limiter = SlidingWindowRateLimiter()
    clients = build_clients()

    run_id = f"smoke_{uuid4().hex[:8]}"
    print(f"Starting run_id={run_id} across {[c.provider.value for c in clients]}\n")

    for tag, prompt in SAMPLE_PROMPTS:
        for client in clients:
            req = CompletionRequest(
                run_id=run_id,
                prompt=prompt,
                expected_format="json" if tag == "json_format" else "text",
                max_tokens=512,
            )
            resp = client.complete(req)
            limiter.record_response(resp)

            route_type = (
                RouteType.LOCAL_HIT
                if client.provider == ProviderName.OLLAMA
                else RouteType.DIRECT_CLOUD
            )
            if not resp.ok:
                route_type = RouteType.FAILED

            store.log_event(
                TelemetryEvent(
                    run_id=run_id,
                    request_id=req.request_id,
                    attempt_number=1,
                    provider=resp.provider,
                    model=resp.model,
                    route_type=route_type,
                    route_reason=f"smoke_test:{tag}",
                    latency_ms=resp.latency_ms,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    tokens_estimated=resp.tokens_estimated,
                    status_code=resp.status_code,
                    error_type=resp.error_type,
                    error_message=resp.error_message,
                )
            )

            preview = (resp.text or resp.error_message or "").replace("\n", " ")[:70]
            print(
                f"[{resp.provider.value:10s}] {tag:11s} | "
                f"ok={str(resp.ok):5s} | {resp.latency_ms:7.1f} ms | "
                f"tok={resp.prompt_tokens}/{resp.completion_tokens} | {preview}"
            )

    print("\n--- SQLite Run Summary ---")
    for row in store.get_run_summary(run_id):
        print(row)

    print("\n--- Rate Limiter Snapshots ---")
    for client in clients:
        print(limiter.get_snapshot(client.provider))


if __name__ == "__main__":
    main()