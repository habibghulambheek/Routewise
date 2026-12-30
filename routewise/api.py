from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from routewise.engine import ExecutionResult, RouteWiseEngine
from routewise.providers import (
    BaseLLMClient,
    OllamaClient,
    create_groq_client,
    create_openrouter_client,
)
from routewise.rate_limiter import SlidingWindowRateLimiter
from routewise.router import CalibratedHybridPolicy, HeuristicPolicy, RouterPolicy
from routewise.schemas import CompletionRequest, ProviderName
from routewise.storage import TelemetryStore


class AppState:
    local_client: BaseLLMClient
    cloud_clients: List[BaseLLMClient]
    rate_limiter: SlidingWindowRateLimiter
    store: TelemetryStore
    policies: Dict[str, RouterPolicy]


state = AppState()


def _build_cloud_clients() -> List[BaseLLMClient]:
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


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_dotenv()
    state.local_client = OllamaClient(
        model=os.getenv("OLLAMA_MODEL", "qwen3:1.7b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        timeout_seconds=60.0,
    )
    state.cloud_clients = _build_cloud_clients()
    state.rate_limiter = SlidingWindowRateLimiter()
    state.store = TelemetryStore(
        db_path=os.getenv("SQLITE_DB_PATH", "artifacts/routewise.db")
    )

    artifact_path = os.getenv("ROUTER_ARTIFACT_PATH", "artifacts/router_v1.joblib")
    state.policies = {
        "calibrated_hybrid": CalibratedHybridPolicy(artifact_path=artifact_path),
        "heuristic": HeuristicPolicy(),
    }
    yield


app = FastAPI(
    title="RouteWise",
    description="Cost- and rate-limit-aware two-stage LLM router",
    version="0.1.0",
    lifespan=lifespan,
)


class CompleteAPIRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    system_prompt: Optional[str] = None
    expected_format: Literal["text", "json", "code"] = "text"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=8192)
    policy: Literal["calibrated_hybrid", "heuristic"] = "calibrated_hybrid"
    run_id: Optional[str] = None


class CompleteAPIResponse(BaseModel):
    request_id: str
    text: Optional[str]
    provider: str
    model: str
    route_type: str
    route_reason: str
    is_fallback: bool
    stage1_confidence: Optional[float]
    stage2_confidence: Optional[float]
    attempts: int
    total_latency_ms: float


@app.get("/v1/health")
def health() -> Dict[str, Any]:
    hybrid = state.policies.get("calibrated_hybrid")
    providers = [state.local_client.provider] + [c.provider for c in state.cloud_clients]
    return {
        "status": "ok",
        "router_version": getattr(hybrid, "version", "unknown"),
        "policies": list(state.policies.keys()),
        "providers": [p.value for p in providers],
        "quotas": {
            p.value: state.rate_limiter.get_snapshot(p)
            for p in providers
            if p != ProviderName.OLLAMA
        },
    }


@app.post("/v1/complete", response_model=CompleteAPIResponse)
def complete(body: CompleteAPIRequest) -> CompleteAPIResponse:
    policy = state.policies.get(body.policy)
    if policy is None:
        raise HTTPException(status_code=400, detail=f"Unknown policy: {body.policy}")

    engine = RouteWiseEngine(
        local_client=state.local_client,
        cloud_clients=state.cloud_clients,
        policy=policy,
        rate_limiter=state.rate_limiter,
        store=state.store,
    )
    req = CompletionRequest(
        run_id=body.run_id,
        prompt=body.prompt,
        system_prompt=body.system_prompt,
        expected_format=body.expected_format,
        temperature=body.temperature,
        max_tokens=body.max_tokens,
    )
    result: ExecutionResult = engine.execute(req)
    return CompleteAPIResponse(
        request_id=result.request_id,
        text=result.response.text,
        provider=result.response.provider.value,
        model=result.response.model,
        route_type=result.decision.route_type.value,
        route_reason=result.decision.reason,
        is_fallback=result.decision.is_fallback,
        stage1_confidence=result.decision.stage1_confidence,
        stage2_confidence=result.decision.stage2_confidence,
        attempts=len(result.attempts),
        total_latency_ms=round(result.total_latency_ms, 2),
    )
