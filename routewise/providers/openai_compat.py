from __future__ import annotations

import time
from typing import Dict, Optional

import httpx

from routewise.providers.base import (
    BaseLLMClient,
    classify_http_error,
    estimate_tokens,
    parse_int_header,
    parse_reset_seconds,
)
from routewise.schemas import CompletionRequest, ErrorType, ProviderName, ProviderResponse


class OpenAICompatClient(BaseLLMClient):
    """Unified adapter for OpenAI-compatible cloud APIs (Groq, OpenRouter)."""

    def __init__(
        self,
        provider: ProviderName,
        model: str,
        api_key: str,
        base_url: str,
        timeout_seconds: float = 20.0,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.extra_headers = extra_headers or {}

    def complete(self, request: CompletionRequest) -> ProviderResponse:
        if not self.api_key:
            return ProviderResponse(
                provider=self.provider,
                model=self.model,
                latency_ms=0.0,
                error_type=ErrorType.AUTH,
                error_message=f"Missing API key for {self.provider.value}",
            )

        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }

        start = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
            latency_ms = (time.perf_counter() - start) * 1000.0

            rem_req = parse_int_header(
                resp.headers, "x-ratelimit-remaining-requests", "x-ratelimit-remaining"
            )
            rem_tok = parse_int_header(resp.headers, "x-ratelimit-remaining-tokens")
            reset_sec = parse_reset_seconds(
                resp.headers.get("retry-after")
                or resp.headers.get("x-ratelimit-reset-requests")
                or resp.headers.get("x-ratelimit-reset-tokens")
            )

            if resp.status_code != 200:
                return ProviderResponse(
                    provider=self.provider,
                    model=self.model,
                    latency_ms=latency_ms,
                    status_code=resp.status_code,
                    error_type=classify_http_error(resp.status_code),
                    error_message=resp.text[:300],
                    rate_limit_remaining_requests=rem_req,
                    rate_limit_remaining_tokens=rem_tok,
                    rate_limit_reset_seconds=reset_sec,
                )

            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
            estimated = False

            if prompt_tokens is None or completion_tokens is None:
                prompt_tokens = prompt_tokens or estimate_tokens(request.prompt)
                completion_tokens = completion_tokens or estimate_tokens(text)
                estimated = True

            return ProviderResponse(
                provider=self.provider,
                model=self.model,
                text=text,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                tokens_estimated=estimated,
                status_code=resp.status_code,
                rate_limit_remaining_requests=rem_req,
                rate_limit_remaining_tokens=rem_tok,
                rate_limit_reset_seconds=reset_sec,
            )

        except httpx.TimeoutException as exc:
            return ProviderResponse(
                provider=self.provider,
                model=self.model,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                error_type=ErrorType.TIMEOUT,
                error_message=str(exc),
            )
        except httpx.ConnectError as exc:
            return ProviderResponse(
                provider=self.provider,
                model=self.model,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                error_type=ErrorType.CONNECTION_ERROR,
                error_message=str(exc),
            )
        except Exception as exc:
            return ProviderResponse(
                provider=self.provider,
                model=self.model,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                error_type=ErrorType.UNKNOWN,
                error_message=str(exc),
            )


def create_groq_client(api_key: str, model: str = "openai/gpt-oss-120b") -> OpenAICompatClient:
    return OpenAICompatClient(
        provider=ProviderName.GROQ,
        model=model,
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )


def create_openrouter_client(
    api_key: str, model: str = "meta-llama/llama-3.3-70b-instruct:free"
) -> OpenAICompatClient:
    return OpenAICompatClient(
        provider=ProviderName.OPENROUTER,
        model=model,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        extra_headers={"X-Title": "RouteWise"},
    )