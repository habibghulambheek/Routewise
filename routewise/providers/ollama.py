from __future__ import annotations

import time
from typing import Optional

import httpx

from routewise.providers.base import BaseLLMClient, classify_http_error, estimate_tokens
from routewise.schemas import CompletionRequest, ErrorType, ProviderName, ProviderResponse


class OllamaClient(BaseLLMClient):
    provider = ProviderName.OLLAMA

    def __init__(
        self,
        model: str = "qwen3:1.7b",
        base_url: str = "http://localhost:11434",
        timeout_seconds: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def complete(self, request: CompletionRequest) -> ProviderResponse:
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": "15m",
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        }

        start = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(f"{self.base_url}/api/chat", json=payload)
            latency_ms = (time.perf_counter() - start) * 1000.0

            if resp.status_code != 200:
                return ProviderResponse(
                    provider=self.provider,
                    model=self.model,
                    latency_ms=latency_ms,
                    status_code=resp.status_code,
                    error_type=classify_http_error(resp.status_code),
                    error_message=resp.text[:300],
                )

            data = resp.json()
            text: Optional[str] = data.get("message", {}).get("content")
            prompt_tokens = data.get("prompt_eval_count")
            completion_tokens = data.get("eval_count")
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
                error_message=f"Could not connect to Ollama at {self.base_url}: {exc}",
            )
        except Exception as exc:
            return ProviderResponse(
                provider=self.provider,
                model=self.model,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                error_type=ErrorType.UNKNOWN,
                error_message=str(exc),
            )