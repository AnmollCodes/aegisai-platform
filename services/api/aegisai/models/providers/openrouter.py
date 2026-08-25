"""
AegisAI — OpenRouter LLM Provider

Implements the LLMProvider interface for OpenRouter (OpenAI-compatible).
Handles request formulation, error mapping, and response parsing.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from aegisai.logging import get_logger
from aegisai.models.errors import (
    MalformedResponseError,
    ModelUnavailableError,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from aegisai.models.pricing import CostCalculator
from aegisai.models.providers.base import LLMProvider
from aegisai.models.types import (
    FinishReason,
    LLMRequest,
    LLMResponse,
    UsageMetadata,
)

logger = get_logger(__name__)


class OpenRouterProvider(LLMProvider):
    """OpenRouter provider implementation."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        client: httpx.AsyncClient | None = None,
        default_timeout: float = 60.0,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._client = client
        self._owns_client = client is None
        self._default_timeout = default_timeout

    @property
    def provider_name(self) -> str:
        return "openrouter"

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                headers={
                    "HTTP-Referer": "https://aegisai.local",
                    "X-Title": "AegisAI Platform",
                },
                timeout=httpx.Timeout(self._default_timeout, connect=10.0),
            )
        return self._client

    async def close(self) -> None:
        """Release underlying HTTP client connections."""
        if self._owns_client and self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    def _build_payload(self, request: LLMRequest, model_id: str) -> dict[str, Any]:
        """Construct the OpenAI-compatible chat completions payload."""
        messages = [m.to_provider_dict() for m in request.messages]
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": request.temperature,
            "top_p": request.top_p,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.stop is not None:
            payload["stop"] = request.stop
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.tools is not None:
            payload["tools"] = request.tools
        if request.response_format is not None:
            payload["response_format"] = request.response_format
        return payload

    async def complete(self, request: LLMRequest, model_id: str) -> LLMResponse:
        """Execute a completion against OpenRouter."""
        if (
            not self._api_key
            or not self._api_key.strip()
            or self._api_key in ("test-key-not-real", "your_openrouter_api_key_here")
        ):
            raise ProviderAuthError(
                "OPENROUTER_API_KEY is not configured or is a placeholder.",
                provider=self.provider_name,
                model=model_id,
            )

        url = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = self._build_payload(request, model_id)

        start_time = time.perf_counter()
        client = await self._get_client()

        try:
            timeout = httpx.Timeout(request.timeout_seconds, connect=10.0)
            response = await client.post(url, json=payload, headers=headers, timeout=timeout)
        except httpx.TimeoutException as exc:
            msg = (
                f"Request to OpenRouter for model '{model_id}' "
                f"timed out after {request.timeout_seconds}s."
            )
            raise ProviderTimeoutError(
                msg,
                provider=self.provider_name,
                model=model_id,
                cause=exc,
            ) from exc
        except httpx.NetworkError as exc:
            raise ProviderUnavailableError(
                f"Network error connecting to OpenRouter: {exc}",
                provider=self.provider_name,
                model=model_id,
                cause=exc,
            ) from exc

        latency_ms = int((time.perf_counter() - start_time) * 1000)

        # ─── Error Handling ───────────────────────────────────────────────────
        if response.status_code != 200:
            self._handle_error_response(response, model_id)

        # ─── Parse Successful Response ───────────────────────────────────────
        try:
            data = response.json()
        except Exception as exc:
            raise MalformedResponseError(
                "Failed to parse JSON response from OpenRouter.",
                provider=self.provider_name,
                model=model_id,
                cause=exc,
            ) from exc

        try:
            choices = data.get("choices")
            if not choices or not isinstance(choices, list):
                raise MalformedResponseError(
                    "OpenRouter response missing 'choices' array.",
                    provider=self.provider_name,
                    model=model_id,
                    details={"raw": data},
                )

            first_choice = choices[0]
            message = first_choice.get("message", {})
            content = message.get("content") or ""
            raw_finish = first_choice.get("finish_reason", "stop")

            # Map finish reason
            finish_reason = FinishReason.STOP
            if raw_finish == "length":
                finish_reason = FinishReason.LENGTH
            elif raw_finish in ("tool_calls", "function_call"):
                finish_reason = FinishReason.TOOL_CALLS
            elif raw_finish == "content_filter":
                finish_reason = FinishReason.CONTENT_FILTER

            actual_model = data.get("model", model_id)
            usage = UsageMetadata.from_provider(data.get("usage"))
            cost = CostCalculator.calculate(actual_model, usage)

            tool_calls = message.get("tool_calls")

            return LLMResponse(
                content=content,
                model=model_id,
                actual_model=actual_model,
                provider=self.provider_name,
                finish_reason=finish_reason,
                tool_calls=tool_calls,
                usage=usage,
                cost=cost,
                latency_ms=latency_ms,
                raw_response=data,
            )
        except Exception as exc:
            if isinstance(exc, ProviderError):
                raise
            raise MalformedResponseError(
                f"Unexpected structure in OpenRouter response: {exc}",
                provider=self.provider_name,
                model=model_id,
                cause=exc,
            ) from exc

    def _handle_error_response(self, response: httpx.Response, model_id: str) -> None:
        """Parse non-200 HTTP response into typed ProviderError."""
        status = response.status_code
        err_msg = ""
        err_details: dict[str, Any] = {}

        try:
            err_json = response.json()
            if isinstance(err_json, dict):
                error_obj = err_json.get("error", {})
                if isinstance(error_obj, dict):
                    err_msg = error_obj.get("message", "")
                    err_details = error_obj
                elif isinstance(error_obj, str):
                    err_msg = error_obj
        except Exception:
            err_msg = response.text[:200]

        if status in (401, 403):
            raise ProviderAuthError(
                f"OpenRouter authentication failed (HTTP {status}): {err_msg or 'Invalid API Key'}",
                provider=self.provider_name,
                model=model_id,
                details=err_details,
            )

        if status == 429:
            retry_after = None
            if "retry-after" in response.headers:
                import contextlib

                with contextlib.suppress(ValueError):
                    retry_after = float(response.headers["retry-after"])
            raise ProviderRateLimitError(
                f"OpenRouter rate limit exceeded (HTTP 429): {err_msg or 'Rate limit'}",
                provider=self.provider_name,
                model=model_id,
                retry_after_seconds=retry_after,
                details=err_details,
            )

        if status == 404:
            raise ModelUnavailableError(
                f"OpenRouter model '{model_id}' was not found or is unavailable: {err_msg}",
                provider=self.provider_name,
                model=model_id,
                details=err_details,
            )

        if status in (500, 502, 503, 504):
            raise ProviderUnavailableError(
                f"OpenRouter service error (HTTP {status}): {err_msg or 'Service Unavailable'}",
                provider=self.provider_name,
                model=model_id,
                details=err_details,
            )

        raise ProviderError(
            f"OpenRouter request failed (HTTP {status}): {err_msg}",
            provider=self.provider_name,
            model=model_id,
            status_code=status,
            retryable=False,
            details=err_details,
        )
