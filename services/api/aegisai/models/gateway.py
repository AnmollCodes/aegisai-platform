"""
AegisAI — Central Model Gateway

The single integration boundary between the platform (RAG, Agents, Guardrails, Evals)
and underlying model providers.

Key Responsibilities:
1. Provider isolation: Downstream code only calls model_gateway.complete(request).
2. Model validation: Verifies requested capabilities against ModelRegistry before dispatching.
3. Bounded retries: Retries transient failures (429, 503, timeouts) with backoff.
4. Fallback execution: Switches to configured fallback model if primary model fails.
5. Observability: Emits structured logs with request_id, latency, tokens, and cost.
6. Cost accounting: Annotates every response with deterministic cost calculation.
"""

from __future__ import annotations

import asyncio

from aegisai.config import Settings, get_settings
from aegisai.logging import get_logger, request_id_ctx, trace_id_ctx
from aegisai.models.errors import ProviderError
from aegisai.models.providers.base import LLMProvider
from aegisai.models.providers.openrouter import OpenRouterProvider
from aegisai.models.registry import ModelRegistry
from aegisai.models.types import LLMRequest, LLMResponse

logger = get_logger(__name__)


class ModelGateway:
    """Central gateway for all LLM interactions in AegisAI."""

    def __init__(
        self,
        provider: LLMProvider | None = None,
        registry: ModelRegistry | None = None,
        settings: Settings | None = None,
        max_retries: int | None = None,
        initial_backoff_seconds: float = 0.5,
    ) -> None:
        self._settings = settings or get_settings()
        self._registry = registry or ModelRegistry()
        self._max_retries = (
            max_retries
            if max_retries is not None
            else getattr(self._settings, "openrouter_max_retries", 2)
        )
        self._initial_backoff = initial_backoff_seconds

        if provider is not None:
            self._provider = provider
        else:
            api_key = self._settings.openrouter_api_key.get_secret_value()
            base_url = str(self._settings.openrouter_base_url)
            timeout = getattr(self._settings, "openrouter_timeout_seconds", 60.0)
            self._provider = OpenRouterProvider(
                api_key=api_key,
                base_url=base_url,
                default_timeout=timeout,
            )

    @property
    def provider(self) -> LLMProvider:
        return self._provider

    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    async def close(self) -> None:
        """Release underlying provider resources."""
        if hasattr(self._provider, "close"):
            close_fn = self._provider.close
            if asyncio.iscoroutinefunction(close_fn):
                await close_fn()
            else:
                close_fn()

    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Execute a complete LLM request with validation, retries, and fallback.

        Args:
            request: Standardized LLMRequest.

        Returns:
            Standardized LLMResponse.

        Raises:
            ProviderError or AegisAIError if all attempts and fallbacks fail.
        """
        request_id = request_id_ctx.get("") or request.metadata.get("request_id", "")
        trace_id = trace_id_ctx.get("") or request.metadata.get("trace_id", "")

        target_model = request.model or self._settings.primary_model
        fallback_model = self._settings.fallback_model

        # ── 1. Validate requested capabilities ──────────────────────────────
        self._registry.validate_request(request, target_model)

        logger.info(
            "model_call_started",
            model=target_model,
            provider=self._provider.provider_name,
            request_id=request_id,
            messages_count=len(request.messages),
        )

        primary_error: Exception | None = None

        # ── 2. Attempt Primary Model with bounded retries ────────────────────
        try:
            response = await self._execute_with_retry(request, target_model)
            response.request_id = request_id
            response.trace_id = trace_id
            self._log_success(response, fallback=False)
            return response
        except ProviderError as exc:
            primary_error = exc
            if (
                not exc.retryable
                or not request.allow_fallback
                or not fallback_model
                or target_model == fallback_model
            ):
                logger.error(
                    "model_call_failed_non_fallbackable",
                    model=target_model,
                    error=str(exc),
                    error_code=exc.code,
                    retryable=exc.retryable,
                    request_id=request_id,
                )
                raise

        # ── 3. Attempt Fallback Model ───────────────────────────────────────
        logger.warning(
            "model_fallback_triggered",
            primary_model=target_model,
            fallback_model=fallback_model,
            reason=str(primary_error),
            request_id=request_id,
        )

        try:
            self._registry.validate_request(request, fallback_model)
            response = await self._execute_with_retry(request, fallback_model)
            response.request_id = request_id
            response.trace_id = trace_id
            response.fallback_used = True
            self._log_success(response, fallback=True)
            return response
        except Exception as fallback_exc:
            logger.error(
                "model_fallback_failed",
                primary_model=target_model,
                fallback_model=fallback_model,
                primary_error=str(primary_error),
                fallback_error=str(fallback_exc),
                request_id=request_id,
            )
            # Re-raise the primary error to maintain true root cause
            if primary_error:
                raise primary_error from fallback_exc
            raise fallback_exc

    async def _execute_with_retry(self, request: LLMRequest, model_id: str) -> LLMResponse:
        """Execute request with bounded exponential backoff on retryable errors."""
        last_error: ProviderError | None = None
        backoff = self._initial_backoff

        for attempt in range(1 + self._max_retries):
            try:
                return await self._provider.complete(request, model_id)
            except ProviderError as exc:
                last_error = exc
                if not exc.retryable or attempt >= self._max_retries:
                    raise exc

                logger.warning(
                    "model_call_retrying",
                    model=model_id,
                    attempt=attempt + 1,
                    max_retries=self._max_retries,
                    backoff_seconds=backoff,
                    error=str(exc),
                )
                await asyncio.sleep(backoff)
                backoff *= 2.0  # Exponential backoff

        if last_error is not None:
            raise last_error
        msg = "Unknown error during model execution."
        raise ProviderError(msg, provider=self._provider.provider_name, model=model_id)

    def _log_success(self, response: LLMResponse, fallback: bool) -> None:
        """Log successful model invocation with observability metrics."""
        logger.info(
            "model_call_completed",
            model=response.model,
            actual_model=response.actual_model,
            provider=response.provider,
            latency_ms=response.latency_ms,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            total_tokens=response.usage.total_tokens,
            total_cost_usd=response.cost.total_cost_usd,
            pricing_available=response.cost.pricing_available,
            fallback_used=fallback,
            request_id=response.request_id,
        )
