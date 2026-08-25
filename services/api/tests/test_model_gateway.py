"""Unit tests for Model Gateway execution, retries, and fallback behavior."""

from __future__ import annotations

import pytest

from aegisai.logging import request_id_ctx
from aegisai.models.errors import (
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderUnavailableError,
)
from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.test_provider import TestProvider
from aegisai.models.types import ChatMessage, LLMRequest


@pytest.fixture()
def test_gateway() -> tuple[ModelGateway, TestProvider]:
    provider = TestProvider(default_response="Default response from AegisAI")
    gateway = ModelGateway(
        provider=provider,
        max_retries=2,
        initial_backoff_seconds=0.01,  # Fast backoff for tests
    )
    return gateway, provider


class TestModelGatewayBasics:
    """Test standard gateway request flow."""

    @pytest.mark.asyncio
    async def test_successful_completion(
        self, test_gateway: tuple[ModelGateway, TestProvider]
    ) -> None:
        gateway, provider = test_gateway
        req = LLMRequest(messages=[ChatMessage.user("What is AegisAI?")])

        response = await gateway.complete(req)

        assert response.content == "Default response from AegisAI"
        assert response.model == "meta-llama/llama-3.1-8b-instruct:free"
        assert response.provider == "test"
        assert response.fallback_used is False
        assert len(provider.call_history) == 1

    @pytest.mark.asyncio
    async def test_explicit_model_selection(
        self, test_gateway: tuple[ModelGateway, TestProvider]
    ) -> None:
        gateway, provider = test_gateway
        req = LLMRequest(
            messages=[ChatMessage.user("Hello")],
            model="openai/gpt-4o-mini",
        )

        response = await gateway.complete(req)
        assert response.model == "openai/gpt-4o-mini"
        assert provider.call_history[0][1] == "openai/gpt-4o-mini"

    @pytest.mark.asyncio
    async def test_request_id_injected_from_context(
        self, test_gateway: tuple[ModelGateway, TestProvider]
    ) -> None:
        gateway, _ = test_gateway
        token = request_id_ctx.set("trace-req-999")
        try:
            req = LLMRequest(messages=[ChatMessage.user("Hello")])
            response = await gateway.complete(req)
            assert response.request_id == "trace-req-999"
        finally:
            request_id_ctx.reset(token)


class TestModelGatewayRetries:
    """Test retry behavior on transient errors."""

    @pytest.mark.asyncio
    async def test_retries_transient_error_and_succeeds(
        self, test_gateway: tuple[ModelGateway, TestProvider]
    ) -> None:
        gateway, provider = test_gateway
        # Queue 1 transient failure, then a success
        provider.enqueue(ProviderRateLimitError("Rate limit hit", retryable=True))
        provider.enqueue("Success after retry!")

        req = LLMRequest(messages=[ChatMessage.user("Retry test")])
        response = await gateway.complete(req)

        assert response.content == "Success after retry!"
        assert response.fallback_used is False
        assert len(provider.call_history) == 2

    @pytest.mark.asyncio
    async def test_non_retryable_error_fails_immediately(
        self, test_gateway: tuple[ModelGateway, TestProvider]
    ) -> None:
        gateway, provider = test_gateway
        provider.enqueue(ProviderAuthError("Bad key", retryable=False))

        req = LLMRequest(messages=[ChatMessage.user("Auth test")])
        with pytest.raises(ProviderAuthError):
            await gateway.complete(req)

        # Non-retryable error should only be called once
        assert len(provider.call_history) == 1


class TestModelGatewayFallback:
    """Test fallback model routing."""

    @pytest.mark.asyncio
    async def test_fallback_triggered_when_primary_exhausted(
        self, test_gateway: tuple[ModelGateway, TestProvider]
    ) -> None:
        gateway, provider = test_gateway
        # Primary fails 3 times (1 initial + 2 retries) with 503
        provider.enqueue(ProviderUnavailableError("Server down", retryable=True))
        provider.enqueue(ProviderUnavailableError("Server down", retryable=True))
        provider.enqueue(ProviderUnavailableError("Server down", retryable=True))
        # Fallback model succeeds
        provider.enqueue("Fallback model response")

        req = LLMRequest(
            messages=[ChatMessage.user("Help")],
            model="meta-llama/llama-3.1-8b-instruct:free",
            allow_fallback=True,
        )

        response = await gateway.complete(req)

        assert response.content == "Fallback model response"
        assert response.fallback_used is True
        # 3 calls on primary + 1 call on fallback
        assert len(provider.call_history) == 4
        # Last call was to fallback model
        assert provider.call_history[-1][1] == "mistralai/mistral-7b-instruct:free"

    @pytest.mark.asyncio
    async def test_fallback_skipped_when_disabled(
        self, test_gateway: tuple[ModelGateway, TestProvider]
    ) -> None:
        gateway, provider = test_gateway
        provider.enqueue(ProviderUnavailableError("Server down", retryable=True))
        provider.enqueue(ProviderUnavailableError("Server down", retryable=True))
        provider.enqueue(ProviderUnavailableError("Server down", retryable=True))

        req = LLMRequest(
            messages=[ChatMessage.user("Help")],
            allow_fallback=False,
        )

        with pytest.raises(ProviderUnavailableError):
            await gateway.complete(req)

        # Retries happened on primary, but no fallback was attempted
        assert len(provider.call_history) == 3


class TestModelGatewayLifecycleAndValidation:
    """Test lifecycle teardown and request validation."""

    @pytest.mark.asyncio
    async def test_gateway_close_cascades_to_provider(self) -> None:
        """Calling gateway.close() calls provider.close() if present."""
        provider = TestProvider()
        gateway = ModelGateway(provider=provider)

        # Attach a mock close method to test provider
        closed = False

        def close_fn() -> None:
            nonlocal closed
            closed = True

        provider.close = close_fn  # type: ignore[attr-defined]

        await gateway.close()
        assert closed is True

    @pytest.mark.asyncio
    async def test_unsupported_capability_raises_before_provider(self) -> None:
        """Requesting unsupported tools raises UnsupportedCapabilityError before provider."""
        from aegisai.models.errors import UnsupportedCapabilityError

        provider = TestProvider()
        gateway = ModelGateway(provider=provider)

        # mistralai/mistral-7b-instruct:free does not support tools
        req = LLMRequest(
            messages=[ChatMessage.user("Run tool")],
            model="mistralai/mistral-7b-instruct:free",
            tools=[{"type": "function", "function": {"name": "test"}}],
        )

        with pytest.raises(UnsupportedCapabilityError) as exc_info:
            await gateway.complete(req)

        assert "does not support tool calling" in str(exc_info.value)
        # Provider was never called
        assert len(provider.call_history) == 0
        await gateway.close()
