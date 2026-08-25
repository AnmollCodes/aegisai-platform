from __future__ import annotations

import json

import httpx
import pytest

from aegisai.models.errors import (
    MalformedResponseError,
    ModelUnavailableError,
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from aegisai.models.providers.openrouter import OpenRouterProvider
from aegisai.models.types import ChatMessage, LLMRequest


class MockTransport(httpx.AsyncBaseTransport):
    """Custom mock transport for simulating OpenRouter HTTP responses."""

    def __init__(
        self,
        status_code: int = 200,
        json_body: dict | None = None,
        raw_content: bytes | None = None,
        headers: dict | None = None,
        exception: Exception | None = None,
    ) -> None:
        self.status_code = status_code
        self.json_body = json_body
        self.raw_content = raw_content
        self.headers = headers or {}
        self.exception = exception

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if self.exception is not None:
            raise self.exception
        if self.raw_content is not None:
            content = self.raw_content
        else:
            content = json.dumps(self.json_body or {}).encode("utf-8")
        return httpx.Response(
            status_code=self.status_code,
            headers=self.headers,
            content=content,
            request=request,
        )


class TestOpenRouterProviderUnit:
    """Unit tests with mocked OpenRouter HTTP responses."""

    @pytest.mark.asyncio
    async def test_successful_response_parsing(self) -> None:
        mock_body = {
            "id": "gen-12345",
            "model": "nvidia/nemotron-3.5-lightning:free",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "Hello from OpenRouter!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        }
        client = httpx.AsyncClient(transport=MockTransport(200, json_body=mock_body))
        provider = OpenRouterProvider(api_key="real-looking-key-123", client=client)

        req = LLMRequest(messages=[ChatMessage.user("Hi")])
        response = await provider.complete(req, "nvidia/nemotron-3.5-lightning:free")

        assert response.content == "Hello from OpenRouter!"
        assert response.model == "nvidia/nemotron-3.5-lightning:free"
        assert response.actual_model == "nvidia/nemotron-3.5-lightning:free"
        assert response.usage.prompt_tokens == 12
        assert response.usage.completion_tokens == 8
        assert response.usage.total_tokens == 20
        assert response.cost.pricing_available is True
        assert response.cost.total_cost_usd == 0.0  # Free model
        assert response.latency_ms >= 0

        await provider.close()

    @pytest.mark.asyncio
    async def test_missing_or_placeholder_key_raises_auth_error(self) -> None:
        """ProviderAuthError is raised immediately if key is missing or placeholder."""
        for bad_key in ("", "   ", "test-key-not-real", "your_openrouter_api_key_here"):
            provider = OpenRouterProvider(api_key=bad_key)
            req = LLMRequest(messages=[ChatMessage.user("Hi")])
            with pytest.raises(ProviderAuthError) as exc_info:
                await provider.complete(req, "nvidia/nemotron-3.5-lightning:free")
            assert exc_info.value.retryable is False
            assert "not configured" in str(exc_info.value)
            await provider.close()

    @pytest.mark.asyncio
    async def test_auth_error_on_401(self) -> None:
        mock_body = {"error": {"message": "Invalid API Key", "code": 401}}
        client = httpx.AsyncClient(transport=MockTransport(401, json_body=mock_body))
        provider = OpenRouterProvider(api_key="bad-key", client=client)

        req = LLMRequest(messages=[ChatMessage.user("Hi")])
        with pytest.raises(ProviderAuthError) as exc_info:
            await provider.complete(req, "nvidia/nemotron-3.5-lightning:free")

        assert "authentication failed" in str(exc_info.value).lower()
        assert exc_info.value.retryable is False
        await provider.close()

    @pytest.mark.asyncio
    async def test_rate_limit_error_on_429(self) -> None:
        mock_body = {"error": {"message": "Rate limit exceeded"}}
        headers = {"retry-after": "5"}
        client = httpx.AsyncClient(
            transport=MockTransport(429, json_body=mock_body, headers=headers)
        )
        provider = OpenRouterProvider(api_key="key-123", client=client)

        req = LLMRequest(messages=[ChatMessage.user("Hi")])
        with pytest.raises(ProviderRateLimitError) as exc_info:
            await provider.complete(req, "nvidia/nemotron-3.5-lightning:free")

        assert exc_info.value.retryable is True
        assert exc_info.value.retry_after_seconds == 5.0
        await provider.close()

    @pytest.mark.asyncio
    async def test_model_unavailable_on_404(self) -> None:
        mock_body = {"error": {"message": "Model not found"}}
        client = httpx.AsyncClient(transport=MockTransport(404, json_body=mock_body))
        provider = OpenRouterProvider(api_key="key-123", client=client)

        req = LLMRequest(messages=[ChatMessage.user("Hi")])
        with pytest.raises(ModelUnavailableError) as exc_info:
            await provider.complete(req, "non-existent-model")

        assert exc_info.value.retryable is False
        await provider.close()

    @pytest.mark.asyncio
    async def test_service_unavailable_on_503(self) -> None:
        mock_body = {"error": {"message": "Backend overloaded"}}
        client = httpx.AsyncClient(transport=MockTransport(503, json_body=mock_body))
        provider = OpenRouterProvider(api_key="key-123", client=client)

        req = LLMRequest(messages=[ChatMessage.user("Hi")])
        with pytest.raises(ProviderUnavailableError) as exc_info:
            await provider.complete(req, "nvidia/nemotron-3.5-lightning:free")

        assert exc_info.value.retryable is True
        await provider.close()

    @pytest.mark.asyncio
    async def test_timeout_exception_handling(self) -> None:
        client = httpx.AsyncClient(
            transport=MockTransport(exception=httpx.ReadTimeout("Read timed out"))
        )
        provider = OpenRouterProvider(api_key="key-123", client=client)

        req = LLMRequest(messages=[ChatMessage.user("Hi")], timeout_seconds=5.0)
        with pytest.raises(ProviderTimeoutError) as exc_info:
            await provider.complete(req, "nvidia/nemotron-3.5-lightning:free")

        assert exc_info.value.retryable is True
        await provider.close()

    @pytest.mark.asyncio
    async def test_network_exception_handling(self) -> None:
        client = httpx.AsyncClient(
            transport=MockTransport(exception=httpx.ConnectError("Connection refused"))
        )
        provider = OpenRouterProvider(api_key="key-123", client=client)

        req = LLMRequest(messages=[ChatMessage.user("Hi")])
        with pytest.raises(ProviderUnavailableError) as exc_info:
            await provider.complete(req, "nvidia/nemotron-3.5-lightning:free")

        assert exc_info.value.retryable is True
        await provider.close()

    @pytest.mark.asyncio
    async def test_malformed_response_missing_choices(self) -> None:
        mock_body = {"unexpected_key": "bad_data"}
        client = httpx.AsyncClient(transport=MockTransport(200, json_body=mock_body))
        provider = OpenRouterProvider(api_key="key-123", client=client)

        req = LLMRequest(messages=[ChatMessage.user("Hi")])
        with pytest.raises(MalformedResponseError):
            await provider.complete(req, "nvidia/nemotron-3.5-lightning:free")
        await provider.close()

    @pytest.mark.asyncio
    async def test_malformed_json_response(self) -> None:
        client = httpx.AsyncClient(
            transport=MockTransport(200, raw_content=b"<html>502 Bad Gateway</html>")
        )
        provider = OpenRouterProvider(api_key="key-123", client=client)

        req = LLMRequest(messages=[ChatMessage.user("Hi")])
        with pytest.raises(MalformedResponseError):
            await provider.complete(req, "nvidia/nemotron-3.5-lightning:free")
        await provider.close()

    @pytest.mark.asyncio
    async def test_http_client_reuse_and_cleanup(self) -> None:
        """Provider reuses internal client across calls and releases it on close()."""
        provider = OpenRouterProvider(api_key="key-123")
        c1 = await provider._get_client()
        c2 = await provider._get_client()
        assert c1 is c2
        assert not c1.is_closed

        await provider.close()
        assert provider._client is None
