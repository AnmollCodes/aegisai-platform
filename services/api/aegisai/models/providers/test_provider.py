"""
AegisAI — Test & Fake LLM Provider

In-memory deterministic provider for unit testing, regression testing, and CI.
Allows queuing specific responses, raising simulated errors, and inspecting call history.
"""

from __future__ import annotations

from aegisai.models.pricing import CostCalculator
from aegisai.models.providers.base import LLMProvider
from aegisai.models.types import (
    FinishReason,
    LLMRequest,
    LLMResponse,
    UsageMetadata,
)


class TestProvider(LLMProvider):
    """Deterministic in-memory LLM provider for tests."""

    __test__ = False  # Prevent pytest from treating this as a test class

    def __init__(
        self,
        default_response: str = "Test response from AegisAI TestProvider.",
        responses: list[str | LLMResponse | Exception] | None = None,
    ) -> None:
        self._default_response = default_response
        self._queued_responses: list[str | LLMResponse | Exception] = list(responses or [])
        self.call_history: list[tuple[LLMRequest, str]] = []

    @property
    def provider_name(self) -> str:
        return "test"

    def enqueue(self, response_or_exception: str | LLMResponse | Exception) -> None:
        """Queue a response or exception to be returned on the next completion call."""
        self._queued_responses.append(response_or_exception)

    def clear(self) -> None:
        """Reset the call history and response queue."""
        self.call_history.clear()
        self._queued_responses.clear()

    async def complete(self, request: LLMRequest, model_id: str) -> LLMResponse:
        """Return a queued response or default deterministic completion."""
        self.call_history.append((request, model_id))

        if self._queued_responses:
            item = self._queued_responses.pop(0)
            if isinstance(item, Exception):
                raise item
            if isinstance(item, LLMResponse):
                return item
            content = str(item)
        else:
            # Generate deterministic response using configured default_response
            if self._default_response != "Test response from AegisAI TestProvider.":
                content = self._default_response
            else:
                user_msg = ""
                for m in reversed(request.messages):
                    if m.role == "user":
                        user_msg = m.content
                        break
                content = self._default_response if not user_msg else f"Echo: {user_msg}"

        usage = UsageMetadata(
            prompt_tokens=15,
            completion_tokens=20,
            total_tokens=35,
            cached_tokens=0,
        )
        cost = CostCalculator.calculate(model_id, usage)

        return LLMResponse(
            content=content,
            model=model_id,
            actual_model=model_id,
            provider=self.provider_name,
            finish_reason=FinishReason.STOP,
            usage=usage,
            cost=cost,
            latency_ms=10,
            raw_response={"test": True},
        )
