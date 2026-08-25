"""Unit tests for Model Gateway types, pricing, and registry."""

from __future__ import annotations

import pytest

from aegisai.models.errors import UnsupportedCapabilityError
from aegisai.models.pricing import CostCalculator
from aegisai.models.registry import ModelRegistry
from aegisai.models.types import (
    ChatMessage,
    LLMRequest,
    MessageRole,
    UsageMetadata,
)


class TestChatMessages:
    """Test ChatMessage serialization and helpers."""

    def test_create_user_message(self) -> None:
        msg = ChatMessage.user("Hello world")
        assert msg.role == MessageRole.USER
        assert msg.content == "Hello world"
        d = msg.to_provider_dict()
        assert d == {"role": "user", "content": "Hello world"}

    def test_create_system_message(self) -> None:
        msg = ChatMessage.system("You are an assistant.")
        assert msg.role == MessageRole.SYSTEM
        assert msg.to_provider_dict() == {"role": "system", "content": "You are an assistant."}

    def test_create_assistant_with_tool_calls(self) -> None:
        tool_calls = [{"id": "call_1", "function": {"name": "search", "arguments": "{}"}}]
        msg = ChatMessage.assistant("Let me search.", tool_calls=tool_calls)
        assert msg.role == MessageRole.ASSISTANT
        assert msg.tool_calls == tool_calls
        d = msg.to_provider_dict()
        assert d["tool_calls"] == tool_calls


class TestUsageMetadata:
    """Test token usage extraction."""

    def test_parse_standard_usage(self) -> None:
        raw = {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}
        usage = UsageMetadata.from_provider(raw)
        assert usage.prompt_tokens == 100
        assert usage.completion_tokens == 50
        assert usage.total_tokens == 150
        assert usage.cached_tokens == 0

    def test_parse_cached_tokens(self) -> None:
        raw = {
            "prompt_tokens": 200,
            "completion_tokens": 50,
            "total_tokens": 250,
            "prompt_tokens_details": {"cached_tokens": 120},
        }
        usage = UsageMetadata.from_provider(raw)
        assert usage.cached_tokens == 120

    def test_parse_none_usage(self) -> None:
        usage = UsageMetadata.from_provider(None)
        assert usage.prompt_tokens == 0
        assert usage.total_tokens == 0


class TestCostCalculator:
    """Test deterministic cost calculation."""

    def test_free_model_pricing(self) -> None:
        usage = UsageMetadata(prompt_tokens=10000, completion_tokens=5000, total_tokens=15000)
        cost = CostCalculator.calculate("meta-llama/llama-3.1-8b-instruct:free", usage)
        assert cost.pricing_available is True
        assert cost.total_cost_usd == 0.0
        assert cost.prompt_cost_usd == 0.0
        assert cost.completion_cost_usd == 0.0

    def test_known_paid_model_pricing(self) -> None:
        # Claude 3.5 Sonnet: $3.00/1M prompt, $15.00/1M completion
        usage = UsageMetadata(
            prompt_tokens=1_000_000, completion_tokens=1_000_000, total_tokens=2_000_000
        )
        cost = CostCalculator.calculate("anthropic/claude-3.5-sonnet", usage)
        assert cost.pricing_available is True
        assert cost.prompt_cost_usd == 3.0
        assert cost.completion_cost_usd == 15.0
        assert cost.total_cost_usd == 18.0

    def test_unknown_model_pricing_never_fakes_numbers(self) -> None:
        usage = UsageMetadata(prompt_tokens=500, completion_tokens=200, total_tokens=700)
        cost = CostCalculator.calculate("custom/unlisted-experimental-model-v99", usage)
        assert cost.pricing_available is False
        assert cost.total_cost_usd is None
        assert cost.prompt_cost_usd is None
        assert cost.completion_cost_usd is None


class TestModelRegistry:
    """Test model capabilities and validation."""

    def test_llama_3_1_supports_tools(self) -> None:
        registry = ModelRegistry()
        cap = registry.get("meta-llama/llama-3.1-8b-instruct:free")
        assert cap.supports_tools is True
        assert cap.supports_structured_output is True

    def test_mistral_7b_rejects_tools(self) -> None:
        registry = ModelRegistry()
        req = LLMRequest(
            messages=[ChatMessage.user("Query")],
            tools=[{"type": "function", "function": {"name": "test"}}],
        )
        with pytest.raises(UnsupportedCapabilityError) as exc_info:
            registry.validate_request(req, "mistralai/mistral-7b-instruct:free")

        assert exc_info.value.details["unsupported_capability"] == "tools"

    def test_mistral_7b_rejects_structured_output(self) -> None:
        registry = ModelRegistry()
        req = LLMRequest(
            messages=[ChatMessage.user("Query")],
            response_format={"type": "json_object"},
        )
        with pytest.raises(UnsupportedCapabilityError) as exc_info:
            registry.validate_request(req, "mistralai/mistral-7b-instruct:free")

        assert exc_info.value.details["unsupported_capability"] == "structured_output"
