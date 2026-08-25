"""
AegisAI — Model Gateway Type Definitions

Strongly-typed data structures for all model interactions.
Isolates the rest of the platform from provider-specific JSON schemas.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class MessageRole(StrEnum):
    """Role of a chat message participant."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    FUNCTION = "function"


class ChatMessage(BaseModel):
    """A single message in a chat conversation."""

    role: MessageRole | str = MessageRole.USER
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None

    def to_provider_dict(self) -> dict[str, Any]:
        """Convert to standard OpenAI-compatible message dictionary."""
        d: dict[str, Any] = {
            "role": str(self.role),
            "content": self.content,
        }
        if self.name:
            d["name"] = self.name
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            d["tool_calls"] = self.tool_calls
        return d

    @classmethod
    def system(cls, content: str) -> ChatMessage:
        return cls(role=MessageRole.SYSTEM, content=content)

    @classmethod
    def user(cls, content: str) -> ChatMessage:
        return cls(role=MessageRole.USER, content=content)

    @classmethod
    def assistant(cls, content: str, tool_calls: list[dict[str, Any]] | None = None) -> ChatMessage:
        return cls(role=MessageRole.ASSISTANT, content=content, tool_calls=tool_calls)


class FinishReason(StrEnum):
    """Reason why the model stopped generating tokens."""

    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    CONTENT_FILTER = "content_filter"
    ERROR = "error"
    UNKNOWN = "unknown"


class UsageMetadata(BaseModel):
    """Token accounting metadata for an LLM invocation."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0

    @classmethod
    def from_provider(cls, usage: dict[str, Any] | None) -> UsageMetadata:
        """Parse token usage safely from raw provider response."""
        if not usage:
            return cls()
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or (prompt + completion))
        cached = int(
            usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
            if isinstance(usage.get("prompt_tokens_details"), dict)
            else 0
        )
        return cls(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            cached_tokens=cached,
        )


class CostEstimate(BaseModel):
    """Estimated financial cost of an LLM invocation."""

    prompt_cost_usd: float | None = None
    completion_cost_usd: float | None = None
    total_cost_usd: float | None = None
    pricing_available: bool = False
    is_estimated: bool = True
    model_identifier: str = ""


class ModelCapability(BaseModel):
    """Capabilities and constraints for an LLM model."""

    model_id: str
    display_name: str = ""
    provider_name: str = "openrouter"
    context_window: int = 8192
    max_output_tokens: int = 4096
    supports_tools: bool = True
    supports_structured_output: bool = True
    supports_streaming: bool = True
    supports_reasoning: bool = False
    supports_vision: bool = False
    pricing_prompt_per_1m: float | None = None
    pricing_completion_per_1m: float | None = None


class LLMRequest(BaseModel):
    """Normalized request payload passed to the Model Gateway."""

    messages: list[ChatMessage]
    model: str | None = None  # None = use configured primary_model
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=1)
    stop: list[str] | str | None = None
    seed: int | None = None
    tools: list[dict[str, Any]] | None = None
    response_format: dict[str, Any] | None = None
    timeout_seconds: float = Field(default=60.0, ge=1.0, le=300.0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    allow_fallback: bool = True


class LLMResponse(BaseModel):
    """Normalized response payload returned by the Model Gateway."""

    content: str
    model: str
    actual_model: str
    provider: str = "openrouter"
    finish_reason: FinishReason = FinishReason.STOP
    tool_calls: list[dict[str, Any]] | None = None
    usage: UsageMetadata = Field(default_factory=UsageMetadata)
    cost: CostEstimate = Field(default_factory=CostEstimate)
    latency_ms: int = 0
    request_id: str = ""
    trace_id: str = ""
    fallback_used: bool = False
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    raw_response: dict[str, Any] | None = None
