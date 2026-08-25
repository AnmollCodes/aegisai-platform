"""AegisAI — Models package."""

from aegisai.models.errors import (
    MalformedResponseError,
    ModelUnavailableError,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedCapabilityError,
)
from aegisai.models.gateway import ModelGateway
from aegisai.models.pricing import CostCalculator
from aegisai.models.providers.base import LLMProvider
from aegisai.models.providers.openrouter import OpenRouterProvider
from aegisai.models.providers.test_provider import TestProvider
from aegisai.models.registry import ModelRegistry
from aegisai.models.types import (
    ChatMessage,
    CostEstimate,
    FinishReason,
    LLMRequest,
    LLMResponse,
    MessageRole,
    ModelCapability,
    UsageMetadata,
)

__all__ = [
    "ChatMessage",
    "CostCalculator",
    "CostEstimate",
    "FinishReason",
    "LLMProvider",
    "LLMRequest",
    "LLMResponse",
    "MalformedResponseError",
    "MessageRole",
    "ModelCapability",
    "ModelGateway",
    "ModelRegistry",
    "ModelUnavailableError",
    "OpenRouterProvider",
    "ProviderAuthError",
    "ProviderError",
    "ProviderRateLimitError",
    "ProviderTimeoutError",
    "ProviderUnavailableError",
    "TestProvider",
    "UnsupportedCapabilityError",
    "UsageMetadata",
]
