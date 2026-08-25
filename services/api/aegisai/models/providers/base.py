"""
AegisAI — LLM Provider Abstract Base Class

Defines the contract that any LLM backend (OpenRouter, local vLLM, TestProvider) must implement.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from aegisai.models.types import LLMRequest, LLMResponse


class LLMProvider(ABC):
    """Abstract interface for LLM model providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Unique identifier for this provider implementation."""
        pass

    @abstractmethod
    async def complete(self, request: LLMRequest, model_id: str) -> LLMResponse:
        """Execute a chat completion request against the provider.

        Args:
            request: Standardized LLMRequest payload.
            model_id: Target model identifier.

        Returns:
            Standardized LLMResponse.

        Raises:
            ProviderError or one of its typed subclasses on failure.
        """
        pass
