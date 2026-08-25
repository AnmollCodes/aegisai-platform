"""
AegisAI — Model Registry & Capability Verification

Maintains capabilities and constraints for supported models.
Validates requests before passing them to providers.
"""

from __future__ import annotations

from aegisai.models.errors import UnsupportedCapabilityError
from aegisai.models.types import LLMRequest, ModelCapability

# Known model capability directory
DEFAULT_CAPABILITIES: dict[str, ModelCapability] = {
    # NVIDIA Nemotron 3.5 Lightning (Pinned Free Model)
    "nvidia/nemotron-3.5-lightning:free": ModelCapability(
        model_id="nvidia/nemotron-3.5-lightning:free",
        display_name="NVIDIA Nemotron 3.5 Lightning (Free)",
        context_window=1000000,
        max_output_tokens=65536,
        supports_tools=True,
        supports_structured_output=True,
        supports_streaming=True,
        supports_reasoning=False,
        supports_vision=False,
        pricing_prompt_per_1m=0.0,
        pricing_completion_per_1m=0.0,
    ),
    # Liquid LFM 2.5 2.6B (Pinned Free Model)
    "liquid/lfm-2.5-2.6b:free": ModelCapability(
        model_id="liquid/lfm-2.5-2.6b:free",
        display_name="LiquidAI LFM 2.5 2.6B (Free)",
        context_window=65536,
        max_output_tokens=8192,
        supports_tools=True,
        supports_structured_output=True,
        supports_streaming=True,
        supports_reasoning=True,
        supports_vision=False,
        pricing_prompt_per_1m=0.0,
        pricing_completion_per_1m=0.0,
    ),
    # OpenAI GPT-OSS 20B (Free)
    "openai/gpt-oss-20b:free": ModelCapability(
        model_id="openai/gpt-oss-20b:free",
        display_name="OpenAI GPT-OSS 20B (Free)",
        context_window=128000,
        max_output_tokens=8192,
        supports_tools=True,
        supports_structured_output=True,
        supports_streaming=True,
        supports_reasoning=False,
        supports_vision=False,
        pricing_prompt_per_1m=0.0,
        pricing_completion_per_1m=0.0,
    ),
    # Google Gemma 4 26B (Free)
    "google/gemma-4-26b-a4b-it:free": ModelCapability(
        model_id="google/gemma-4-26b-a4b-it:free",
        display_name="Google Gemma 4 26B (Free)",
        context_window=131072,
        max_output_tokens=8192,
        supports_tools=True,
        supports_structured_output=True,
        supports_streaming=True,
        supports_reasoning=False,
        supports_vision=False,
        pricing_prompt_per_1m=0.0,
        pricing_completion_per_1m=0.0,
    ),
    # Meta Llama 3.1 8B (Free / Paid)
    "meta-llama/llama-3.1-8b-instruct:free": ModelCapability(
        model_id="meta-llama/llama-3.1-8b-instruct:free",
        display_name="Llama 3.1 8B Instruct (Free)",
        context_window=131072,
        max_output_tokens=8192,
        supports_tools=True,
        supports_structured_output=True,
        supports_streaming=True,
        supports_reasoning=False,
        supports_vision=False,
        pricing_prompt_per_1m=0.0,
        pricing_completion_per_1m=0.0,
    ),
    "meta-llama/llama-3.1-8b-instruct": ModelCapability(
        model_id="meta-llama/llama-3.1-8b-instruct",
        display_name="Llama 3.1 8B Instruct",
        context_window=131072,
        max_output_tokens=8192,
        supports_tools=True,
        supports_structured_output=True,
        supports_streaming=True,
        supports_reasoning=False,
        supports_vision=False,
        pricing_prompt_per_1m=0.055,
        pricing_completion_per_1m=0.055,
    ),
    # Mistral 7B (Free / Paid)
    "mistralai/mistral-7b-instruct:free": ModelCapability(
        model_id="mistralai/mistral-7b-instruct:free",
        display_name="Mistral 7B Instruct (Free)",
        context_window=32768,
        max_output_tokens=4096,
        supports_tools=False,
        supports_structured_output=False,
        supports_streaming=True,
        supports_reasoning=False,
        supports_vision=False,
        pricing_prompt_per_1m=0.0,
        pricing_completion_per_1m=0.0,
    ),
    # Anthropic Claude 3.5 Sonnet
    "anthropic/claude-3.5-sonnet": ModelCapability(
        model_id="anthropic/claude-3.5-sonnet",
        display_name="Claude 3.5 Sonnet",
        context_window=200000,
        max_output_tokens=8192,
        supports_tools=True,
        supports_structured_output=True,
        supports_streaming=True,
        supports_reasoning=True,
        supports_vision=True,
        pricing_prompt_per_1m=3.0,
        pricing_completion_per_1m=15.0,
    ),
    # OpenAI GPT-4o
    "openai/gpt-4o": ModelCapability(
        model_id="openai/gpt-4o",
        display_name="GPT-4o",
        context_window=128000,
        max_output_tokens=4096,
        supports_tools=True,
        supports_structured_output=True,
        supports_streaming=True,
        supports_reasoning=False,
        supports_vision=True,
        pricing_prompt_per_1m=2.5,
        pricing_completion_per_1m=10.0,
    ),
    # OpenAI GPT-4o Mini
    "openai/gpt-4o-mini": ModelCapability(
        model_id="openai/gpt-4o-mini",
        display_name="GPT-4o Mini",
        context_window=128000,
        max_output_tokens=4096,
        supports_tools=True,
        supports_structured_output=True,
        supports_streaming=True,
        supports_reasoning=False,
        supports_vision=True,
        pricing_prompt_per_1m=0.15,
        pricing_completion_per_1m=0.60,
    ),
}


class ModelRegistry:
    """Registry for querying and validating model capabilities."""

    def __init__(self, capabilities: dict[str, ModelCapability] | None = None) -> None:
        self._capabilities = dict(DEFAULT_CAPABILITIES)
        if capabilities:
            self._capabilities.update(capabilities)

    def register(self, capability: ModelCapability) -> None:
        """Register or update a model's capability metadata."""
        self._capabilities[capability.model_id] = capability

    def get(self, model_id: str) -> ModelCapability:
        """Get capabilities for a model, defaulting to safe generic capabilities if unknown."""
        clean_id = model_id.strip()
        if clean_id in self._capabilities:
            return self._capabilities[clean_id]

        # Generic safe fallback for unlisted models
        return ModelCapability(
            model_id=clean_id,
            display_name=clean_id,
            context_window=8192,
            max_output_tokens=4096,
            supports_tools=True,
            supports_structured_output=True,
            supports_streaming=True,
            supports_reasoning=False,
            supports_vision=False,
        )

    def validate_request(self, request: LLMRequest, model_id: str) -> None:
        """Verify that the model supports all capabilities requested.

        Raises:
            UnsupportedCapabilityError: If the request asks for a feature the model cannot execute.
        """
        cap = self.get(model_id)

        if request.tools and not cap.supports_tools:
            msg = f"Model '{model_id}' does not support tool calling / function execution."
            raise UnsupportedCapabilityError(msg, model=model_id, capability="tools")

        if request.response_format and not cap.supports_structured_output:
            msg = (
                f"Model '{model_id}' does not support "
                "constrained structured output / response_format."
            )
            raise UnsupportedCapabilityError(msg, model=model_id, capability="structured_output")
