"""
AegisAI — Deterministic LLM Cost Calculator

Calculates token-based invocation costs from verifiable pricing metadata.
Never fakes cost numbers: if pricing metadata is unavailable for a model,
cost is returned as None with pricing_available=False.
"""

from __future__ import annotations

from typing import NamedTuple

from aegisai.models.types import CostEstimate, UsageMetadata


class ModelPricing(NamedTuple):
    prompt_per_1m: float
    completion_per_1m: float


# Known OpenRouter pricing table (USD per 1,000,000 tokens)
KNOWN_PRICING: dict[str, ModelPricing] = {
    # Free tier models ($0.00)
    "meta-llama/llama-3.1-8b-instruct:free": ModelPricing(0.0, 0.0),
    "meta-llama/llama-3.2-3b-instruct:free": ModelPricing(0.0, 0.0),
    "meta-llama/llama-3.2-1b-instruct:free": ModelPricing(0.0, 0.0),
    "mistralai/mistral-7b-instruct:free": ModelPricing(0.0, 0.0),
    "google/gemma-2-9b-it:free": ModelPricing(0.0, 0.0),
    "qwen/qwen-2.5-7b-instruct:free": ModelPricing(0.0, 0.0),
    "openrouter/free": ModelPricing(0.0, 0.0),
    # Paid / Standard OpenRouter models
    "meta-llama/llama-3.1-8b-instruct": ModelPricing(0.055, 0.055),
    "meta-llama/llama-3.1-70b-instruct": ModelPricing(0.35, 0.40),
    "meta-llama/llama-3.1-405b-instruct": ModelPricing(2.00, 2.00),
    "anthropic/claude-3.5-sonnet": ModelPricing(3.00, 15.00),
    "anthropic/claude-3-haiku": ModelPricing(0.25, 1.25),
    "openai/gpt-4o": ModelPricing(2.50, 10.00),
    "openai/gpt-4o-mini": ModelPricing(0.15, 0.60),
    "google/gemini-pro-1.5": ModelPricing(1.25, 5.00),
    "google/gemini-flash-1.5": ModelPricing(0.075, 0.30),
    "mistralai/mistral-large": ModelPricing(2.00, 6.00),
}


class CostCalculator:
    """Calculates financial costs for LLM invocations."""

    @staticmethod
    def calculate(model_id: str, usage: UsageMetadata) -> CostEstimate:
        """Calculate the cost of an invocation.

        Args:
            model_id: Model identifier (e.g. meta-llama/llama-3.1-8b-instruct:free)
            usage: Token usage metadata

        Returns:
            CostEstimate with exact costs or pricing_available=False if unknown.
        """
        # Clean model ID
        clean_id = model_id.strip()

        # Check if it's explicitly a :free model
        if clean_id.endswith(":free") or clean_id == "openrouter/free":
            return CostEstimate(
                prompt_cost_usd=0.0,
                completion_cost_usd=0.0,
                total_cost_usd=0.0,
                pricing_available=True,
                is_estimated=False,
                model_identifier=clean_id,
            )

        pricing = KNOWN_PRICING.get(clean_id)
        if pricing is None:
            # Fallback check without provider prefix
            short_id = clean_id.split("/")[-1] if "/" in clean_id else clean_id
            for known_key, known_price in KNOWN_PRICING.items():
                if known_key.endswith("/" + short_id) or known_key == short_id:
                    pricing = known_price
                    break

        if pricing is None:
            # Do NOT guess or fake pricing
            return CostEstimate(
                prompt_cost_usd=None,
                completion_cost_usd=None,
                total_cost_usd=None,
                pricing_available=False,
                is_estimated=True,
                model_identifier=clean_id,
            )

        prompt_cost = (usage.prompt_tokens / 1_000_000.0) * pricing.prompt_per_1m
        completion_cost = (usage.completion_tokens / 1_000_000.0) * pricing.completion_per_1m
        total_cost = prompt_cost + completion_cost

        return CostEstimate(
            prompt_cost_usd=round(prompt_cost, 7),
            completion_cost_usd=round(completion_cost, 7),
            total_cost_usd=round(total_cost, 7),
            pricing_available=True,
            is_estimated=True,
            model_identifier=clean_id,
        )
