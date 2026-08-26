"""
AegisAI — LLMOps Registry Package

Provides governance, versioning, canonical checksumming, and transactional activation
for Models, Prompts, Retrieval Configurations, and Guardrail Policies.
"""

from __future__ import annotations

from aegisai.llmops.registry.contracts import (
    ActivationAuditRecord,
    GuardrailPolicyArtifactRecord,
    ModelArtifactRecord,
    ModelAvailabilityStatus,
    ModelCapabilities,
    ModelFallbackRole,
    PromptArtifactRecord,
    RegistryLifecycleStatus,
    RetrievalConfigArtifactRecord,
    ScopeType,
    compute_canonical_checksum,
    validate_lifecycle_transition,
)
from aegisai.llmops.registry.guardrails import GuardrailPolicyRegistry
from aegisai.llmops.registry.models import ModelRegistry
from aegisai.llmops.registry.prompts import PromptRegistry
from aegisai.llmops.registry.retrieval import RetrievalConfigRegistry

__all__ = [
    "ActivationAuditRecord",
    "GuardrailPolicyArtifactRecord",
    "GuardrailPolicyRegistry",
    "ModelArtifactRecord",
    "ModelAvailabilityStatus",
    "ModelCapabilities",
    "ModelFallbackRole",
    "ModelRegistry",
    "PromptArtifactRecord",
    "PromptRegistry",
    "RegistryLifecycleStatus",
    "RetrievalConfigArtifactRecord",
    "RetrievalConfigRegistry",
    "ScopeType",
    "compute_canonical_checksum",
    "validate_lifecycle_transition",
]
