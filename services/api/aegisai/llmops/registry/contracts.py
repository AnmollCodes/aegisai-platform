"""
AegisAI — LLMOps Registry Contracts & Domain Objects

Defines lifecycle state machine, domain models, capabilities, and canonical
checksum calculation for Model, Prompt, RetrievalConfig, and GuardrailPolicy registries.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator

from aegisai.llmops.errors import (
    InvalidArtifactConfigurationError,
    InvalidLifecycleTransitionError,
    ScopeViolationError,
)


class RegistryLifecycleStatus(StrEnum):
    """Lifecycle state machine for versioned registry artifacts."""

    DRAFT = "DRAFT"
    EVALUATING = "EVALUATING"
    APPROVED = "APPROVED"
    ACTIVE = "ACTIVE"
    DEPRECATED = "DEPRECATED"
    RETIRED = "RETIRED"


class ScopeType(StrEnum):
    """Scope boundary for registry artifacts."""

    GLOBAL = "GLOBAL"
    TENANT = "TENANT"


class ModelAvailabilityStatus(StrEnum):
    """Cataloged health/availability status for models."""

    AVAILABLE = "AVAILABLE"
    DEGRADED = "DEGRADED"
    UNAVAILABLE = "UNAVAILABLE"
    UNKNOWN = "UNKNOWN"


class ModelFallbackRole(StrEnum):
    """Role classification for model fallback routing."""

    PRIMARY = "PRIMARY"
    FALLBACK = "FALLBACK"
    NONE = "NONE"


# Legal state machine transitions
VALID_TRANSITIONS: dict[RegistryLifecycleStatus, set[RegistryLifecycleStatus]] = {
    RegistryLifecycleStatus.DRAFT: {
        RegistryLifecycleStatus.EVALUATING,
        RegistryLifecycleStatus.APPROVED,
        RegistryLifecycleStatus.RETIRED,
    },
    RegistryLifecycleStatus.EVALUATING: {
        RegistryLifecycleStatus.APPROVED,
        RegistryLifecycleStatus.DRAFT,
        RegistryLifecycleStatus.RETIRED,
    },
    RegistryLifecycleStatus.APPROVED: {
        RegistryLifecycleStatus.ACTIVE,
        RegistryLifecycleStatus.RETIRED,
    },
    RegistryLifecycleStatus.ACTIVE: {
        RegistryLifecycleStatus.DEPRECATED,
        RegistryLifecycleStatus.RETIRED,
    },
    RegistryLifecycleStatus.DEPRECATED: {
        RegistryLifecycleStatus.ACTIVE,
        RegistryLifecycleStatus.RETIRED,
    },
    RegistryLifecycleStatus.RETIRED: set(),  # Terminal state
}


def validate_lifecycle_transition(
    current_status: RegistryLifecycleStatus,
    target_status: RegistryLifecycleStatus,
) -> None:
    """Validate that a proposed lifecycle transition is legal.

    Raises:
        InvalidLifecycleTransitionError: If the transition violates the state machine.
    """
    if current_status == target_status:
        return

    allowed = VALID_TRANSITIONS.get(current_status, set())
    if target_status not in allowed:
        msg = (
            f"Illegal registry lifecycle transition from {current_status.value} "
            f"to {target_status.value}. Permitted targets: {[s.value for s in allowed]}"
        )
        raise InvalidLifecycleTransitionError(msg)


def compute_canonical_checksum(content: dict[str, Any] | str | bytes) -> str:
    """Compute deterministic SHA-256 checksum over normalized content.

    Ensures that key reordering in dictionaries produces identical checksums.
    """
    if isinstance(content, (dict, list)):
        normalized_str = json.dumps(content, sort_keys=True, separators=(",", ":"), default=str)
        data = normalized_str.encode()
    elif isinstance(content, str):
        data = content.encode()
    else:
        data = content

    return hashlib.sha256(data).hexdigest()


class ModelCapabilities(BaseModel):
    """Strongly-typed capability contract for model registry."""

    supports_tools: bool = True
    supports_structured_output: bool = True
    supports_streaming: bool = True
    supports_vision: bool = False
    supports_reasoning: bool = False
    context_window: int = 8192


class ModelArtifactRecord(BaseModel):
    """Registry record for an immutable model configuration version."""

    model_id: str
    version: str
    provider_name: str
    requested_model: str
    actual_serving_model: str
    display_name: str
    context_window: int = 8192
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)
    pricing_prompt_per_1m: float | None = None
    pricing_completion_per_1m: float | None = None
    pricing_known: bool = True
    fallback_role: ModelFallbackRole = ModelFallbackRole.NONE
    fallback_model_id: str | None = None
    availability_status: ModelAvailabilityStatus = ModelAvailabilityStatus.AVAILABLE
    status: RegistryLifecycleStatus = RegistryLifecycleStatus.DRAFT
    checksum: str = ""
    previous_active_version: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    activated_at: datetime | None = None
    approved_by: str | None = None
    retired_at: datetime | None = None

    @model_validator(mode="after")
    def compute_and_verify_checksum(self) -> ModelArtifactRecord:
        if not self.checksum:
            payload = {
                "model_id": self.model_id,
                "version": self.version,
                "provider_name": self.provider_name,
                "requested_model": self.requested_model,
                "actual_serving_model": self.actual_serving_model,
                "context_window": self.context_window,
                "capabilities": self.capabilities.model_dump(),
                "pricing_prompt_per_1m": self.pricing_prompt_per_1m,
                "pricing_completion_per_1m": self.pricing_completion_per_1m,
                "fallback_role": self.fallback_role.value,
                "fallback_model_id": self.fallback_model_id,
            }
            self.checksum = compute_canonical_checksum(payload)
        return self


class PromptArtifactRecord(BaseModel):
    """Registry record for an immutable prompt template version."""

    prompt_id: str
    version: str
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    system_template: str = ""
    user_template: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)
    checksum: str = ""
    status: RegistryLifecycleStatus = RegistryLifecycleStatus.DRAFT
    previous_active_version: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    activated_at: datetime | None = None
    approved_by: str | None = None
    retired_at: datetime | None = None

    @model_validator(mode="after")
    def validate_scope_and_checksum(self) -> PromptArtifactRecord:
        if self.scope == ScopeType.GLOBAL and self.tenant_id is not None:
            msg = f"GLOBAL scope prompt {self.prompt_id} must not specify tenant_id."
            raise ScopeViolationError(msg)
        if self.scope == ScopeType.TENANT and not self.tenant_id:
            msg = f"TENANT scope prompt {self.prompt_id} requires a valid tenant_id."
            raise ScopeViolationError(msg)

        if not self.checksum:
            payload = {
                "prompt_id": self.prompt_id,
                "version": self.version,
                "scope": self.scope.value,
                "tenant_id": self.tenant_id,
                "system_template": self.system_template,
                "user_template": self.user_template,
                "parameters": self.parameters,
            }
            self.checksum = compute_canonical_checksum(payload)
        return self


class RetrievalConfigArtifactRecord(BaseModel):
    """Registry record for an immutable RAG retrieval configuration version."""

    config_id: str
    version: str
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    embedding_model: str
    embedding_dimension: int
    vector_store: str = "pgvector"
    retrieval_mode: str = "HYBRID"
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 5
    rrf_k: int = 60
    rrf_weight_dense: float = 0.5000
    rrf_weight_sparse: float = 0.5000
    reranker_model: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    checksum: str = ""
    status: RegistryLifecycleStatus = RegistryLifecycleStatus.DRAFT
    previous_active_version: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    activated_at: datetime | None = None
    approved_by: str | None = None
    retired_at: datetime | None = None

    @model_validator(mode="after")
    def validate_retrieval_parameters(self) -> RetrievalConfigArtifactRecord:
        if self.scope == ScopeType.GLOBAL and self.tenant_id is not None:
            msg = f"GLOBAL scope retrieval config {self.config_id} must not specify tenant_id."
            raise ScopeViolationError(msg)
        if self.scope == ScopeType.TENANT and not self.tenant_id:
            msg = f"TENANT scope retrieval config {self.config_id} requires a valid tenant_id."
            raise ScopeViolationError(msg)

        if self.embedding_dimension <= 0:
            msg = f"Invalid embedding dimension: {self.embedding_dimension}. Must be > 0."
            raise InvalidArtifactConfigurationError(msg)
        if self.chunk_size <= 0:
            msg = f"Invalid chunk size: {self.chunk_size}. Must be > 0."
            raise InvalidArtifactConfigurationError(msg)
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            msg = (
                f"Invalid chunk overlap: {self.chunk_overlap}. Must be >= 0 and < chunk_size "
                f"({self.chunk_size})."
            )
            raise InvalidArtifactConfigurationError(msg)
        if self.top_k <= 0:
            msg = f"Invalid top_k: {self.top_k}. Must be > 0."
            raise InvalidArtifactConfigurationError(msg)

        if not self.checksum:
            payload = {
                "config_id": self.config_id,
                "version": self.version,
                "scope": self.scope.value,
                "tenant_id": self.tenant_id,
                "embedding_model": self.embedding_model,
                "embedding_dimension": self.embedding_dimension,
                "vector_store": self.vector_store,
                "retrieval_mode": self.retrieval_mode,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "top_k": self.top_k,
                "rrf_k": self.rrf_k,
                "rrf_weight_dense": float(self.rrf_weight_dense),
                "rrf_weight_sparse": float(self.rrf_weight_sparse),
                "reranker_model": self.reranker_model,
                "parameters": self.parameters,
            }
            self.checksum = compute_canonical_checksum(payload)
        return self


class GuardrailPolicyArtifactRecord(BaseModel):
    """Registry record for an immutable guardrail policy version."""

    policy_id: str
    version: str
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    rollout_mode: str = "ENFORCE"
    policy_document: dict[str, Any] = Field(default_factory=dict)
    rule_count: int = 0
    checksum: str = ""
    status: RegistryLifecycleStatus = RegistryLifecycleStatus.DRAFT
    previous_active_version: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    activated_at: datetime | None = None
    approved_by: str | None = None
    retired_at: datetime | None = None

    @model_validator(mode="after")
    def validate_policy_and_checksum(self) -> GuardrailPolicyArtifactRecord:
        if self.scope == ScopeType.GLOBAL and self.tenant_id is not None:
            msg = f"GLOBAL scope guardrail policy {self.policy_id} must not specify tenant_id."
            raise ScopeViolationError(msg)
        if self.scope == ScopeType.TENANT and not self.tenant_id:
            msg = f"TENANT scope guardrail policy {self.policy_id} requires a valid tenant_id."
            raise ScopeViolationError(msg)

        if not self.checksum:
            payload = {
                "policy_id": self.policy_id,
                "version": self.version,
                "scope": self.scope.value,
                "tenant_id": self.tenant_id,
                "rollout_mode": self.rollout_mode,
                "policy_document": self.policy_document,
                "rule_count": self.rule_count,
            }
            self.checksum = compute_canonical_checksum(payload)
        return self


class ActivationAuditRecord(BaseModel):
    """Immutable audit record generated on every artifact activation."""

    audit_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    artifact_type: str
    artifact_id: str
    previous_version: str | None = None
    new_version: str
    scope: ScopeType
    tenant_id: str | None = None
    actor: str | None = None
    reason: str | None = None
    checksum: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
