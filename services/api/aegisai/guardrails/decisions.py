"""
AegisAI — Guardrails Decision Models & Transformation Results

Defines immutable domain models for individual policy evaluation decisions,
transformations, boundary aggregations, and run-level evaluation results.
"""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from aegisai.guardrails.enums import (
    ActionType,
    GuardrailDecision,
    GuardrailSeverity,
    GuardrailType,
    SubjectType,
    TransformationType,
)


class TransformationResult(BaseModel):
    """Result of an explicit payload sanitization or normalization.

    Carries original and transformed content hashes without storing raw secrets.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    transformation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    transformation_type: TransformationType
    content_changed: bool
    safe_content: str
    original_hash: str
    transformed_hash: str


class GuardrailDecisionRecord(BaseModel):
    """Immutable audit record of a single guardrail policy evaluation.

    Zero raw secrets or sensitive input payloads are persisted in this model.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    decision_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    guard_type: GuardrailType
    guard_name: str
    policy_id: str
    policy_version: str
    policy_checksum: str
    decision: GuardrailDecision
    severity: GuardrailSeverity
    reason_code: str

    subject_type: SubjectType
    action_type: ActionType
    resource_type: str = "text"

    transformation: TransformationResult | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    latency_ms: int = Field(default=0, ge=0)
    violation_metadata: dict[str, Any] = Field(default_factory=dict)


class BoundaryDecisionResult(BaseModel):
    """Aggregated decision result across all guards evaluated at a single boundary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    boundary_name: str
    final_decision: GuardrailDecision
    highest_severity: GuardrailSeverity
    effective_payload: Any
    individual_decisions: list[GuardrailDecisionRecord]
    total_latency_ms: int = Field(default=0, ge=0)
    is_blocked: bool = False
    block_reason: str | None = None


class GuardrailEvaluationResult(BaseModel):
    """Cumulative guardrail evaluation result for an entire agent or RAG request."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evaluation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    run_id: str | None = None
    request_id: str
    overall_decision: GuardrailDecision
    highest_severity: GuardrailSeverity
    is_blocked: bool = False
    block_reason: str | None = None
    boundaries: dict[str, BoundaryDecisionResult] = Field(default_factory=dict)
    total_latency_ms: int = Field(default=0, ge=0)
