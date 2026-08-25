"""
AegisAI — Guardrails Subsystem Public API

Exports core contracts, domain models, policy representations, and the policy engine.
"""

from __future__ import annotations

from aegisai.guardrails.context import GuardrailContext
from aegisai.guardrails.contracts import Guardrail, PolicyEngine
from aegisai.guardrails.decisions import (
    BoundaryDecisionResult,
    GuardrailDecisionRecord,
    GuardrailEvaluationResult,
    TransformationResult,
)
from aegisai.guardrails.engine import GuardrailPolicyEngine
from aegisai.guardrails.enums import (
    ActionType,
    GuardrailDecision,
    GuardrailSeverity,
    GuardrailType,
    RolloutMode,
    SubjectType,
    TransformationType,
)
from aegisai.guardrails.errors import (
    GuardrailBlockedError,
    GuardrailConfigurationError,
    GuardrailError,
    GuardrailInfrastructureError,
    GuardrailPolicyLoadError,
    GuardrailPolicyViolationError,
    GuardrailTransformationError,
)
from aegisai.guardrails.policy import (
    GuardrailPolicy,
    RuleConfig,
    calculate_policy_checksum,
)
from aegisai.guardrails.registry import GuardrailRegistry

__all__ = [
    "ActionType",
    "BoundaryDecisionResult",
    "Guardrail",
    "GuardrailBlockedError",
    "GuardrailConfigurationError",
    "GuardrailContext",
    "GuardrailDecision",
    "GuardrailDecisionRecord",
    "GuardrailError",
    "GuardrailEvaluationResult",
    "GuardrailInfrastructureError",
    "GuardrailPolicy",
    "GuardrailPolicyEngine",
    "GuardrailPolicyLoadError",
    "GuardrailPolicyViolationError",
    "GuardrailRegistry",
    "GuardrailSeverity",
    "GuardrailTransformationError",
    "GuardrailType",
    "PolicyEngine",
    "RolloutMode",
    "RuleConfig",
    "SubjectType",
    "TransformationResult",
    "TransformationType",
    "calculate_policy_checksum",
]
