"""
AegisAI — Guardrails Policy Models & Deterministic Checksum

Provides domain models for guardrail policies and rule definitions,
along with canonical SHA-256 checksum generation for audit immutability.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from aegisai.guardrails.enums import GuardrailSeverity, GuardrailType, RolloutMode


def _canonical_json_dumps(obj: Any) -> str:
    """Serialize object to canonical JSON with sorted keys and no extra whitespace."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def calculate_policy_checksum(policy_data: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 hex digest over canonical policy dictionary representation."""
    # Exclude dynamic or volatile checksum field if present
    data_to_hash = {k: v for k, v in policy_data.items() if k != "checksum"}
    canonical_json = _canonical_json_dumps(data_to_hash)
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


class RuleConfig(BaseModel):
    """Configuration definition for a single guardrail rule."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str
    guard_type: GuardrailType
    enabled: bool = True
    severity: GuardrailSeverity = GuardrailSeverity.HIGH
    action: str = "block"  # "block" | "sanitize" | "flag" | "allow"
    parameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("action")
    @classmethod
    def validate_action(cls, v: str) -> str:
        valid_actions = {"block", "sanitize", "flag", "allow"}
        if v.lower() not in valid_actions:
            raise ValueError(f"Action '{v}' must be one of {valid_actions}")
        return v.lower()


class GuardrailPolicy(BaseModel):
    """Immutable, versioned guardrail policy document with checksum verification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    policy_id: str
    version: str
    description: str
    checksum: str = ""
    rollout_mode: RolloutMode = RolloutMode.ENFORCE
    rules: list[RuleConfig] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        if not self.checksum:
            calculated = calculate_policy_checksum(self.model_dump())
            object.__setattr__(self, "checksum", calculated)

    def get_rules_for_guard(self, guard_type: GuardrailType) -> list[RuleConfig]:
        """Return all enabled rules applicable to a specific guardrail type."""
        return [r for r in self.rules if r.guard_type == guard_type and r.enabled]
