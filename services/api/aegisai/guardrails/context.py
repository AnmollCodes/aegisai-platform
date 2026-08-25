"""
AegisAI — Guardrails Context

Defines the immutable execution context containing trusted tenant identity,
user roles, request IDs, and active policy metadata provided to guardrails.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class GuardrailContext(BaseModel):
    """Trusted runtime execution metadata provided to guardrail evaluators.

    Invariants:
    1. Tenant ID and User Role originate from authenticated boundaries (JWT).
    2. Untrusted subject payloads can NEVER override context fields.
    3. Context is strictly frozen (immutable).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str
    run_id: str | None = None
    tenant_id: str
    user_id: str | None = None
    user_role: str = "member"
    policy_id: str = "default_policy"
    policy_version: str = "v1.0.0"
    policy_checksum: str = ""
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)
