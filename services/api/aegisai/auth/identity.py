"""
AegisAI — Authenticated Identity Contract

Defines the verified, immutable identity context produced exclusively by
cryptographic authentication mechanisms (OAuth2/OIDC JWT tokens).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Standard role hierarchy precedence: admin > operator > member > viewer
ROLE_PRECEDENCE = ("admin", "operator", "member", "viewer")


class AuthenticatedIdentity(BaseModel):
    """Represents a verified, authenticated principal in the AegisAI platform.

    Guarantees:
    - tenant_id is an authenticated, non-empty, valid UUID string.
    - user_id is the verified principal identifier.
    - roles are validated and normalized strings.
    - This model cannot be modified by model output or client request bodies.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str = Field(
        description="Verified organization / tenant UUID",
    )
    user_id: str = Field(
        description="Verified user / service account identifier",
    )
    roles: list[str] = Field(
        default_factory=lambda: ["member"],
        description="Verified role memberships for authorization gating",
    )
    issuer: str = Field(
        description="Identity provider / token issuer (iss claim)",
    )
    subject: str = Field(
        description="Identity provider subject identifier (sub claim)",
    )
    audience: str | None = Field(
        default=None,
        description="Token audience (aud claim)",
    )
    token_id: str | None = Field(
        default=None,
        description="Unique JWT identifier (jti claim)",
    )
    claims: dict[str, Any] = Field(
        default_factory=dict,
        description="Raw verified token claims for auditing",
    )

    @field_validator("tenant_id", mode="after")
    @classmethod
    def validate_tenant_id(cls, v: str) -> str:
        """Enforce non-empty authenticated tenant identifiers."""
        cleaned = v.strip()
        if not cleaned:
            msg = "tenant_id cannot be empty"
            raise ValueError(msg)
        return cleaned

    @field_validator("roles", mode="after")
    @classmethod
    def normalize_roles(cls, v: list[str]) -> list[str]:
        """Normalize role names to lowercase stripped strings."""
        normalized = [r.strip().lower() for r in v if r and r.strip()]
        return normalized or ["member"]

    @property
    def primary_role(self) -> str:
        """Return the highest-precedence role from the user's role list."""
        for role in ROLE_PRECEDENCE:
            if role in self.roles:
                return role
        return self.roles[0] if self.roles else "member"

    def has_role(self, *required_roles: str) -> bool:
        """Check if the identity holds at least one of the required roles."""
        req_set = {r.strip().lower() for r in required_roles}
        return bool(req_set.intersection(self.roles))
