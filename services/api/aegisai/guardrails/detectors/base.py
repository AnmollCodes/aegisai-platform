"""
AegisAI — DLP Detector Protocols & Finding Contracts

Defines the FindingType enum, DLPFinding domain model, secret-safe hashing helper,
and the DLPDetector protocol. Zero raw secrets are stored in findings.
"""

from __future__ import annotations

import hashlib
import unicodedata
import uuid
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aegisai.guardrails.enums import GuardrailSeverity, SubjectType


class FindingCategory(StrEnum):
    """Broad categorization for DLP finding types."""

    SECRET = "secret"  # noqa: S105
    CREDENTIAL = "credential"
    PII = "pii"


class FindingType(StrEnum):
    """Typed taxonomy of identifiable sensitive data findings."""

    # Secret types
    API_KEY = "api_key"
    AUTH_TOKEN = "auth_token"  # noqa: S105
    JWT = "jwt"
    PRIVATE_KEY = "private_key"
    SECRET = "secret"  # noqa: S105
    PASSWORD = "password"  # noqa: S105

    # Credential types
    DATABASE_URL = "database_url"
    CLOUD_CREDENTIAL = "cloud_credential"
    BASIC_AUTH = "basic_auth"
    SSH_CREDENTIAL = "ssh_credential"

    # PII types
    EMAIL = "email"
    PHONE = "phone"
    IP_ADDRESS = "ip_address"
    CREDIT_CARD = "credit_card"
    NATIONAL_ID = "national_id"

    @property
    def category(self) -> FindingCategory:
        """Map finding type to its broad category."""
        if self in {
            FindingType.API_KEY,
            FindingType.AUTH_TOKEN,
            FindingType.JWT,
            FindingType.PRIVATE_KEY,
            FindingType.SECRET,
            FindingType.PASSWORD,
        }:
            return FindingCategory.SECRET

        if self in {
            FindingType.DATABASE_URL,
            FindingType.CLOUD_CREDENTIAL,
            FindingType.BASIC_AUTH,
            FindingType.SSH_CREDENTIAL,
        }:
            return FindingCategory.CREDENTIAL

        return FindingCategory.PII


def hash_sensitive_value(value: str) -> str:
    """Compute deterministic SHA-256 hex digest over raw sensitive value.

    Ensures zero raw secrets or sensitive PII are logged or stored in telemetry.
    """
    normalized = unicodedata.normalize("NFKC", value)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class DLPFinding(BaseModel):
    """Immutable audit record of a single detected sensitive span.

    Invariant: Zero raw secrets or plaintext matches are stored in this model.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    finding_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    detector_id: str
    detector_version: str
    finding_type: FindingType
    severity: GuardrailSeverity
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    subject_type: SubjectType

    start_offset: int = Field(ge=0)
    end_offset: int = Field(ge=0)
    value_hash: str
    redaction_available: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_offsets(self) -> DLPFinding:
        if self.end_offset < self.start_offset:
            raise ValueError(
                f"end_offset ({self.end_offset}) cannot be less than start_offset "
                f"({self.start_offset})"
            )
        return self


@runtime_checkable
class DLPDetector(Protocol):
    """Runtime protocol for DLP pattern and heuristic detectors."""

    @property
    def detector_id(self) -> str:
        """Return unique detector identifier."""
        ...

    @property
    def detector_version(self) -> str:
        """Return semantic version of the detector."""
        ...

    @property
    def supported_finding_types(self) -> list[FindingType]:
        """Return list of finding types this detector can identify."""
        ...

    def detect(
        self,
        text: str,
        subject_type: SubjectType,
    ) -> list[DLPFinding]:
        """Inspect input text and return detected findings without raw secrets."""
        ...
