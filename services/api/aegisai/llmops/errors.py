"""
AegisAI — LLMOps Exception Hierarchy

Defines typed error hierarchies for the LLMOps telemetry and registry subsystems.
"""

from __future__ import annotations


class LLMOpsError(Exception):
    """Base exception for all LLMOps subsystem errors."""

    pass


# ─── Telemetry Errors ──────────────────────────────────────────────────────────


class TelemetryBufferFullError(LLMOpsError):
    """Raised when in-memory span buffer exceeds maximum capacity."""

    pass


class TelemetrySerializationError(LLMOpsError):
    """Raised when telemetry payload cannot be safely serialized to JSON."""

    pass


class TelemetryPersistenceError(LLMOpsError):
    """Raised when database batch write fails after retry exhaustion."""

    pass


class InvalidTelemetryPayloadError(LLMOpsError):
    """Raised when telemetry payload exceeds configured metadata bounds."""

    pass


class TelemetryPrivacyViolationError(LLMOpsError):
    """Raised when unredacted raw credentials or secrets are detected in telemetry."""

    pass


# ─── Registry Governance Errors ───────────────────────────────────────────────


class RegistryError(LLMOpsError):
    """Base exception for LLMOps registry operations."""

    pass


class ArtifactNotFoundError(RegistryError):
    """Raised when a requested artifact or version is not found in the registry."""

    pass


class DuplicateVersionError(RegistryError):
    """Raised when attempting to create a version that already exists with conflicting content."""

    pass


class InvalidLifecycleTransitionError(RegistryError):
    """Raised when attempting an illegal state transition (e.g. DRAFT -> ACTIVE or from RETIRED)."""

    pass


class ImmutableArtifactError(RegistryError):
    """Raised when mutating content of an approved, active, deprecated, or retired version."""

    pass


class ChecksumMismatchError(RegistryError):
    """Raised when artifact payload checksum does not match expected canonical digest."""

    pass


class InvalidArtifactConfigurationError(RegistryError):
    """Raised when artifact parameters fail domain validation (e.g. invalid dimensions)."""

    pass


class TenantIsolationViolationError(RegistryError):
    """Raised when a tenant attempts to access or mutate another tenant's registry artifacts."""

    pass


class ScopeViolationError(RegistryError):
    """Raised when an artifact has invalid scope/tenant_id combinations."""

    pass


class ConcurrentActivationConflictError(RegistryError):
    """Raised when a concurrent transaction conflicts during artifact activation."""

    pass
