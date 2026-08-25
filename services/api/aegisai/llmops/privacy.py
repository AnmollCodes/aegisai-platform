"""
AegisAI — LLMOps Telemetry Privacy & Cryptographic Hashing Engine

Enforces secret-safety, payload size bounds, and deterministic hashing
(canonical SHA-256 for static artifacts, keyed HMAC-SHA256 for operational identifiers).
"""

from __future__ import annotations

import hashlib
import hmac
import json
from enum import StrEnum
from typing import Any

from aegisai.llmops.errors import InvalidTelemetryPayloadError


class TelemetryDataClassification(StrEnum):
    """Classification tiers for data traversing the telemetry pipeline."""

    SAFE_METADATA = "safe_metadata"
    HASHED_IDENTIFIER = "hashed_identifier"
    SENSITIVE = "sensitive"
    SECRET = "secret"  # noqa: S105


# Forbidden keys that must never appear in telemetry attributes
FORBIDDEN_KEY_SUBSTRINGS: tuple[str, ...] = (
    "authorization",
    "bearer",
    "password",
    "secret",
    "api_key",
    "apikey",
    "token",
    "private_key",
    "conn_str",
    "connection_string",
    "db_url",
    "database_url",
    "cookie",
    "set-cookie",
)

# Keys identified as semi-structured operational identifiers to be HMAC-hashed
OPERATIONAL_IDENTIFIER_KEYS: tuple[str, ...] = (
    "user_id",
    "customer_id",
    "query",
    "tool_input",
    "arguments",
    "email",
    "ip_address",
)


class TelemetryHasher:
    """Cryptographic hashing interface for secret-safe telemetry."""

    def __init__(
        self, platform_hmac_secret: bytes | None = None, salt_version: str = "v1"
    ) -> None:
        self._secret = platform_hmac_secret or b"aegisai-telemetry-default-synthetic-secret-key-32b"
        self._salt_version = salt_version

    def hash_static(self, value: str | bytes) -> str:
        """Deterministic SHA-256 for static artifacts, YAML configs, and dataset checksums."""
        data = value.encode("utf-8") if isinstance(value, str) else value
        return hashlib.sha256(data).hexdigest()

    def hmac_operational(
        self, value: str, tenant_id: str | None = None, truncate_len: int = 16
    ) -> str:
        """Keyed HMAC-SHA256 for semi-structured operational arguments.

        Prevents offline rainbow table / dictionary attacks and cross-tenant correlation.
        """
        tenant_scope = tenant_id or "global"
        scoped_key = hmac.new(
            self._secret,
            f"{tenant_scope}:{self._salt_version}".encode(),
            hashlib.sha256,
        ).digest()
        digest = hmac.new(scoped_key, value.encode(), hashlib.sha256).hexdigest()
        return digest[:truncate_len] if truncate_len > 0 else digest


class TelemetryPrivacyNormalizer:
    """Normalizes and bounds telemetry metadata to ensure privacy and prevent memory bloat."""

    MAX_KEYS: int = 50
    MAX_STRING_LENGTH: int = 1000
    MAX_PAYLOAD_BYTES: int = 32_768  # 32 KB limit per attribute dictionary

    def __init__(self, hasher: TelemetryHasher | None = None) -> None:
        self.hasher = hasher or TelemetryHasher()

    def normalize_attributes(
        self,
        attributes: dict[str, Any],
        tenant_id: str | None = None,
        *,
        capture_raw_payloads: bool = False,
    ) -> dict[str, Any]:
        """Normalize, sanitize, and bound an attribute dictionary.

        Args:
            attributes: Raw telemetry attributes.
            tenant_id: Tenant context for HMAC hashing.
            capture_raw_payloads: Debug flag (strictly for non-production tests).

        Returns:
            Sanitized, bound, secret-free dictionary.
        """
        if not attributes:
            return {}

        if len(attributes) > self.MAX_KEYS:
            msg = (
                f"Attribute count ({len(attributes)}) exceeds "
                f"maximum permitted limit ({self.MAX_KEYS})."
            )
            raise InvalidTelemetryPayloadError(msg)

        sanitized: dict[str, Any] = {}

        for k, v in attributes.items():
            k_lower = str(k).lower()

            # 1. Prohibited sensitive key filter
            if any(forbidden in k_lower for forbidden in FORBIDDEN_KEY_SUBSTRINGS):
                sanitized[f"{k}_redacted"] = "[REDACTED_SECRET]"
                continue

            # 2. Operational identifier HMAC transformation
            if not capture_raw_payloads and any(
                ident == k_lower for ident in OPERATIONAL_IDENTIFIER_KEYS
            ):
                if isinstance(v, str):
                    sanitized[f"{k}_hmac"] = self.hasher.hmac_operational(v, tenant_id=tenant_id)
                elif isinstance(v, (dict, list)):
                    dumped = json.dumps(v, sort_keys=True)
                    sanitized[f"{k}_hmac"] = self.hasher.hmac_operational(
                        dumped, tenant_id=tenant_id
                    )
                else:
                    sanitized[k] = v
                continue

            # 3. String length bounding
            if isinstance(v, str):
                if len(v) > self.MAX_STRING_LENGTH:
                    sanitized[k] = v[: self.MAX_STRING_LENGTH] + "...[TRUNCATED]"
                else:
                    sanitized[k] = v
            elif isinstance(v, (int, float, bool)) or v is None:
                sanitized[k] = v
            elif isinstance(v, (dict, list)):
                dumped = json.dumps(v, default=str)
                if len(dumped) > self.MAX_STRING_LENGTH:
                    sanitized[k] = dumped[: self.MAX_STRING_LENGTH] + "...[TRUNCATED]"
                else:
                    sanitized[k] = v
            else:
                sanitized[k] = str(v)[: self.MAX_STRING_LENGTH]

        # 4. Total payload size check
        serialized_size = len(json.dumps(sanitized, default=str).encode("utf-8"))
        if serialized_size > self.MAX_PAYLOAD_BYTES:
            msg = (
                f"Serialized telemetry payload ({serialized_size} bytes) "
                f"exceeds limit ({self.MAX_PAYLOAD_BYTES} bytes)."
            )
            raise InvalidTelemetryPayloadError(msg)

        return sanitized
