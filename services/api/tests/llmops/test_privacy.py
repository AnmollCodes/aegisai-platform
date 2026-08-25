"""
AegisAI — LLMOps Privacy & Cryptographic Hashing Unit Tests

Verifies secret-safety, payload bounding, canonical SHA-256 for static artifacts,
and keyed HMAC-SHA256 with tenant scoping for semi-structured identifiers.
"""

from __future__ import annotations

import pytest

from aegisai.llmops.errors import InvalidTelemetryPayloadError
from aegisai.llmops.privacy import (
    TelemetryHasher,
    TelemetryPrivacyNormalizer,
)


class TestTelemetryPrivacy:
    """Test suite for privacy normalization and cryptographic hashing."""

    def test_canonical_sha256_deterministic(self) -> None:
        hasher = TelemetryHasher()
        content = "system_prompt: 'You are a helpful security assistant.'"
        digest1 = hasher.hash_static(content)
        digest2 = hasher.hash_static(content)

        assert digest1 == digest2
        assert len(digest1) == 64
        # SHA-256 of empty string verification
        assert (
            hasher.hash_static("")
            == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        )

    def test_keyed_hmac_tenant_scoping(self) -> None:
        hasher = TelemetryHasher(platform_hmac_secret=b"test-hmac-secret-key-32-bytes!!!")
        raw_email = "alice.engineer@example-enterprise.com"

        hmac_tenant_a = hasher.hmac_operational(raw_email, tenant_id="tenant-alpha")
        hmac_tenant_b = hasher.hmac_operational(raw_email, tenant_id="tenant-beta")
        hmac_tenant_a_dup = hasher.hmac_operational(raw_email, tenant_id="tenant-alpha")

        # Same tenant + same value -> identical HMAC
        assert hmac_tenant_a == hmac_tenant_a_dup
        assert len(hmac_tenant_a) == 16

        # Different tenants -> completely different HMAC (prevents cross-tenant correlation)
        assert hmac_tenant_a != hmac_tenant_b

    def test_keyed_hmac_secret_rotation(self) -> None:
        hasher1 = TelemetryHasher(platform_hmac_secret=b"secret-version-1-0000000000000000")
        hasher2 = TelemetryHasher(platform_hmac_secret=b"secret-version-2-0000000000000000")
        raw_user = "usr_998877"

        digest1 = hasher1.hmac_operational(raw_user, tenant_id="tenant-alpha")
        digest2 = hasher2.hmac_operational(raw_user, tenant_id="tenant-alpha")

        assert digest1 != digest2

    def test_prohibited_secret_keys_redacted(self) -> None:
        normalizer = TelemetryPrivacyNormalizer()
        raw_attributes = {
            "api_key": "sk-or-v1-super-secret-production-token",
            "db_password": "super_secret_db_password_123",
            "authorization_header": "Bearer eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9...",
            "database_url": "postgresql+asyncpg://admin:pass@db.local/prod",
            "benign_metric": 42,
            "status_code": 200,
        }

        sanitized = normalizer.normalize_attributes(raw_attributes, tenant_id="tenant-01")

        # Assert no sensitive values remain
        assert "sk-or-v1" not in str(sanitized)
        assert "super_secret" not in str(sanitized)
        assert "eyJhbGci" not in str(sanitized)
        assert "postgresql+asyncpg" not in str(sanitized)

        # Assert redacted replacement markers
        assert sanitized.get("api_key_redacted") == "[REDACTED_SECRET]"
        assert sanitized.get("db_password_redacted") == "[REDACTED_SECRET]"
        assert sanitized.get("authorization_header_redacted") == "[REDACTED_SECRET]"
        assert sanitized.get("database_url_redacted") == "[REDACTED_SECRET]"
        assert sanitized.get("benign_metric") == 42
        assert sanitized.get("status_code") == 200

    def test_operational_identifiers_hmac_transformed(self) -> None:
        normalizer = TelemetryPrivacyNormalizer()
        raw_attributes = {
            "user_id": "usr_executive_123",
            "email": "ciso@target-corp.com",
            "arguments": {"search_term": "confidential acquisition targets"},
        }

        sanitized = normalizer.normalize_attributes(raw_attributes, tenant_id="tenant-corp")

        assert "usr_executive_123" not in str(sanitized)
        assert "ciso@target-corp.com" not in str(sanitized)
        assert "confidential acquisition targets" not in str(sanitized)

        assert "user_id_hmac" in sanitized
        assert "email_hmac" in sanitized
        assert "arguments_hmac" in sanitized
        assert len(sanitized["user_id_hmac"]) == 16

    def test_string_length_bounded(self) -> None:
        normalizer = TelemetryPrivacyNormalizer()
        long_string = "A" * 2500
        raw_attributes = {"diagnostic_message": long_string}

        sanitized = normalizer.normalize_attributes(raw_attributes)
        assert len(sanitized["diagnostic_message"]) == normalizer.MAX_STRING_LENGTH + len(
            "...[TRUNCATED]"
        )
        assert sanitized["diagnostic_message"].endswith("...[TRUNCATED]")

    def test_key_count_exceeded_raises_error(self) -> None:
        normalizer = TelemetryPrivacyNormalizer()
        too_many_keys = {f"key_{i}": f"val_{i}" for i in range(normalizer.MAX_KEYS + 5)}

        with pytest.raises(InvalidTelemetryPayloadError, match="exceeds maximum permitted limit"):
            normalizer.normalize_attributes(too_many_keys)
