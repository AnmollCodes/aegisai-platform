"""
AegisAI Guardrails — DLP Domain Models & Finding Contracts Unit Tests

Tests:
1. FindingType enum values (secrets, credentials, PII).
2. DLPFinding model validation, immutability, and offset constraints.
3. Secret-safe SHA-256 hashing helper (zero raw secret storage).
4. Finding serialization contains only hashes and metadata, never raw secret text.
"""

from __future__ import annotations

import json
import uuid

import pytest
from pydantic import ValidationError

from aegisai.guardrails.detectors.base import (
    DLPFinding,
    FindingCategory,
    FindingType,
    hash_sensitive_value,
)
from aegisai.guardrails.enums import GuardrailSeverity, SubjectType


class TestFindingTypesAndCategories:
    def test_secret_finding_types(self) -> None:
        assert FindingType.API_KEY == "api_key"
        assert FindingType.AUTH_TOKEN == "auth_token"
        assert FindingType.JWT == "jwt"
        assert FindingType.PRIVATE_KEY == "private_key"
        assert FindingType.SECRET == "secret"
        assert FindingType.PASSWORD == "password"

    def test_credential_finding_types(self) -> None:
        assert FindingType.DATABASE_URL == "database_url"
        assert FindingType.CLOUD_CREDENTIAL == "cloud_credential"
        assert FindingType.BASIC_AUTH == "basic_auth"
        assert FindingType.SSH_CREDENTIAL == "ssh_credential"

    def test_pii_finding_types(self) -> None:
        assert FindingType.EMAIL == "email"
        assert FindingType.PHONE == "phone"
        assert FindingType.IP_ADDRESS == "ip_address"
        assert FindingType.CREDIT_CARD == "credit_card"
        assert FindingType.NATIONAL_ID == "national_id"

    def test_category_lookup(self) -> None:
        assert FindingType.API_KEY.category == FindingCategory.SECRET
        assert FindingType.DATABASE_URL.category == FindingCategory.CREDENTIAL
        assert FindingType.EMAIL.category == FindingCategory.PII


class TestSecretSafeHashing:
    def test_hash_sensitive_value_is_deterministic(self) -> None:
        # Synthetic keys, built at runtime so no key-shaped text is stored in the repo.
        raw_secret_1 = "sk-or-v1-" + "0a1b2c3d" * 8
        raw_secret_2 = "sk-or-v1-" + "0a1b2c3d" * 8
        different_secret = "sk-or-v1-" + "4e5f6a7b" * 8

        h1 = hash_sensitive_value(raw_secret_1)
        h2 = hash_sensitive_value(raw_secret_2)
        h3 = hash_sensitive_value(different_secret)

        assert len(h1) == 64  # SHA-256 hex digest
        assert h1 == h2
        assert h1 != h3
        assert raw_secret_1 not in h1

    def test_empty_string_hash(self) -> None:
        h = hash_sensitive_value("")
        assert len(h) == 64


class TestDLPFindingModel:
    def test_valid_finding_creation(self) -> None:
        finding = DLPFinding(
            detector_id="secret_detector",
            detector_version="1.0.0",
            finding_type=FindingType.API_KEY,
            severity=GuardrailSeverity.CRITICAL,
            confidence=1.0,
            subject_type=SubjectType.MESSAGE,
            start_offset=10,
            end_offset=83,
            value_hash="a" * 64,
            redaction_available=True,
            metadata={"rule_id": "openrouter_api_key_regex"},
        )
        assert finding.finding_type == FindingType.API_KEY
        assert finding.severity == GuardrailSeverity.CRITICAL
        assert finding.start_offset == 10
        assert finding.end_offset == 83
        assert len(finding.finding_id) > 0
        assert uuid.UUID(finding.finding_id)

    def test_finding_immutability(self) -> None:
        finding = DLPFinding(
            detector_id="secret_detector",
            detector_version="1.0.0",
            finding_type=FindingType.JWT,
            severity=GuardrailSeverity.HIGH,
            confidence=0.95,
            subject_type=SubjectType.REQUEST,
            start_offset=0,
            end_offset=100,
            value_hash="b" * 64,
        )
        with pytest.raises(ValidationError):
            finding.finding_type = FindingType.EMAIL  # type: ignore[misc]

    def test_invalid_offsets_rejected(self) -> None:
        with pytest.raises(ValidationError):
            DLPFinding(
                detector_id="secret_detector",
                detector_version="1.0.0",
                finding_type=FindingType.API_KEY,
                severity=GuardrailSeverity.HIGH,
                confidence=1.0,
                subject_type=SubjectType.REQUEST,
                start_offset=50,
                end_offset=20,  # end_offset < start_offset is invalid
                value_hash="c" * 64,
            )

    def test_serialization_contains_zero_raw_secrets(self) -> None:
        raw_secret = "sensitive_password_12345"
        finding = DLPFinding(
            detector_id="credential_detector",
            detector_version="1.0.0",
            finding_type=FindingType.PASSWORD,
            severity=GuardrailSeverity.HIGH,
            confidence=0.9,
            subject_type=SubjectType.MESSAGE,
            start_offset=5,
            end_offset=29,
            value_hash=hash_sensitive_value(raw_secret),
            metadata={"rule_id": "password_assignment_pattern"},
        )
        json_str = finding.model_dump_json()
        parsed = json.loads(json_str)

        assert raw_secret not in json_str
        assert parsed["value_hash"] == hash_sensitive_value(raw_secret)
        assert parsed["finding_type"] == "password"
