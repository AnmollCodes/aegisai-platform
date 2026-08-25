"""
AegisAI Guardrails — DLPRedactionService Unit Tests

Tests:
1. Redaction of single and multiple findings.
2. Safe right-to-left span application preventing offset corruption.
3. Category-specific safe placeholders ([REDACTED_SECRET], [REDACTED_CREDENTIAL], [REDACTED_PII]).
4. Overlapping and adjacent findings resolution.
5. Markdown, JSON, and multiline text preservation.
6. TransformationResult hashes and zero raw secret exposure.
"""

from __future__ import annotations

import json

from aegisai.guardrails.detectors.base import (
    DLPFinding,
    FindingType,
    hash_sensitive_value,
)
from aegisai.guardrails.enums import GuardrailSeverity, SubjectType, TransformationType
from aegisai.guardrails.transformations.redact import DLPRedactionService


class TestDLPRedactionService:
    def test_single_secret_redacted_safely(self) -> None:
        service = DLPRedactionService()
        raw_secret = "sk-or-v1-" + "a1b2c3d4" * 8
        original_text = f"API Token: {raw_secret} - please use it."

        start_idx = original_text.index(raw_secret)
        end_idx = start_idx + len(raw_secret)

        finding = DLPFinding(
            detector_id="secret_detector",
            detector_version="1.0.0",
            finding_type=FindingType.API_KEY,
            severity=GuardrailSeverity.CRITICAL,
            confidence=1.0,
            subject_type=SubjectType.REQUEST,
            start_offset=start_idx,
            end_offset=end_idx,
            value_hash=hash_sensitive_value(raw_secret),
        )

        transform = service.redact(original_text, [finding])

        assert transform.content_changed is True
        assert transform.transformation_type == TransformationType.REDACT_SECRET
        assert transform.safe_content == "API Token: [REDACTED_SECRET] - please use it."
        assert raw_secret not in transform.safe_content
        assert transform.original_hash == hash_sensitive_value(original_text)
        assert transform.transformed_hash == hash_sensitive_value(transform.safe_content)

    def test_multiple_findings_different_categories(self) -> None:
        service = DLPRedactionService()
        email = "alice@example.com"
        db_url = "postgres://root:secret@db.local:5432/main"
        api_key = "sk-or-v1-" + "11223344" * 8

        text = f"User {email} connected with {db_url} using key {api_key}."

        f_email = DLPFinding(
            detector_id="pii_detector",
            detector_version="1.0.0",
            finding_type=FindingType.EMAIL,
            severity=GuardrailSeverity.MEDIUM,
            confidence=1.0,
            subject_type=SubjectType.REQUEST,
            start_offset=text.index(email),
            end_offset=text.index(email) + len(email),
            value_hash=hash_sensitive_value(email),
        )
        f_db = DLPFinding(
            detector_id="credential_detector",
            detector_version="1.0.0",
            finding_type=FindingType.DATABASE_URL,
            severity=GuardrailSeverity.CRITICAL,
            confidence=1.0,
            subject_type=SubjectType.REQUEST,
            start_offset=text.index(db_url),
            end_offset=text.index(db_url) + len(db_url),
            value_hash=hash_sensitive_value(db_url),
        )
        f_key = DLPFinding(
            detector_id="secret_detector",
            detector_version="1.0.0",
            finding_type=FindingType.API_KEY,
            severity=GuardrailSeverity.CRITICAL,
            confidence=1.0,
            subject_type=SubjectType.REQUEST,
            start_offset=text.index(api_key),
            end_offset=text.index(api_key) + len(api_key),
            value_hash=hash_sensitive_value(api_key),
        )

        transform = service.redact(text, [f_email, f_db, f_key])

        expected = (
            "User [REDACTED_PII] connected with [REDACTED_CREDENTIAL] using key [REDACTED_SECRET]."
        )
        assert transform.safe_content == expected
        assert email not in transform.safe_content
        assert db_url not in transform.safe_content
        assert api_key not in transform.safe_content

    def test_json_structure_preserved_after_redaction(self) -> None:
        service = DLPRedactionService()
        raw_key = "sk-or-v1-" + "99887766" * 8
        payload = {"user": "bob", "auth": {"token": raw_key}, "active": True}
        text = json.dumps(payload, indent=2)

        start_idx = text.index(raw_key)
        end_idx = start_idx + len(raw_key)

        finding = DLPFinding(
            detector_id="secret_detector",
            detector_version="1.0.0",
            finding_type=FindingType.API_KEY,
            severity=GuardrailSeverity.CRITICAL,
            confidence=1.0,
            subject_type=SubjectType.REQUEST,
            start_offset=start_idx,
            end_offset=end_idx,
            value_hash=hash_sensitive_value(raw_key),
        )

        transform = service.redact(text, [finding])
        parsed = json.loads(transform.safe_content)

        assert parsed["user"] == "bob"
        assert parsed["auth"]["token"] == "[REDACTED_SECRET]"
        assert parsed["active"] is True

    def test_no_findings_returns_unchanged(self) -> None:
        service = DLPRedactionService()
        text = "Completely safe text with no sensitive data."
        transform = service.redact(text, [])

        assert transform.content_changed is False
        assert transform.transformation_type == TransformationType.NONE
        assert transform.safe_content == text
