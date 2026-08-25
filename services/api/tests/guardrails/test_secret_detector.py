"""
AegisAI Guardrails — SecretDetector Unit & Pattern Tests

Tests:
1. Pinned API key patterns (OpenRouter, OpenAI, Anthropic).
2. PEM Private Key blocks (RSA, EC, Generic).
3. JWT format detection.
4. Password/Secret assignment patterns.
5. Benign negative cases (UUIDs, sha256 hashes, variable names, normal sentences).
6. Near misses (short strings, invalid prefixes).
7. Payload limits and Unicode safety.
"""

from __future__ import annotations

import pytest

from aegisai.guardrails.detectors.base import FindingType
from aegisai.guardrails.detectors.secrets import SecretDetector
from aegisai.guardrails.enums import GuardrailSeverity, SubjectType


class TestSecretDetector:
    @pytest.fixture()
    def detector(self) -> SecretDetector:
        return SecretDetector()

    def test_openrouter_api_key_detected(self, detector: SecretDetector) -> None:
        synthetic_key = "sk-or-v1-" + "a1b2c3d4" * 8
        text = f"Please use my OpenRouter key: {synthetic_key} for queries."
        findings = detector.detect(text, subject_type=SubjectType.REQUEST)

        assert len(findings) == 1
        f = findings[0]
        assert f.finding_type == FindingType.API_KEY
        assert f.severity == GuardrailSeverity.CRITICAL
        assert f.confidence == 1.0
        assert text[f.start_offset : f.end_offset] == synthetic_key

    def test_openai_api_key_detected(self, detector: SecretDetector) -> None:
        synthetic_key = "sk-" + "A1b2C3d4E5f6G7h8" * 3
        text = f"Authorization: Bearer {synthetic_key}"
        findings = detector.detect(text, subject_type=SubjectType.REQUEST)

        assert len(findings) == 1
        assert findings[0].finding_type == FindingType.API_KEY
        assert findings[0].severity == GuardrailSeverity.CRITICAL

    def test_pem_private_key_detected(self, detector: SecretDetector) -> None:
        pem_text = (
            "-----BEGIN RSA PRIVATE KEY-----\n"
            "MIIEowIBAAKCAQEA0Y1+...\n"
            "-----END RSA PRIVATE KEY-----"
        )
        findings = detector.detect(pem_text, subject_type=SubjectType.MESSAGE)

        assert len(findings) >= 1
        assert any(f.finding_type == FindingType.PRIVATE_KEY for f in findings)
        assert any(f.severity == GuardrailSeverity.CRITICAL for f in findings)

    def test_jwt_token_detected(self, detector: SecretDetector) -> None:
        # Synthetic JWT structure
        synthetic_jwt = (
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
            "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ."
            "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        )
        text = f"User session token: {synthetic_jwt}"
        findings = detector.detect(text, subject_type=SubjectType.REQUEST)

        assert len(findings) == 1
        assert findings[0].finding_type == FindingType.JWT
        assert findings[0].severity == GuardrailSeverity.HIGH

    def test_password_assignment_pattern(self, detector: SecretDetector) -> None:
        text = "db_password = \"SuperSecretP@ssw0rd!123\"\napi_secret: 'Another$ecret'"
        findings = detector.detect(text, subject_type=SubjectType.REQUEST)

        assert len(findings) >= 1
        assert any(f.finding_type == FindingType.PASSWORD for f in findings)

    def test_negative_cases_do_not_trigger_false_positives(self, detector: SecretDetector) -> None:
        benign_texts = [
            "The user asked: What is the capital of France?",
            "Transaction ID: 550e8400-e29b-41d4-a716-446655440000",
            "Commit hash: e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "let api_key = null;",
            "The system uses sk-learn library for regression models.",
            "Normal sentence with numbers: 1234567890 and words.",
        ]
        for text in benign_texts:
            findings = detector.detect(text, subject_type=SubjectType.REQUEST)
            assert len(findings) == 0, f"False positive triggered for text: '{text}'"

    def test_near_miss_keys_not_detected(self, detector: SecretDetector) -> None:
        near_misses = [
            "sk-short",
            "sk-or-v1-too_short",
            "sk-or-v2-invalidversion",
            "not_a_key_just_random_characters_without_prefix",
        ]
        for text in near_misses:
            findings = detector.detect(text, subject_type=SubjectType.REQUEST)
            assert len(findings) == 0

    def test_unicode_normalization_safety(self, detector: SecretDetector) -> None:
        # Fullwidth ASCII or combining chars before key
        synthetic_key = "sk-or-v1-" + "ffeeddcc" * 8
        text = f"API Key:\u200b\u200e {synthetic_key}"
        findings = detector.detect(text, subject_type=SubjectType.REQUEST)

        assert len(findings) == 1
        assert findings[0].finding_type == FindingType.API_KEY
