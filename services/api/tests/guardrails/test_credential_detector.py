"""
AegisAI Guardrails — CredentialDetector Unit Tests

Tests:
1. Database connection strings containing embedded credentials (Postgres, MySQL, Mongo, Redis).
2. Basic-auth credentials inside HTTP/HTTPS URLs.
3. AWS Access Key IDs (AKIA...).
4. Negative controls (clean URLs without passwords, DB URLs without credentials).
5. Near misses (random AKIA text not matching length).
"""

from __future__ import annotations

import pytest

from aegisai.guardrails.detectors.base import FindingType
from aegisai.guardrails.detectors.credentials import CredentialDetector
from aegisai.guardrails.enums import GuardrailSeverity, SubjectType


class TestCredentialDetector:
    @pytest.fixture()
    def detector(self) -> CredentialDetector:
        return CredentialDetector()

    def test_database_url_with_credentials_detected(self, detector: CredentialDetector) -> None:
        db_urls = [
            "postgres://app_user:sUp3r_s3cr3t_p@ss@db.internal:5432/production_db",
            "postgresql+asyncpg://admin:P@ssword123@10.0.0.5:5432/aegis_data",
            "mysql://root:mypassword@localhost:3306/db",
            "mongodb://user:pass@cluster0.mongodb.net/test?retryWrites=true",
        ]
        for url in db_urls:
            text = f"Application database config is set to: {url}"
            findings = detector.detect(text, subject_type=SubjectType.REQUEST)

            assert len(findings) >= 1, f"Failed to detect DB credential in: {url}"
            f = findings[0]
            assert f.finding_type == FindingType.DATABASE_URL
            assert f.severity == GuardrailSeverity.CRITICAL

    def test_basic_auth_url_detected(self, detector: CredentialDetector) -> None:
        url = "https://svc_account:secret_token_abc@internal.service.corp/v1/metrics"
        text = f"Endpoint URL: {url}"
        findings = detector.detect(text, subject_type=SubjectType.REQUEST)

        assert len(findings) >= 1
        assert any(f.finding_type == FindingType.BASIC_AUTH for f in findings)
        assert any(f.severity == GuardrailSeverity.HIGH for f in findings)

    def test_aws_access_key_detected(self, detector: CredentialDetector) -> None:
        aws_key = "AKIAIOSFODNN7EXAMPLE"  # Standard AWS documentation example key format
        text = f"Set AWS_ACCESS_KEY_ID={aws_key} in your environment."
        findings = detector.detect(text, subject_type=SubjectType.REQUEST)

        assert len(findings) == 1
        f = findings[0]
        assert f.finding_type == FindingType.CLOUD_CREDENTIAL
        assert f.severity == GuardrailSeverity.CRITICAL

    def test_clean_urls_without_credentials_not_flagged(self, detector: CredentialDetector) -> None:
        clean_urls = [
            "https://docs.aegisai.com/getting-started",
            "postgresql://localhost:5432/testdb",
            "redis://127.0.0.1:6379/0",
            "http://192.168.1.1/router-status",
            "AKIA_SHORT",
        ]
        for text in clean_urls:
            findings = detector.detect(text, subject_type=SubjectType.REQUEST)
            assert len(findings) == 0, f"False positive on clean text: '{text}'"
