"""
AegisAI — Credential Detector

Provides deterministic pattern detection for database URLs, basic-auth URLs,
AWS access keys, and cloud credentials with zero raw secret exposure.
"""

from __future__ import annotations

import re
import unicodedata
from typing import ClassVar

from aegisai.guardrails.detectors.base import (
    DLPDetector,
    DLPFinding,
    FindingType,
    hash_sensitive_value,
)
from aegisai.guardrails.enums import GuardrailSeverity, SubjectType


class CredentialDetector(DLPDetector):
    """Detects database URLs containing credentials, basic-auth URLs, and cloud access keys."""

    DETECTOR_ID: ClassVar[str] = "credential_detector"
    DETECTOR_VERSION: ClassVar[str] = "1.0.0"

    # Deterministic regex patterns for credential formats
    _DB_URL_RE = re.compile(
        r"""(?i)\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|amqp|mssql)(?:\+[a-z0-9_]+)?://[^:\s]+:[^@\s]+@[^\s/]+[^\s]*"""
    )
    _BASIC_AUTH_URL_RE = re.compile(r"""(?i)\bhttps?://[^:\s]+:[^@\s]+@[^\s/]+[^\s]*""")
    _AWS_KEY_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")

    @property
    def detector_id(self) -> str:
        return self.DETECTOR_ID

    @property
    def detector_version(self) -> str:
        return self.DETECTOR_VERSION

    @property
    def supported_finding_types(self) -> list[FindingType]:
        return [
            FindingType.DATABASE_URL,
            FindingType.BASIC_AUTH,
            FindingType.CLOUD_CREDENTIAL,
        ]

    def detect(
        self,
        text: str,
        subject_type: SubjectType,
    ) -> list[DLPFinding]:
        """Scan text and return detected credential findings without raw credentials."""
        if not text:
            return []

        normalized = unicodedata.normalize("NFKC", text)
        findings: list[DLPFinding] = []

        # 1. Database Connection Strings with Credentials
        for match in self._DB_URL_RE.finditer(normalized):
            val = match.group(0)
            findings.append(
                DLPFinding(
                    detector_id=self.DETECTOR_ID,
                    detector_version=self.DETECTOR_VERSION,
                    finding_type=FindingType.DATABASE_URL,
                    severity=GuardrailSeverity.CRITICAL,
                    confidence=1.0,
                    subject_type=subject_type,
                    start_offset=match.start(),
                    end_offset=match.end(),
                    value_hash=hash_sensitive_value(val),
                    metadata={"scheme": val.split("://")[0]},
                )
            )

        # 2. Basic Auth URLs (HTTP / HTTPS)
        for match in self._BASIC_AUTH_URL_RE.finditer(normalized):
            val = match.group(0)
            findings.append(
                DLPFinding(
                    detector_id=self.DETECTOR_ID,
                    detector_version=self.DETECTOR_VERSION,
                    finding_type=FindingType.BASIC_AUTH,
                    severity=GuardrailSeverity.HIGH,
                    confidence=1.0,
                    subject_type=subject_type,
                    start_offset=match.start(),
                    end_offset=match.end(),
                    value_hash=hash_sensitive_value(val),
                    metadata={"protocol": "http_basic_auth"},
                )
            )

        # 3. AWS Access Key IDs
        for match in self._AWS_KEY_RE.finditer(normalized):
            val = match.group(0)
            findings.append(
                DLPFinding(
                    detector_id=self.DETECTOR_ID,
                    detector_version=self.DETECTOR_VERSION,
                    finding_type=FindingType.CLOUD_CREDENTIAL,
                    severity=GuardrailSeverity.CRITICAL,
                    confidence=1.0,
                    subject_type=subject_type,
                    start_offset=match.start(),
                    end_offset=match.end(),
                    value_hash=hash_sensitive_value(val),
                    metadata={"provider": "aws"},
                )
            )

        return findings
