"""
AegisAI — Secret Detector

Provides deterministic pattern detection for API keys, private keys, JWTs,
and password assignments with zero raw secret exposure.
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


class SecretDetector(DLPDetector):
    """Detects API keys, cryptographic private keys, JWTs, and secret assignments."""

    DETECTOR_ID: ClassVar[str] = "secret_detector"
    DETECTOR_VERSION: ClassVar[str] = "1.0.0"

    # Compiled deterministic regex patterns with explicit boundaries
    _OPENROUTER_KEY_RE = re.compile(r"\bsk-or-v1-[a-f0-9]{64}\b")
    _OPENAI_KEY_RE = re.compile(r"\bsk-[a-zA-Z0-9]{20,64}\b")
    _ANTHROPIC_KEY_RE = re.compile(r"\bsk-ant-[a-zA-Z0-9_\-]{80,120}\b")
    _PEM_PRIVATE_KEY_RE = re.compile(
        r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----[\s\S]*?-----END (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"  # noqa: E501
    )
    _JWT_RE = re.compile(
        r"\bey[A-Za-z0-9\-_=]{10,}\.[A-Za-z0-9\-_=]{10,}\.[A-Za-z0-9\-_.+/=]{10,}\b"
    )
    _PASSWORD_ASSIGN_RE = re.compile(
        r"""(?i)\b(?:password|passwd|api_secret|secret_key|client_secret)\s*[:=]\s*["']([^"']{6,})["']"""
    )

    @property
    def detector_id(self) -> str:
        return self.DETECTOR_ID

    @property
    def detector_version(self) -> str:
        return self.DETECTOR_VERSION

    @property
    def supported_finding_types(self) -> list[FindingType]:
        return [
            FindingType.API_KEY,
            FindingType.PRIVATE_KEY,
            FindingType.JWT,
            FindingType.PASSWORD,
            FindingType.SECRET,
        ]

    def detect(
        self,
        text: str,
        subject_type: SubjectType,
    ) -> list[DLPFinding]:
        """Scan text and return detected secret findings without storing raw secrets."""
        if not text:
            return []

        # Safe normalization without mutating character offsets of original ASCII
        normalized = unicodedata.normalize("NFKC", text)
        findings: list[DLPFinding] = []

        # 1. OpenRouter API Keys
        for match in self._OPENROUTER_KEY_RE.finditer(normalized):
            val = match.group(0)
            findings.append(
                DLPFinding(
                    detector_id=self.DETECTOR_ID,
                    detector_version=self.DETECTOR_VERSION,
                    finding_type=FindingType.API_KEY,
                    severity=GuardrailSeverity.CRITICAL,
                    confidence=1.0,
                    subject_type=subject_type,
                    start_offset=match.start(),
                    end_offset=match.end(),
                    value_hash=hash_sensitive_value(val),
                    metadata={"provider": "openrouter"},
                )
            )

        # 2. OpenAI API Keys
        for match in self._OPENAI_KEY_RE.finditer(normalized):
            val = match.group(0)
            # Exclude OpenRouter keys if overlap
            if not val.startswith("sk-or-v1-"):
                findings.append(
                    DLPFinding(
                        detector_id=self.DETECTOR_ID,
                        detector_version=self.DETECTOR_VERSION,
                        finding_type=FindingType.API_KEY,
                        severity=GuardrailSeverity.CRITICAL,
                        confidence=1.0,
                        subject_type=subject_type,
                        start_offset=match.start(),
                        end_offset=match.end(),
                        value_hash=hash_sensitive_value(val),
                        metadata={"provider": "openai"},
                    )
                )

        # 3. Anthropic API Keys
        for match in self._ANTHROPIC_KEY_RE.finditer(normalized):
            val = match.group(0)
            findings.append(
                DLPFinding(
                    detector_id=self.DETECTOR_ID,
                    detector_version=self.DETECTOR_VERSION,
                    finding_type=FindingType.API_KEY,
                    severity=GuardrailSeverity.CRITICAL,
                    confidence=1.0,
                    subject_type=subject_type,
                    start_offset=match.start(),
                    end_offset=match.end(),
                    value_hash=hash_sensitive_value(val),
                    metadata={"provider": "anthropic"},
                )
            )

        # 4. PEM Private Keys
        for match in self._PEM_PRIVATE_KEY_RE.finditer(normalized):
            val = match.group(0)
            findings.append(
                DLPFinding(
                    detector_id=self.DETECTOR_ID,
                    detector_version=self.DETECTOR_VERSION,
                    finding_type=FindingType.PRIVATE_KEY,
                    severity=GuardrailSeverity.CRITICAL,
                    confidence=1.0,
                    subject_type=subject_type,
                    start_offset=match.start(),
                    end_offset=match.end(),
                    value_hash=hash_sensitive_value(val),
                    metadata={"format": "pem"},
                )
            )

        # 5. JWT Tokens
        for match in self._JWT_RE.finditer(normalized):
            val = match.group(0)
            findings.append(
                DLPFinding(
                    detector_id=self.DETECTOR_ID,
                    detector_version=self.DETECTOR_VERSION,
                    finding_type=FindingType.JWT,
                    severity=GuardrailSeverity.HIGH,
                    confidence=0.95,
                    subject_type=subject_type,
                    start_offset=match.start(),
                    end_offset=match.end(),
                    value_hash=hash_sensitive_value(val),
                    metadata={"format": "jwt"},
                )
            )

        # 6. Password Assignments
        for match in self._PASSWORD_ASSIGN_RE.finditer(normalized):
            # Target the captured secret string value span
            secret_val = match.group(1)
            start_span = match.start(1)
            end_span = match.end(1)
            findings.append(
                DLPFinding(
                    detector_id=self.DETECTOR_ID,
                    detector_version=self.DETECTOR_VERSION,
                    finding_type=FindingType.PASSWORD,
                    severity=GuardrailSeverity.HIGH,
                    confidence=0.90,
                    subject_type=subject_type,
                    start_offset=start_span,
                    end_offset=end_span,
                    value_hash=hash_sensitive_value(secret_val),
                    metadata={"pattern": "assignment"},
                )
            )

        return findings
