"""
AegisAI — PII Detector

Provides deterministic pattern detection for emails, phone numbers,
credit card numbers (with Luhn checksum validation), and IP addresses.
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


def luhn_check(number_str: str) -> bool:
    """Validate credit card number using Luhn checksum algorithm (Mod 10)."""
    clean_digits = [int(c) for c in number_str if c.isdigit()]
    if len(clean_digits) < 13 or len(clean_digits) > 19:
        return False

    checksum = 0
    reverse_digits = clean_digits[::-1]

    for idx, digit in enumerate(reverse_digits):
        if idx % 2 == 1:
            doubled = digit * 2
            checksum += doubled - 9 if doubled > 9 else doubled
        else:
            checksum += digit

    return checksum % 10 == 0


class PIIDetector(DLPDetector):
    """Detects personally identifiable information (emails, phones, credit cards, IPs)."""

    DETECTOR_ID: ClassVar[str] = "pii_detector"
    DETECTOR_VERSION: ClassVar[str] = "1.0.0"

    _EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
    _PHONE_RE = re.compile(
        r"""(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,5}\)|\d{2,5})[\s.-]\d{3,5}(?:[\s.-]\d{3,5})+\b|(?:\+\d{1,3}[\s.-]?)?\(\d{2,5}\)[\s.-]?\d{3,5}[\s.-]?\d{3,5}\b"""
    )
    _CREDIT_CARD_CANDIDATE_RE = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{1,4}\b|\b\d{13,19}\b")
    _IPV4_RE = re.compile(
        r"\b(?:(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\b(?![a-zA-Z0-9_\-])"
    )
    _VERSION_PREFIX_RE = re.compile(r"\b(?:version|ver|v)\s*[:=]?\s*$", re.IGNORECASE)

    @property
    def detector_id(self) -> str:
        return self.DETECTOR_ID

    @property
    def detector_version(self) -> str:
        return self.DETECTOR_VERSION

    @property
    def supported_finding_types(self) -> list[FindingType]:
        return [
            FindingType.EMAIL,
            FindingType.PHONE,
            FindingType.CREDIT_CARD,
            FindingType.IP_ADDRESS,
        ]

    def detect(
        self,
        text: str,
        subject_type: SubjectType,
    ) -> list[DLPFinding]:
        """Scan text and return detected PII findings without storing raw PII."""
        if not text:
            return []

        normalized = unicodedata.normalize("NFKC", text)
        findings: list[DLPFinding] = []

        # 1. Emails
        for match in self._EMAIL_RE.finditer(normalized):
            val = match.group(0)
            start_pos = match.start()
            # Filter out basic-auth URL credentials (e.g. 'https://user:pass@host')
            prefix_window = normalized[max(0, start_pos - 30) : start_pos]
            if "://" in prefix_window and ":" in prefix_window:
                continue
            findings.append(
                DLPFinding(
                    detector_id=self.DETECTOR_ID,
                    detector_version=self.DETECTOR_VERSION,
                    finding_type=FindingType.EMAIL,
                    severity=GuardrailSeverity.MEDIUM,
                    confidence=1.0,
                    subject_type=subject_type,
                    start_offset=match.start(),
                    end_offset=match.end(),
                    value_hash=hash_sensitive_value(val),
                    metadata={"type": "email_address"},
                )
            )

        # 2. Credit Cards with Luhn Check
        for match in self._CREDIT_CARD_CANDIDATE_RE.finditer(normalized):
            val = match.group(0)
            digits_only = "".join(c for c in val if c.isdigit())
            if len(digits_only) >= 13 and luhn_check(digits_only):
                findings.append(
                    DLPFinding(
                        detector_id=self.DETECTOR_ID,
                        detector_version=self.DETECTOR_VERSION,
                        finding_type=FindingType.CREDIT_CARD,
                        severity=GuardrailSeverity.CRITICAL,
                        confidence=1.0,
                        subject_type=subject_type,
                        start_offset=match.start(),
                        end_offset=match.end(),
                        value_hash=hash_sensitive_value(val),
                        metadata={"digits_count": len(digits_only)},
                    )
                )

        # 3. Phone Numbers
        for match in self._PHONE_RE.finditer(normalized):
            val = match.group(0)
            digits_only = "".join(c for c in val if c.isdigit())
            if 7 <= len(digits_only) <= 15 and not any(
                f.start_offset <= match.start() and f.end_offset >= match.end() for f in findings
            ):
                findings.append(
                    DLPFinding(
                        detector_id=self.DETECTOR_ID,
                        detector_version=self.DETECTOR_VERSION,
                        finding_type=FindingType.PHONE,
                        severity=GuardrailSeverity.MEDIUM,
                        confidence=0.85,
                        subject_type=subject_type,
                        start_offset=match.start(),
                        end_offset=match.end(),
                        value_hash=hash_sensitive_value(val),
                        metadata={"digits_count": len(digits_only)},
                    )
                )

        # 4. IP Addresses (IPv4)
        for match in self._IPV4_RE.finditer(normalized):
            val = match.group(0)
            start_pos = match.start()
            # Avoid matching version numbers (e.g. 'v1.2.3.4' or 'version: 1.2.3.4')
            prefix_window = normalized[max(0, start_pos - 15) : start_pos]
            if self._VERSION_PREFIX_RE.search(prefix_window):
                continue
            findings.append(
                DLPFinding(
                    detector_id=self.DETECTOR_ID,
                    detector_version=self.DETECTOR_VERSION,
                    finding_type=FindingType.IP_ADDRESS,
                    severity=GuardrailSeverity.LOW,
                    confidence=0.95,
                    subject_type=subject_type,
                    start_offset=match.start(),
                    end_offset=match.end(),
                    value_hash=hash_sensitive_value(val),
                    metadata={"ip_version": "ipv4"},
                )
            )

        return findings
