"""
AegisAI Guardrails — PIIDetector Unit Tests

Tests:
1. Email address pattern matching.
2. Phone number matching (E.164 & standard phone formats).
3. Credit Card detection with Luhn checksum validation.
4. IP address detection (IPv4 / IPv6).
5. Benign negative controls (dates, version numbers, prices, timestamps, zip codes).
"""

from __future__ import annotations

import pytest

from aegisai.guardrails.detectors.base import FindingType
from aegisai.guardrails.detectors.pii import PIIDetector, luhn_check
from aegisai.guardrails.enums import GuardrailSeverity, SubjectType


class TestLuhnChecksum:
    def test_valid_luhn_credit_cards(self) -> None:
        # Standard synthetic Luhn test numbers
        assert luhn_check("4532015112830366") is True  # Visa test number
        assert luhn_check("5425233430109903") is True  # Mastercard test number
        assert luhn_check("378282246310005") is True  # Amex test number

    def test_invalid_luhn_sequences(self) -> None:
        assert luhn_check("4532015112830367") is False
        assert luhn_check("1234567812345671") is False
        assert luhn_check("0000000000000001") is False


class TestPIIDetector:
    @pytest.fixture()
    def detector(self) -> PIIDetector:
        return PIIDetector()

    def test_email_addresses_detected(self, detector: PIIDetector) -> None:
        emails = [
            "alice.smith@example.com",
            "contact_support+urgent@my-company.co.uk",
            "dev.ops123@sub.domain.org",
        ]
        for email in emails:
            text = f"Send invoice to {email} immediately."
            findings = detector.detect(text, subject_type=SubjectType.REQUEST)

            assert len(findings) >= 1, f"Failed to detect email: {email}"
            assert any(f.finding_type == FindingType.EMAIL for f in findings)
            assert any(f.severity == GuardrailSeverity.MEDIUM for f in findings)

    def test_phone_numbers_detected(self, detector: PIIDetector) -> None:
        phones = [
            "+1-800-555-0199",
            "+44 20 7946 0958",
            "(555) 234-5678",
            "+91 98765 43210",
        ]
        for phone in phones:
            text = f"Call customer support at {phone} for details."
            findings = detector.detect(text, subject_type=SubjectType.REQUEST)

            assert len(findings) >= 1, f"Failed to detect phone: {phone}"
            assert any(f.finding_type == FindingType.PHONE for f in findings)

    def test_credit_card_detected_with_luhn(self, detector: PIIDetector) -> None:
        valid_card = "4532-0151-1283-0366"
        text = f"Payment card charged: {valid_card}"
        findings = detector.detect(text, subject_type=SubjectType.REQUEST)

        assert len(findings) == 1
        assert findings[0].finding_type == FindingType.CREDIT_CARD
        assert findings[0].severity == GuardrailSeverity.CRITICAL

    def test_non_luhn_number_not_flagged_as_credit_card(self, detector: PIIDetector) -> None:
        invalid_card = "4532-0151-1283-0367"  # Checksum failed
        text = f"Transaction tracking code: {invalid_card}"
        findings = detector.detect(text, subject_type=SubjectType.REQUEST)

        assert not any(f.finding_type == FindingType.CREDIT_CARD for f in findings)

    def test_ip_address_detected(self, detector: PIIDetector) -> None:
        text = "Server IP address: 192.168.1.105 and secondary 10.240.0.1"
        findings = detector.detect(text, subject_type=SubjectType.REQUEST)

        assert len(findings) >= 2
        assert all(f.finding_type == FindingType.IP_ADDRESS for f in findings)

    def test_negative_cases_not_detected_as_pii(self, detector: PIIDetector) -> None:
        benign_texts = [
            "Today's date is 2026-08-25 and time is 14:30:00",
            "Release version: 1.2.3.4-beta",
            "Price is $19.99 or 45.50 EUR",
            "Zip code: 90210",
            "Order #987654321 was shipped.",
            "Normal text without any personal identification.",
        ]
        for text in benign_texts:
            findings = detector.detect(text, subject_type=SubjectType.REQUEST)
            assert len(findings) == 0, f"False positive on benign text: '{text}'"
