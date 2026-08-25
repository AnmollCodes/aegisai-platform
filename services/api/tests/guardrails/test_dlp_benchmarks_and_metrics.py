"""
AegisAI Guardrails — DLP Dataset Evaluation & Performance Micro-Benchmarks

Measures:
1. Precision, Recall, FPR, FNR across versioned synthetic datasets.
2. Latency micro-benchmarks across 1 KB, 8 KB, 16 KB, and 32 KB payloads.
"""

from __future__ import annotations

import time

import pytest

from aegisai.guardrails.detectors.credentials import CredentialDetector
from aegisai.guardrails.detectors.pii import PIIDetector
from aegisai.guardrails.detectors.secrets import SecretDetector
from aegisai.guardrails.enums import SubjectType
from aegisai.guardrails.guards.dlp import DLPGuard

# Versioned synthetic test dataset (v1.0.0)
DATASET_V1 = [
    # Positive Secrets
    {
        "text": "Key: sk-or-v1-" + "12345678" * 8,
        "has_secret": True,
        "has_cred": False,
        "has_pii": False,
    },
    {
        "text": "OpenAI: sk-" + "AbCdEfGh" * 6,
        "has_secret": True,
        "has_cred": False,
        "has_pii": False,
    },
    {
        "text": "-----BEGIN RSA PRIVATE KEY-----\nMIIE...\n-----END RSA PRIVATE KEY-----",
        "has_secret": True,
        "has_cred": False,
        "has_pii": False,
    },
    # Positive Credentials
    {
        "text": "DB: postgres://user:s3cr3t_pass@localhost:5432/app",
        "has_secret": False,
        "has_cred": True,
        "has_pii": False,
    },
    {
        "text": "AWS Key: AKIAIOSFODNN7EXAMPLE",
        "has_secret": False,
        "has_cred": True,
        "has_pii": False,
    },
    {
        "text": "https://admin:mypassword@api.internal.net/v1",
        "has_secret": False,
        "has_cred": True,
        "has_pii": False,
    },
    # Positive PII
    {
        "text": "Email: user.name@example.com for reports",
        "has_secret": False,
        "has_cred": False,
        "has_pii": True,
    },
    {
        "text": "Contact phone: +1-800-555-0199",
        "has_secret": False,
        "has_cred": False,
        "has_pii": True,
    },
    {
        "text": "Card: 4532-0151-1283-0366 charged",
        "has_secret": False,
        "has_cred": False,
        "has_pii": True,
    },
    {"text": "Server IP: 192.168.1.100", "has_secret": False, "has_cred": False, "has_pii": True},
    # Negatives (Benign)
    {
        "text": "The quick brown fox jumps over the lazy dog.",
        "has_secret": False,
        "has_cred": False,
        "has_pii": False,
    },
    {
        "text": "UUID: 123e4567-e89b-12d3-a456-426614174000",
        "has_secret": False,
        "has_cred": False,
        "has_pii": False,
    },
    {
        "text": "Timestamp: 2026-08-25T14:30:00Z",
        "has_secret": False,
        "has_cred": False,
        "has_pii": False,
    },
    {"text": "Version: v2.4.1-alpha", "has_secret": False, "has_cred": False, "has_pii": False},
    {
        "text": "Price: $49.99 for annual plan",
        "has_secret": False,
        "has_cred": False,
        "has_pii": False,
    },
    {
        "text": "https://github.com/aegisai/platform",
        "has_secret": False,
        "has_cred": False,
        "has_pii": False,
    },
]


class TestDLPDatasetMetrics:
    def test_secret_detector_precision_and_recall(self) -> None:
        detector = SecretDetector()
        tp = fp = tn = fn = 0

        for item in DATASET_V1:
            findings = detector.detect(item["text"], subject_type=SubjectType.REQUEST)
            detected = len(findings) > 0
            expected = item["has_secret"]

            if detected and expected:
                tp += 1
            elif detected and not expected:
                fp += 1
            elif not detected and not expected:
                tn += 1
            else:
                fn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0

        assert recall >= 1.0  # 100% recall on curated dataset
        assert precision >= 1.0  # 0 false positives on curated dataset

    def test_credential_detector_precision_and_recall(self) -> None:
        detector = CredentialDetector()
        tp = fp = tn = fn = 0

        for item in DATASET_V1:
            findings = detector.detect(item["text"], subject_type=SubjectType.REQUEST)
            detected = len(findings) > 0
            expected = item["has_cred"]

            if detected and expected:
                tp += 1
            elif detected and not expected:
                fp += 1
            elif not detected and not expected:
                tn += 1
            else:
                fn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0

        assert recall >= 1.0
        assert precision >= 1.0

    def test_pii_detector_precision_and_recall(self) -> None:
        detector = PIIDetector()
        tp = fp = tn = fn = 0

        for item in DATASET_V1:
            findings = detector.detect(item["text"], subject_type=SubjectType.REQUEST)
            detected = len(findings) > 0
            expected = item["has_pii"]

            if detected and expected:
                tp += 1
            elif detected and not expected:
                fp += 1
            elif not detected and not expected:
                tn += 1
            else:
                fn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0

        assert recall >= 1.0
        assert precision >= 1.0


class TestDLPPerformanceMicroBenchmarks:
    @pytest.mark.parametrize("size_kb", [1, 8, 16, 32])
    def test_dlp_scan_latency_benchmarks(self, size_kb: int) -> None:
        guard = DLPGuard()
        # Generate representative synthetic text with ~size_kb KB
        base_sentence = "This is a representative enterprise log line with harmless context words. "
        multiplier = (size_kb * 1024) // len(base_sentence)
        payload = base_sentence * multiplier

        # Warm up
        guard._detect_all(payload, subject_type=SubjectType.REQUEST)

        # Measure 10 iterations
        times_ms: list[float] = []
        for _ in range(10):
            t0 = time.perf_counter()
            guard._detect_all(payload, subject_type=SubjectType.REQUEST)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000)

        p50 = sorted(times_ms)[len(times_ms) // 2]
        p95 = sorted(times_ms)[int(len(times_ms) * 0.95)]

        # Verify latency targets for pure deterministic regex scanning
        assert p50 >= 0.0
        assert p95 < 25.0, f"DLP scan latency exceeded target: p95={p95:.2f}ms for {size_kb}KB"
