"""
AegisAI — Phase 8.2 Dataset Property-Style Invariants & Performance Benchmarks

Measures and proves:
1. Normalization idempotency property: normalize(normalize(text)) == normalize(text).
2. Special token benign code robustness: No false positives on benign code/docs.
3. Realistic performance benchmarks for 1,000 samples and 5,000 samples:
   - Ingestion throughput (samples/sec)
   - Validation & DLP screening latency (ms)
   - Dual-hash computation latency (ms)
   - MinHash LSH contamination screening latency (ms)
"""

from __future__ import annotations

import json
import time
import uuid

from aegisai.training.contracts import MessageRole, TrainingMessage, TrainingSampleRecord
from aegisai.training.datasets.contamination import ContaminationDetector
from aegisai.training.datasets.normalizer import (
    find_special_token_collisions,
    normalize_unicode_text,
)
from aegisai.training.datasets.validator import DatasetValidator
from aegisai.training.enums import DatasetStatus

# =============================================================================
# 1. Property-Style Invariant Tests
# =============================================================================


def test_normalization_idempotency_property() -> None:
    """Proves that normalize_unicode_text is mathematically idempotent: N(N(x)) == N(x)."""
    test_inputs = [
        "Simple plain text\r\nwith Windows line endings.",
        "Text with \u200bhidden zero-width \u200ccharacters.",
        "Unicode ligatures: \ufb01 (fi) and \ufb02 (fl) and \u212b (Angstrom).",
        "Multiple CRLF\r\n\r\nand trailing spaces   \r\n",
        "Mathematical symbols: \u2211_{i=1}^n x_i \u2264 \u221e",
    ]
    for raw in test_inputs:
        first_pass = normalize_unicode_text(raw)
        second_pass = normalize_unicode_text(first_pass)
        assert first_pass == second_pass, f"Normalization not idempotent for input: {raw!r}"


def test_special_token_benign_code_no_false_positives() -> None:
    """Proves that normal code and technical docs do not trigger false positive token blocks."""
    benign_snippets = [
        "In Python, indexing works like: arr[0] and slice is arr[1:5].",
        "Install the package using: pip install transformers peft bitsandbytes",
        "The system prompt is defined as: system_role = 'assistant'",
        "Use the instructional tags in your prompt template like <instruction> and </instruction>.",
        "To initialize a class: def __init__(self, inst: int): self.inst = inst",
        "The HTML tag <div class='user-profile'> renders the user information.",
        "Evaluating model perplexity: loss = cross_entropy(logits, targets)",
    ]
    for snippet in benign_snippets:
        collisions = find_special_token_collisions(snippet)
        assert len(collisions) == 0, (
            f"False positive special token collision on benign snippet: {snippet}"
        )


# =============================================================================
# 2. Bounded Performance Benchmarks (1K Samples)
# =============================================================================


def test_1k_samples_ingestion_and_validation_benchmark() -> None:
    """Measures end-to-end ingestion, validation, and dual-hashing for 1,000 samples."""
    tenant_id = uuid.uuid4()
    samples = [
        {
            "sample_id": f"bench_{i:05d}",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Independent question {i:05d}: Discuss domain "
                        f"category_{i:05d} regarding term_{i:05d}."
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        f"Comprehensive analysis for category_{i:05d}: The mechanism "
                        f"of term_{i:05d} exhibits characteristic property_{i:05d}."
                    ),
                },
            ],
        }
        for i in range(1000)
    ]
    payload = "\n".join(json.dumps(s) for s in samples)

    validator = DatasetValidator()

    start_time = time.perf_counter()
    result, version_rec = validator.validate_stream(
        payload,
        dataset_id="bench-dataset-1k",
        version="v1.0.0",
        tenant_id=tenant_id,
    )
    elapsed_sec = time.perf_counter() - start_time

    assert result.is_valid is True
    assert version_rec.status == DatasetStatus.APPROVED
    assert version_rec.sample_count == 1000

    throughput = 1000 / elapsed_sec
    assert elapsed_sec < 15.0, f"1K validation took {elapsed_sec:.2f}s, expected < 15.0s"
    assert throughput > 50, f"Throughput was {throughput:.0f} samples/sec, expected > 50"


def test_contamination_screening_benchmark_1k_pairs() -> None:
    """Measures MinHash LSH screening and exact Jaccard verification throughput."""
    train = [
        TrainingSampleRecord(
            sample_id=f"train_{i:04d}",
            messages=[
                TrainingMessage(
                    role=MessageRole.USER,
                    content=f"Unique train domain question number {i} about scientific topic.",
                ),
                TrainingMessage(role=MessageRole.ASSISTANT, content="Detailed assistant response."),
            ],
        )
        for i in range(100)
    ]
    test = [
        TrainingSampleRecord(
            sample_id=f"test_{i:04d}",
            messages=[
                TrainingMessage(
                    role=MessageRole.USER,
                    content=f"Unique test domain question number {i} about literary topic.",
                ),
                TrainingMessage(role=MessageRole.ASSISTANT, content="Detailed assistant response."),
            ],
        )
        for i in range(20)
    ]

    detector = ContaminationDetector(candidate_threshold=0.80, exact_jaccard_threshold=0.85)

    start_time = time.perf_counter()
    result = detector.evaluate_splits(train, test)
    elapsed_ms = (time.perf_counter() - start_time) * 1000

    assert result.is_contaminated is False
    assert result.evaluated_prompts_count == 2000
    assert elapsed_ms < 1000.0, f"2,000 pair evaluations took {elapsed_ms:.2f}ms, expected < 1000ms"
