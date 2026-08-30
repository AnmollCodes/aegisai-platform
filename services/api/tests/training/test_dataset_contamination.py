"""
AegisAI — Unit & Invariant Tests for Dataset Contamination Engine

Verifies:
1. Exact identical prompt leakage between train and test splits.
2. High-similarity prompt leakage (Jaccard >= 0.85).
3. Non-contaminated distinct prompts (Jaccard < 0.80).
4. Determinism of MinHash signatures and 128 permutation vectors.
5. Privacy invariant: Zero raw prompt content persisted in diagnostic results.
"""

from __future__ import annotations

from aegisai.training.contracts import MessageRole, TrainingMessage, TrainingSampleRecord
from aegisai.training.datasets.contamination import (
    ContaminationDetector,
    build_k_shingles,
    compute_minhash_signature,
)


def make_sample(
    sample_id: str, prompt: str, response: str = "Response text"
) -> TrainingSampleRecord:
    return TrainingSampleRecord(
        sample_id=sample_id,
        messages=[
            TrainingMessage(role=MessageRole.USER, content=prompt),
            TrainingMessage(role=MessageRole.ASSISTANT, content=response),
        ],
    )


def test_exact_prompt_contamination_detected() -> None:
    """Proves that identical prompt in train and test splits is flagged as contaminated."""
    train_samples = [
        make_sample("train_1", "How do I configure OAuth2 with PKCE in FastAPI?"),
        make_sample("train_2", "Explain the difference between L1 and L2 regularization."),
    ]
    test_samples = [
        make_sample("test_1", "How do I configure OAuth2 with PKCE in FastAPI?"),  # Leaked
    ]

    detector = ContaminationDetector(candidate_threshold=0.80, exact_jaccard_threshold=0.85)
    result = detector.evaluate_splits(train_samples, test_samples)

    assert result.is_contaminated is True
    assert result.violating_pairs_count >= 1
    assert result.max_similarity == 1.0


def test_high_overlap_prompt_contamination() -> None:
    """Proves that near-verbatim prompts (Jaccard >= 0.85) are flagged."""
    train_samples = [
        make_sample(
            "train_1", "Write a python function to compute the Fibonacci sequence recursively."
        ),
    ]
    test_samples = [
        make_sample(
            "test_1", "Write a python function to compute the Fibonacci sequence recursively now."
        ),
    ]

    detector = ContaminationDetector(candidate_threshold=0.80, exact_jaccard_threshold=0.85)
    result = detector.evaluate_splits(train_samples, test_samples)

    assert result.is_contaminated is True
    assert result.max_similarity >= 0.85


def test_clean_distinct_splits_not_contaminated() -> None:
    """Proves that distinct topics/prompts pass without contamination."""
    train_samples = [
        make_sample("train_1", "What is the capital of France and what is its history?"),
        make_sample("train_2", "How to implement binary search trees in C++?"),
    ]
    test_samples = [
        make_sample("test_1", "Explain quantum entanglement in quantum computing."),
        make_sample("test_2", "What are the core components of the human digestive system?"),
    ]

    detector = ContaminationDetector(candidate_threshold=0.80, exact_jaccard_threshold=0.85)
    result = detector.evaluate_splits(train_samples, test_samples)

    assert result.is_contaminated is False
    assert result.violating_pairs_count == 0
    assert result.max_similarity < 0.50


def test_minhash_signature_determinism() -> None:
    """Proves that MinHash signatures are 100% deterministic across multiple runs."""
    text = "The quick brown fox jumps over the lazy dog."
    shingles1 = build_k_shingles(text)
    shingles2 = build_k_shingles(text)

    sig1 = compute_minhash_signature(shingles1)
    sig2 = compute_minhash_signature(shingles2)

    assert len(sig1) == 128
    assert sig1 == sig2


def test_privacy_zero_raw_prompt_in_result() -> None:
    """Proves that ContaminationDetectionResult contains zero raw prompt strings."""
    secret_prompt = "CONFIDENTIAL_ORGANIZATION_PROMPT_WITH_INTERNAL_CODENAMES"
    train_samples = [make_sample("train_1", secret_prompt)]
    test_samples = [make_sample("test_1", secret_prompt)]

    detector = ContaminationDetector()
    result = detector.evaluate_splits(train_samples, test_samples)

    serialized = result.model_dump_json()
    assert secret_prompt not in serialized
    assert "CONFIDENTIAL" not in serialized
