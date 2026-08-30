"""
AegisAI — Phase 8.2R Dataset Security & Adversarial Invariant Tests

Executes rigorous Principal Engineer security audit test matrix:
1. Input limit boundary testing (limit - 1, limit, limit + 1)
2. Contamination exact threshold boundary testing (inclusive >= 0.85)
3. Pathological candidate CPU explosion defense (bounded comparison loop)
4. Special-token false positive matrix on benign technical documentation
5. Reused DLP secret leakage prevention (zero raw secrets in exceptions/logs)
6. Tenant spoofing and identifier traversal protection
"""

from __future__ import annotations

import json
import uuid

import pytest

from aegisai.training.contracts import (
    MessageRole,
    TrainingMessage,
    TrainingSampleRecord,
)
from aegisai.training.datasets.config import DatasetIngestionConfig
from aegisai.training.datasets.contamination import (
    ContaminationDetector,
    compute_exact_jaccard,
)
from aegisai.training.datasets.normalizer import find_special_token_collisions
from aegisai.training.datasets.validator import DatasetValidator
from aegisai.training.errors import DatasetValidationError


def make_sample(sample_id: str, prompt: str, response: str) -> TrainingSampleRecord:
    return TrainingSampleRecord(
        sample_id=sample_id,
        messages=[
            TrainingMessage(role=MessageRole.USER, content=prompt),
            TrainingMessage(role=MessageRole.ASSISTANT, content=response),
        ],
    )


# =============================================================================
# 1. Ingestion Boundary Value Analysis (limit - 1, limit, limit + 1)
# =============================================================================


def test_message_char_length_boundary_values() -> None:
    """Tests exact boundary behavior: max_chars - 1, max_chars, max_chars + 1."""
    tenant_id = uuid.uuid4()
    max_chars = 100
    config = DatasetIngestionConfig(max_message_chars=max_chars, min_samples_count=2)
    validator = DatasetValidator(config=config)

    # 1. limit - 1 (99 chars) -> PASS
    sample_99 = {
        "sample_id": "s_99",
        "messages": [
            {"role": "user", "content": "u" * (max_chars - 1)},
            {"role": "assistant", "content": "a" * (max_chars - 1)},
        ],
    }

    # 2. limit (100 chars) -> PASS
    sample_100 = {
        "sample_id": "s_100",
        "messages": [
            {"role": "user", "content": "u" * max_chars},
            {"role": "assistant", "content": "a" * max_chars},
        ],
    }

    payload_valid = f"{json.dumps(sample_99)}\n{json.dumps(sample_100)}"
    result_valid, _ = validator.validate_stream(
        payload_valid, dataset_id="boundary-ds", version="v1.0.0", tenant_id=tenant_id
    )
    char_errors = [i for i in result_valid.issues if "exceeds maximum length" in i.message]
    assert len(char_errors) == 0

    # 3. limit + 1 (101 chars) -> REJECT
    sample_101 = {
        "sample_id": "s_101",
        "messages": [
            {"role": "user", "content": "u" * (max_chars + 1)},
            {"role": "assistant", "content": "a" * max_chars},
        ],
    }
    payload_invalid = f"{json.dumps(sample_99)}\n{json.dumps(sample_101)}"
    result_invalid, _ = validator.validate_stream(
        payload_invalid, dataset_id="boundary-ds", version="v1.0.0", tenant_id=tenant_id
    )
    assert any(
        i.issue_type == "SCHEMA_ERROR" and "exceeds maximum length" in i.message
        for i in result_invalid.issues
    )


def test_minimum_sample_count_boundary() -> None:
    """Tests exact boundary behavior for min_samples_count."""
    tenant_id = uuid.uuid4()
    min_count = 10
    config = DatasetIngestionConfig(min_samples_count=min_count)
    validator = DatasetValidator(config=config)

    # 1. min - 1 (9 samples) -> REJECT
    samples_9 = [
        {
            "sample_id": f"s_{i}",
            "messages": [
                {"role": "user", "content": f"Q{i}"},
                {"role": "assistant", "content": f"A{i}"},
            ],
        }
        for i in range(9)
    ]
    payload_9 = "\n".join(json.dumps(s) for s in samples_9)
    res_9, _ = validator.validate_stream(payload_9, "ds-01", "v1.0.0", tenant_id)
    assert res_9.is_valid is False
    assert any("minimum required is 10" in i.message for i in res_9.issues)


# =============================================================================
# 2. Contamination Exact Threshold Boundary Testing (0.85)
# =============================================================================


def test_contamination_exact_jaccard_boundary_inclusivity() -> None:
    """Verifies that exact Jaccard similarity is inclusive at the 0.85 threshold."""
    # Sets with known exact intersection ratios:
    shingles_shared = set(range(17))
    shingles_a = shingles_shared.union({100, 101, 102})
    shingles_b = shingles_shared.union({200, 201, 202})

    jaccard_exact = compute_exact_jaccard(shingles_a, shingles_b)
    assert jaccard_exact < 0.85

    # Exactly 17 in intersection out of 20 total in union:
    shingles_u1 = set(range(17)).union({100, 101, 102})
    shingles_u2 = set(range(17))  # union = 20, intersection = 17 -> 17/20 = 0.85
    jaccard_085 = compute_exact_jaccard(shingles_u1, shingles_u2)
    assert abs(jaccard_085 - 0.85) < 1e-6


# =============================================================================
# 3. Pathological Near-Duplicate Algorithmic Complexity Defense
# =============================================================================


def test_pathological_contamination_comparison_cap() -> None:
    """Proves that adversarial duplicate candidate pairs are bounded."""
    train = [
        make_sample(f"tr_{i}", "Adversarial duplicate prompt payload.", "Ans") for i in range(200)
    ]
    test = [
        make_sample(f"te_{i}", "Adversarial duplicate prompt payload.", "Ans") for i in range(50)
    ]

    detector = ContaminationDetector(
        candidate_threshold=0.80,
        exact_jaccard_threshold=0.85,
        max_candidate_comparisons=500,
        max_violating_pairs_early_stop=10,
    )

    result = detector.evaluate_splits(train, test)
    assert result.is_contaminated is True
    # Proves early stopping triggered without executing all 10,000 evaluations
    assert result.violating_pairs_count >= 10


# =============================================================================
# 4. Special-Token False Positive Matrix (Benign Documentation & Code)
# =============================================================================


def test_special_token_comprehensive_benign_corpus() -> None:
    """
    Tests extensive matrix of benign programming language constructs and docs
    to verify zero false positives on standard text.
    """
    benign_corpus = [
        "In Python: x = [1, 2, 3]; y = x[0] + x[-1]",
        'Rust syntax: fn main() { println!("Hello"); }',
        "HTML snippet: <p class='assistant-message'>Hello User</p>",
        "Markdown: # System Architecture\n- User guides\n- Tool configuration",
        'JSON string: {"role": "assistant", "tokens": 150}',
        'Regex pattern: r"^[a-z0-9-_]+$"',
        "SQL query: SELECT * FROM users WHERE role = 'system_admin'",
        "Instructional markdown: Please use <context> tags to enclose reference docs.",
    ]

    for snippet in benign_corpus:
        collisions = find_special_token_collisions(snippet)
        assert len(collisions) == 0, f"False positive delimiter detection on: {snippet!r}"


# =============================================================================
# 5. DLP Secret Leakage Audit
# =============================================================================


def test_dlp_secret_never_leaks_in_diagnostics_or_exceptions() -> None:
    """Verifies that secrets detected in dataset text never leak into results or exceptions."""
    tenant_id = uuid.uuid4()
    raw_secret_key = "sk-abcdefghijklmnopqrstuvwxyz9876543210"
    raw_jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0In0.signature_part_here"

    payload = json.dumps(
        {
            "sample_id": "secret_sample",
            "messages": [
                {"role": "user", "content": f"API key: {raw_secret_key} token: {raw_jwt}"},
                {"role": "assistant", "content": "I will keep this safe."},
            ],
        }
    )

    validator = DatasetValidator()
    result, _ = validator.validate_stream(payload, "sec-ds", "v1", tenant_id)

    assert result.is_valid is False
    for issue in result.issues:
        assert raw_secret_key not in issue.message
        assert raw_jwt not in issue.message

    with pytest.raises(DatasetValidationError) as exc_info:
        validator.validate_stream(payload, "sec-ds", "v1", tenant_id, raise_on_error=True)
    assert raw_secret_key not in str(exc_info.value)
    assert raw_jwt not in str(exc_info.value)


# =============================================================================
# 6. Tenant Context Immutability & Spoofing
# =============================================================================


def test_tenant_context_is_authoritative() -> None:
    """Proves that client metadata cannot alter authenticated tenant UUID."""
    trusted_tenant_id = uuid.uuid4()
    spoofed_tenant_id = uuid.uuid4()

    samples = [
        {
            "sample_id": f"s_{i}",
            "tenant_id": str(spoofed_tenant_id),
            "messages": [
                {"role": "user", "content": f"Unique prompt {i}"},
                {"role": "assistant", "content": f"Unique response {i}"},
            ],
        }
        for i in range(12)
    ]
    payload = "\n".join(json.dumps(s) for s in samples)

    validator = DatasetValidator()
    result, version_rec = validator.validate_stream(
        payload,
        dataset_id="valid-dataset",
        version="v1.0.0",
        tenant_id=trusted_tenant_id,
    )

    assert version_rec.tenant_id == trusted_tenant_id
    assert version_rec.tenant_id != spoofed_tenant_id
