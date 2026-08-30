"""
AegisAI — Unit & Invariant Tests for DatasetSplitValidator

Verifies:
1. Cross-split duplicate ID detection.
2. Cross-split exact content duplicate detection.
3. Minimum partition size enforcement.
4. Comprehensive statistics calculation (tokens, sample counts).
5. Deterministic sample partitioning (80/10/10).
"""

from __future__ import annotations

from aegisai.training.contracts import MessageRole, TrainingMessage, TrainingSampleRecord
from aegisai.training.datasets.config import DatasetIngestionConfig
from aegisai.training.datasets.split import DatasetSplitValidator


def create_sample(sample_id: str, prompt: str, response: str) -> TrainingSampleRecord:
    return TrainingSampleRecord(
        sample_id=sample_id,
        messages=[
            TrainingMessage(role=MessageRole.USER, content=prompt),
            TrainingMessage(role=MessageRole.ASSISTANT, content=response),
        ],
    )


def test_duplicate_sample_id_across_splits_fails() -> None:
    """Proves that reusing a sample_id across train and test splits is caught."""
    train = [create_sample(f"sample_{i}", f"Prompt {i}", f"Response {i}") for i in range(10)]
    test = [create_sample("sample_0", "Different prompt", "Different response")]  # Reused ID
    val = [create_sample("sample_val_1", "Val prompt", "Val response")]

    validator = DatasetSplitValidator()
    stats, issues = validator.validate_and_compute_statistics(train, val, test)

    assert any(i.severity == "ERROR" and "Duplicate sample ID" in i.message for i in issues)


def test_duplicate_content_across_splits_fails() -> None:
    """Proves that identical sample content between train and test splits is caught."""
    train = [
        create_sample(f"train_{i}", f"Unique prompt {i}", f"Unique response {i}") for i in range(10)
    ]
    # Distinct ID, identical content
    test = [create_sample("test_0", "Unique prompt 0", "Unique response 0")]
    val = [create_sample("val_0", "Val prompt", "Val response")]

    validator = DatasetSplitValidator()
    stats, issues = validator.validate_and_compute_statistics(train, val, test)

    assert any(i.severity == "ERROR" and i.issue_type == "CONTAMINATION" for i in issues)


def test_insufficient_split_sizes_fail() -> None:
    """Proves that partitions with fewer samples than minimum thresholds fail."""
    config = DatasetIngestionConfig(min_train_samples=8, min_val_samples=1, min_test_samples=1)
    validator = DatasetSplitValidator(config)

    train = [create_sample(f"train_{i}", f"P {i}", f"R {i}") for i in range(3)]  # Only 3 < 8
    val = [create_sample("val_1", "VP", "VR")]
    test = [create_sample("test_1", "TP", "TR")]

    stats, issues = validator.validate_and_compute_statistics(train, val, test)
    assert any("Train split has 3 samples, minimum required is 8" in i.message for i in issues)


def test_valid_splits_statistics_calculation() -> None:
    """Proves that valid splits produce accurate aggregate statistics."""
    train = [
        create_sample(f"train_{i}", f"Train prompt {i}", f"Train response {i}") for i in range(10)
    ]
    val = [create_sample(f"val_{i}", f"Val prompt {i}", f"Val response {i}") for i in range(2)]
    test = [create_sample(f"test_{i}", f"Test prompt {i}", f"Test response {i}") for i in range(2)]

    validator = DatasetSplitValidator()
    stats, issues = validator.validate_and_compute_statistics(train, val, test)

    assert len(issues) == 0
    assert stats.train_count == 10
    assert stats.validation_count == 2
    assert stats.test_count == 2
    assert stats.total_samples == 14
    assert stats.total_tokens > 0
    assert stats.min_tokens > 0
    assert stats.max_tokens >= stats.min_tokens
    assert stats.avg_tokens > 0.0


def test_deterministic_partition_samples() -> None:
    """Proves that partition_samples splits unpartitioned lists deterministically."""
    samples = [create_sample(f"s_{i}", f"Prompt {i}", f"Response {i}") for i in range(20)]

    train, val, test = DatasetSplitValidator.partition_samples(
        samples, train_ratio=0.8, val_ratio=0.1
    )

    assert len(train) == 16
    assert len(val) == 2
    assert len(test) == 2
    assert len(train) + len(val) + len(test) == 20
