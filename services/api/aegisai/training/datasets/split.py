"""
AegisAI — Phase 8.2 TrainingOps Dataset Split Validator

Validates dataset train/validation/test partitioning:
- Enforces zero duplicate sample IDs across partitions.
- Enforces zero exact sample content duplication across splits.
- Validates minimum partition counts.
- Computes comprehensive token and sample statistics.
"""

from __future__ import annotations

from aegisai.training.contracts import (
    DatasetSplitStatistics,
    DatasetValidationIssue,
    TrainingSampleRecord,
)
from aegisai.training.datasets.config import DatasetIngestionConfig
from aegisai.training.datasets.hasher import DatasetHasher
from aegisai.training.datasets.normalizer import estimate_token_count


class DatasetSplitValidator:
    """Validates train, validation, and test partitions and calculates aggregate statistics."""

    def __init__(self, config: DatasetIngestionConfig | None = None) -> None:
        self.config = config or DatasetIngestionConfig()

    def validate_and_compute_statistics(
        self,
        train_samples: list[TrainingSampleRecord],
        validation_samples: list[TrainingSampleRecord],
        test_samples: list[TrainingSampleRecord],
    ) -> tuple[DatasetSplitStatistics, list[DatasetValidationIssue]]:
        """
        Validates cross-split invariants and computes dataset statistics:
        1. Checks for duplicate sample IDs across splits.
        2. Checks for exact duplicate sample content across train and test/validation splits.
        3. Enforces minimum sample count thresholds.
        4. Calculates token metrics (min, max, avg, total).
        """
        issues: list[DatasetValidationIssue] = []

        # 1. Check minimum split sizes
        if len(train_samples) < self.config.min_train_samples:
            issues.append(
                DatasetValidationIssue(
                    issue_type="SCHEMA_ERROR",
                    message=(
                        f"Train split has {len(train_samples)} samples, minimum required is "
                        f"{self.config.min_train_samples}."
                    ),
                    severity="ERROR",
                )
            )

        if len(validation_samples) < self.config.min_val_samples:
            issues.append(
                DatasetValidationIssue(
                    issue_type="SCHEMA_ERROR",
                    message=(
                        f"Validation split has {len(validation_samples)} samples, min required is "
                        f"{self.config.min_val_samples}."
                    ),
                    severity="ERROR",
                )
            )

        if len(test_samples) < self.config.min_test_samples:
            issues.append(
                DatasetValidationIssue(
                    issue_type="SCHEMA_ERROR",
                    message=(
                        f"Test split has {len(test_samples)} samples, min required is "
                        f"{self.config.min_test_samples}."
                    ),
                    severity="ERROR",
                )
            )

        # 2. Check for duplicate IDs across splits
        seen_ids: dict[str, str] = {}
        splits: list[tuple[str, list[TrainingSampleRecord]]] = [
            ("train", train_samples),
            ("validation", validation_samples),
            ("test", test_samples),
        ]

        for split_name, samples in splits:
            for s in samples:
                if s.sample_id in seen_ids:
                    issues.append(
                        DatasetValidationIssue(
                            issue_type="SCHEMA_ERROR",
                            sample_id=s.sample_id,
                            message=(
                                f"Duplicate sample ID '{s.sample_id}' in split '{split_name}' "
                                f"(seen in '{seen_ids[s.sample_id]}')."
                            ),
                            severity="ERROR",
                        )
                    )
                else:
                    seen_ids[s.sample_id] = split_name

        # 3. Check for exact duplicate content across train vs test/validation
        train_hashes: dict[str, str] = {}
        for s in train_samples:
            h = DatasetHasher.hash_messages_content(s.messages)
            train_hashes[h] = s.sample_id

        for split_name, samples in [("validation", validation_samples), ("test", test_samples)]:
            for s in samples:
                h = DatasetHasher.hash_messages_content(s.messages)
                if h in train_hashes:
                    issues.append(
                        DatasetValidationIssue(
                            issue_type="CONTAMINATION",
                            sample_id=s.sample_id,
                            message=(
                                f"Exact duplicate between {split_name} sample '{s.sample_id}' "
                                f"and train sample '{train_hashes[h]}'."
                            ),
                            severity="ERROR",
                        )
                    )

        # 4. Compute aggregate token statistics
        all_samples = train_samples + validation_samples + test_samples
        total_samples = len(all_samples)
        total_tokens = 0
        min_tokens = float("inf") if total_samples > 0 else 0
        max_tokens = 0

        for s in all_samples:
            sample_text = " ".join(m.content for m in s.messages)
            tok_count = estimate_token_count(sample_text)
            total_tokens += tok_count
            if tok_count < min_tokens:
                min_tokens = tok_count
            if tok_count > max_tokens:
                max_tokens = tok_count

        avg_tokens = round(total_tokens / total_samples, 2) if total_samples > 0 else 0.0
        final_min_tokens = int(min_tokens) if total_samples > 0 else 0

        stats = DatasetSplitStatistics(
            train_count=len(train_samples),
            validation_count=len(validation_samples),
            test_count=len(test_samples),
            total_samples=total_samples,
            min_tokens=final_min_tokens,
            max_tokens=max_tokens,
            avg_tokens=avg_tokens,
            total_tokens=total_tokens,
        )

        return stats, issues

    @staticmethod
    def partition_samples(
        samples: list[TrainingSampleRecord],
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
    ) -> tuple[list[TrainingSampleRecord], list[TrainingSampleRecord], list[TrainingSampleRecord]]:
        """
        Deterministically partitions an unpartitioned sample list into train, validation, and test.
        Uses deterministic sequence order.
        """
        n = len(samples)
        if n == 0:
            return [], [], []

        train_end = max(1, int(n * train_ratio))
        val_end = max(train_end + 1, int(n * (train_ratio + val_ratio)))

        if val_end >= n and n >= 3:
            train_end = n - 2
            val_end = n - 1

        train = samples[:train_end]
        val = samples[train_end:val_end]
        test = samples[val_end:]

        return train, val, test
