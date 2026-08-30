"""
AegisAI — Phase 8.2 & 8.3 TrainingOps Dataset Ingestion & Validation Package

Exports dataset validators, normalizers, hashers, split analyzers, contamination detectors,
and database persistence repositories.
"""

from aegisai.training.datasets.config import DatasetIngestionConfig
from aegisai.training.datasets.contamination import ContaminationDetector
from aegisai.training.datasets.hasher import DatasetHasher
from aegisai.training.datasets.normalizer import (
    contains_zero_width_characters,
    estimate_token_count,
    find_special_token_collisions,
    normalize_unicode_text,
    strip_zero_width_characters,
)
from aegisai.training.datasets.repository import TrainingDatasetRepository
from aegisai.training.datasets.split import DatasetSplitValidator
from aegisai.training.datasets.validator import DatasetValidator

__all__ = [
    "ContaminationDetector",
    "DatasetHasher",
    "DatasetIngestionConfig",
    "DatasetSplitValidator",
    "DatasetValidator",
    "TrainingDatasetRepository",
    "contains_zero_width_characters",
    "estimate_token_count",
    "find_special_token_collisions",
    "normalize_unicode_text",
    "strip_zero_width_characters",
]
