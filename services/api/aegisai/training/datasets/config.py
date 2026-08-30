"""
AegisAI — Phase 8.2 TrainingOps Dataset Ingestion & Validation Configuration

Defines configuration-driven bounds, limits, thresholds, and parameters for dataset validation.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class DatasetIngestionConfig(BaseModel):
    """Configuration-driven limits and thresholds for dataset ingestion and validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Byte and volume bounds
    max_dataset_bytes: int = Field(default=500 * 1024 * 1024, ge=1024)  # 500 MB max
    max_samples_count: int = Field(default=500_000, ge=1)
    max_sample_bytes: int = Field(default=256 * 1024, ge=256)  # 256 KB max per sample
    max_message_chars: int = Field(default=32_768, ge=1)
    min_samples_count: int = Field(default=10, ge=2)

    # Split minimum bounds
    min_train_samples: int = Field(default=8, ge=1)
    min_val_samples: int = Field(default=1, ge=0)
    min_test_samples: int = Field(default=1, ge=0)

    # Contamination screening thresholds
    minhash_num_permutations: int = Field(default=128, ge=16, le=512)
    contamination_candidate_threshold: float = Field(default=0.80, ge=0.5, le=1.0)
    contamination_exact_jaccard_threshold: float = Field(default=0.85, ge=0.5, le=1.0)

    # Security and screening toggles
    dlp_enabled: bool = True
    special_token_screening_enabled: bool = True
    reject_zero_width_characters: bool = True
    strict_role_transitions: bool = True
