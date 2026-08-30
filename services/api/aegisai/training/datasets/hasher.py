"""
AegisAI — Phase 8.2 TrainingOps Dataset Hasher

Implements deterministic dual-hashing for datasets:
1. content_identity_sha256: Order-independent multiset identity hash.
2. materialization_sha256: Order-dependent training materialization sequence hash.
3. manifest_sha256: Metadata and partition provenance hash.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from typing import Any

from aegisai.training.contracts import (
    TrainingMessage,
    TrainingSampleRecord,
    compute_dataset_identity_checksum,
    compute_sample_hash,
    compute_training_materialization_checksum,
)


class DatasetHasher:
    """Deterministic cryptographic hashing engine for training dataset samples and versions."""

    @staticmethod
    def hash_sample(sample: TrainingSampleRecord) -> str:
        """Computes deterministic SHA-256 hash for a normalized single sample."""
        return compute_sample_hash(sample)

    @staticmethod
    def hash_messages_content(messages: list[TrainingMessage]) -> str:
        """Computes deterministic SHA-256 hash over message roles and contents only."""
        payload = [{"role": m.role.value, "content": m.content} for m in messages]
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def compute_content_identity_hash(samples: list[TrainingSampleRecord]) -> str:
        """
        Computes order-independent content identity hash.
        Sorts sample hashes alphabetically and hashes the multiset.
        """
        return compute_dataset_identity_checksum(samples)

    @staticmethod
    def compute_materialization_hash(samples: list[TrainingSampleRecord]) -> str:
        """
        Computes order-dependent materialization sequence hash.
        Hashes the exact canonical sample order passed into the training engine.
        """
        return compute_training_materialization_checksum(samples)

    @staticmethod
    def compute_manifest_hash(metadata: dict[str, Any]) -> str:
        """Computes deterministic SHA-256 over canonical JSON serialization of dataset metadata."""
        encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def hash_bytes_stream(chunks: Iterable[bytes]) -> str:
        """Computes single-pass SHA-256 over an iterable stream of raw bytes."""
        hasher = hashlib.sha256()
        for chunk in chunks:
            hasher.update(chunk)
        return hasher.hexdigest()
