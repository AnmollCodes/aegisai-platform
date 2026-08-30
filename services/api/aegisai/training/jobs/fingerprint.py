"""
AegisAI — Phase 8.3 TrainingOps Job Fingerprinting & Idempotency Engine

Computes deterministic configuration checksums and database idempotency hashes
governing duplicate submission prevention and worker execution reproducibility.
"""

from __future__ import annotations

import hashlib
import json
import uuid

from aegisai.training.contracts import (
    TrainingHyperparameters,
    compute_training_config_checksum,
)
from aegisai.training.enums import ReproducibilityLevel


def compute_configuration_checksum(
    dataset_materialization_sha256: str,
    base_model_id: str,
    tokenizer_id: str,
    hyperparameters: TrainingHyperparameters,
    runtime_commit_sha: str = "",
    python_version: str = "3.11",
    pytorch_version: str = "2.3.0",
    transformers_version: str = "4.41.0",
    peft_version: str = "0.11.0",
    cuda_version: str = "12.1",
    reproducibility_level: ReproducibilityLevel = ReproducibilityLevel.CONFIGURATION_REPRODUCIBLE,
) -> str:
    """Computes deterministic SHA-256 configuration checksum for a training configuration."""
    return compute_training_config_checksum(
        dataset_materialization_sha256=dataset_materialization_sha256,
        base_model_id=base_model_id,
        tokenizer_id=tokenizer_id,
        hyperparameters=hyperparameters,
        runtime_commit_sha=runtime_commit_sha,
        python_version=python_version,
        pytorch_version=pytorch_version,
        transformers_version=transformers_version,
        peft_version=peft_version,
        cuda_version=cuda_version,
        reproducibility_level=reproducibility_level,
    )


def compute_job_idempotency_hash(
    tenant_id: uuid.UUID | str,
    configuration_checksum: str,
    dataset_id: str,
    dataset_version: str,
    idempotency_key: str | None = None,
) -> str:
    """
    Computes deterministic SHA-256 idempotency hash for a training job submission.
    If an explicit idempotency_key is provided, it is bound to the tenant and configuration.
    """
    t_id_str = str(tenant_id)
    payload = {
        "tenant_id": t_id_str,
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "configuration_checksum": configuration_checksum,
        "idempotency_key": idempotency_key or "",
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
