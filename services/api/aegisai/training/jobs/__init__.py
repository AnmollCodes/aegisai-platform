"""AegisAI — TrainingOps Job Management & Persistence Subsystem."""

from aegisai.training.jobs.fingerprint import (
    compute_configuration_checksum,
    compute_job_idempotency_hash,
)
from aegisai.training.jobs.repository import TrainingJobRepository

__all__ = [
    "TrainingJobRepository",
    "compute_configuration_checksum",
    "compute_job_idempotency_hash",
]
