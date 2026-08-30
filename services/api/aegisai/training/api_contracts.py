"""
AegisAI — Phase 8.7 TrainingOps API Public Contracts

Pydantic v2 schemas for the public REST gateway boundary under /api/v1/training.
Strict models rejecting unknown fields and prohibiting server-owned authority overrides.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from aegisai.training.contracts import TrainingHyperparameters

# Safe identifier regex: alphanumeric, hyphen, underscore
SafeIdentifier = Annotated[
    str,
    StringConstraints(min_length=3, max_length=64, pattern=r"^[a-z0-9_\-]+$"),
]
SafeVersion = Annotated[
    str,
    StringConstraints(min_length=1, max_length=32, pattern=r"^[a-zA-Z0-9_\-\.]+$"),
]


# =============================================================================
# 1. Dataset API Contracts
# =============================================================================


class DatasetCreateRequest(BaseModel):
    """Request payload for creating a parent training dataset collection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_id: SafeIdentifier = Field(
        ...,
        description="Unique alphanumeric identifier for dataset collection",
    )
    name: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Human-readable name of the dataset collection",
    )
    description: str = Field(
        default="",
        max_length=1024,
        description="Detailed description of the dataset purpose and contents",
    )


class DatasetResponse(BaseModel):
    """Public representation of a parent training dataset entity."""

    model_config = ConfigDict(frozen=True)

    dataset_id: str
    tenant_id: str
    name: str
    description: str
    created_by: str
    created_at: datetime


class DatasetListResponse(BaseModel):
    """Paginated list of parent training datasets."""

    model_config = ConfigDict(frozen=True)

    items: list[DatasetResponse]
    total: int
    limit: int
    offset: int


class DatasetVersionResponse(BaseModel):
    """Public representation of an immutable dataset version record."""

    model_config = ConfigDict(frozen=True)

    dataset_id: str
    version: str
    tenant_id: str
    status: str
    sample_count: int
    train_count: int
    validation_count: int
    test_count: int
    content_identity_sha256: str
    materialization_sha256: str
    manifest_sha256: str
    created_at: datetime
    approved_at: datetime | None = None


class DatasetVersionDetailResponse(DatasetVersionResponse):
    """Extended representation of a dataset version with validation summary."""

    format: str
    storage_uri: str
    normalization_version: str
    validator_version: str
    dlp_policy_version: str
    contamination_policy_version: str
    validation_summary: dict[str, Any] = Field(default_factory=dict)


class DatasetVersionListResponse(BaseModel):
    """Paginated list of immutable dataset versions."""

    model_config = ConfigDict(frozen=True)

    items: list[DatasetVersionResponse]
    total: int
    limit: int
    offset: int


# =============================================================================
# 2. Training Job API Contracts
# =============================================================================


class JobCreateRequest(BaseModel):
    """Request payload for creating and enqueuing a training job."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: SafeIdentifier = Field(
        ...,
        description="Unique alphanumeric identifier for the training job",
    )
    dataset_id: SafeIdentifier = Field(
        ...,
        description="Target dataset collection identifier",
    )
    dataset_version: SafeVersion = Field(
        ...,
        description="Target approved dataset version",
    )
    base_model_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Base model identifier (e.g. HuggingFace repo or base checkpoint)",
    )
    target_model_name: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Target fine-tuned model name",
    )
    hyperparameters: TrainingHyperparameters = Field(
        default_factory=TrainingHyperparameters,
        description="LoRA / QLoRA training hyperparameters",
    )
    baseline_model_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional baseline model ID for comparative evaluation",
    )
    priority: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Scheduling priority (1-1000, higher = higher priority)",
    )
    requested_runtime_profile: str = Field(
        default="gpu_standard",
        max_length=64,
        description="Target runtime hardware profile request",
    )
    idempotency_key: str | None = Field(
        default=None,
        max_length=128,
        description="Optional client idempotency key for replay deduplication",
    )


class JobResponse(BaseModel):
    """Public safe representation of a training job."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    tenant_id: str
    dataset_id: str
    dataset_version: str
    base_model_id: str
    target_model_name: str
    baseline_model_id: str | None = None
    status: str
    priority: int
    requested_runtime_profile: str
    configuration_checksum: str
    created_by: str
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error_code: str | None = None
    error_message: str | None = None


class JobListResponse(BaseModel):
    """Paginated list of training jobs."""

    model_config = ConfigDict(frozen=True)

    items: list[JobResponse]
    total: int
    limit: int
    offset: int


class JobCancelRequest(BaseModel):
    """Optional request payload for job cancellation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reason: str = Field(
        default="User requested cancellation.",
        max_length=256,
        description="Reason for job cancellation",
    )


class JobCancelResponse(BaseModel):
    """Response payload for job cancellation."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    tenant_id: str
    status: str
    cancelled: bool
    message: str


# ─── CHECKPOINT & ARTIFACT CONTRACTS (PHASE 8.7.3) ──────────────────────────


class CheckpointFileResponse(BaseModel):
    """Public safe metadata for an individual artifact file."""

    model_config = ConfigDict(frozen=True)

    relative_path: str
    sha256: str
    size_bytes: int
    is_safetensors: bool = False


class CheckpointResponse(BaseModel):
    """Public safe representation of a training checkpoint."""

    model_config = ConfigDict(frozen=True)

    checkpoint_id: str
    job_id: str
    tenant_id: str
    step: int
    epoch: float
    status: str
    artifact_type: str = "lora_adapter"
    is_final: bool = False
    manifest_sha256: str
    overall_sha256: str
    training_loss: float | None = None
    validation_loss: float | None = None
    created_at: datetime
    verified_at: datetime | None = None
    registered_at: datetime | None = None


class CheckpointListResponse(BaseModel):
    """Paginated list of checkpoints for a training job."""

    model_config = ConfigDict(frozen=True)

    items: list[CheckpointResponse]
    total: int
    limit: int
    offset: int


class CheckpointDetailResponse(BaseModel):
    """Detailed public safe representation of a checkpoint including file manifest."""

    model_config = ConfigDict(frozen=True)

    checkpoint_id: str
    job_id: str
    tenant_id: str
    step: int
    epoch: float
    status: str
    artifact_type: str = "lora_adapter"
    is_final: bool = False
    manifest_sha256: str
    overall_sha256: str
    training_loss: float | None = None
    validation_loss: float | None = None
    created_at: datetime
    verified_at: datetime | None = None
    registered_at: datetime | None = None
    files: list[CheckpointFileResponse] = Field(default_factory=list)


class CheckpointVerifyResponse(BaseModel):
    """Response payload for cryptographic artifact verification."""

    model_config = ConfigDict(frozen=True)

    checkpoint_id: str
    job_id: str
    tenant_id: str
    status: str
    verified: bool
    manifest_sha256: str
    verified_at: datetime
    message: str
