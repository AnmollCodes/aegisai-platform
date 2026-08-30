"""
AegisAI — Phase 8.1 TrainingOps Domain Contracts & Typed Models

Defines strictly typed, immutable Pydantic v2 domain records, configurations,
checkpoints, artifacts, worker lease contracts, and deterministic hashing functions.
Zero SQLAlchemy, database sessions, filesystem, or CUDA operations.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from aegisai.training.enums import (
    CheckpointStatus,
    CostStatus,
    DatasetStatus,
    JobPriority,
    MessageRole,
    QuantizationMode,
    ReproducibilityLevel,
    TrainingFailureCode,
    TrainingJobStatus,
    TrainingMethod,
)

# =============================================================================
# Type Constraints & Identifiers
# =============================================================================

DatasetId = Annotated[str, StringConstraints(min_length=3, max_length=64, pattern=r"^[a-z0-9-_]+$")]
JobId = Annotated[str, StringConstraints(min_length=3, max_length=64, pattern=r"^job_[a-z0-9-_]+$")]
CheckpointId = Annotated[
    str, StringConstraints(min_length=3, max_length=64, pattern=r"^chk_[a-z0-9-_]+$")
]
ArtifactId = Annotated[
    str, StringConstraints(min_length=3, max_length=64, pattern=r"^art_[a-z0-9-_]+$")
]
PublicationId = Annotated[
    str, StringConstraints(min_length=3, max_length=64, pattern=r"^pub_[a-z0-9-_]+$")
]
SHA256Hash = Annotated[
    str, StringConstraints(min_length=64, max_length=64, pattern=r"^[a-f0-9]{64}$")
]


# =============================================================================
# 1. Dataset & Sample Contracts
# =============================================================================


class TrainingMessage(BaseModel):
    """Single chat message within an instructional training sample."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: MessageRole
    content: Annotated[str, StringConstraints(min_length=1, max_length=32768)]


class TrainingSampleRecord(BaseModel):
    """Raw prompt-response sample formatted for causal instruction tuning."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str
    messages: list[TrainingMessage] = Field(min_length=2)


class NormalizedSampleRecord(BaseModel):
    """Sample normalized via Unicode NFKC with special-token delimiters verified."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str
    messages: list[TrainingMessage]
    sample_hash: SHA256Hash
    token_count: int = Field(ge=1)


class DatasetValidationIssue(BaseModel):
    """Detailed error or warning discovered during dataset validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    issue_type: Literal[
        "SCHEMA_ERROR", "DLP_VIOLATION", "SPECIAL_TOKEN_COLLISION", "UNICODE_ERROR", "CONTAMINATION"
    ]
    line_number: int | None = None
    sample_id: str | None = None
    message: str
    severity: Literal["ERROR", "WARNING"]


class ContaminationDetectionResult(BaseModel):
    """Result of MinHash LSH screening and exact n-gram Jaccard overlap analysis."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_contaminated: bool
    max_similarity: float = Field(ge=0.0, le=1.0)
    violating_pairs_count: int = Field(ge=0)
    evaluated_prompts_count: int = Field(ge=0)


class DatasetSplitStatistics(BaseModel):
    """Token and sample count statistics across train, validation, and test partitions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    train_count: int = Field(ge=0)
    validation_count: int = Field(ge=0)
    test_count: int = Field(ge=0)
    total_samples: int = Field(ge=0)
    min_tokens: int = Field(ge=0)
    max_tokens: int = Field(ge=0)
    avg_tokens: float = Field(ge=0.0)
    total_tokens: int = Field(ge=0)


class DatasetValidationResult(BaseModel):
    """Complete diagnostic result from the multi-stage dataset validation pipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_valid: bool
    content_identity_sha256: SHA256Hash | None = None
    materialization_sha256: SHA256Hash | None = None
    manifest_sha256: SHA256Hash | None = None
    statistics: DatasetSplitStatistics | None = None
    contamination: ContaminationDetectionResult | None = None
    issues: list[DatasetValidationIssue] = Field(default_factory=list)


class DatasetManifest(BaseModel):
    """Immutable manifest declaring cryptographic provenance of a dataset version."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_id: DatasetId
    version: str
    tenant_id: UUID
    content_identity_sha256: SHA256Hash
    materialization_sha256: SHA256Hash
    manifest_sha256: SHA256Hash
    sample_count: int = Field(ge=1)
    storage_uri: str
    created_at: datetime


class TrainingDatasetRecord(BaseModel):
    """Top-level dataset container record scoped to an organizational tenant."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_id: DatasetId
    tenant_id: UUID
    name: str
    description: str | None = None
    created_by: str
    created_at: datetime


class TrainingDatasetVersionRecord(BaseModel):
    """Immutable versioned dataset artifact containing partition metadata and status."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_id: DatasetId
    version: str
    tenant_id: UUID
    format: Literal["chat_messages"] = "chat_messages"
    content_identity_sha256: SHA256Hash
    materialization_sha256: SHA256Hash
    manifest_sha256: SHA256Hash
    sample_count: int = Field(ge=0)
    train_count: int = Field(ge=0)
    validation_count: int = Field(ge=0)
    test_count: int = Field(ge=0)
    storage_uri: str
    status: DatasetStatus = DatasetStatus.DRAFT
    created_at: datetime
    approved_at: datetime | None = None
    retired_at: datetime | None = None


# =============================================================================
# 2. Training Configuration & Hardware Profiles
# =============================================================================


class TrainingHyperparameters(BaseModel):
    """Validated bounds and parameters for SFT LoRA / QLoRA training."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: TrainingMethod = TrainingMethod.QLORA
    quantization: QuantizationMode = QuantizationMode.NF4
    lora_r: int = Field(default=16, ge=1, le=64)
    lora_alpha: int = Field(default=32, ge=1, le=128)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=0.5)
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    sequence_length: int = Field(default=2048, ge=128, le=4096)
    micro_batch_size: int = Field(default=1, ge=1, le=8)
    gradient_accumulation_steps: int = Field(default=8, ge=1, le=64)
    learning_rate: float = Field(default=2e-4, gt=0.0, le=1e-2)
    num_epochs: int = Field(default=3, ge=1, le=20)
    optimizer: Literal["adamw_bnb_8bit", "adamw_torch", "paged_adamw_8bit"] = "paged_adamw_8bit"
    scheduler: Literal["cosine", "linear", "constant"] = "cosine"
    warmup_ratio: float = Field(default=0.03, ge=0.0, le=0.2)
    weight_decay: float = Field(default=0.01, ge=0.0, le=0.1)
    seed: int = Field(default=42, ge=0, le=2147483647)
    gradient_checkpointing: bool = True
    precision: Literal["bfloat16", "float16"] = "bfloat16"
    checkpoint_interval_steps: int = Field(default=100, ge=10)


class TrainingConfigurationRecord(BaseModel):
    """Canonical immutable configuration binding hyperparameters, base model, and runtime."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    configuration_checksum: SHA256Hash
    dataset_id: DatasetId
    dataset_version: str
    dataset_materialization_sha256: SHA256Hash
    base_model_id: str
    base_model_revision: str | None = None
    tokenizer_id: str
    hyperparameters: TrainingHyperparameters
    reproducibility_level: ReproducibilityLevel = ReproducibilityLevel.CONFIGURATION_REPRODUCIBLE
    runtime_commit_sha: str
    python_version: str
    pytorch_version: str
    transformers_version: str
    peft_version: str
    cuda_version: str


class HardwareGPUProfile(BaseModel):
    """Physical GPU hardware capabilities queried via NVML / PyTorch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    gpu_index: int = Field(ge=0)
    gpu_name: str
    total_vram_mb: int = Field(ge=1024)
    compute_capability: str
    driver_version: str
    cuda_runtime_version: str


class WorkerRuntimeProfile(BaseModel):
    """Host worker execution environment and assigned GPU hardware."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    worker_id: str
    hostname: str
    worker_pid: int = Field(ge=1)
    python_version: str
    torch_version: str
    gpu_profile: HardwareGPUProfile


# =============================================================================
# 3. Training Job & Worker Fencing Contracts
# =============================================================================


class TrainingJobRecord(BaseModel):
    """Control plane record representing the end-to-end lifecycle of a training job."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: JobId
    tenant_id: UUID
    job_idempotency_hash: SHA256Hash
    dataset_id: DatasetId
    dataset_version: str
    base_model_id: str
    target_model_name: str
    baseline_model_id: str | None = None
    configuration_checksum: SHA256Hash
    hyperparameters: TrainingHyperparameters
    priority: JobPriority = JobPriority.NORMAL
    status: TrainingJobStatus = TrainingJobStatus.QUEUED
    worker_id: str | None = None
    worker_pid: int | None = None
    allocated_gpu_index: int | None = None
    lease_token: UUID | None = None
    lease_epoch: int = Field(default=0, ge=0)
    lease_renewed_at: datetime | None = None
    retry_count: int = Field(default=0, ge=0)
    max_retries: int = Field(default=2, ge=0)
    started_at: datetime | None = None
    completed_at: datetime | None = None
    duration_seconds: int | None = None
    cost_usd: float | None = None
    cost_status: CostStatus = CostStatus.UNPRICED
    error_code: TrainingFailureCode | None = None
    error_message: str | None = None
    created_by: str
    created_at: datetime


class LeaseClaim(BaseModel):
    """Payload representing a worker claiming a queued job."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: JobId
    worker_id: str
    worker_pid: int
    allocated_gpu_index: int
    claimed_at: datetime


class LeaseHeartbeat(BaseModel):
    """Payload transmitted periodically by the worker supervisor heartbeat thread."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: JobId
    worker_id: str
    lease_token: UUID
    lease_epoch: int
    heartbeat_at: datetime
    step: int = Field(ge=0)
    vram_mb: float = Field(ge=0.0)


class LeaseFence(BaseModel):
    """Fencing token tuple required for every authoritative worker database mutation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: JobId
    lease_token: UUID
    lease_epoch: int


class WorkerOwnership(BaseModel):
    """Authoritative token proving worker ownership of a job."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    worker_id: str
    worker_pid: int
    lease_token: UUID
    lease_epoch: int
    acquired_at: datetime
    expires_at: datetime


class TrainingCancellationRequest(BaseModel):
    """Administrative or user request to cancel an in-flight training job."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: JobId
    tenant_id: UUID
    requested_by: str
    reason: str
    requested_at: datetime


class TrainingJobResult(BaseModel):
    """Final outcome summary produced upon successful job completion."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: JobId
    status: TrainingJobStatus
    final_checkpoint_id: CheckpointId
    final_artifact_uri: str
    eval_run_id: str | None = None
    duration_seconds: int
    cost_usd: float | None = None
    cost_status: CostStatus


# =============================================================================
# 4. Checkpoint & Artifact Contracts
# =============================================================================


class CheckpointFileMetadata(BaseModel):
    """Cryptographic hash and size for an individual file in a checkpoint directory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sha256: SHA256Hash
    size_bytes: int = Field(ge=1)


class TrainingCheckpointManifest(BaseModel):
    """Authoritative manifest declaring all SafeTensors weights and configs in a checkpoint."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    checkpoint_id: CheckpointId
    job_id: JobId
    tenant_id: UUID
    base_model_id: str
    configuration_checksum: SHA256Hash
    dataset_materialization_sha256: SHA256Hash
    files: dict[str, CheckpointFileMetadata]
    overall_sha256: SHA256Hash
    is_final: bool = False
    created_at: datetime


class LoRAAdapterArtifact(BaseModel):
    """Domain record representing a verified standalone PEFT LoRA adapter artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_id: ArtifactId
    job_id: JobId
    tenant_id: UUID
    base_model_id: str
    adapter_type: Literal["LORA", "QLORA"] = "QLORA"
    r: int = Field(ge=1)
    lora_alpha: int = Field(ge=1)
    target_modules: list[str]
    storage_uri: str
    sha256: SHA256Hash
    size_bytes: int = Field(ge=1)
    status: CheckpointStatus = CheckpointStatus.VERIFIED
    created_at: datetime
    verified_at: datetime | None = None


class MergedModelArtifact(BaseModel):
    """Domain record representing a standalone merged model artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_id: ArtifactId
    source_adapter_artifact_id: ArtifactId
    tenant_id: UUID
    base_model_id: str
    storage_uri: str
    sha256: SHA256Hash
    size_bytes: int = Field(ge=1)
    status: CheckpointStatus = CheckpointStatus.VERIFIED
    created_at: datetime
    verified_at: datetime | None = None


class TrainingCheckpointRecord(BaseModel):
    """Control plane record tracking intermediate or final checkpoints."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    checkpoint_id: CheckpointId
    job_id: JobId
    tenant_id: UUID
    step: int = Field(ge=0)
    epoch: float = Field(ge=0.0)
    training_loss: float | None = None
    validation_loss: float | None = None
    storage_uri: str
    manifest_sha256: SHA256Hash
    overall_sha256: SHA256Hash
    is_final: bool = False
    status: CheckpointStatus = CheckpointStatus.CREATED
    created_at: datetime


class TwoPhasePublicationRecord(BaseModel):
    """Dual-write reconciliation record for atomic artifact publishing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    publication_id: PublicationId
    artifact_id: ArtifactId
    job_id: JobId
    tenant_id: UUID
    temporary_path: str
    final_storage_uri: str
    status: CheckpointStatus
    checksum: SHA256Hash
    created_at: datetime
    verified_at: datetime | None = None
    reconciled_at: datetime | None = None
    failure_reason: str | None = None


# =============================================================================
# 5. Telemetry, Evaluation, and Reproducibility Contracts
# =============================================================================


class TrainingStepMetric(BaseModel):
    """Numeric-only telemetry metrics emitted per training step. Zero prompt/text strings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: JobId
    step: int = Field(ge=0)
    epoch: float = Field(ge=0.0)
    loss: float = Field(ge=0.0)
    learning_rate: float = Field(gt=0.0)
    tokens_per_second: float = Field(ge=0.0)
    vram_mb: float = Field(ge=0.0)
    elapsed_seconds: float = Field(ge=0.0)
    gradient_norm: float | None = Field(default=None, ge=0.0)
    timestamp: datetime


class TrainingEvaluationLink(BaseModel):
    """Binding linking a training job and candidate checkpoint to an EvaluationRunner run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: JobId
    checkpoint_id: CheckpointId
    candidate_model_id: str
    candidate_version: str
    eval_dataset_id: str
    eval_run_id: str
    gate_decision: Literal["PASS", "FAIL", "INSUFFICIENT_DATA"] | None = None
    baseline_model_id: str | None = None
    created_at: datetime


class TrainingCostRecord(BaseModel):
    """Financial tracking and GPU duration record for an executed job."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: JobId
    tenant_id: UUID
    duration_seconds: int = Field(ge=0)
    gpu_model: str
    gpu_hourly_rate: float | None = None
    token_count: int = Field(ge=0)
    sample_count: int = Field(ge=0)
    cost_usd: float | None = None
    cost_status: CostStatus = CostStatus.UNPRICED
    reconciled_at: datetime | None = None


class ReproducibilityManifest(BaseModel):
    """Exhaustive audit record enabling exact or approximate training reconstruction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reproducibility_level: ReproducibilityLevel
    base_model_id: str
    base_model_sha: str | None = None
    tokenizer_id: str
    dataset_id: DatasetId
    dataset_version: str
    content_identity_sha256: SHA256Hash
    materialization_sha256: SHA256Hash
    configuration_checksum: SHA256Hash
    runtime_commit_sha: str
    python_version: str
    pytorch_version: str
    transformers_version: str
    peft_version: str
    cuda_version: str
    gpu_name: str
    seed: int
    artifact_sha256: SHA256Hash
    reproducibility_checksum: SHA256Hash


# =============================================================================
# Deterministic Checksum & Identity Pure Functions
# =============================================================================


def compute_sample_hash(sample: TrainingSampleRecord) -> str:
    """Computes a deterministic SHA-256 hash for a single normalized training sample."""
    payload = {
        "sample_id": sample.sample_id,
        "messages": [{"role": m.role.value, "content": m.content} for m in sample.messages],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_dataset_identity_checksum(samples: list[TrainingSampleRecord]) -> str:
    """
    Computes order-independent content identity hash.
    Sorts sample hashes alphabetically and computes overall SHA-256.
    """
    sample_hashes = [compute_sample_hash(s) for s in samples]
    sample_hashes.sort()
    combined = "\n".join(sample_hashes).encode("utf-8")
    return hashlib.sha256(combined).hexdigest()


def compute_training_materialization_checksum(samples: list[TrainingSampleRecord]) -> str:
    """
    Computes order-dependent materialization hash.
    Hashes the exact sequence of samples passed to the trainer.
    """
    sample_hashes = [compute_sample_hash(s) for s in samples]
    combined = "->".join(sample_hashes).encode("utf-8")
    return hashlib.sha256(combined).hexdigest()


def compute_training_config_checksum(
    dataset_materialization_sha256: str,
    base_model_id: str,
    tokenizer_id: str,
    hyperparameters: TrainingHyperparameters,
    runtime_commit_sha: str,
    python_version: str,
    pytorch_version: str,
    transformers_version: str,
    peft_version: str,
    cuda_version: str,
    reproducibility_level: ReproducibilityLevel = ReproducibilityLevel.CONFIGURATION_REPRODUCIBLE,
) -> str:
    """Computes deterministic SHA-256 for a training configuration."""
    canonical_payload = {
        "dataset_materialization_sha256": dataset_materialization_sha256,
        "base_model_id": base_model_id,
        "tokenizer_id": tokenizer_id,
        "hyperparameters": hyperparameters.model_dump(mode="json"),
        "reproducibility_level": reproducibility_level.value,
        "runtime_commit_sha": runtime_commit_sha,
        "python_version": python_version,
        "pytorch_version": pytorch_version,
        "transformers_version": transformers_version,
        "peft_version": peft_version,
        "cuda_version": cuda_version,
    }
    encoded = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_artifact_manifest_checksum(files: dict[str, CheckpointFileMetadata]) -> str:
    """Computes overall SHA-256 for an artifact manifest from sorted file entries."""
    canonical_files = {
        name: {"sha256": meta.sha256, "size_bytes": meta.size_bytes}
        for name, meta in sorted(files.items())
    }
    encoded = json.dumps(canonical_files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_job_idempotency_hash(
    tenant_id: UUID,
    base_model_id: str,
    dataset_version: str,
    configuration_checksum: str,
) -> str:
    """Computes unique idempotency hash per tenant and configuration to prevent duplicate runs."""
    payload = f"{tenant_id}:{base_model_id}:{dataset_version}:{configuration_checksum}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_reproducibility_checksum(
    reproducibility_level: ReproducibilityLevel,
    base_model_id: str,
    dataset_materialization_sha256: str,
    configuration_checksum: str,
    runtime_commit_sha: str,
    artifact_sha256: str,
) -> str:
    """Computes top-level reproducibility fingerprint."""
    payload = (
        f"{reproducibility_level.value}:{base_model_id}:{dataset_materialization_sha256}:"
        f"{configuration_checksum}:{runtime_commit_sha}:{artifact_sha256}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
