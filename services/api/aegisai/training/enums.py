"""
AegisAI — Phase 8.1 TrainingOps Enums and State Machine Definitions

Defines canonical enum types, state machine constants, failure taxonomy,
and hardware profiling classifications for the TrainingOps subsystem.
"""

from __future__ import annotations

from enum import StrEnum


class MessageRole(StrEnum):
    """Supported chat message roles in instructional dataset samples."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class DatasetStatus(StrEnum):
    """Lifecycle states for a training dataset version."""

    DRAFT = "DRAFT"
    VALIDATING = "VALIDATING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    RETIRED = "RETIRED"


class TrainingJobStatus(StrEnum):
    """Lifecycle states for a fine-tuning job."""

    QUEUED = "QUEUED"
    VALIDATING = "VALIDATING"
    RUNNING = "RUNNING"
    EVALUATING = "EVALUATING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    LIMIT_EXCEEDED = "LIMIT_EXCEEDED"


class CheckpointStatus(StrEnum):
    """Lifecycle and publication verification states for a training checkpoint."""

    CREATED = "CREATED"
    VALIDATING = "VALIDATING"
    VERIFIED = "VERIFIED"
    REGISTER_PENDING = "REGISTER_PENDING"
    REGISTERED = "REGISTERED"
    ORPHANED = "ORPHANED"
    CORRUPTED = "CORRUPTED"
    RETIRED = "RETIRED"


class ArtifactType(StrEnum):
    """Supported machine learning artifact categories produced by TrainingOps."""

    LORA_ADAPTER = "lora_adapter"
    MERGED_MODEL = "merged_model"
    TOKENIZER = "tokenizer"
    DATASET_SPLIT = "dataset_split"


class ReproducibilityLevel(StrEnum):
    """Formally declared degree of training execution reproducibility."""

    BITWISE_VERIFIED = "BITWISE_VERIFIED"
    CONFIGURATION_REPRODUCIBLE = "CONFIGURATION_REPRODUCIBLE"
    ENVIRONMENT_DEPENDENT = "ENVIRONMENT_DEPENDENT"


class TrainingMethod(StrEnum):
    """Supported Parameter-Efficient Fine-Tuning algorithms."""

    LORA = "LORA"
    QLORA = "QLORA"


class QuantizationMode(StrEnum):
    """Base model precision quantization modes."""

    NONE = "none"
    INT8 = "8bit"
    NF4 = "4bit"


class JobPriority(StrEnum):
    """Queue scheduling priority levels for training jobs."""

    LOW = "LOW"
    NORMAL = "NORMAL"
    HIGH = "HIGH"
    URGENT = "URGENT"


class CostStatus(StrEnum):
    """Financial reconciliation status of training job execution costs."""

    UNPRICED = "UNPRICED"
    ESTIMATED = "ESTIMATED"
    RECONCILED = "RECONCILED"


class TrainingFailureCode(StrEnum):
    """Machine-readable taxonomy of fine-tuning failure modes."""

    DATASET_INVALID = "DATASET_INVALID"
    DATASET_TAMPERED = "DATASET_TAMPERED"
    DATASET_CONTAMINATED = "DATASET_CONTAMINATED"
    DLP_VIOLATION = "DLP_VIOLATION"
    GPU_UNAVAILABLE = "GPU_UNAVAILABLE"
    GPU_OOM = "GPU_OOM"
    CUDA_ERROR = "CUDA_ERROR"
    MODEL_LOAD_ERROR = "MODEL_LOAD_ERROR"
    TOKENIZER_ERROR = "TOKENIZER_ERROR"
    TRAINING_ERROR = "TRAINING_ERROR"
    CHECKPOINT_WRITE_ERROR = "CHECKPOINT_WRITE_ERROR"
    CHECKPOINT_CORRUPTED = "CHECKPOINT_CORRUPTED"
    ARTIFACT_CHECKSUM_MISMATCH = "ARTIFACT_CHECKSUM_MISMATCH"
    LEASE_LOST = "LEASE_LOST"
    WORKER_LOST = "WORKER_LOST"
    DB_ERROR = "DB_ERROR"
    EVALUATION_ERROR = "EVALUATION_ERROR"
    GATE_FAILED = "GATE_FAILED"
    CANCELLED = "CANCELLED"
    LIMIT_EXCEEDED = "LIMIT_EXCEEDED"
    PROMOTION_REJECTED = "PROMOTION_REJECTED"


class OperatorActionCategory(StrEnum):
    """Recommended remediation action category for operations teams."""

    RETRY_TRANSIENT = "RETRY_TRANSIENT"
    REDUCE_BATCH_OR_SEQ_LEN = "REDUCE_BATCH_OR_SEQ_LEN"
    FIX_DATASET_PAYLOAD = "FIX_DATASET_PAYLOAD"
    CHECK_GPU_HARDWARE = "CHECK_GPU_HARDWARE"
    INSPECT_GOVERNANCE = "INSPECT_GOVERNANCE"
    UNRECOVERABLE = "UNRECOVERABLE"
