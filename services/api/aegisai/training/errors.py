"""
AegisAI — Phase 8.1 TrainingOps Domain Errors and Typed Exceptions

Defines typed exceptions for the TrainingOps subsystem inheriting from AegisAIError.
"""

from __future__ import annotations

from http import HTTPStatus
from typing import Any

from aegisai.errors import AegisAIError, ErrorCode
from aegisai.training.enums import OperatorActionCategory, TrainingFailureCode


class TrainingDomainError(AegisAIError):
    """Base exception for all training subsystem errors."""

    code: str = ErrorCode.INTERNAL_ERROR
    status_code: int = HTTPStatus.INTERNAL_SERVER_ERROR
    failure_code: TrainingFailureCode = TrainingFailureCode.TRAINING_ERROR
    retryable: bool = False
    operator_action: OperatorActionCategory = OperatorActionCategory.UNRECOVERABLE

    def __init__(
        self,
        message: str | None = None,
        *,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message=message, details=details, cause=cause)


class DatasetValidationError(TrainingDomainError):
    """Raised when a dataset fails schema, encoding, special-token, or PII/DLP screening."""

    code = ErrorCode.VALIDATION_ERROR
    status_code = HTTPStatus.UNPROCESSABLE_ENTITY
    failure_code = TrainingFailureCode.DATASET_INVALID
    retryable = False
    operator_action = OperatorActionCategory.FIX_DATASET_PAYLOAD


class DatasetContaminatedError(TrainingDomainError):
    """Raised when train and test splits violate contamination/leakage thresholds."""

    code = ErrorCode.VALIDATION_ERROR
    status_code = HTTPStatus.UNPROCESSABLE_ENTITY
    failure_code = TrainingFailureCode.DATASET_CONTAMINATED
    retryable = False
    operator_action = OperatorActionCategory.FIX_DATASET_PAYLOAD


class TrainingQuotaExceededError(TrainingDomainError):
    """Raised when a tenant exceeds active concurrent jobs or GPU hour allocations."""

    code = ErrorCode.RATE_LIMITED
    status_code = HTTPStatus.TOO_MANY_REQUESTS
    failure_code = TrainingFailureCode.LIMIT_EXCEEDED
    retryable = False
    operator_action = OperatorActionCategory.CHECK_GPU_HARDWARE


class BaseModelNotFoundError(TrainingDomainError):
    """Raised when the base foundational model is not registered in ModelRegistry."""

    code = ErrorCode.NOT_FOUND
    status_code = HTTPStatus.NOT_FOUND
    failure_code = TrainingFailureCode.MODEL_LOAD_ERROR
    retryable = False
    operator_action = OperatorActionCategory.FIX_DATASET_PAYLOAD


class TrainingJobNotFoundError(TrainingDomainError):
    """Raised when a requested training job ID does not exist for the authenticated tenant."""

    code = ErrorCode.NOT_FOUND
    status_code = HTTPStatus.NOT_FOUND
    failure_code = TrainingFailureCode.TRAINING_ERROR
    retryable = False
    operator_action = OperatorActionCategory.FIX_DATASET_PAYLOAD


class TrainingLeaseLostError(TrainingDomainError):
    """Raised when a worker attempts a database write after losing its lease epoch."""

    code = ErrorCode.CONFLICT
    status_code = HTTPStatus.CONFLICT
    failure_code = TrainingFailureCode.LEASE_LOST
    retryable = False
    operator_action = OperatorActionCategory.RETRY_TRANSIENT


class TrainingIdempotencyConflictError(TrainingDomainError):
    """Raised when an identical job is already QUEUED or RUNNING for the tenant."""

    code = ErrorCode.CONFLICT
    status_code = HTTPStatus.CONFLICT
    failure_code = TrainingFailureCode.TRAINING_ERROR
    retryable = False
    operator_action = OperatorActionCategory.FIX_DATASET_PAYLOAD


class CheckpointCorruptedError(TrainingDomainError):
    """Raised when a checkpoint fails SHA-256 integrity or SafeTensors header validation."""

    code = ErrorCode.INTERNAL_ERROR
    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
    failure_code = TrainingFailureCode.CHECKPOINT_CORRUPTED
    retryable = False
    operator_action = OperatorActionCategory.RETRY_TRANSIENT


class ArtifactNotFoundError(TrainingDomainError):
    """Raised when a referenced artifact URI or checkpoint file does not exist in storage."""

    code = ErrorCode.NOT_FOUND
    status_code = HTTPStatus.NOT_FOUND
    failure_code = TrainingFailureCode.ARTIFACT_CHECKSUM_MISMATCH
    retryable = False
    operator_action = OperatorActionCategory.UNRECOVERABLE


class TrainingExecutionError(TrainingDomainError):
    """Raised when the training execution subprocess crashes or fails."""

    code = ErrorCode.INTERNAL_ERROR
    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
    failure_code = TrainingFailureCode.TRAINING_ERROR
    retryable = False
    operator_action = OperatorActionCategory.UNRECOVERABLE


class TrainingCUDAMemoryError(TrainingDomainError):
    """Raised when training exhausts GPU VRAM (CUDA Out of Memory)."""

    code = ErrorCode.INTERNAL_ERROR
    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
    failure_code = TrainingFailureCode.GPU_OOM
    retryable = False
    operator_action = OperatorActionCategory.REDUCE_BATCH_OR_SEQ_LEN


class TrainingCancelledError(TrainingDomainError):
    """Raised when a training job is cooperatively cancelled by user or administrator."""

    code = "CLIENT_CLOSED_REQUEST"
    status_code: int = 499
    failure_code = TrainingFailureCode.CANCELLED
    retryable = False
    operator_action = OperatorActionCategory.UNRECOVERABLE


class DatasetImmutableError(TrainingDomainError):
    """Raised when an attempted mutation targets an approved immutable dataset version."""

    code = ErrorCode.CONFLICT
    status_code = HTTPStatus.CONFLICT
    failure_code = TrainingFailureCode.DATASET_INVALID
    retryable = False
    operator_action = OperatorActionCategory.FIX_DATASET_PAYLOAD


class DatasetLifecycleError(TrainingDomainError):
    """Raised on invalid dataset lifecycle state transitions."""

    code = ErrorCode.VALIDATION_ERROR
    status_code = HTTPStatus.BAD_REQUEST
    failure_code = TrainingFailureCode.DATASET_INVALID
    retryable = False
    operator_action = OperatorActionCategory.FIX_DATASET_PAYLOAD


class TrainingStateTransitionError(TrainingDomainError):
    """Raised on illegal training job lifecycle state transitions."""

    code = ErrorCode.VALIDATION_ERROR
    status_code = HTTPStatus.BAD_REQUEST
    failure_code = TrainingFailureCode.TRAINING_ERROR
    retryable = False
    operator_action = OperatorActionCategory.FIX_DATASET_PAYLOAD


class ArtifactPublicationError(TrainingDomainError):
    """Raised on artifact publication failures: path traversal, overwrite attempt, or
    a filesystem operation that would violate two-phase atomicity invariants."""

    code = ErrorCode.INTERNAL_ERROR
    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
    failure_code = TrainingFailureCode.CHECKPOINT_WRITE_ERROR
    retryable = False
    operator_action = OperatorActionCategory.UNRECOVERABLE


class ArtifactChecksumMismatchError(TrainingDomainError):
    """Raised when post-publication SHA-256 verification of an artifact file fails,
    indicating on-disk corruption or a tampered artifact."""

    code = ErrorCode.INTERNAL_ERROR
    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
    failure_code = TrainingFailureCode.ARTIFACT_CHECKSUM_MISMATCH
    retryable = False
    operator_action = OperatorActionCategory.UNRECOVERABLE


class ArtifactOrphanedError(TrainingDomainError):
    """Raised when the reconciler detects a REGISTER_PENDING artifact that cannot be
    recovered — files are missing, corrupted, or the publication window has expired."""

    code = ErrorCode.INTERNAL_ERROR
    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
    failure_code = TrainingFailureCode.CHECKPOINT_CORRUPTED
    retryable = False
    operator_action = OperatorActionCategory.UNRECOVERABLE
