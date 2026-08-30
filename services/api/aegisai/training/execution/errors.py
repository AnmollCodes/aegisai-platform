"""
errors.py — Strongly-typed domain exceptions for TrainingOps execution runtime.
"""


class TrainingExecutionError(Exception):
    """Base exception for all TrainingOps runtime execution errors."""


class TrainingHardwareCapabilityError(TrainingExecutionError):
    """Raised when the requested hardware/method cannot be satisfied by host capabilities."""


class DatasetChecksumMismatchError(TrainingExecutionError):
    """Raised when materialized dataset content does not match the approved cryptographic hash."""


class TrainingCUDAMemoryError(TrainingExecutionError):
    """Raised on GPU Out-Of-Memory (OOM) condition."""


class TrainingTimeoutError(TrainingExecutionError):
    """Raised when training execution exceeds the configured wall-clock deadline."""


class TrainingLeaseLostError(TrainingExecutionError):
    """Raised when a worker's lease token or epoch is superseded by another worker."""


class TrainingSubprocessCrashError(TrainingExecutionError):
    """Raised when the training subprocess terminates unexpectedly with a non-zero exit code."""


class SafeTensorsValidationError(TrainingExecutionError):
    """Raised when the generated checkpoint header, tensor keys, or shape data are invalid."""
