"""
aegisai.training.execution — Multi-backend capability-driven training runtime.
"""

from aegisai.training.execution.capability import TrainingCapabilityResolver
from aegisai.training.execution.config import TrainingHyperparameters, TrainingJobPlan
from aegisai.training.execution.enums import (
    BackendIdentifier,
    BackendStatus,
    QuantizationType,
    ReproducibilityLevel,
    TrainingMethod,
)
from aegisai.training.execution.errors import (
    DatasetChecksumMismatchError,
    SafeTensorsValidationError,
    TrainingCUDAMemoryError,
    TrainingExecutionError,
    TrainingHardwareCapabilityError,
    TrainingLeaseLostError,
    TrainingSubprocessCrashError,
    TrainingTimeoutError,
)
from aegisai.training.execution.protocols import CapabilityReport, StepMetrics, TrainingBackend

__all__ = [
    "BackendIdentifier",
    "BackendStatus",
    "CapabilityReport",
    "DatasetChecksumMismatchError",
    "QuantizationType",
    "ReproducibilityLevel",
    "SafeTensorsValidationError",
    "StepMetrics",
    "TrainingBackend",
    "TrainingCUDAMemoryError",
    "TrainingCapabilityResolver",
    "TrainingExecutionError",
    "TrainingHardwareCapabilityError",
    "TrainingHyperparameters",
    "TrainingJobPlan",
    "TrainingLeaseLostError",
    "TrainingMethod",
    "TrainingSubprocessCrashError",
    "TrainingTimeoutError",
]
