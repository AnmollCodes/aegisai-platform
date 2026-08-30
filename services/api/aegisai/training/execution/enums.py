"""
enums.py — Execution status, backend identifiers, methods, and quantization enums.
"""

from enum import StrEnum


class TrainingMethod(StrEnum):
    LORA = "LORA"
    QLORA = "QLORA"


class QuantizationType(StrEnum):
    NONE = "NONE"
    FOUR_BIT = "4BIT"
    EIGHT_BIT = "8BIT"


class BackendIdentifier(StrEnum):
    CUDA_QLORA = "CUDA_QLORA"
    CUDA_LORA = "CUDA_LORA"
    INTEL_XPU_LORA = "INTEL_XPU_LORA"
    STANDARD_LORA = "STANDARD_LORA"


class BackendStatus(StrEnum):
    SUPPORTED = "SUPPORTED"
    GATED = "GATED"
    BLOCKED = "BLOCKED"
    DEV_ONLY = "DEV_ONLY"


class ReproducibilityLevel(StrEnum):
    BITWISE_VERIFIED = "BITWISE_VERIFIED"
    CONFIGURATION_REPRODUCIBLE = "CONFIGURATION_REPRODUCIBLE"
    ENVIRONMENT_DEPENDENT = "ENVIRONMENT_DEPENDENT"
