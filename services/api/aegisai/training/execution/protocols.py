"""
protocols.py — Abstract interface definitions for TrainingBackend and CapabilityResolver.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from aegisai.training.execution.config import TrainingJobPlan
from aegisai.training.execution.enums import BackendIdentifier, BackendStatus


@dataclass(frozen=True)
class CapabilityReport:
    """Hardware and runtime diagnostic report for a specific host node."""

    backend_id: BackendIdentifier
    status: BackendStatus
    device_name: str
    device_memory_gb: float
    cuda_version: str | None
    driver_version: str | None
    supports_quantization: bool
    supports_lora: bool
    supports_qlora: bool
    rejection_reason: str | None = None


@dataclass(frozen=True)
class StepMetrics:
    """Strictly numeric telemetry metrics emitted during training steps."""

    step: int
    epoch: int
    loss: float
    learning_rate: float
    grad_norm: float
    tokens_per_sec: float
    gpu_memory_allocated_mb: float
    elapsed_ms: float


class TrainingBackend(Protocol):
    """Protocol for concrete ML training hardware backends."""

    @property
    def identifier(self) -> BackendIdentifier: ...

    def preflight_check(self, plan: TrainingJobPlan) -> CapabilityReport: ...

    def prepare_model(self, plan: TrainingJobPlan) -> Any: ...

    def prepare_peft(self, model: Any, plan: TrainingJobPlan) -> Any: ...

    def execute_train_loop(
        self,
        model: Any,
        tokenizer: Any,
        dataset_path: Path,
        plan: TrainingJobPlan,
        telemetry_callback: Any,
    ) -> Path: ...

    def cleanup(self) -> None: ...
