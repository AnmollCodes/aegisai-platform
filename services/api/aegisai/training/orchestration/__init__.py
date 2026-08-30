"""
AegisAI — Phase 8.6 TrainingOps Integration & Orchestration Package

Provides thin lifecycle coordination, worker leasing, SafeTensors CAS handoff,
candidate evaluation linkage, and zombie reaper sweeps.
"""

from __future__ import annotations

from aegisai.training.orchestration.config import TrainingOrchestrationConfig
from aegisai.training.orchestration.contracts import (
    OrchestrationCycleResult,
    TrainingExecutionContext,
    TrainingJobResponse,
    TrainingJobSubmissionRequest,
    TrainingOrchestrator,
)
from aegisai.training.orchestration.orchestrator import DefaultTrainingOrchestrator
from aegisai.training.orchestration.recovery import TrainingRecoveryCoordinator

__all__ = [
    "DefaultTrainingOrchestrator",
    "OrchestrationCycleResult",
    "TrainingExecutionContext",
    "TrainingJobResponse",
    "TrainingJobSubmissionRequest",
    "TrainingOrchestrationConfig",
    "TrainingOrchestrator",
    "TrainingRecoveryCoordinator",
]
