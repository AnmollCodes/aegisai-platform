"""
AegisAI — Phase 8.6 TrainingOps Orchestration Contracts & Protocols

Defines typed request/response models, execution contexts, and the thin
TrainingOrchestrator protocol interface.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from aegisai.database.models import TrainingJob
from aegisai.training.contracts import (
    TrainingHyperparameters,
)
from aegisai.training.enums import (
    JobPriority,
    ReproducibilityLevel,
    TrainingJobStatus,
)
from aegisai.training.execution.protocols import StepMetrics


class TrainingJobSubmissionRequest(BaseModel):
    """Client request model for submitting a fine-tuning job."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_id: str
    dataset_version: str
    base_model_id: str
    target_model_name: str
    hyperparameters: TrainingHyperparameters
    baseline_model_id: str | None = None
    priority: JobPriority = JobPriority.NORMAL
    requested_runtime_profile: str = "gpu_standard"
    reproducibility_level: ReproducibilityLevel = ReproducibilityLevel.CONFIGURATION_REPRODUCIBLE
    runtime_commit_sha: str = ""
    idempotency_key: str | None = None


class TrainingJobResponse(BaseModel):
    """Response model representing a submitted or queried training job."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: str
    tenant_id: uuid.UUID
    status: TrainingJobStatus
    dataset_id: str
    dataset_version: str
    base_model_id: str
    target_model_name: str
    configuration_checksum: str
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    worker_id: str | None = None
    error_code: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class TrainingExecutionContext:
    """Immutable context encapsulating a claimed job's worker execution environment."""

    job_id: str
    tenant_id: uuid.UUID
    worker_id: str
    lease_token: uuid.UUID
    lease_epoch: int
    dataset_id: str
    dataset_version: str
    dataset_path: str
    dataset_sha256: str
    base_model_id: str
    target_model_name: str
    staging_dir: str
    telemetry_sink: Callable[[StepMetrics], Any] | None = None


@dataclass(frozen=True)
class OrchestrationCycleResult:
    """Summary metrics of an orchestration loop pass."""

    claimed_jobs: int = 0
    completed_jobs: int = 0
    failed_jobs: int = 0
    reconciled_jobs: int = 0


@runtime_checkable
class TrainingOrchestrator(Protocol):
    """Thin orchestration coordinator interface for TrainingOps lifecycle operations."""

    async def submit_job(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID,
        request: TrainingJobSubmissionRequest,
        created_by: str = "system",
    ) -> TrainingJob:
        """Validates dataset approval, checks idempotency, and enqueues the job."""
        ...

    async def process_next_job(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        worker_id: str,
        allocated_gpu_index: int | None = None,
        telemetry_sink: Callable[[StepMetrics], Any] | None = None,
    ) -> TrainingJob | None:
        """Claims a QUEUED job and orchestrates execution through completion."""
        ...

    async def cancel_job(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID,
        job_id: str,
        reason: str,
    ) -> bool:
        """Sets cancellation intent and signals active workers."""
        ...

    async def reconcile_stale_leases(
        self,
        session: AsyncSession,
        *,
        now: datetime | None = None,
    ) -> int:
        """Runs the zombie reaper sweep using configuration-driven lease timeouts."""
        ...
