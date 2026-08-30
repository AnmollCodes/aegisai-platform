"""
worker.py — High-level training worker execution orchestrating subprocess and publication.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.database.models import TrainingJob
from aegisai.training.artifacts.publisher import ArtifactPublisher
from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
from aegisai.training.enums import ArtifactType, TrainingJobStatus
from aegisai.training.execution.config import (
    TrainingHyperparameters,
    TrainingJobPlan,
)
from aegisai.training.execution.enums import (
    QuantizationType,
    TrainingMethod,
)
from aegisai.training.execution.errors import (
    TrainingExecutionError,
    TrainingLeaseLostError,
)
from aegisai.training.execution.protocols import StepMetrics
from aegisai.training.execution.supervisor import TrainingSubprocessSupervisor
from aegisai.training.jobs.repository import TrainingJobRepository

logger = logging.getLogger(__name__)


class TrainingWorkerExecutor:
    """Executes a claimed training job with continuous lease fencing and artifact publication."""

    def __init__(
        self,
        job_repo: TrainingJobRepository,
        artifact_store: LocalFilesystemArtifactStore,
        evaluation_runner: Any | None = None,
        heartbeat_interval_seconds: float = 10.0,
    ) -> None:
        self.job_repo = job_repo
        self.artifact_store = artifact_store
        self.evaluation_runner = evaluation_runner
        self.heartbeat_interval_seconds = heartbeat_interval_seconds

    async def execute_job(
        self,
        session_factory: Callable[[], AsyncSession],
        job: TrainingJob,
        *,
        dataset_path: str,
        dataset_sha256: str,
        staging_dir: str,
        telemetry_sink: Callable[[StepMetrics], Any] | None = None,
    ) -> TrainingJob:
        """Runs the full vertical training execution pipeline under strict lease fencing."""
        assert job.lease_token is not None
        assert job.lease_epoch is not None
        assert job.worker_id is not None

        worker_id: str = job.worker_id
        lease_token: uuid.UUID | str = job.lease_token
        lease_epoch: int = job.lease_epoch

        # 1. Fenced Transition: CLAIMED -> RUNNING
        async with session_factory() as session:
            job = await self.job_repo.fenced_update_job(
                session,
                job_id=job.job_id,
                worker_id=worker_id,
                lease_token=lease_token,
                lease_epoch=lease_epoch,
                target_status=TrainingJobStatus.RUNNING,
                event_type="JOB_STARTED",
                event_message=f"Worker {worker_id} started training execution.",
            )

        # 2. Build TrainingJobPlan
        hp_raw = job.hyperparameters or {}
        hp = TrainingHyperparameters(
            learning_rate=float(hp_raw.get("learning_rate", 2e-4)),
            batch_size=int(hp_raw.get("batch_size", 4)),
            gradient_accumulation_steps=int(hp_raw.get("gradient_accumulation_steps", 4)),
            max_seq_length=int(hp_raw.get("max_seq_length", 2048)),
            max_steps=int(hp_raw.get("max_steps", 500)),
            max_epochs=int(hp_raw.get("max_epochs", 3)),
            warmup_steps=int(hp_raw.get("warmup_steps", 20)),
            weight_decay=float(hp_raw.get("weight_decay", 0.01)),
            seed=int(hp_raw.get("seed", 42)),
            lora_r=int(hp_raw.get("lora_r", 16)),
            lora_alpha=int(hp_raw.get("lora_alpha", 32)),
            lora_dropout=float(hp_raw.get("lora_dropout", 0.05)),
            target_modules=tuple(hp_raw.get("target_modules", ("q_proj", "v_proj"))),
        )

        plan = TrainingJobPlan(
            job_id=job.job_id,
            tenant_id=job.tenant_id,
            base_model=job.base_model_id,
            tokenizer=job.base_model_id,
            training_method=TrainingMethod.LORA,
            quantization=QuantizationType.NONE,
            hyperparameters=hp,
            dataset_version_id=job.tenant_id,  # Linked dataset version UUID
            dataset_materialization_sha256=dataset_sha256,
            dataset_materialized_path=dataset_path,
            output_staging_dir=staging_dir,
        )

        supervisor = TrainingSubprocessSupervisor(plan)
        heartbeat_task: asyncio.Task[None] | None = None
        adapter_output_dir: Path | None = None

        lease_lost_event = asyncio.Event()

        # Background heartbeat loop enforcing continuous lease fencing
        async def _heartbeat_loop() -> None:
            try:
                while True:
                    await asyncio.sleep(self.heartbeat_interval_seconds)
                    async with session_factory() as s:
                        alive = await self.job_repo.heartbeat_job(
                            s,
                            job_id=job.job_id,
                            worker_id=worker_id,
                            lease_token=lease_token,
                            lease_epoch=lease_epoch,
                        )
                        if not alive:
                            logger.error(
                                "Lease lost during training for job %s, terminating",
                                job.job_id,
                            )
                            lease_lost_event.set()
                            await supervisor.terminate(force=True)
                            return
            except asyncio.CancelledError:
                pass

        heartbeat_task = asyncio.create_task(_heartbeat_loop())

        try:
            # 3. Stream StepMetrics and await completion event
            async for event in supervisor.execute():
                if lease_lost_event.is_set():
                    raise TrainingLeaseLostError(f"Lease lost on job {job.job_id}")
                if isinstance(event, StepMetrics):
                    if telemetry_sink:
                        res = telemetry_sink(event)
                        if asyncio.iscoroutine(res):
                            await res
                elif isinstance(event, dict) and event.get("event_type") == "TRAINING_COMPLETE":
                    adapter_output_dir = Path(event["adapter_dir"])

            if lease_lost_event.is_set():
                raise TrainingLeaseLostError(f"Lease lost on job {job.job_id}")

            if adapter_output_dir is None or not adapter_output_dir.exists():
                raise TrainingExecutionError(
                    "Training subprocess ended without producing an adapter output."
                )

            # Stop heartbeat loop before final publication
            if heartbeat_task:
                heartbeat_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await heartbeat_task

            # 4. Atomic Publication to Phase 8.4 ArtifactStore
            publisher = ArtifactPublisher(self.artifact_store)
            artifact_id = f"art_lora_{job.job_id}"
            tmp_pub = publisher.begin_publication(
                artifact_id=artifact_id,
                tenant_id=job.tenant_id,
                job_id=job.job_id,
            )

            # Copy generated adapter files to staging directory
            import shutil

            for item in adapter_output_dir.iterdir():
                if item.is_file():
                    shutil.copy2(item, tmp_pub / item.name)

            pub_result = publisher.publish(
                artifact_id=artifact_id,
                tenant_id=job.tenant_id,
                job_id=job.job_id,
                artifact_type=ArtifactType.LORA_ADAPTER,
                tmp_dir=tmp_pub,
            )

            # 5. Optional LLMOps Evaluation Runner handoff
            if self.evaluation_runner:
                async with session_factory() as session:
                    job = await self.job_repo.fenced_update_job(
                        session,
                        job_id=job.job_id,
                        worker_id=worker_id,
                        lease_token=lease_token,
                        lease_epoch=lease_epoch,
                        target_status=TrainingJobStatus.EVALUATING,
                        event_type="EVALUATION_STARTED",
                        event_message="Candidate adapter published, evaluation runner triggered.",
                    )

                eval_result = await self.evaluation_runner.evaluate_candidate(
                    artifact_uri=pub_result.final_uri,
                    manifest_checksum=pub_result.manifest_checksum,
                )
                if not getattr(eval_result, "passed", True):
                    raise TrainingExecutionError(
                        f"Candidate adapter evaluation failed: {eval_result}"
                    )

            # 6. Fenced Transition: RUNNING/EVALUATING -> COMPLETED
            async with session_factory() as session:
                job = await self.job_repo.fenced_update_job(
                    session,
                    job_id=job.job_id,
                    worker_id=worker_id,
                    lease_token=lease_token,
                    lease_epoch=lease_epoch,
                    target_status=TrainingJobStatus.COMPLETED,
                    event_type="JOB_COMPLETED",
                    event_message=f"Training succeeded. Artifact URI: {pub_result.final_uri}",
                )
            return job

        except Exception as exc:
            if heartbeat_task and not heartbeat_task.done():
                heartbeat_task.cancel()

            if lease_lost_event.is_set():
                raise TrainingLeaseLostError(f"Lease lost on job {job.job_id}") from exc

            # Transition to FAILED if lease was not lost to another worker
            if not isinstance(exc, TrainingLeaseLostError):
                with contextlib.suppress(Exception):
                    async with session_factory() as session:
                        job = await self.job_repo.fenced_update_job(
                            session,
                            job_id=job.job_id,
                            worker_id=worker_id,
                            lease_token=lease_token,
                            lease_epoch=lease_epoch,
                            target_status=TrainingJobStatus.FAILED,
                            error_code=exc.__class__.__name__,
                            error_message=str(exc)[:300],
                            event_type="JOB_FAILED",
                            event_message=f"Execution error: {str(exc)[:200]}",
                        )
            raise
