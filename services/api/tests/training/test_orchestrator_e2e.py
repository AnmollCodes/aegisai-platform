"""
test_orchestrator_e2e.py — End-to-end integration and trace verification under
DefaultTrainingOrchestrator.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from aegisai.database.models import TrainingDatasetVersion, TrainingJob
from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
from aegisai.training.enums import DatasetStatus, TrainingJobStatus
from aegisai.training.errors import TrainingLeaseLostError
from aegisai.training.execution.protocols import StepMetrics
from aegisai.training.orchestration import (
    DefaultTrainingOrchestrator,
    TrainingOrchestrationConfig,
)


@pytest.mark.asyncio
async def test_full_orchestration_vertical_trace_standard_lora(tmp_path: Path) -> None:
    """
    Vertical Proof Trace:
    APPROVED dataset -> Submit Job -> Claim Lease -> Capability Resolution ->
    Real StandardLoRA -> SafeTensors CAS Checkpoint -> EvaluationRunner ->
    COMPLETED State -> Telemetry Stream.
    """
    dataset_file = tmp_path / "train.jsonl"
    records = [{"input": f"Sample query {i}", "output": f"Sample response {i}"} for i in range(4)]
    content = "\n".join(json.dumps(r) for r in records).encode("utf-8")
    dataset_file.write_bytes(content)
    dataset_sha256 = hashlib.sha256(content).hexdigest()

    store_dir = tmp_path / "cas_store"
    artifact_store = LocalFilesystemArtifactStore(root=store_dir)

    tenant_id = uuid.uuid4()
    job_id = "job_lora_e2e_001"

    ds_ver = TrainingDatasetVersion(
        dataset_id="ds_vertical_01",
        version="v1.0",
        status=DatasetStatus.APPROVED.value,
        materialization_sha256=dataset_sha256,
        storage_uri=str(dataset_file),
    )

    job = TrainingJob(
        job_id=job_id,
        tenant_id=tenant_id,
        worker_id="worker_gpu_node_01",
        lease_token=uuid.uuid4(),
        lease_epoch=1,
        dataset_id="ds_vertical_01",
        dataset_version="v1.0",
        base_model_id="tiny-random-gpt2",
        target_model_name="aegis_finetuned_v1",
        status=TrainingJobStatus.VALIDATING.value,
        hyperparameters={
            "max_steps": 2,
            "batch_size": 2,
            "max_seq_length": 16,
            "learning_rate": 1e-3,
        },
    )

    mock_dataset_repo = MagicMock()
    mock_dataset_repo.get_version = AsyncMock(return_value=ds_ver)

    status_history: list[str] = []

    mock_job_repo = MagicMock()
    mock_job_repo.create_job = AsyncMock(return_value=job)
    mock_job_repo.claim_job_for_worker = AsyncMock(return_value=job)

    async def _fenced_update(session, **kwargs):
        target = kwargs.get("target_status")
        if target:
            val = target.value if hasattr(target, "value") else str(target)
            job.status = val
            status_history.append(val)
        return job

    mock_job_repo.fenced_update_job = AsyncMock(side_effect=_fenced_update)
    mock_job_repo.heartbeat_job = AsyncMock(return_value=True)

    # EvaluationRunner benchmark passes
    mock_eval_runner = MagicMock()
    mock_eval_runner.evaluate_candidate = AsyncMock(
        return_value=MagicMock(passed=True, score=0.95, message="All gates passed")
    )

    class TestSessionFactory:
        async def __aenter__(self):
            return MagicMock()

        async def __aexit__(self, *args):
            pass

    emitted_telemetry: list[StepMetrics] = []

    config = TrainingOrchestrationConfig(
        heartbeat_interval_seconds=5.0,
        lease_timeout_seconds=300,
        reconciliation_interval_seconds=60,
    )

    orchestrator = DefaultTrainingOrchestrator(
        dataset_repo=mock_dataset_repo,
        job_repo=mock_job_repo,
        artifact_store=artifact_store,
        evaluation_runner=mock_eval_runner,
        config=config,
    )

    result_job = await orchestrator.process_next_job(
        session_factory=TestSessionFactory,
        worker_id="worker_gpu_node_01",
        telemetry_sink=lambda m: emitted_telemetry.append(m),
    )

    assert result_job is not None
    assert result_job.status == TrainingJobStatus.COMPLETED.value
    assert TrainingJobStatus.RUNNING.value in status_history
    assert TrainingJobStatus.EVALUATING.value in status_history
    assert TrainingJobStatus.COMPLETED.value in status_history

    # Prove telemetry was captured with pure numeric scalars
    assert len(emitted_telemetry) >= 1
    metric = emitted_telemetry[0]
    assert metric.loss >= 0.0
    assert metric.step >= 0

    # Prove SafeTensors artifact was published to CAS storage
    published_manifests = list(store_dir.rglob("manifest.json"))
    assert len(published_manifests) == 1


@pytest.mark.asyncio
async def test_failure_trace_stale_worker_fenced_out_no_stale_completion(tmp_path: Path) -> None:
    """
    Failure / Fencing Proof Trace:
    Worker A (epoch 1) claims job -> Worker B takes lease (epoch 2) ->
    Worker A attempts state transition -> Fencing matches 0 rows ->
    TrainingLeaseLostError raised -> Zero stale completion or artifact corruption committed.
    """
    dataset_file = tmp_path / "ds.jsonl"
    records = [{"input": "Query", "output": "Response"}]
    dataset_file.write_bytes("\n".join(json.dumps(r) for r in records).encode("utf-8"))

    store_dir = tmp_path / "cas_store"
    artifact_store = LocalFilesystemArtifactStore(root=store_dir)

    tenant_id = uuid.uuid4()
    job_id = "job_split_brain_test"

    job_worker_a = TrainingJob(
        job_id=job_id,
        tenant_id=tenant_id,
        worker_id="worker_A",
        lease_token=uuid.uuid4(),
        lease_epoch=1,
        dataset_id="ds_test",
        dataset_version="v1.0",
        base_model_id="tiny-random-gpt2",
        status=TrainingJobStatus.VALIDATING.value,
        hyperparameters={"max_steps": 1, "batch_size": 2},
    )

    mock_dataset_repo = MagicMock()
    mock_dataset_repo.get_version = AsyncMock(
        return_value=TrainingDatasetVersion(
            dataset_id="ds_test",
            version="v1.0",
            status=DatasetStatus.APPROVED.value,
            materialization_sha256="c" * 64,
            storage_uri=str(dataset_file),
        )
    )

    mock_job_repo = MagicMock()
    mock_job_repo.claim_job_for_worker = AsyncMock(return_value=job_worker_a)

    # Worker B took lease; database is at epoch 2. Worker A's update fails
    mock_job_repo.fenced_update_job = AsyncMock(
        side_effect=TrainingLeaseLostError("Lease epoch 1 has been revoked by epoch 2")
    )
    mock_job_repo.heartbeat_job = AsyncMock(return_value=False)

    class TestSessionFactory:
        async def __aenter__(self):
            return MagicMock()

        async def __aexit__(self, *args):
            pass

    orchestrator = DefaultTrainingOrchestrator(
        dataset_repo=mock_dataset_repo,
        job_repo=mock_job_repo,
        artifact_store=artifact_store,
    )

    with pytest.raises(TrainingLeaseLostError, match="revoked by epoch 2"):
        await orchestrator.process_next_job(
            session_factory=TestSessionFactory,
            worker_id="worker_A",
        )

    # Prove no artifacts were registered in CAS store by stale worker A
    published_manifests = list(store_dir.rglob("manifest.json"))
    assert len(published_manifests) == 0
