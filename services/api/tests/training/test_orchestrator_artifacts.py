"""
test_orchestrator_artifacts.py — Checkpoint and artifact store handoff tests under orchestrator.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from aegisai.database.models import TrainingDatasetVersion, TrainingJob
from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
from aegisai.training.enums import DatasetStatus, TrainingJobStatus
from aegisai.training.orchestration import DefaultTrainingOrchestrator


@pytest.mark.asyncio
async def test_orchestrator_delegates_to_artifact_store_and_publishes_manifest(
    tmp_path: Path,
) -> None:
    """Orchestrator processes a claimed job, trains on CPU, and publishes SafeTensors CAS
    to store."""
    dataset_file = tmp_path / "ds.jsonl"
    records = [{"input": f"prompt {i}", "output": f"response {i}"} for i in range(2)]
    content = "\n".join(json.dumps(r) for r in records).encode("utf-8")
    dataset_file.write_bytes(content)

    store_dir = tmp_path / "cas_store"
    artifact_store = LocalFilesystemArtifactStore(root=store_dir)

    tenant_id = uuid.uuid4()
    job_id = "job_art_handoff_001"

    job = TrainingJob(
        job_id=job_id,
        tenant_id=tenant_id,
        worker_id="worker_art_01",
        lease_token=uuid.uuid4(),
        lease_epoch=1,
        dataset_id="ds_art",
        dataset_version="v1.0",
        base_model_id="tiny-random-gpt2",
        status=TrainingJobStatus.VALIDATING.value,
        hyperparameters={"max_steps": 1, "batch_size": 2, "learning_rate": 1e-3},
    )

    import hashlib

    sha256 = hashlib.sha256(content).hexdigest()

    mock_dataset_repo = MagicMock()
    mock_dataset_repo.get_version = AsyncMock(
        return_value=TrainingDatasetVersion(
            dataset_id="ds_art",
            version="v1.0",
            status=DatasetStatus.APPROVED.value,
            materialization_sha256=sha256,
            storage_uri=str(dataset_file),
        )
    )

    mock_job_repo = MagicMock()
    mock_job_repo.claim_job_for_worker = AsyncMock(return_value=job)

    async def _fenced_update(session, **kwargs):
        target = kwargs.get("target_status")
        if target:
            job.status = target.value if hasattr(target, "value") else str(target)
        return job

    mock_job_repo.fenced_update_job = AsyncMock(side_effect=_fenced_update)
    mock_job_repo.heartbeat_job = AsyncMock(return_value=True)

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

    result_job = await orchestrator.process_next_job(
        session_factory=TestSessionFactory,
        worker_id="worker_art_01",
    )

    assert result_job is not None
    assert result_job.status == TrainingJobStatus.COMPLETED.value

    # Verify manifest.json exists in CAS artifact store
    manifests = list(store_dir.rglob("manifest.json"))
    assert len(manifests) == 1
