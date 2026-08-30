"""
AegisAI — Phase 8.7 Dataset API Test Fixtures

Provides test clients, in-memory repository mock adapters,
authenticated identity contexts, and helper factories for testing /api/v1/training/datasets.
"""

from __future__ import annotations

import hashlib
import json
import struct
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.config import get_settings
from aegisai.database.connection import get_db
from aegisai.database.models import (
    TrainingDataset,
    TrainingDatasetVersion,
    TrainingJob,
)
from aegisai.main import create_app
from aegisai.rag.factory import create_rag_pipeline
from aegisai.training.artifacts.repository import CheckpointRow
from aegisai.training.artifacts.verifier import compute_manifest_checksum
from aegisai.training.contracts import CheckpointFileMetadata
from aegisai.training.enums import CostStatus, DatasetStatus, TrainingJobStatus
from aegisai.training.errors import (
    DatasetImmutableError,
    DatasetLifecycleError,
    TrainingIdempotencyConflictError,
    TrainingStateTransitionError,
)

TENANT_A = "11111111-1111-1111-1111-111111111111"
TENANT_B = "22222222-2222-2222-2222-222222222222"
USER_ADMIN = "admin-user-001"
USER_MEMBER = "member-user-001"
USER_VIEWER = "viewer-user-001"


class InMemoryDatasetStore:
    """Thread-safe in-memory store simulating PostgreSQL persistence for dataset tests."""

    def __init__(self) -> None:
        self.datasets: dict[tuple[uuid.UUID, str], TrainingDataset] = {}
        self.versions: dict[tuple[uuid.UUID, str, str], TrainingDatasetVersion] = {}

    def clear(self) -> None:
        self.datasets.clear()
        self.versions.clear()

    async def create_dataset(
        self,
        session: Any,
        *,
        tenant_id: uuid.UUID | str,
        dataset_id: str,
        name: str,
        description: str = "",
        created_by: str = "system",
        created_at: datetime | None = None,
    ) -> TrainingDataset:
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        now_utc = created_at or datetime.now(UTC)
        key = (t_id, dataset_id)
        if key in self.datasets:
            # PostgreSQL unique constraint simulation
            raise Exception(f"Dataset '{dataset_id}' already exists for tenant.")
        d = TrainingDataset(
            dataset_id=dataset_id,
            tenant_id=t_id,
            name=name,
            description=description,
            created_by=created_by,
            created_at=now_utc,
        )
        self.datasets[key] = d
        return d

    async def get_dataset(
        self,
        session: Any,
        *,
        tenant_id: uuid.UUID | str,
        dataset_id: str,
    ) -> TrainingDataset | None:
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        return self.datasets.get((t_id, dataset_id))

    async def list_datasets(
        self,
        session: Any,
        *,
        tenant_id: uuid.UUID | str,
        limit: int = 100,
        offset: int = 0,
    ) -> list[TrainingDataset]:
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        filtered = [d for (tid, _), d in self.datasets.items() if tid == t_id]
        filtered.sort(key=lambda d: d.created_at, reverse=True)
        return filtered[offset : offset + limit]

    async def create_version(
        self,
        session: Any,
        *,
        tenant_id: uuid.UUID | str,
        dataset_id: str,
        version: str,
        content_identity_sha256: str,
        materialization_sha256: str,
        manifest_sha256: str,
        sample_count: int,
        train_count: int,
        validation_count: int,
        test_count: int,
        storage_uri: str,
        format: str = "chat_messages",
        status: DatasetStatus | str = DatasetStatus.DRAFT,
        normalization_version: str = "v1.0.0",
        validator_version: str = "v1.0.0",
        dlp_policy_version: str = "v1.0.0",
        contamination_policy_version: str = "v1.0.0",
        validation_summary: dict[str, Any] | None = None,
        created_at: datetime | None = None,
    ) -> TrainingDatasetVersion:
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        now_utc = created_at or datetime.now(UTC)
        status_val = status.value if isinstance(status, DatasetStatus) else str(status)
        key = (t_id, dataset_id, version)

        existing = self.versions.get(key)
        if existing is not None:
            if existing.status == DatasetStatus.APPROVED.value:
                raise DatasetImmutableError(
                    f"Dataset version '{dataset_id}:{version}' is already approved and immutable."
                )
            raise DatasetLifecycleError(
                f"Dataset version '{dataset_id}:{version}' already exists "
                f"in status '{existing.status}'."
            )

        ver = TrainingDatasetVersion(
            dataset_id=dataset_id,
            version=version,
            tenant_id=t_id,
            format=format,
            content_identity_sha256=content_identity_sha256,
            materialization_sha256=materialization_sha256,
            manifest_sha256=manifest_sha256,
            sample_count=sample_count,
            train_count=train_count,
            validation_count=validation_count,
            test_count=test_count,
            storage_uri=storage_uri,
            status=status_val,
            normalization_version=normalization_version,
            validator_version=validator_version,
            dlp_policy_version=dlp_policy_version,
            contamination_policy_version=contamination_policy_version,
            validation_summary=validation_summary or {},
            created_at=now_utc,
            approved_at=now_utc if status_val == DatasetStatus.APPROVED.value else None,
        )
        self.versions[key] = ver
        return ver

    async def get_version(
        self,
        session: Any,
        *,
        tenant_id: uuid.UUID | str,
        dataset_id: str,
        version: str,
    ) -> TrainingDatasetVersion | None:
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        return self.versions.get((t_id, dataset_id, version))

    async def list_versions(
        self,
        session: Any,
        *,
        tenant_id: uuid.UUID | str,
        dataset_id: str,
        limit: int = 100,
        offset: int = 0,
    ) -> list[TrainingDatasetVersion]:
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        filtered = [
            v for (tid, did, _), v in self.versions.items() if tid == t_id and did == dataset_id
        ]
        filtered.sort(key=lambda v: v.created_at, reverse=True)
        return filtered[offset : offset + limit]

    async def approve_version(
        self,
        session: Any,
        *,
        tenant_id: uuid.UUID | str,
        dataset_id: str,
        version: str,
        now: datetime | None = None,
    ) -> TrainingDatasetVersion:
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        key = (t_id, dataset_id, version)
        ver = self.versions.get(key)
        if ver is None:
            raise DatasetLifecycleError(f"Dataset version '{dataset_id}:{version}' not found.")
        if ver.status == DatasetStatus.APPROVED.value:
            return ver
        now_utc = now or datetime.now(UTC)
        ver.status = DatasetStatus.APPROVED.value
        ver.approved_at = now_utc
        return ver


class InMemoryJobStore:
    """Thread-safe in-memory store simulating PostgreSQL persistence for job tests."""

    def __init__(self) -> None:
        self.jobs: dict[tuple[uuid.UUID, str], TrainingJob] = {}
        self.active_hashes: dict[tuple[uuid.UUID, str], TrainingJob] = {}
        self.idempotency_keys: dict[tuple[uuid.UUID, str], tuple[str, TrainingJob]] = {}

    def clear(self) -> None:
        self.jobs.clear()
        self.active_hashes.clear()
        self.idempotency_keys.clear()

    async def create_job(
        self,
        session: Any,
        *,
        job_id: str,
        tenant_id: uuid.UUID | str,
        job_idempotency_hash: str,
        dataset_id: str,
        dataset_version: str,
        base_model_id: str,
        target_model_name: str,
        configuration_checksum: str,
        hyperparameters: Any,
        baseline_model_id: str | None = None,
        priority: int = 100,
        requested_runtime_profile: str = "gpu_standard",
        reproducibility_level: Any = "CONFIGURATION_REPRODUCIBLE",
        runtime_commit_sha: str = "",
        created_by: str = "system",
        created_at: datetime | None = None,
    ) -> TrainingJob:
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        now_utc = created_at or datetime.now(UTC)

        # 1. Check active hash idempotency first
        existing_active = self.active_hashes.get((t_id, job_idempotency_hash))
        if existing_active is not None and existing_active.status in (
            "QUEUED",
            "VALIDATING",
            "RUNNING",
            "EVALUATING",
        ):
            if existing_active.configuration_checksum == configuration_checksum:
                return existing_active
            raise TrainingIdempotencyConflictError(
                f"Active job '{existing_active.job_id}' already exists with matching "
                f"idempotency key but conflicting configuration."
            )

        # 2. Check if job_id already exists for tenant
        key = (t_id, job_id)
        if key in self.jobs:
            raise TrainingIdempotencyConflictError(f"Job '{job_id}' already exists for tenant.")

        hp_dict = (
            hyperparameters.model_dump(mode="json")
            if hasattr(hyperparameters, "model_dump")
            else hyperparameters
        )
        job = TrainingJob(
            job_id=job_id,
            tenant_id=t_id,
            job_idempotency_hash=job_idempotency_hash,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            base_model_id=base_model_id,
            target_model_name=target_model_name,
            baseline_model_id=baseline_model_id,
            configuration_checksum=configuration_checksum,
            hyperparameters=hp_dict,
            status=TrainingJobStatus.QUEUED.value,
            priority=priority,
            requested_runtime_profile=requested_runtime_profile,
            created_by=created_by,
            created_at=now_utc,
            lease_epoch=0,
            cost_status=CostStatus.UNPRICED.value,
            safe_failure_metadata={},
        )
        self.jobs[key] = job
        self.active_hashes[(t_id, job_idempotency_hash)] = job
        return job

    async def get_job(
        self,
        session: Any,
        *,
        tenant_id: uuid.UUID | str,
        job_id: str,
    ) -> TrainingJob | None:
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        return self.jobs.get((t_id, job_id))

    async def list_jobs(
        self,
        session: Any,
        *,
        tenant_id: uuid.UUID | str,
        status: Any = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[TrainingJob]:
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        matching = [j for (tid, _jid), j in self.jobs.items() if tid == t_id]
        if status:
            s_val = status.value if hasattr(status, "value") else str(status)
            matching = [j for j in matching if j.status == s_val]
        matching.sort(key=lambda j: j.created_at, reverse=True)
        return matching[offset : offset + limit]

    async def cancel_job(
        self,
        session: Any,
        *,
        tenant_id: uuid.UUID | str,
        job_id: str,
        reason: str = "User requested cancellation.",
        now: datetime | None = None,
    ) -> TrainingJob:
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        job = self.jobs.get((t_id, job_id))
        if job is None:
            raise TrainingStateTransitionError(f"Job '{job_id}' not found.")
        if job.status in ("COMPLETED", "FAILED", "CANCELLED", "LIMIT_EXCEEDED"):
            return job
        job.status = TrainingJobStatus.CANCELLED.value
        job.error_code = "USER_CANCELLED"
        job.error_message = reason
        job.completed_at = now or datetime.now(UTC)
        return job


class InMemoryArtifactStore:
    """Thread-safe in-memory store simulating persistence for checkpoint/artifact tests."""

    def __init__(self) -> None:
        self.checkpoints: dict[tuple[uuid.UUID, str], CheckpointRow] = {}
        self.files: dict[tuple[uuid.UUID, str], list[dict[str, Any]]] = {}

    def clear(self) -> None:
        self.checkpoints.clear()
        self.files.clear()

    async def create_checkpoint(
        self,
        session: Any,
        *,
        checkpoint_id: str,
        job_id: str,
        tenant_id: uuid.UUID | str,
        step: int,
        epoch: float,
        storage_uri: str,
        manifest_sha256: str,
        overall_sha256: str,
        is_final: bool = False,
        artifact_type: str = "lora_adapter",
        status: str = "CREATED",
        training_loss: float | None = None,
        validation_loss: float | None = None,
        now: datetime | None = None,
    ) -> CheckpointRow:
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        now_utc = now or datetime.now(UTC)
        row = CheckpointRow(
            checkpoint_id=checkpoint_id,
            job_id=job_id,
            tenant_id=t_id,
            step=step,
            epoch=epoch,
            training_loss=training_loss,
            validation_loss=validation_loss,
            storage_uri=storage_uri,
            manifest_sha256=manifest_sha256,
            overall_sha256=overall_sha256,
            is_final=is_final,
            status=status,
            artifact_type=artifact_type,
            created_at=now_utc,
            verified_at=now_utc if status == "VERIFIED" else None,
            registered_at=now_utc if status == "REGISTERED" else None,
        )
        self.checkpoints[(t_id, checkpoint_id)] = row
        return row

    async def get_checkpoint(
        self,
        session: Any,
        *,
        tenant_id: uuid.UUID | str,
        checkpoint_id: str,
    ) -> CheckpointRow | None:
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        return self.checkpoints.get((t_id, checkpoint_id))

    async def list_checkpoints(
        self,
        session: Any,
        *,
        tenant_id: uuid.UUID | str,
        job_id: str,
    ) -> list[CheckpointRow]:
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        matching = [
            c for (tid, _cid), c in self.checkpoints.items() if tid == t_id and c.job_id == job_id
        ]
        matching.sort(key=lambda c: c.step)
        return matching

    async def transition_checkpoint_status(
        self,
        session: Any,
        *,
        checkpoint_id: str,
        tenant_id: uuid.UUID | str,
        from_status: Any,
        to_status: Any,
        extra_updates: dict[str, Any] | None = None,
    ) -> bool:
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        c = self.checkpoints.get((t_id, checkpoint_id))
        if c is None:
            return False
        from_s = from_status.value if hasattr(from_status, "value") else str(from_status)
        to_s = to_status.value if hasattr(to_status, "value") else str(to_status)
        if c.status != from_s:
            return False
        c.status = to_s
        if extra_updates:
            if "verified_at" in extra_updates:
                c.verified_at = extra_updates["verified_at"]
            if "registered_at" in extra_updates:
                c.registered_at = extra_updates["registered_at"]
        return True

    async def persist_file_metadata(
        self,
        session: Any,
        *,
        checkpoint_id: str,
        relative_path: str,
        sha256: str,
        size_bytes: int,
        is_safetensors: bool = False,
        safetensors_header_summary: dict[str, Any] | None = None,
    ) -> None:
        tenant_id = None
        for (tid, cid), _ in self.checkpoints.items():
            if cid == checkpoint_id:
                tenant_id = tid
                break
        if tenant_id is None:
            return
        key = (tenant_id, checkpoint_id)
        if key not in self.files:
            self.files[key] = []
        self.files[key].append(
            {
                "relative_path": relative_path,
                "sha256": sha256,
                "size_bytes": size_bytes,
                "is_safetensors": is_safetensors,
                "safetensors_header_summary": safetensors_header_summary,
            }
        )

    async def list_files_for_checkpoint(
        self,
        session: Any,
        *,
        tenant_id: uuid.UUID | str,
        checkpoint_id: str,
    ) -> list[dict[str, Any]]:
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        return self.files.get((t_id, checkpoint_id), [])


_global_dataset_store = InMemoryDatasetStore()
_global_job_store = InMemoryJobStore()
_global_artifact_store = InMemoryArtifactStore()


@pytest.fixture()
def artifact_store() -> InMemoryArtifactStore:
    """Provides the active in-memory artifact store instance."""
    return _global_artifact_store


@pytest.fixture()
def job_store() -> InMemoryJobStore:
    """Provides the active in-memory job store instance."""
    return _global_job_store


@pytest.fixture()
def dataset_store() -> InMemoryDatasetStore:
    """Provides the active in-memory dataset store instance."""
    return _global_dataset_store


@pytest.fixture(autouse=True)
def reset_in_memory_stores() -> Any:
    """Reset stores between test runs."""
    _global_dataset_store.clear()
    _global_job_store.clear()
    _global_artifact_store.clear()
    yield
    _global_dataset_store.clear()
    _global_job_store.clear()
    _global_artifact_store.clear()


@pytest_asyncio.fixture()
async def test_api_client() -> AsyncGenerator[AsyncClient, None]:
    """FastAPI AsyncClient configured with in-memory store patches."""

    async def _mock_get_db() -> AsyncGenerator[AsyncMock, None]:
        mock_session = AsyncMock(spec=AsyncSession)
        yield mock_session

    async def mock_lifespan(app: Any) -> AsyncGenerator[None, None]:
        yield

    with (
        patch("aegisai.main.lifespan", asynccontextmanager(mock_lifespan)),
        patch(
            "aegisai.training.datasets.repository.TrainingDatasetRepository.create_dataset",
            _global_dataset_store.create_dataset,
        ),
        patch(
            "aegisai.training.datasets.repository.TrainingDatasetRepository.get_dataset",
            _global_dataset_store.get_dataset,
        ),
        patch(
            "aegisai.training.datasets.repository.TrainingDatasetRepository.list_datasets",
            _global_dataset_store.list_datasets,
        ),
        patch(
            "aegisai.training.datasets.repository.TrainingDatasetRepository.create_version",
            _global_dataset_store.create_version,
        ),
        patch(
            "aegisai.training.datasets.repository.TrainingDatasetRepository.get_version",
            _global_dataset_store.get_version,
        ),
        patch(
            "aegisai.training.datasets.repository.TrainingDatasetRepository.list_versions",
            _global_dataset_store.list_versions,
        ),
        patch(
            "aegisai.training.datasets.repository.TrainingDatasetRepository.approve_version",
            _global_dataset_store.approve_version,
        ),
        patch(
            "aegisai.training.jobs.repository.TrainingJobRepository.create_job",
            _global_job_store.create_job,
        ),
        patch(
            "aegisai.training.jobs.repository.TrainingJobRepository.get_job",
            _global_job_store.get_job,
        ),
        patch(
            "aegisai.training.jobs.repository.TrainingJobRepository.list_jobs",
            _global_job_store.list_jobs,
        ),
        patch(
            "aegisai.training.jobs.repository.TrainingJobRepository.cancel_job",
            _global_job_store.cancel_job,
        ),
        patch(
            "aegisai.training.artifacts.repository.ArtifactRepository.create_checkpoint",
            _global_artifact_store.create_checkpoint,
        ),
        patch(
            "aegisai.training.artifacts.repository.ArtifactRepository.get_checkpoint",
            _global_artifact_store.get_checkpoint,
        ),
        patch(
            "aegisai.training.artifacts.repository.ArtifactRepository.list_checkpoints",
            _global_artifact_store.list_checkpoints,
        ),
        patch(
            "aegisai.training.artifacts.repository.ArtifactRepository.transition_checkpoint_status",
            _global_artifact_store.transition_checkpoint_status,
        ),
        patch(
            "aegisai.training.artifacts.repository.ArtifactRepository.persist_file_metadata",
            _global_artifact_store.persist_file_metadata,
        ),
        patch(
            "aegisai.training.artifacts.repository.ArtifactRepository.list_files_for_checkpoint",
            _global_artifact_store.list_files_for_checkpoint,
        ),
    ):
        app = create_app()
        settings = get_settings()
        app.state.rag_pipeline = create_rag_pipeline(settings)
        app.dependency_overrides[get_db] = _mock_get_db

        async with AsyncClient(
            transport=ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            yield client


def auth_headers(
    tenant_id: str = TENANT_A,
    user_id: str = USER_ADMIN,
    role: str = "admin",
) -> dict[str, str]:
    """Return standard development identity headers for API tests."""
    return {
        "X-Tenant-ID": tenant_id,
        "X-User-ID": user_id,
        "X-User-Role": role,
    }


CLEAN_TOPICS = [
    (
        "What is photosynthesis?",
        "Photosynthesis converts light energy into chemical energy in chloroplasts.",
    ),
    (
        "Explain quicksort in computer science.",
        "Quicksort is a divide-and-conquer sorting algorithm using a pivot.",
    ),
    (
        "What causes solar eclipses?",
        "A solar eclipse occurs when the Moon passes between the Earth and the Sun.",
    ),
    (
        "How does Keynesian economics work?",
        "Keynesian economics advocates government intervention during recessions.",
    ),
    (
        "Describe the structure of DNA.",
        "DNA is a double helix composed of adenine, thymine, cytosine, and guanine.",
    ),
    (
        "What is the Doppler effect?",
        "The Doppler effect is the change in wave frequency relative to an observer.",
    ),
    (
        "How do neural networks learn?",
        "Neural networks adjust weights via backpropagation and gradient descent.",
    ),
    (
        "Explain the water cycle on Earth.",
        "The water cycle involves evaporation, condensation, precipitation, and runoff.",
    ),
    (
        "What is the law of supply and demand?",
        "Prices adjust to balance the quantity supplied and demanded in markets.",
    ),
    (
        "How does CRISPR gene editing work?",
        "CRISPR uses guide RNA and Cas enzymes to cut and modify specific DNA sequences.",
    ),
    (
        "What is plate tectonics in geology?",
        "Plate tectonics describes the motion of Earth's lithospheric plates.",
    ),
    (
        "Explain the principle of relativity.",
        "The laws of physics are invariant across all inertial reference frames.",
    ),
    (
        "What is asymptotic complexity in algorithms?",
        "Asymptotic complexity describes algorithm resource scaling with input size.",
    ),
    (
        "How do vaccines create immunity?",
        "Vaccines introduce antigens to stimulate antibody production without causing disease.",
    ),
    (
        "What is quantum superposition?",
        "Superposition allows quantum systems to exist in multiple states.",
    ),
]


def sample_valid_jsonl(count: int = 15) -> bytes:
    """Generate a clean JSONL dataset payload satisfying all Phase 8.2 validation rules."""
    samples: list[str] = []
    n = min(count, len(CLEAN_TOPICS))
    for i in range(n):
        topic = CLEAN_TOPICS[i]
        sample = {
            "sample_id": f"sample_{i:04d}",
            "messages": [
                {"role": "user", "content": topic[0]},
                {"role": "assistant", "content": topic[1]},
            ],
        }
        samples.append(json.dumps(sample))
    return "\n".join(samples).encode("utf-8")


def create_mock_checkpoint_artifact(
    directory: Path,
    *,
    artifact_id: str = "chk_001",
    job_id: str = "job_001",
    tenant_id: str = TENANT_A,
) -> tuple[str, str]:
    """Create a physically valid SafeTensors checkpoint directory with manifest.json."""
    directory.mkdir(parents=True, exist_ok=True)

    # 1. adapter_config.json
    config_content = json.dumps(
        {"r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"]}
    ).encode("utf-8")
    (directory / "adapter_config.json").write_bytes(config_content)
    config_sha = hashlib.sha256(config_content).hexdigest()

    # 2. adapter_model.safetensors with valid header
    header_dict = {
        "base_model.model.layer.0.self_attn.q_proj.lora_A.weight": {
            "dtype": "F32",
            "shape": [8, 64],
            "data_offsets": [0, 2048],
        },
        "__metadata__": {"format": "pt"},
    }
    header_json = json.dumps(header_dict).encode("utf-8")
    header_len = len(header_json)
    tensor_data = b"\x00" * 2048
    safetensors_bytes = struct.pack("<Q", header_len) + header_json + tensor_data
    (directory / "adapter_model.safetensors").write_bytes(safetensors_bytes)
    safetensors_sha = hashlib.sha256(safetensors_bytes).hexdigest()

    # 3. manifest.json
    files_map = {
        "adapter_config.json": {"sha256": config_sha, "size_bytes": len(config_content)},
        "adapter_model.safetensors": {
            "sha256": safetensors_sha,
            "size_bytes": len(safetensors_bytes),
        },
    }
    file_meta_map = {
        k: CheckpointFileMetadata(sha256=v["sha256"], size_bytes=v["size_bytes"])
        for k, v in files_map.items()
    }
    manifest_checksum = compute_manifest_checksum(file_meta_map)

    manifest_dict = {
        "artifact_id": artifact_id,
        "tenant_id": str(tenant_id),
        "job_id": job_id,
        "artifact_type": "lora_adapter",
        "manifest_checksum": manifest_checksum,
        "files": files_map,
    }
    manifest_bytes = json.dumps(manifest_dict, indent=2).encode("utf-8")
    (directory / "manifest.json").write_bytes(manifest_bytes)
    overall_sha = hashlib.sha256(safetensors_bytes + config_content).hexdigest()

    return manifest_checksum, overall_sha
