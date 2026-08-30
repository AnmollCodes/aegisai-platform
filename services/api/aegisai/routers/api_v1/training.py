"""
AegisAI — TrainingOps REST API Router (Phase 8.7)

Provides authenticated, tenant-isolated public REST endpoints for:
- Parent dataset collection creation, retrieval, and listing
- Streaming JSONL dataset version upload and Phase 8.2 validation
- Dataset version approval and immutability gating
- Training job submission, retrieval, and cancellation (Phases 8.7.2+)
- Checkpoint and artifact verification (Phases 8.7.3+)
"""

from __future__ import annotations

import os
import re
import tempfile
from datetime import UTC, datetime
from typing import Annotated, Any
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    File,
    Path,
    Query,
    UploadFile,
    status,
)
from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.auth.dependencies import require_role
from aegisai.auth.identity import AuthenticatedIdentity
from aegisai.config import Settings, get_settings
from aegisai.database.connection import get_db
from aegisai.database.models import (
    TrainingDataset,
    TrainingDatasetVersion,
    TrainingJob,
)
from aegisai.errors import (
    BadRequestError,
    ConflictError,
    NotFoundError,
    PayloadTooLargeError,
    ValidationError,
)
from aegisai.logging import get_logger
from aegisai.training.api_contracts import (
    CheckpointDetailResponse,
    CheckpointFileResponse,
    CheckpointListResponse,
    CheckpointResponse,
    CheckpointVerifyResponse,
    DatasetCreateRequest,
    DatasetListResponse,
    DatasetResponse,
    DatasetVersionDetailResponse,
    DatasetVersionListResponse,
    DatasetVersionResponse,
    JobCancelRequest,
    JobCancelResponse,
    JobCreateRequest,
    JobListResponse,
    JobResponse,
)
from aegisai.training.artifacts.repository import CheckpointRow
from aegisai.training.datasets.repository import TrainingDatasetRepository
from aegisai.training.enums import DatasetStatus, TrainingJobStatus
from aegisai.training.errors import (
    ArtifactChecksumMismatchError,
    ArtifactNotFoundError,
    ArtifactPublicationError,
    DatasetContaminatedError,
    DatasetImmutableError,
    DatasetLifecycleError,
    DatasetValidationError,
    TrainingIdempotencyConflictError,
    TrainingStateTransitionError,
)
from aegisai.training.service import TrainingService

logger = get_logger(__name__)

router = APIRouter(prefix="/training", tags=["training"])

# Safe identifier regular expression
_SAFE_ID_RE = re.compile(r"^[a-z0-9_\-]+$")
_SAFE_VER_RE = re.compile(r"^[a-zA-Z0-9_\-\.]+$")

_ROLE_ALL = require_role("admin", "operator", "member", "viewer")
_ROLE_MUTATE = require_role("admin", "operator", "member")
_ROLE_APPROVE = require_role("admin", "operator")


def _to_dataset_response(d: TrainingDataset) -> DatasetResponse:
    """Map ORM entity to public DatasetResponse."""
    return DatasetResponse(
        dataset_id=d.dataset_id,
        tenant_id=str(d.tenant_id),
        name=d.name,
        description=d.description,
        created_by=d.created_by,
        created_at=d.created_at,
    )


def _to_version_response(v: TrainingDatasetVersion) -> DatasetVersionResponse:
    """Map ORM entity to public DatasetVersionResponse."""
    return DatasetVersionResponse(
        dataset_id=v.dataset_id,
        version=v.version,
        tenant_id=str(v.tenant_id),
        status=v.status,
        sample_count=v.sample_count,
        train_count=v.train_count,
        validation_count=v.validation_count,
        test_count=v.test_count,
        content_identity_sha256=v.content_identity_sha256,
        materialization_sha256=v.materialization_sha256,
        manifest_sha256=v.manifest_sha256,
        created_at=v.created_at,
        approved_at=v.approved_at,
    )


def _to_version_detail_response(v: TrainingDatasetVersion) -> DatasetVersionDetailResponse:
    """Map ORM entity to detailed public DatasetVersionDetailResponse with sanitized URI."""
    # Sanitize storage_uri so raw server disk paths are never exposed
    safe_storage_uri = f"datasets/{v.dataset_id}/{v.version}.jsonl"

    return DatasetVersionDetailResponse(
        dataset_id=v.dataset_id,
        version=v.version,
        tenant_id=str(v.tenant_id),
        status=v.status,
        sample_count=v.sample_count,
        train_count=v.train_count,
        validation_count=v.validation_count,
        test_count=v.test_count,
        content_identity_sha256=v.content_identity_sha256,
        materialization_sha256=v.materialization_sha256,
        manifest_sha256=v.manifest_sha256,
        created_at=v.created_at,
        approved_at=v.approved_at,
        format=v.format,
        storage_uri=safe_storage_uri,
        normalization_version=v.normalization_version,
        validator_version=v.validator_version,
        dlp_policy_version=v.dlp_policy_version,
        contamination_policy_version=v.contamination_policy_version,
        validation_summary=v.validation_summary or {},
    )


def _to_job_response(job: TrainingJob) -> JobResponse:
    """Converts a database TrainingJob into a public, safe JobResponse."""
    return JobResponse(
        job_id=job.job_id,
        tenant_id=str(job.tenant_id),
        dataset_id=job.dataset_id,
        dataset_version=job.dataset_version,
        base_model_id=job.base_model_id,
        target_model_name=job.target_model_name,
        baseline_model_id=job.baseline_model_id,
        status=job.status,
        priority=job.priority,
        requested_runtime_profile=job.requested_runtime_profile,
        configuration_checksum=job.configuration_checksum,
        created_by=job.created_by,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
        error_code=job.error_code,
        error_message=job.error_message,
    )


def _to_checkpoint_response(c: CheckpointRow) -> CheckpointResponse:
    """Maps CheckpointRow entity to public safe CheckpointResponse."""
    return CheckpointResponse(
        checkpoint_id=c.checkpoint_id,
        job_id=c.job_id,
        tenant_id=str(c.tenant_id),
        step=c.step,
        epoch=c.epoch,
        status=c.status,
        artifact_type=c.artifact_type,
        is_final=c.is_final,
        manifest_sha256=c.manifest_sha256,
        overall_sha256=c.overall_sha256,
        training_loss=c.training_loss,
        validation_loss=c.validation_loss,
        created_at=c.created_at,
        verified_at=c.verified_at,
        registered_at=c.registered_at,
    )


def _to_checkpoint_detail_response(
    c: CheckpointRow, files: list[dict[str, Any]]
) -> CheckpointDetailResponse:
    """Maps CheckpointRow entity and file metadata to public safe CheckpointDetailResponse."""
    file_responses = [
        CheckpointFileResponse(
            relative_path=f["relative_path"],
            sha256=f["sha256"],
            size_bytes=f["size_bytes"],
            is_safetensors=f.get("is_safetensors", False),
        )
        for f in files
    ]
    return CheckpointDetailResponse(
        checkpoint_id=c.checkpoint_id,
        job_id=c.job_id,
        tenant_id=str(c.tenant_id),
        step=c.step,
        epoch=c.epoch,
        status=c.status,
        artifact_type=c.artifact_type,
        is_final=c.is_final,
        manifest_sha256=c.manifest_sha256,
        overall_sha256=c.overall_sha256,
        training_loss=c.training_loss,
        validation_loss=c.validation_loss,
        created_at=c.created_at,
        verified_at=c.verified_at,
        registered_at=c.registered_at,
        files=file_responses,
    )


# =============================================================================
# 1. Dataset Collection Endpoints
# =============================================================================


@router.post(
    "/datasets",
    response_model=DatasetResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a parent training dataset collection",
)
async def create_dataset(
    request: DatasetCreateRequest,
    identity: Annotated[AuthenticatedIdentity, Depends(_ROLE_MUTATE)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> DatasetResponse:
    """Creates a new parent training dataset collection for the authenticated tenant."""
    t_id = UUID(identity.tenant_id)
    repo = TrainingDatasetRepository()

    existing = await repo.get_dataset(session, tenant_id=t_id, dataset_id=request.dataset_id)
    if existing is not None:
        raise ConflictError(
            f"Dataset '{request.dataset_id}' already exists for tenant.",
            details={"dataset_id": request.dataset_id},
        )

    dataset = await repo.create_dataset(
        session,
        tenant_id=t_id,
        dataset_id=request.dataset_id,
        name=request.name,
        description=request.description,
        created_by=identity.user_id,
    )
    return _to_dataset_response(dataset)


@router.get(
    "/datasets",
    response_model=DatasetListResponse,
    status_code=status.HTTP_200_OK,
    summary="List training dataset collections for authenticated tenant",
)
async def list_datasets(
    identity: Annotated[AuthenticatedIdentity, Depends(_ROLE_ALL)],
    session: Annotated[AsyncSession, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=100, description="Max datasets to return")] = 20,
    offset: Annotated[int, Query(ge=0, description="Offset for pagination")] = 0,
) -> DatasetListResponse:
    """Lists parent training dataset collections strictly scoped to the authenticated tenant."""
    t_id = UUID(identity.tenant_id)
    repo = TrainingDatasetRepository()
    items = await repo.list_datasets(session, tenant_id=t_id, limit=limit, offset=offset)

    return DatasetListResponse(
        items=[_to_dataset_response(d) for d in items],
        total=len(items),
        limit=limit,
        offset=offset,
    )


@router.get(
    "/datasets/{dataset_id}",
    response_model=DatasetResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve parent training dataset details",
)
async def get_dataset(
    dataset_id: Annotated[str, Path(description="Dataset identifier")],
    identity: Annotated[AuthenticatedIdentity, Depends(_ROLE_ALL)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> DatasetResponse:
    """Retrieves a dataset parent record strictly filtered by tenant."""
    if not _SAFE_ID_RE.match(dataset_id):
        raise NotFoundError(f"Dataset '{dataset_id}' not found.")

    t_id = UUID(identity.tenant_id)
    repo = TrainingDatasetRepository()
    dataset = await repo.get_dataset(session, tenant_id=t_id, dataset_id=dataset_id)
    if dataset is None:
        raise NotFoundError(f"Dataset '{dataset_id}' not found.")

    return _to_dataset_response(dataset)


# =============================================================================
# 2. Dataset Version Endpoints
# =============================================================================


@router.post(
    "/datasets/{dataset_id}/versions",
    response_model=DatasetVersionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and validate a new dataset version (JSONL stream)",
)
async def upload_dataset_version(
    dataset_id: Annotated[str, Path(description="Dataset identifier")],
    version: Annotated[str, Query(min_length=1, max_length=32, description="Version string")],
    file: Annotated[UploadFile, File(description="JSONL training dataset file")],
    identity: Annotated[AuthenticatedIdentity, Depends(_ROLE_MUTATE)],
    session: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> DatasetVersionResponse:
    """Streams and validates an incoming JSONL dataset file.

    Validates schema structure, splits, DLP/PII violations, token bounds, and contamination.
    Persists immutable TrainingDatasetVersion in PostgreSQL upon successful validation.
    """
    if not _SAFE_ID_RE.match(dataset_id):
        raise NotFoundError(f"Dataset '{dataset_id}' not found.")
    if not _SAFE_VER_RE.match(version):
        raise BadRequestError(f"Invalid version string '{version}'. Must match [a-zA-Z0-9_.-]+.")

    # 1. Stream upload to a temporary spool file with size bounding (no DB transaction held)
    max_bytes = settings.training_max_dataset_upload_bytes
    spool_fd, spool_path = tempfile.mkstemp(prefix="aegis_ds_upload_", suffix=".jsonl")
    total_bytes = 0

    try:
        with open(spool_fd, "wb") as spool_file:
            while chunk := await file.read(65536):  # 64KB buffer
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise PayloadTooLargeError(
                        f"Dataset upload exceeded maximum size limit of {max_bytes} bytes.",
                        details={"max_bytes": max_bytes, "received_bytes": total_bytes},
                    )
                spool_file.write(chunk)

        if total_bytes == 0:
            raise ValidationError(
                "Uploaded dataset file is empty.",
                details={"dataset_id": dataset_id, "version": version},
            )

        t_id = UUID(identity.tenant_id)
        repo = TrainingDatasetRepository()

        # 2. Verify parent dataset exists
        parent = await repo.get_dataset(session, tenant_id=t_id, dataset_id=dataset_id)
        if parent is None:
            raise NotFoundError(f"Dataset '{dataset_id}' not found.")

        # 3. Verify version does not already exist
        existing_ver = await repo.get_version(
            session, tenant_id=t_id, dataset_id=dataset_id, version=version
        )
        if existing_ver is not None:
            if existing_ver.status == DatasetStatus.APPROVED.value:
                raise ConflictError(
                    f"Dataset version '{dataset_id}:{version}' is already approved and immutable.",
                    details={"dataset_id": dataset_id, "version": version},
                )
            raise ConflictError(
                f"Dataset version '{dataset_id}:{version}' already exists "
                f"in status '{existing_ver.status}'.",
                details={
                    "dataset_id": dataset_id,
                    "version": version,
                    "status": existing_ver.status,
                },
            )

        # 4. Run Phase 8.2 validation & persistence through TrainingService
        service = TrainingService(dataset_repo=repo)
        safe_storage_uri = f"datasets/{dataset_id}/{version}.jsonl"

        try:
            val_result, version_rec = await service.submit_and_validate_dataset(
                session,
                tenant_id=t_id,
                dataset_id=dataset_id,
                version=version,
                stream=spool_path,
                storage_uri=safe_storage_uri,
                name=parent.name,
                description=parent.description,
                created_by=identity.user_id,
                raise_on_validation_error=True,
            )
        except (
            DatasetValidationError,
            DatasetContaminatedError,
        ) as err:
            logger.warning(
                "dataset_validation_failed",
                dataset_id=dataset_id,
                version=version,
                tenant_id=identity.tenant_id,
                error=str(err),
            )
            details = err.details if hasattr(err, "details") else {}
            msg = err.message if hasattr(err, "message") else str(err)
            raise ValidationError(
                f"Dataset validation failed: {msg}",
                details=details,
            ) from err

        if not val_result.is_valid:
            first_err = (
                val_result.issues[0].message if val_result.issues else "Unknown validation failure."
            )
            raise ValidationError(
                f"Dataset validation rejected: {first_err}",
                details={"issues": [i.model_dump(mode="json") for i in val_result.issues]},
            )

        return _to_version_response(version_rec)

    finally:
        # Guarantee spool file cleanup
        if os.path.exists(spool_path):
            try:
                os.remove(spool_path)
            except OSError as cleanup_err:
                logger.warning(
                    "dataset_spool_cleanup_failed",
                    path=spool_path,
                    error=str(cleanup_err),
                )


@router.get(
    "/datasets/{dataset_id}/versions",
    response_model=DatasetVersionListResponse,
    status_code=status.HTTP_200_OK,
    summary="List versions for a training dataset collection",
)
async def list_dataset_versions(
    dataset_id: Annotated[str, Path(description="Dataset identifier")],
    identity: Annotated[AuthenticatedIdentity, Depends(_ROLE_ALL)],
    session: Annotated[AsyncSession, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=100, description="Max versions to return")] = 20,
    offset: Annotated[int, Query(ge=0, description="Offset for pagination")] = 0,
) -> DatasetVersionListResponse:
    """Lists all versions of a training dataset collection strictly filtered by tenant."""
    if not _SAFE_ID_RE.match(dataset_id):
        raise NotFoundError(f"Dataset '{dataset_id}' not found.")

    t_id = UUID(identity.tenant_id)
    repo = TrainingDatasetRepository()

    parent = await repo.get_dataset(session, tenant_id=t_id, dataset_id=dataset_id)
    if parent is None:
        raise NotFoundError(f"Dataset '{dataset_id}' not found.")

    versions = await repo.list_versions(
        session, tenant_id=t_id, dataset_id=dataset_id, limit=limit, offset=offset
    )
    return DatasetVersionListResponse(
        items=[_to_version_response(v) for v in versions],
        total=len(versions),
        limit=limit,
        offset=offset,
    )


@router.get(
    "/datasets/{dataset_id}/versions/{version}",
    response_model=DatasetVersionDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve details and validation metadata of a dataset version",
)
async def get_dataset_version(
    dataset_id: Annotated[str, Path(description="Dataset identifier")],
    version: Annotated[str, Path(description="Version string")],
    identity: Annotated[AuthenticatedIdentity, Depends(_ROLE_ALL)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> DatasetVersionDetailResponse:
    """Retrieves detailed metadata for a specific dataset version."""
    if not _SAFE_ID_RE.match(dataset_id) or not _SAFE_VER_RE.match(version):
        raise NotFoundError(f"Dataset version '{dataset_id}:{version}' not found.")

    t_id = UUID(identity.tenant_id)
    repo = TrainingDatasetRepository()
    ver_record = await repo.get_version(
        session, tenant_id=t_id, dataset_id=dataset_id, version=version
    )
    if ver_record is None:
        raise NotFoundError(f"Dataset version '{dataset_id}:{version}' not found.")

    return _to_version_detail_response(ver_record)


@router.post(
    "/datasets/{dataset_id}/versions/{version}/approve",
    response_model=DatasetVersionResponse,
    status_code=status.HTTP_200_OK,
    summary="Approve a dataset version, making it permanently immutable",
)
async def approve_dataset_version(
    dataset_id: Annotated[str, Path(description="Dataset identifier")],
    version: Annotated[str, Path(description="Version string")],
    identity: Annotated[AuthenticatedIdentity, Depends(_ROLE_APPROVE)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> DatasetVersionResponse:
    """Transitions a dataset version to APPROVED status.

    Once APPROVED, the dataset version becomes strictly immutable and can be used for training.
    """
    if not _SAFE_ID_RE.match(dataset_id) or not _SAFE_VER_RE.match(version):
        raise NotFoundError(f"Dataset version '{dataset_id}:{version}' not found.")

    t_id = UUID(identity.tenant_id)
    service = TrainingService()

    try:
        approved_rec = await service.approve_dataset_version(
            session,
            tenant_id=t_id,
            dataset_id=dataset_id,
            version=version,
        )
        return _to_version_response(approved_rec)
    except DatasetLifecycleError as err:
        if "not found" in str(err).lower():
            raise NotFoundError(f"Dataset version '{dataset_id}:{version}' not found.") from err
        raise ConflictError(str(err)) from err
    except DatasetImmutableError as err:
        raise ConflictError(str(err)) from err


# =============================================================================
# 2. Training Job Endpoints (Phase 8.7.2)
# =============================================================================


@router.post(
    "/jobs",
    response_model=JobResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit and enqueue a new fine-tuning training job",
)
async def submit_training_job(
    request: JobCreateRequest,
    identity: Annotated[AuthenticatedIdentity, Depends(_ROLE_MUTATE)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> JobResponse:
    """Submits and enqueues a new training job in QUEUED status.

    Preconditions:
    - Target dataset version must exist and be APPROVED.
    - Idempotency key deduplicates identical active submissions.
    - Client-supplied server-authoritative fields are forbidden.
    """
    t_id = UUID(identity.tenant_id)
    service = TrainingService()

    try:
        job = await service.submit_training_job(
            session,
            tenant_id=t_id,
            job_id=request.job_id,
            dataset_id=request.dataset_id,
            dataset_version=request.dataset_version,
            base_model_id=request.base_model_id,
            target_model_name=request.target_model_name,
            hyperparameters=request.hyperparameters,
            baseline_model_id=request.baseline_model_id,
            priority=request.priority,
            requested_runtime_profile=request.requested_runtime_profile,
            idempotency_key=request.idempotency_key,
            created_by=identity.user_id,
        )
        return _to_job_response(job)
    except DatasetLifecycleError as err:
        err_msg = str(err)
        if "not found" in err_msg.lower():
            raise NotFoundError(err_msg) from err
        raise ConflictError(err_msg) from err
    except TrainingIdempotencyConflictError as err:
        raise ConflictError(str(err)) from err


@router.get(
    "/jobs",
    response_model=JobListResponse,
    status_code=status.HTTP_200_OK,
    summary="List training jobs for the authenticated tenant",
)
async def list_training_jobs(
    identity: Annotated[AuthenticatedIdentity, Depends(_ROLE_ALL)],
    session: Annotated[AsyncSession, Depends(get_db)],
    status: Annotated[str | None, Query(description="Filter by job status")] = None,
    limit: Annotated[int, Query(ge=1, le=100, description="Items per page")] = 50,
    offset: Annotated[int, Query(ge=0, description="Pagination offset")] = 0,
) -> JobListResponse:
    """Lists training jobs scoped strictly to the authenticated tenant."""
    t_id = UUID(identity.tenant_id)
    service = TrainingService()
    jobs = await service.list_training_jobs(
        session,
        tenant_id=t_id,
        status=status,
        limit=limit,
        offset=offset,
    )
    job_responses = [_to_job_response(j) for j in jobs]
    return JobListResponse(
        items=job_responses,
        total=len(job_responses),
        limit=limit,
        offset=offset,
    )


@router.get(
    "/jobs/{job_id}",
    response_model=JobResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve details of a training job",
)
async def get_training_job(
    job_id: Annotated[str, Path(description="Training job identifier")],
    identity: Annotated[AuthenticatedIdentity, Depends(_ROLE_ALL)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> JobResponse:
    """Retrieves metadata and status of a training job."""
    if not _SAFE_ID_RE.match(job_id):
        raise NotFoundError(f"Training job '{job_id}' not found.")

    t_id = UUID(identity.tenant_id)
    service = TrainingService()
    job = await service.get_training_job(session, tenant_id=t_id, job_id=job_id)
    if job is None:
        raise NotFoundError(f"Training job '{job_id}' not found.")

    return _to_job_response(job)


@router.post(
    "/jobs/{job_id}/cancel",
    response_model=JobCancelResponse,
    status_code=status.HTTP_200_OK,
    summary="Cancel a queued or active training job",
)
async def cancel_training_job(
    job_id: Annotated[str, Path(description="Training job identifier")],
    identity: Annotated[AuthenticatedIdentity, Depends(_ROLE_MUTATE)],
    session: Annotated[AsyncSession, Depends(get_db)],
    payload: JobCancelRequest | None = None,
    reason: Annotated[
        str | None,
        Query(description="Cancellation reason"),
    ] = None,
) -> JobCancelResponse:
    """Cancels a queued or running training job."""
    if not _SAFE_ID_RE.match(job_id):
        raise NotFoundError(f"Training job '{job_id}' not found.")

    t_id = UUID(identity.tenant_id)
    service = TrainingService()

    cancel_reason = "User requested cancellation."
    if payload is not None and payload.reason:
        cancel_reason = payload.reason
    elif reason:
        cancel_reason = reason

    try:
        job = await service.cancel_training_job(
            session,
            tenant_id=t_id,
            job_id=job_id,
            reason=cancel_reason,
        )
        return JobCancelResponse(
            job_id=job.job_id,
            tenant_id=str(job.tenant_id),
            status=job.status,
            cancelled=(job.status == TrainingJobStatus.CANCELLED.value),
            message=f"Job '{job_id}' status is '{job.status}'.",
        )
    except TrainingStateTransitionError as err:
        raise NotFoundError(f"Training job '{job_id}' not found.") from err


# =============================================================================
# 3. Checkpoint & Artifact Endpoints (Phase 8.7.3)
# =============================================================================


@router.get(
    "/jobs/{job_id}/checkpoints",
    response_model=CheckpointListResponse,
    status_code=status.HTTP_200_OK,
    summary="List checkpoints for a training job",
)
async def list_job_checkpoints(
    job_id: Annotated[str, Path(description="Training job identifier")],
    identity: Annotated[AuthenticatedIdentity, Depends(_ROLE_ALL)],
    session: Annotated[AsyncSession, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=100, description="Items per page")] = 50,
    offset: Annotated[int, Query(ge=0, description="Pagination offset")] = 0,
) -> CheckpointListResponse:
    """Lists checkpoint metadata for a specific training job, strictly tenant-scoped."""
    if not _SAFE_ID_RE.match(job_id):
        raise NotFoundError(f"Training job '{job_id}' not found.")

    t_id = UUID(identity.tenant_id)
    service = TrainingService()
    try:
        checkpoints, total = await service.list_job_checkpoints(
            session,
            tenant_id=t_id,
            job_id=job_id,
            limit=limit,
            offset=offset,
        )
    except ArtifactNotFoundError as err:
        raise NotFoundError(str(err)) from err

    items = [_to_checkpoint_response(c) for c in checkpoints]
    return CheckpointListResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/checkpoints/{checkpoint_id}",
    response_model=CheckpointDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve details and file manifest of a checkpoint",
)
async def get_checkpoint_detail(
    checkpoint_id: Annotated[str, Path(description="Checkpoint identifier")],
    identity: Annotated[AuthenticatedIdentity, Depends(_ROLE_ALL)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> CheckpointDetailResponse:
    """Retrieves metadata and public file manifest of a training checkpoint."""
    if not _SAFE_ID_RE.match(checkpoint_id):
        raise NotFoundError(f"Checkpoint '{checkpoint_id}' not found.")

    t_id = UUID(identity.tenant_id)
    service = TrainingService()
    result = await service.get_checkpoint_detail(
        session,
        tenant_id=t_id,
        checkpoint_id=checkpoint_id,
    )
    if result is None:
        raise NotFoundError(f"Checkpoint '{checkpoint_id}' not found.")

    checkpoint, files = result
    return _to_checkpoint_detail_response(checkpoint, files)


@router.post(
    "/checkpoints/{checkpoint_id}/verify",
    response_model=CheckpointVerifyResponse,
    status_code=status.HTTP_200_OK,
    summary="Trigger cryptographic SHA-256 CAS verification for a checkpoint",
)
async def verify_checkpoint(
    checkpoint_id: Annotated[str, Path(description="Checkpoint identifier")],
    identity: Annotated[AuthenticatedIdentity, Depends(_ROLE_APPROVE)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> CheckpointVerifyResponse:
    """Triggers authoritative cryptographic SHA-256 CAS verification for a checkpoint."""
    if not _SAFE_ID_RE.match(checkpoint_id):
        raise NotFoundError(f"Checkpoint '{checkpoint_id}' not found.")

    t_id = UUID(identity.tenant_id)
    service = TrainingService()

    try:
        checkpoint = await service.verify_checkpoint(
            session,
            tenant_id=t_id,
            checkpoint_id=checkpoint_id,
        )
        return CheckpointVerifyResponse(
            checkpoint_id=checkpoint.checkpoint_id,
            job_id=checkpoint.job_id,
            tenant_id=str(checkpoint.tenant_id),
            status=checkpoint.status,
            verified=True,
            manifest_sha256=checkpoint.manifest_sha256,
            verified_at=checkpoint.verified_at or datetime.now(UTC),
            message=f"Checkpoint '{checkpoint_id}' cryptographically verified.",
        )
    except ArtifactNotFoundError as err:
        raise NotFoundError(str(err)) from err
    except (ArtifactChecksumMismatchError, ArtifactPublicationError) as err:
        raise ConflictError(f"Verification failed: {err}") from err
