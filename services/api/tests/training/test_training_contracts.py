"""
AegisAI — Phase 8.1 TrainingOps Domain Contracts & Typed Models Tests

Comprehensive unit tests verifying Pydantic v2 domain models, enum values,
frozen model immutability, dual-hash semantics, bounds validation, checksum determinism,
and tenant isolation contracts. Zero database or GPU dependencies.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from aegisai.training.contracts import (
    CheckpointFileMetadata,
    ContaminationDetectionResult,
    DatasetManifest,
    DatasetSplitStatistics,
    DatasetValidationIssue,
    DatasetValidationResult,
    HardwareGPUProfile,
    LeaseClaim,
    LeaseFence,
    LeaseHeartbeat,
    LoRAAdapterArtifact,
    MergedModelArtifact,
    NormalizedSampleRecord,
    ReproducibilityManifest,
    TrainingCancellationRequest,
    TrainingCheckpointManifest,
    TrainingCheckpointRecord,
    TrainingConfigurationRecord,
    TrainingCostRecord,
    TrainingDatasetRecord,
    TrainingDatasetVersionRecord,
    TrainingEvaluationLink,
    TrainingHyperparameters,
    TrainingJobRecord,
    TrainingJobResult,
    TrainingMessage,
    TrainingSampleRecord,
    TrainingStepMetric,
    TwoPhasePublicationRecord,
    WorkerOwnership,
    WorkerRuntimeProfile,
    compute_artifact_manifest_checksum,
    compute_dataset_identity_checksum,
    compute_job_idempotency_hash,
    compute_reproducibility_checksum,
    compute_sample_hash,
    compute_training_config_checksum,
    compute_training_materialization_checksum,
)
from aegisai.training.enums import (
    ArtifactType,
    CheckpointStatus,
    CostStatus,
    DatasetStatus,
    JobPriority,
    MessageRole,
    OperatorActionCategory,
    QuantizationMode,
    ReproducibilityLevel,
    TrainingFailureCode,
    TrainingJobStatus,
    TrainingMethod,
)
from aegisai.training.errors import (
    DatasetContaminatedError,
    DatasetValidationError,
    TrainingCUDAMemoryError,
    TrainingDomainError,
    TrainingIdempotencyConflictError,
    TrainingLeaseLostError,
    TrainingQuotaExceededError,
)

# =============================================================================
# 1. Enum Canonical Values & Coverage Tests
# =============================================================================


def test_enum_canonical_values() -> None:
    """Verify all LLD-specified enums match their exact canonical string representations."""
    assert DatasetStatus.DRAFT == "DRAFT"
    assert DatasetStatus.VALIDATING == "VALIDATING"
    assert DatasetStatus.APPROVED == "APPROVED"
    assert DatasetStatus.REJECTED == "REJECTED"
    assert DatasetStatus.RETIRED == "RETIRED"

    assert TrainingJobStatus.QUEUED == "QUEUED"
    assert TrainingJobStatus.RUNNING == "RUNNING"
    assert TrainingJobStatus.COMPLETED == "COMPLETED"
    assert TrainingJobStatus.LIMIT_EXCEEDED == "LIMIT_EXCEEDED"

    assert CheckpointStatus.CREATED == "CREATED"
    assert CheckpointStatus.REGISTER_PENDING == "REGISTER_PENDING"
    assert CheckpointStatus.REGISTERED == "REGISTERED"
    assert CheckpointStatus.ORPHANED == "ORPHANED"
    assert CheckpointStatus.CORRUPTED == "CORRUPTED"

    assert ArtifactType.LORA_ADAPTER == "lora_adapter"
    assert ArtifactType.MERGED_MODEL == "merged_model"

    assert ReproducibilityLevel.BITWISE_VERIFIED == "BITWISE_VERIFIED"
    assert ReproducibilityLevel.CONFIGURATION_REPRODUCIBLE == "CONFIGURATION_REPRODUCIBLE"
    assert ReproducibilityLevel.ENVIRONMENT_DEPENDENT == "ENVIRONMENT_DEPENDENT"

    assert TrainingMethod.QLORA == "QLORA"
    assert TrainingMethod.LORA == "LORA"

    assert QuantizationMode.NF4 == "4bit"
    assert QuantizationMode.INT8 == "8bit"
    assert QuantizationMode.NONE == "none"

    assert JobPriority.LOW == "LOW"
    assert JobPriority.NORMAL == "NORMAL"
    assert JobPriority.HIGH == "HIGH"
    assert JobPriority.URGENT == "URGENT"


# =============================================================================
# 2. Frozen Model Immutability Tests
# =============================================================================


def test_frozen_model_immutability() -> None:
    """Verify that domain records are frozen and reject in-place attribute mutations."""
    msg = TrainingMessage(role=MessageRole.USER, content="Explain quantum computing.")
    with pytest.raises(ValidationError):
        msg.content = "Mutated content"  # type: ignore[misc]

    hyperparams = TrainingHyperparameters(lora_r=16, lora_alpha=32)
    with pytest.raises(ValidationError):
        hyperparams.lora_r = 32  # type: ignore[misc]

    tenant_id = uuid.uuid4()
    job = TrainingJobRecord(
        job_id="job_001",
        tenant_id=tenant_id,
        job_idempotency_hash="a" * 64,
        dataset_id="dataset-1",
        dataset_version="v1.0.0",
        base_model_id="meta-llama/llama-3.1-8b",
        target_model_name="ft-llama-1",
        configuration_checksum="b" * 64,
        hyperparameters=hyperparams,
        created_by="admin_user",
        created_at=datetime.now(UTC),
    )
    with pytest.raises(ValidationError):
        job.status = TrainingJobStatus.RUNNING  # type: ignore[misc]


# =============================================================================
# 3. Dataset Dual-Hash Semantics (Identity vs Materialization)
# =============================================================================


def test_dataset_dual_hash_semantics() -> None:
    """
    Verify that content_identity_sha256 is order-independent,
    while materialization_sha256 is order-dependent.
    """
    sample_a = TrainingSampleRecord(
        sample_id="s1",
        messages=[
            TrainingMessage(role=MessageRole.SYSTEM, content="System prompt"),
            TrainingMessage(role=MessageRole.USER, content="Question A"),
            TrainingMessage(role=MessageRole.ASSISTANT, content="Answer A"),
        ],
    )
    sample_b = TrainingSampleRecord(
        sample_id="s2",
        messages=[
            TrainingMessage(role=MessageRole.SYSTEM, content="System prompt"),
            TrainingMessage(role=MessageRole.USER, content="Question B"),
            TrainingMessage(role=MessageRole.ASSISTANT, content="Answer B"),
        ],
    )

    list_1 = [sample_a, sample_b]
    list_2 = [sample_b, sample_a]

    # Order-independent content identity hashes MUST be equal
    id_hash_1 = compute_dataset_identity_checksum(list_1)
    id_hash_2 = compute_dataset_identity_checksum(list_2)
    assert id_hash_1 == id_hash_2
    assert len(id_hash_1) == 64

    # Order-dependent materialization hashes MUST be different
    mat_hash_1 = compute_training_materialization_checksum(list_1)
    mat_hash_2 = compute_training_materialization_checksum(list_2)
    assert mat_hash_1 != mat_hash_2
    assert len(mat_hash_1) == 64


# =============================================================================
# 4. Training Configuration Bounds Validation
# =============================================================================


def test_training_hyperparameters_bounds_validation() -> None:
    """Verify that invalid hyperparameter values are strictly rejected."""
    # Valid hyperparameter instantiation
    valid_params = TrainingHyperparameters(
        sequence_length=2048,
        micro_batch_size=1,
        learning_rate=2e-4,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
    )
    assert valid_params.lora_r == 16

    # Invalid sequence length (too short)
    with pytest.raises(ValidationError):
        TrainingHyperparameters(sequence_length=64)

    # Invalid sequence length (too long for single-GPU envelope)
    with pytest.raises(ValidationError):
        TrainingHyperparameters(sequence_length=8192)

    # Invalid LoRA rank (exceeds max 64)
    with pytest.raises(ValidationError):
        TrainingHyperparameters(lora_r=128)

    # Invalid learning rate (<= 0)
    with pytest.raises(ValidationError):
        TrainingHyperparameters(learning_rate=0.0)

    # Invalid dropout (>= 1.0)
    with pytest.raises(ValidationError):
        TrainingHyperparameters(lora_dropout=1.0)


# =============================================================================
# 5. Worker Lease & Fencing Tokens
# =============================================================================


def test_worker_lease_and_fencing_contracts() -> None:
    """Verify worker lease claim, heartbeat, and fencing token structures."""
    lease_token = uuid.uuid4()
    fence = LeaseFence(
        job_id="job_123",
        lease_token=lease_token,
        lease_epoch=3,
    )
    assert fence.job_id == "job_123"
    assert fence.lease_epoch == 3

    heartbeat = LeaseHeartbeat(
        job_id="job_123",
        worker_id="worker_gpu_0",
        lease_token=lease_token,
        lease_epoch=3,
        heartbeat_at=datetime.now(UTC),
        step=150,
        vram_mb=9124.5,
    )
    assert heartbeat.step == 150
    assert heartbeat.vram_mb > 9000.0


# =============================================================================
# 6. Separate Adapter vs Merged Artifact Contracts
# =============================================================================


def test_adapter_vs_merged_artifact_separation() -> None:
    """Verify that LoRA adapters and merged models are distinct domain types."""
    tenant_id = uuid.uuid4()
    adapter = LoRAAdapterArtifact(
        artifact_id="art_adapter_01",
        job_id="job_001",
        tenant_id=tenant_id,
        base_model_id="meta-llama/llama-3.1-8b",
        adapter_type="QLORA",
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        storage_uri="s3://aegisai/tenants/t1/adapters/01",
        sha256="c" * 64,
        size_bytes=157286400,
        created_at=datetime.now(UTC),
    )
    assert adapter.artifact_id == "art_adapter_01"
    assert adapter.r == 16

    merged = MergedModelArtifact(
        artifact_id="art_merged_01",
        source_adapter_artifact_id="art_adapter_01",
        tenant_id=tenant_id,
        base_model_id="meta-llama/llama-3.1-8b",
        storage_uri="s3://aegisai/tenants/t1/models/01",
        sha256="d" * 64,
        size_bytes=16106127360,
        created_at=datetime.now(UTC),
    )
    assert merged.artifact_id == "art_merged_01"
    assert merged.source_adapter_artifact_id == "art_adapter_01"
    assert merged.size_bytes > 15000000000


# =============================================================================
# 7. Checkpoint Two-Phase Publication Contracts
# =============================================================================


def test_two_phase_publication_contract() -> None:
    """Verify dual-write reconciliation publication record."""
    tenant_id = uuid.uuid4()
    pub = TwoPhasePublicationRecord(
        publication_id="pub_001",
        artifact_id="art_001",
        job_id="job_001",
        tenant_id=tenant_id,
        temporary_path="/storage/tenants/t1/.tmp_chk_01",
        final_storage_uri="s3://aegisai/tenants/t1/checkpoints/chk_01",
        status=CheckpointStatus.REGISTER_PENDING,
        checksum="e" * 64,
        created_at=datetime.now(UTC),
    )
    assert pub.status == CheckpointStatus.REGISTER_PENDING
    assert pub.temporary_path.startswith("/storage")


# =============================================================================
# 8. Numeric-Only Telemetry Privacy Rule
# =============================================================================


def test_numeric_only_telemetry_metrics() -> None:
    """Verify TrainingStepMetric contains only scalar numbers, hashes, and timestamps."""
    metric = TrainingStepMetric(
        job_id="job_001",
        step=50,
        epoch=0.5,
        loss=1.842,
        learning_rate=1.8e-4,
        tokens_per_second=142.5,
        vram_mb=8920.0,
        elapsed_seconds=120.4,
        gradient_norm=0.42,
        timestamp=datetime.now(UTC),
    )
    payload = metric.model_dump()
    # Confirm no prompt or string text fields exist except identifiers
    assert "prompt" not in payload
    assert "content" not in payload
    assert "messages" not in payload
    assert isinstance(payload["loss"], float)
    assert isinstance(payload["step"], int)


# =============================================================================
# 9. Deterministic Checksum Calculations & Sensitivity
# =============================================================================


def test_checksum_determinism_and_sensitivity() -> None:
    """Verify that configuration checksums are strictly deterministic and sensitive to changes."""
    hyperparams = TrainingHyperparameters(lora_r=16, lora_alpha=32, num_epochs=3)

    chk1 = compute_training_config_checksum(
        dataset_materialization_sha256="a" * 64,
        base_model_id="meta-llama/llama-3.1-8b",
        tokenizer_id="meta-llama/llama-3.1-8b",
        hyperparameters=hyperparams,
        runtime_commit_sha="87b5db586a8abed08c630ea4ce2628dee8cdb00f",
        python_version="3.11.9",
        pytorch_version="2.3.1",
        transformers_version="4.40.0",
        peft_version="0.11.1",
        cuda_version="12.4",
        reproducibility_level=ReproducibilityLevel.CONFIGURATION_REPRODUCIBLE,
    )

    chk2 = compute_training_config_checksum(
        dataset_materialization_sha256="a" * 64,
        base_model_id="meta-llama/llama-3.1-8b",
        tokenizer_id="meta-llama/llama-3.1-8b",
        hyperparameters=hyperparams,
        runtime_commit_sha="87b5db586a8abed08c630ea4ce2628dee8cdb00f",
        python_version="3.11.9",
        pytorch_version="2.3.1",
        transformers_version="4.40.0",
        peft_version="0.11.1",
        cuda_version="12.4",
        reproducibility_level=ReproducibilityLevel.CONFIGURATION_REPRODUCIBLE,
    )
    # Determinism
    assert chk1 == chk2

    # Sensitivity (changing epochs from 3 to 4 MUST change checksum)
    hyperparams_modified = TrainingHyperparameters(lora_r=16, lora_alpha=32, num_epochs=4)
    chk3 = compute_training_config_checksum(
        dataset_materialization_sha256="a" * 64,
        base_model_id="meta-llama/llama-3.1-8b",
        tokenizer_id="meta-llama/llama-3.1-8b",
        hyperparameters=hyperparams_modified,
        runtime_commit_sha="87b5db586a8abed08c630ea4ce2628dee8cdb00f",
        python_version="3.11.9",
        pytorch_version="2.3.1",
        transformers_version="4.40.0",
        peft_version="0.11.1",
        cuda_version="12.4",
    )
    assert chk1 != chk3

    config_rec = TrainingConfigurationRecord(
        configuration_checksum=chk1,
        dataset_id="ds-support",
        dataset_version="v1.0.0",
        dataset_materialization_sha256="a" * 64,
        base_model_id="meta-llama/llama-3.1-8b",
        tokenizer_id="meta-llama/llama-3.1-8b",
        hyperparameters=hyperparams,
        reproducibility_level=ReproducibilityLevel.CONFIGURATION_REPRODUCIBLE,
        runtime_commit_sha="87b5db586a8abed08c630ea4ce2628dee8cdb00f",
        python_version="3.11.9",
        pytorch_version="2.3.1",
        transformers_version="4.40.0",
        peft_version="0.11.1",
        cuda_version="12.4",
    )
    assert config_rec.configuration_checksum == chk1


# =============================================================================
# 10. Idempotency Hash Computation
# =============================================================================


def test_idempotency_hash_computation() -> None:
    """Verify job idempotency hash stability across identical parameters."""
    tenant_id = uuid.uuid4()
    idemp_1 = compute_job_idempotency_hash(
        tenant_id=tenant_id,
        base_model_id="meta-llama/llama-3.1-8b",
        dataset_version="v1.0.0",
        configuration_checksum="f" * 64,
    )
    idemp_2 = compute_job_idempotency_hash(
        tenant_id=tenant_id,
        base_model_id="meta-llama/llama-3.1-8b",
        dataset_version="v1.0.0",
        configuration_checksum="f" * 64,
    )
    assert idemp_1 == idemp_2

    # Different tenant MUST produce different idempotency hash
    other_tenant_id = uuid.uuid4()
    idemp_3 = compute_job_idempotency_hash(
        tenant_id=other_tenant_id,
        base_model_id="meta-llama/llama-3.1-8b",
        dataset_version="v1.0.0",
        configuration_checksum="f" * 64,
    )
    assert idemp_1 != idemp_3


# =============================================================================
# 11. Typed Error Hierarchy & Safety
# =============================================================================


def test_typed_training_errors() -> None:
    """Verify typed domain errors and failure code associations."""
    err1 = DatasetValidationError("Invalid JSON syntax on line 42")
    assert isinstance(err1, TrainingDomainError)
    assert err1.failure_code == TrainingFailureCode.DATASET_INVALID
    assert err1.retryable is False
    assert err1.operator_action == OperatorActionCategory.FIX_DATASET_PAYLOAD
    assert err1.status_code == 422

    err2 = TrainingCUDAMemoryError("CUDA out of memory during backward pass")
    assert err2.failure_code == TrainingFailureCode.GPU_OOM
    assert err2.operator_action == OperatorActionCategory.REDUCE_BATCH_OR_SEQ_LEN
    assert err2.status_code == 500

    err3 = TrainingLeaseLostError("Lease epoch 4 expired")
    assert err3.failure_code == TrainingFailureCode.LEASE_LOST
    assert err3.status_code == 409


# =============================================================================
# 12. Reproducibility Manifest
# =============================================================================


def test_reproducibility_manifest() -> None:
    """Verify complete reproducibility manifest contract."""
    manifest = ReproducibilityManifest(
        reproducibility_level=ReproducibilityLevel.CONFIGURATION_REPRODUCIBLE,
        base_model_id="meta-llama/llama-3.1-8b",
        tokenizer_id="meta-llama/llama-3.1-8b",
        dataset_id="support-dataset-01",
        dataset_version="v1.0.0",
        content_identity_sha256="1" * 64,
        materialization_sha256="2" * 64,
        configuration_checksum="3" * 64,
        runtime_commit_sha="87b5db586a8abed08c630ea4ce2628dee8cdb00f",
        python_version="3.11.9",
        pytorch_version="2.3.1",
        transformers_version="4.40.0",
        peft_version="0.11.1",
        cuda_version="12.4",
        gpu_name="NVIDIA A10G",
        seed=42,
        artifact_sha256="4" * 64,
        reproducibility_checksum="5" * 64,
    )
    assert manifest.reproducibility_level == ReproducibilityLevel.CONFIGURATION_REPRODUCIBLE
    assert manifest.seed == 42


# =============================================================================
# 13. Tenant Isolation & Identifier Regex Constraint Tests
# =============================================================================


def test_tenant_isolation_presence_in_contracts() -> None:
    """Verify tenant_id is an un-nullable UUID across all primary domain records."""
    tenant_id = uuid.uuid4()
    ds_rec = TrainingDatasetRecord(
        dataset_id="ds-customer-support",
        tenant_id=tenant_id,
        name="Customer Support Intent Dataset",
        created_by="admin_a",
        created_at=datetime.now(UTC),
    )
    assert ds_rec.tenant_id == tenant_id
    assert isinstance(ds_rec.tenant_id, uuid.UUID)

    # Missing tenant_id MUST fail validation
    with pytest.raises(ValidationError):
        TrainingDatasetRecord(
            dataset_id="ds-customer-support",
            name="Customer Support Intent Dataset",
            created_by="admin_a",
            created_at=datetime.now(UTC),
        )  # type: ignore[call-arg]


def test_identifier_string_constraints() -> None:
    """Verify regex patterns on DatasetId, JobId, CheckpointId, ArtifactId, SHA256Hash."""
    tenant_id = uuid.uuid4()

    # Invalid DatasetId (contains uppercase or special characters)
    with pytest.raises(ValidationError):
        TrainingDatasetRecord(
            dataset_id="INVALID_NAME!",
            tenant_id=tenant_id,
            name="Test",
            created_by="admin",
            created_at=datetime.now(UTC),
        )

    # Invalid JobId (must start with job_)
    with pytest.raises(ValidationError):
        TrainingJobRecord(
            job_id="invalid_job_123",
            tenant_id=tenant_id,
            job_idempotency_hash="a" * 64,
            dataset_id="dataset-1",
            dataset_version="v1.0.0",
            base_model_id="meta-llama/llama-3.1-8b",
            target_model_name="ft-model",
            configuration_checksum="b" * 64,
            hyperparameters=TrainingHyperparameters(),
            created_by="admin",
            created_at=datetime.now(UTC),
        )

    # Invalid SHA256 (not 64 hex characters)
    with pytest.raises(ValidationError):
        TrainingJobRecord(
            job_id="job_valid_123",
            tenant_id=tenant_id,
            job_idempotency_hash="too_short_hash",
            dataset_id="dataset-1",
            dataset_version="v1.0.0",
            base_model_id="meta-llama/llama-3.1-8b",
            target_model_name="ft-model",
            configuration_checksum="b" * 64,
            hyperparameters=TrainingHyperparameters(),
            created_by="admin",
            created_at=datetime.now(UTC),
        )


def test_hardware_and_runtime_profiles() -> None:
    """Verify hardware GPU profile and worker runtime profiles."""
    gpu = HardwareGPUProfile(
        gpu_index=0,
        gpu_name="NVIDIA A10G",
        total_vram_mb=23028,
        compute_capability="8.6",
        driver_version="535.129.03",
        cuda_runtime_version="12.2",
    )
    assert gpu.total_vram_mb == 23028

    worker = WorkerRuntimeProfile(
        worker_id="worker_gpu_host_01",
        hostname="gpu-runner-prod-01",
        worker_pid=12894,
        python_version="3.11.9",
        torch_version="2.3.1",
        gpu_profile=gpu,
    )
    assert worker.worker_pid == 12894
    assert worker.gpu_profile.gpu_name == "NVIDIA A10G"


def test_training_evaluation_link_and_cost_records() -> None:
    """Verify training evaluation linkage and cost tracking contracts."""
    tenant_id = uuid.uuid4()
    eval_link = TrainingEvaluationLink(
        job_id="job_001",
        checkpoint_id="chk_final_01",
        candidate_model_id="ft-llama-support",
        candidate_version="v1.0.0",
        eval_dataset_id="eval-golden-set-01",
        eval_run_id="run_eval_99812",
        gate_decision="PASS",
        baseline_model_id="meta-llama/llama-3.1-8b-instruct",
        created_at=datetime.now(UTC),
    )
    assert eval_link.gate_decision == "PASS"

    cost_rec = TrainingCostRecord(
        job_id="job_001",
        tenant_id=tenant_id,
        duration_seconds=3600,
        gpu_model="NVIDIA A10G",
        gpu_hourly_rate=1.25,
        token_count=1250000,
        sample_count=5000,
        cost_usd=1.25,
        cost_status=CostStatus.RECONCILED,
        reconciled_at=datetime.now(UTC),
    )
    assert cost_rec.cost_status == CostStatus.RECONCILED
    assert cost_rec.cost_usd == 1.25


# =============================================================================
# 14. Dataset Validation Pipeline & Manifest Models
# =============================================================================


def test_dataset_validation_pipeline_models() -> None:
    """Verify validation result, contamination result, split stats, and normalized sample."""
    sample = TrainingSampleRecord(
        sample_id="norm-s1",
        messages=[
            TrainingMessage(role=MessageRole.USER, content="Hello"),
            TrainingMessage(role=MessageRole.ASSISTANT, content="Hi there!"),
        ],
    )
    s_hash = compute_sample_hash(sample)
    norm_sample = NormalizedSampleRecord(
        sample_id="norm-s1",
        messages=sample.messages,
        sample_hash=s_hash,
        token_count=12,
    )
    assert norm_sample.token_count == 12
    assert norm_sample.sample_hash == s_hash

    issue = DatasetValidationIssue(
        issue_type="SPECIAL_TOKEN_COLLISION",
        line_number=45,
        sample_id="s45",
        message="Found forbidden special token <|im_start|>",
        severity="ERROR",
    )
    assert issue.issue_type == "SPECIAL_TOKEN_COLLISION"

    stats = DatasetSplitStatistics(
        train_count=800,
        validation_count=100,
        test_count=100,
        total_samples=1000,
        min_tokens=24,
        max_tokens=512,
        avg_tokens=180.4,
        total_tokens=180400,
    )
    assert stats.total_samples == 1000

    contam = ContaminationDetectionResult(
        is_contaminated=False,
        max_similarity=0.34,
        violating_pairs_count=0,
        evaluated_prompts_count=100,
    )
    assert contam.is_contaminated is False

    val_res = DatasetValidationResult(
        is_valid=True,
        content_identity_sha256="1" * 64,
        materialization_sha256="2" * 64,
        manifest_sha256="3" * 64,
        statistics=stats,
        contamination=contam,
        issues=[issue],
    )
    assert val_res.is_valid is True
    assert len(val_res.issues) == 1


def test_dataset_version_and_manifest_contracts() -> None:
    """Verify TrainingDatasetVersionRecord and DatasetManifest models."""
    tenant_id = uuid.uuid4()
    version_rec = TrainingDatasetVersionRecord(
        dataset_id="ds-customer-support",
        version="v1.0.0",
        tenant_id=tenant_id,
        content_identity_sha256="a" * 64,
        materialization_sha256="b" * 64,
        manifest_sha256="c" * 64,
        sample_count=1000,
        train_count=800,
        validation_count=100,
        test_count=100,
        storage_uri="s3://aegisai/tenants/t1/datasets/support/v1.0.0.jsonl",
        status=DatasetStatus.APPROVED,
        created_at=datetime.now(UTC),
        approved_at=datetime.now(UTC),
    )
    assert version_rec.status == DatasetStatus.APPROVED
    assert version_rec.sample_count == 1000

    manifest = DatasetManifest(
        dataset_id="ds-customer-support",
        version="v1.0.0",
        tenant_id=tenant_id,
        content_identity_sha256="a" * 64,
        materialization_sha256="b" * 64,
        manifest_sha256="c" * 64,
        sample_count=1000,
        storage_uri="s3://aegisai/tenants/t1/datasets/support/v1.0.0.jsonl",
        created_at=datetime.now(UTC),
    )
    assert manifest.sample_count == 1000


def test_worker_ownership_cancellation_and_job_result() -> None:
    """Verify WorkerOwnership, LeaseClaim, CancellationRequest, and TrainingJobResult."""
    tenant_id = uuid.uuid4()
    lease_token = uuid.uuid4()

    claim = LeaseClaim(
        job_id="job_001",
        worker_id="worker_01",
        worker_pid=4512,
        allocated_gpu_index=0,
        claimed_at=datetime.now(UTC),
    )
    assert claim.worker_pid == 4512

    ownership = WorkerOwnership(
        worker_id="worker_01",
        worker_pid=4512,
        lease_token=lease_token,
        lease_epoch=1,
        acquired_at=datetime.now(UTC),
        expires_at=datetime.now(UTC),
    )
    assert ownership.lease_epoch == 1

    cancel_req = TrainingCancellationRequest(
        job_id="job_001",
        tenant_id=tenant_id,
        requested_by="admin_ops",
        reason="Priority preemption",
        requested_at=datetime.now(UTC),
    )
    assert cancel_req.reason == "Priority preemption"

    job_res = TrainingJobResult(
        job_id="job_001",
        status=TrainingJobStatus.COMPLETED,
        final_checkpoint_id="chk_final_01",
        final_artifact_uri="s3://aegisai/checkpoints/chk_final_01",
        eval_run_id="eval_run_123",
        duration_seconds=1800,
        cost_usd=0.625,
        cost_status=CostStatus.RECONCILED,
    )
    assert job_res.status == TrainingJobStatus.COMPLETED


def test_checkpoint_manifest_and_additional_checksums() -> None:
    """Verify TrainingCheckpointManifest, CheckpointRecord, and checksum helpers."""
    tenant_id = uuid.uuid4()
    files = {
        "adapter_model.safetensors": CheckpointFileMetadata(sha256="1" * 64, size_bytes=104857600),
        "adapter_config.json": CheckpointFileMetadata(sha256="2" * 64, size_bytes=1024),
    }
    overall_sha = compute_artifact_manifest_checksum(files)
    assert len(overall_sha) == 64

    chk_manifest = TrainingCheckpointManifest(
        checkpoint_id="chk_001",
        job_id="job_001",
        tenant_id=tenant_id,
        base_model_id="meta-llama/llama-3.1-8b",
        configuration_checksum="3" * 64,
        dataset_materialization_sha256="4" * 64,
        files=files,
        overall_sha256=overall_sha,
        is_final=True,
        created_at=datetime.now(UTC),
    )
    assert chk_manifest.is_final is True
    assert chk_manifest.overall_sha256 == overall_sha

    chk_rec = TrainingCheckpointRecord(
        checkpoint_id="chk_001",
        job_id="job_001",
        tenant_id=tenant_id,
        step=500,
        epoch=3.0,
        training_loss=1.12,
        validation_loss=1.24,
        storage_uri="s3://aegisai/checkpoints/chk_001",
        manifest_sha256="5" * 64,
        overall_sha256=overall_sha,
        is_final=True,
        status=CheckpointStatus.VERIFIED,
        created_at=datetime.now(UTC),
    )
    assert chk_rec.status == CheckpointStatus.VERIFIED

    repro_checksum = compute_reproducibility_checksum(
        reproducibility_level=ReproducibilityLevel.CONFIGURATION_REPRODUCIBLE,
        base_model_id="meta-llama/llama-3.1-8b",
        dataset_materialization_sha256="4" * 64,
        configuration_checksum="3" * 64,
        runtime_commit_sha="87b5db586a8abed08c630ea4ce2628dee8cdb00f",
        artifact_sha256=overall_sha,
    )
    assert len(repro_checksum) == 64


def test_additional_typed_errors() -> None:
    """Verify remaining typed error classes and attributes."""
    err_contam = DatasetContaminatedError("Test split leaked into train")
    assert err_contam.failure_code == TrainingFailureCode.DATASET_CONTAMINATED

    err_quota = TrainingQuotaExceededError("Tenant exceeded concurrent GPU quota")
    assert err_quota.failure_code == TrainingFailureCode.LIMIT_EXCEEDED

    err_idemp = TrainingIdempotencyConflictError("Identical job already active")
    assert err_idemp.failure_code == TrainingFailureCode.TRAINING_ERROR


# =============================================================================
# 15. Extra Fields Forbid & Snapshot Mutation Safety Tests
# =============================================================================


def test_extra_fields_rejection() -> None:
    """Verify extra='forbid' strictly rejects unauthorized or extraneous fields."""
    # Attempting to inject is_merged or rogue properties into LoRAAdapterArtifact
    tenant_id = uuid.uuid4()
    with pytest.raises(ValidationError):
        LoRAAdapterArtifact(
            artifact_id="art_adapter_01",
            job_id="job_001",
            tenant_id=tenant_id,
            base_model_id="meta-llama/llama-3.1-8b",
            adapter_type="QLORA",
            r=16,
            lora_alpha=32,
            target_modules=["q_proj"],
            storage_uri="s3://aegisai/tenants/t1/adapters/01",
            sha256="c" * 64,
            size_bytes=1000,
            created_at=datetime.now(UTC),
            is_merged=True,  # type: ignore[call-arg]
        )

    # Attempting to inject extra keys into TrainingJobRecord
    with pytest.raises(ValidationError):
        TrainingJobRecord(
            job_id="job_001",
            tenant_id=tenant_id,
            job_idempotency_hash="a" * 64,
            dataset_id="dataset-1",
            dataset_version="v1.0.0",
            base_model_id="meta-llama/llama-3.1-8b",
            target_model_name="ft-model",
            configuration_checksum="b" * 64,
            hyperparameters=TrainingHyperparameters(),
            created_by="admin",
            created_at=datetime.now(UTC),
            unauthorized_extra_field="malicious_payload",  # type: ignore[call-arg]
        )


def test_training_step_metric_bounds_validation() -> None:
    """Verify numeric field bounds on TrainingStepMetric (no negative loss or learning rates)."""
    # Negative loss MUST fail validation
    with pytest.raises(ValidationError):
        TrainingStepMetric(
            job_id="job_001",
            step=10,
            epoch=0.1,
            loss=-0.5,
            learning_rate=1e-4,
            tokens_per_second=100.0,
            vram_mb=8000.0,
            elapsed_seconds=10.0,
            timestamp=datetime.now(UTC),
        )

    # Zero or negative learning rate MUST fail validation
    with pytest.raises(ValidationError):
        TrainingStepMetric(
            job_id="job_001",
            step=10,
            epoch=0.1,
            loss=1.5,
            learning_rate=0.0,
            tokens_per_second=100.0,
            vram_mb=8000.0,
            elapsed_seconds=10.0,
            timestamp=datetime.now(UTC),
        )


def test_snapshot_model_copy_semantics() -> None:
    """Verify that updating a job snapshot creates a distinct record while preserving original."""
    tenant_id = uuid.uuid4()
    original_job = TrainingJobRecord(
        job_id="job_001",
        tenant_id=tenant_id,
        job_idempotency_hash="a" * 64,
        dataset_id="dataset-1",
        dataset_version="v1.0.0",
        base_model_id="meta-llama/llama-3.1-8b",
        target_model_name="ft-model",
        configuration_checksum="b" * 64,
        hyperparameters=TrainingHyperparameters(),
        status=TrainingJobStatus.QUEUED,
        created_by="admin",
        created_at=datetime.now(UTC),
    )

    # Model copy update
    running_snapshot = original_job.model_copy(
        update={
            "status": TrainingJobStatus.RUNNING,
            "worker_id": "worker_01",
            "lease_epoch": 1,
        }
    )

    assert original_job.status == TrainingJobStatus.QUEUED
    assert original_job.worker_id is None
    assert original_job.lease_epoch == 0

    assert running_snapshot.status == TrainingJobStatus.RUNNING
    assert running_snapshot.worker_id == "worker_01"
    assert running_snapshot.lease_epoch == 1
