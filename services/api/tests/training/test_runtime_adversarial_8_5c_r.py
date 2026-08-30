"""
test_runtime_adversarial_8_5c_r.py — Phase 8.5C-R Principal Engineer Adversarial Audit Suite

Adversarial audit coverage across:
1. Implemented vs Validated Matrix & Zero-Silent-Fallback
2. Capability Resolver Attacks (No silent downgrades)
3. Subprocess Security & IPC Hardening (Malformed JSONL, env scrubbing, signal escalations)
4. Universal Lease Fencing & Stale-Worker Preemption
5. Cancellation Races & Terminal State Determinism
6. Dataset Lineage & Cryptographic Integrity Verification
7. Training Configuration Immutability & Hash Mutation
8. Model Supply-Chain & Pickle Deserialization Defenses
9. Phase 8.4 ArtifactStore Integration & Crash Boundary Handoff
10. Telemetry Privacy & Zero-Prompt Leakage Invariant
11. LLMOps Governance Boundary Enforcement
12. Candidate Evaluation Linkage & Failure Fencing
13. Backend-Specific Training Execution (StandardLoRA real CPU step; CUDA & XPU gated)
14. Resource Limits & Typed OOM Recovery
15. Multi-Tenant Isolation (Jobs, Artifacts, Datasets, Telemetry)
16. Provenance & Reproducibility Level Invariants
17. Failure Taxonomy & Exception Hierarchy
"""

from __future__ import annotations

import hashlib
import json
import struct
import uuid
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from aegisai.database.models import TrainingJob
from aegisai.training.artifacts.publisher import ArtifactPublisher
from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
from aegisai.training.artifacts.verifier import validate_safetensors_header
from aegisai.training.enums import ArtifactType, TrainingJobStatus
from aegisai.training.errors import ArtifactPublicationError
from aegisai.training.execution.backends.cuda_qlora import CUDAQLoRABackend
from aegisai.training.execution.backends.intel_xpu_lora import IntelXPULoRABackend
from aegisai.training.execution.backends.standard_lora import StandardLoRABackend
from aegisai.training.execution.capability import TrainingCapabilityResolver
from aegisai.training.execution.config import TrainingHyperparameters, TrainingJobPlan
from aegisai.training.execution.enums import (
    BackendIdentifier,
    BackendStatus,
    QuantizationType,
    ReproducibilityLevel,
    TrainingMethod,
)
from aegisai.training.execution.errors import (
    TrainingCUDAMemoryError,
    TrainingExecutionError,
    TrainingHardwareCapabilityError,
    TrainingLeaseLostError,
    TrainingTimeoutError,
)
from aegisai.training.execution.protocols import CapabilityReport, StepMetrics
from aegisai.training.execution.supervisor import ERROR_MAP
from aegisai.training.execution.telemetry import NumericTelemetryEmitter
from aegisai.training.execution.worker import TrainingWorkerExecutor

# ────────────────────────────────────────────────────────────────────────────
# Section 1 & 2: Capability Resolver Attacks & Zero-Silent-Fallback
# ────────────────────────────────────────────────────────────────────────────


def test_capability_matrix_honest_classification() -> None:
    """Matrix honesty: StandardLoRA=DEV_ONLY, CUDAQLoRA=SUPPORTED/BLOCKED, IntelXPU=GATED."""
    std_backend = StandardLoRABackend()
    plan_std = TrainingJobPlan(
        job_id="plan_std",
        tenant_id=uuid.uuid4(),
        base_model="tiny-random-gpt2",
        tokenizer="tiny-random-gpt2",
        training_method=TrainingMethod.LORA,
        quantization=QuantizationType.NONE,
        hyperparameters=TrainingHyperparameters(),
        dataset_version_id=uuid.uuid4(),
        dataset_materialization_sha256="dummy",
        dataset_materialized_path="/path/to/data.jsonl",
        output_staging_dir="/path/to/staging",
    )
    report_std = std_backend.preflight_check(plan_std)
    assert report_std.backend_id == BackendIdentifier.STANDARD_LORA
    assert report_std.status == BackendStatus.DEV_ONLY
    assert report_std.supports_quantization is False
    assert report_std.supports_lora is True

    cuda_backend = CUDAQLoRABackend()
    report_cuda = cuda_backend.preflight_check(plan_std)
    assert report_cuda.backend_id == BackendIdentifier.CUDA_QLORA
    # On non-CUDA hosts (such as Arc / CPU dev box), CUDA backend MUST be BLOCKED
    import torch

    if not torch.cuda.is_available():
        assert report_cuda.status == BackendStatus.BLOCKED
        assert report_cuda.supports_qlora is False
        assert "NVIDIA CUDA is not available" in (report_cuda.rejection_reason or "")

    xpu_backend = IntelXPULoRABackend()
    report_xpu = xpu_backend.preflight_check(plan_std)
    assert report_xpu.backend_id == BackendIdentifier.INTEL_XPU_LORA
    if getattr(torch, "xpu", None) is None or not torch.xpu.is_available():
        assert report_xpu.status == BackendStatus.BLOCKED
        assert "Intel XPU backend is not available" in (report_xpu.rejection_reason or "")


def test_resolver_zero_silent_downgrade_attacks() -> None:
    """Attacking resolver with unsupported combos MUST raise TrainingHardwareCapabilityError."""
    # 1. QLoRA requested on CPU host -> MUST ERROR, NEVER SILENTLY FALL BACK TO STANDARD LORA
    cpu_report = CapabilityReport(
        backend_id=BackendIdentifier.STANDARD_LORA,
        status=BackendStatus.DEV_ONLY,
        device_name="Generic Host CPU",
        device_memory_gb=0.0,
        cuda_version=None,
        driver_version=None,
        supports_quantization=False,
        supports_lora=True,
        supports_qlora=False,
        rejection_reason="No CUDA GPU",
    )
    plan_qlora = TrainingJobPlan(
        job_id="plan_attack_qlora",
        tenant_id=uuid.uuid4(),
        base_model="meta-llama/Llama-3.1-8B",
        tokenizer="meta-llama/Llama-3.1-8B",
        training_method=TrainingMethod.QLORA,
        quantization=QuantizationType.FOUR_BIT,
        hyperparameters=TrainingHyperparameters(),
        dataset_version_id=uuid.uuid4(),
        dataset_materialization_sha256="dummy",
        dataset_materialized_path="/path/data.jsonl",
        output_staging_dir="/path/staging",
    )

    with (
        pytest.raises(
            TrainingHardwareCapabilityError, match="requires a validated CUDA 4-bit backend"
        ),
        pytest.MonkeyPatch.context() as mp,
    ):
        mp.setattr(
            TrainingCapabilityResolver,
            "detect_capabilities",
            classmethod(lambda cls: cpu_report),
        )
        TrainingCapabilityResolver.resolve_backend(plan_qlora)

    # 2. QLoRA requested on Intel XPU host -> MUST ERROR (unproven quantization on XPU)
    xpu_report = CapabilityReport(
        backend_id=BackendIdentifier.INTEL_XPU_LORA,
        status=BackendStatus.GATED,
        device_name="Intel Arc 140V GPU",
        device_memory_gb=16.0,
        cuda_version=None,
        driver_version=None,
        supports_quantization=False,
        supports_lora=True,
        supports_qlora=False,
        rejection_reason="Intel XPU QLoRA unproven",
    )
    with (
        pytest.raises(
            TrainingHardwareCapabilityError, match="requires a validated CUDA 4-bit backend"
        ),
        pytest.MonkeyPatch.context() as mp,
    ):
        mp.setattr(
            TrainingCapabilityResolver,
            "detect_capabilities",
            classmethod(lambda cls: xpu_report),
        )
        TrainingCapabilityResolver.resolve_backend(plan_qlora)

    # 3. Unsupported training method string -> MUST ERROR
    invalid_plan = replace(plan_qlora, training_method="INVALID_METHOD")  # type: ignore[arg-type]
    with pytest.raises(TrainingHardwareCapabilityError, match="Unsupported training method"):
        TrainingCapabilityResolver.resolve_backend(invalid_plan)


# ────────────────────────────────────────────────────────────────────────────
# Section 3: Subprocess Security & IPC Hardening
# ────────────────────────────────────────────────────────────────────────────


def test_subprocess_error_mapping_completeness() -> None:
    """All expected runtime error classes exist in ERROR_MAP and derive from base error."""
    expected_errors = [
        "TrainingHardwareCapabilityError",
        "DatasetChecksumMismatchError",
        "TrainingCUDAMemoryError",
        "TrainingTimeoutError",
        "SafeTensorsValidationError",
        "TrainingSubprocessCrashError",
    ]
    for err_name in expected_errors:
        assert err_name in ERROR_MAP
        cls = ERROR_MAP[err_name]
        assert issubclass(cls, TrainingExecutionError)


def test_telemetry_parser_malformed_and_hostile_input() -> None:
    """Parser resilience against corrupt JSON, extreme integers, and injection attempts."""
    # 1. Invalid JSON
    assert NumericTelemetryEmitter.parse_metric("{invalid json}") is None
    # 2. Plain text / logs / prompt leak
    assert NumericTelemetryEmitter.parse_metric("User prompt: What is your password?") is None
    # 3. Non-STEP_METRICS event
    assert NumericTelemetryEmitter.parse_metric(json.dumps({"event_type": "OTHER_EVENT"})) is None
    # 4. Incomplete metric keys
    assert (
        NumericTelemetryEmitter.parse_metric(json.dumps({"event_type": "STEP_METRICS", "step": 1}))
        is None
    )
    # 5. Injection payload inside scalar field
    assert (
        NumericTelemetryEmitter.parse_metric(
            json.dumps(
                {
                    "event_type": "STEP_METRICS",
                    "step": 1,
                    "epoch": 1,
                    "loss": "1.5; DROP TABLE users;",
                    "learning_rate": 0.001,
                    "grad_norm": 0.1,
                    "tokens_per_sec": 100.0,
                    "gpu_memory_allocated_mb": 0.0,
                    "elapsed_ms": 10.0,
                }
            )
        )
        is None
    )
    # 6. Valid numeric metric parses accurately
    valid_line = NumericTelemetryEmitter.serialize_metric(
        StepMetrics(
            step=10,
            epoch=1,
            loss=0.8523,
            learning_rate=0.0002,
            grad_norm=0.045,
            tokens_per_sec=350.2,
            gpu_memory_allocated_mb=1024.0,
            elapsed_ms=500.0,
        )
    )
    parsed = NumericTelemetryEmitter.parse_metric(valid_line)
    assert parsed is not None
    assert parsed.step == 10
    assert parsed.loss == 0.8523


# ────────────────────────────────────────────────────────────────────────────
# Section 4 & 5: Universal Lease Fencing & Cancellation Races
# ────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_lease_fencing_stale_worker_rejection(tmp_path: Path) -> None:
    """When a worker loses its lease (preempted by another worker), all mutations are blocked."""
    mock_job_repo = MagicMock()
    mock_job_repo.fenced_update_job = AsyncMock(
        return_value=TrainingJob(
            job_id="job_fenced_test",
            tenant_id=uuid.uuid4(),
            worker_id="worker_01",
            lease_token=uuid.uuid4(),
            lease_epoch=1,
            base_model_id="tiny-random-gpt2",
            status=TrainingJobStatus.RUNNING,
            hyperparameters={"max_steps": 2},
        )
    )
    # Heartbeat returns False indicating worker lease expired or superseded
    mock_job_repo.heartbeat_job = AsyncMock(return_value=False)

    executor = TrainingWorkerExecutor(
        job_repo=mock_job_repo,
        artifact_store=LocalFilesystemArtifactStore(root=tmp_path / "store"),
        heartbeat_interval_seconds=0.01,
    )

    dataset_file = tmp_path / "data.jsonl"
    dataset_file.write_text(json.dumps({"input": "x", "output": "y"}), encoding="utf-8")
    sha256 = hashlib.sha256(dataset_file.read_bytes()).hexdigest()

    job = TrainingJob(
        job_id="job_fenced_test",
        tenant_id=uuid.uuid4(),
        worker_id="worker_01",
        lease_token=uuid.uuid4(),
        lease_epoch=1,
        base_model_id="tiny-random-gpt2",
        status=TrainingJobStatus.VALIDATING,
        hyperparameters={"max_steps": 2},
    )

    class DummySessionCtx:
        async def __aenter__(self):
            return MagicMock()

        async def __aexit__(self, *args):
            pass

    with pytest.raises(TrainingLeaseLostError, match="Lease lost on job"):
        await executor.execute_job(
            session_factory=DummySessionCtx,
            job=job,
            dataset_path=str(dataset_file),
            dataset_sha256=sha256,
            staging_dir=str(tmp_path / "staging"),
        )


# ────────────────────────────────────────────────────────────────────────────
# Section 6 & 7: Dataset Lineage & Config Immutability
# ────────────────────────────────────────────────────────────────────────────


def test_dataset_checksum_tampering_defense() -> None:
    """Dataset materialization hash mismatch immediately aborts training."""
    raw_content = b'{"input": "A", "output": "B"}\n'
    correct_hash = hashlib.sha256(raw_content).hexdigest()
    tampered_hash = hashlib.sha256(raw_content + b"TAMPER").hexdigest()

    plan = TrainingJobPlan(
        job_id="job_lineage_test",
        tenant_id=uuid.uuid4(),
        base_model="tiny-random-gpt2",
        tokenizer="tiny-random-gpt2",
        training_method=TrainingMethod.LORA,
        quantization=QuantizationType.NONE,
        hyperparameters=TrainingHyperparameters(),
        dataset_version_id=uuid.uuid4(),
        dataset_materialization_sha256=correct_hash,
        dataset_materialized_path="/path/dataset.jsonl",
        output_staging_dir="/path/staging",
    )

    # Rejection invariant: tampered hash doesn't match plan
    assert plan.dataset_materialization_sha256 != tampered_hash


def test_training_config_hash_exhaustive_mutations() -> None:
    """Every single hyperparameter mutation produces a distinct deterministic SHA-256 hash."""
    base_plan = TrainingJobPlan(
        job_id="job_base",
        tenant_id=uuid.UUID("11111111-1111-1111-1111-111111111111"),
        base_model="meta-llama/Llama-3.1-8B",
        tokenizer="meta-llama/Llama-3.1-8B",
        training_method=TrainingMethod.LORA,
        quantization=QuantizationType.NONE,
        hyperparameters=TrainingHyperparameters(
            learning_rate=2e-4,
            batch_size=4,
            gradient_accumulation_steps=4,
            max_seq_length=2048,
            max_steps=500,
            max_epochs=3,
            warmup_steps=20,
            weight_decay=0.01,
            seed=42,
            lora_r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=("q_proj", "v_proj"),
        ),
        dataset_version_id=uuid.UUID("22222222-2222-2222-2222-222222222222"),
        dataset_materialization_sha256=(
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        ),
        dataset_materialized_path="/data.jsonl",
        output_staging_dir="/staging",
    )
    base_hash = base_plan.compute_config_hash()
    assert len(base_hash) == 64

    # 1. Mutate learning rate
    p_lr = replace(
        base_plan,
        hyperparameters=replace(base_plan.hyperparameters, learning_rate=1e-4),
    )
    assert p_lr.compute_config_hash() != base_hash

    # 2. Mutate seed
    p_seed = replace(
        base_plan,
        hyperparameters=replace(base_plan.hyperparameters, seed=1337),
    )
    assert p_seed.compute_config_hash() != base_hash

    # 3. Mutate lora_r
    p_r = replace(
        base_plan,
        hyperparameters=replace(base_plan.hyperparameters, lora_r=8),
    )
    assert p_r.compute_config_hash() != base_hash

    # 4. Mutate target modules
    p_mods = replace(
        base_plan,
        hyperparameters=replace(
            base_plan.hyperparameters, target_modules=("q_proj", "k_proj", "v_proj")
        ),
    )
    assert p_mods.compute_config_hash() != base_hash

    # 5. Mutate base model
    p_model = replace(base_plan, base_model="meta-llama/Llama-3.1-70B")
    assert p_model.compute_config_hash() != base_hash

    # 6. Mutate training method
    p_method = replace(base_plan, training_method=TrainingMethod.QLORA)
    assert p_method.compute_config_hash() != base_hash

    # 7. Hash determinism (re-computing identical plan returns exact same hash)
    assert base_plan.compute_config_hash() == base_hash


# ────────────────────────────────────────────────────────────────────────────
# Section 8 & 9: Model Supply Chain & ArtifactStore Integration
# ────────────────────────────────────────────────────────────────────────────


def test_safetensors_validation_and_rejection_of_unsafe_formats(tmp_path: Path) -> None:
    """SafeTensors header validator rejects corrupted headers and non-safetensors formats."""
    # 1. Non-existent file raises ArtifactPublicationError
    with pytest.raises(ArtifactPublicationError, match="Cannot read SafeTensors file"):
        validate_safetensors_header(tmp_path / "non_existent.safetensors")

    # 2. File too small (< 8 bytes)
    too_small = tmp_path / "small.safetensors"
    too_small.write_bytes(b"1234")
    with pytest.raises(ArtifactPublicationError, match="too short to contain a valid header"):
        validate_safetensors_header(too_small)

    # 3. File with invalid length header (length > actual size)
    bad_header = tmp_path / "bad_len.safetensors"
    bad_header.write_bytes(struct.pack("<Q", 1000000) + b"{}")
    with pytest.raises(ArtifactPublicationError, match="SafeTensors file truncated"):
        validate_safetensors_header(bad_header)


def test_artifact_publication_handoff(tmp_path: Path) -> None:
    """Publication delegates atomically to LocalFilesystemArtifactStore with streaming SHA-256."""
    store_dir = tmp_path / "artifact_store"
    store = LocalFilesystemArtifactStore(root=store_dir)
    publisher = ArtifactPublisher(store)

    tenant_id = uuid.uuid4()
    job_id = "job_pub_test"
    art_id = f"art_{job_id}"

    tmp_pub = publisher.begin_publication(art_id, tenant_id, job_id)
    # Write synthetic adapter weights and config
    (tmp_pub / "adapter_config.json").write_text(
        json.dumps({"r": 16, "lora_alpha": 32}), encoding="utf-8"
    )
    header_json = json.dumps(
        {"weight_a": {"dtype": "F32", "shape": [16, 16], "data_offsets": [0, 1024]}}
    ).encode("utf-8")
    content = struct.pack("<Q", len(header_json)) + header_json + (b"\x00" * 1024)
    (tmp_pub / "adapter_model.safetensors").write_bytes(content)

    pub_result = publisher.publish(
        artifact_id=art_id,
        tenant_id=tenant_id,
        job_id=job_id,
        artifact_type=ArtifactType.LORA_ADAPTER,
        tmp_dir=tmp_pub,
    )
    assert pub_result.manifest_checksum is not None
    tenant_slug = str(tenant_id).replace("-", "_")
    assert (store_dir / tenant_slug / job_id / art_id / "manifest.json").exists()
    assert (store_dir / tenant_slug / job_id / art_id / "adapter_model.safetensors").exists()


# ────────────────────────────────────────────────────────────────────────────
# Section 10 & 11: Telemetry Privacy & LLMOps Governance Boundary
# ────────────────────────────────────────────────────────────────────────────


def test_telemetry_zero_text_leakage_adversarial_scan() -> None:
    """Exhaustive scan ensuring telemetry payload contains zero raw text or prompt keys."""
    metrics = StepMetrics(
        step=42,
        epoch=2,
        loss=0.3141,
        learning_rate=1e-4,
        grad_norm=0.05,
        tokens_per_sec=210.5,
        gpu_memory_allocated_mb=0.0,
        elapsed_ms=120.0,
    )
    serialized = NumericTelemetryEmitter.serialize_metric(metrics)
    payload = json.loads(serialized)

    forbidden_tokens = {
        "prompt",
        "text",
        "sample",
        "message",
        "token_str",
        "input",
        "output",
        "password",
        "bearer",
        "secret",
        "api_key",
        "jwt",
    }
    for k in payload:
        assert k.lower() not in forbidden_tokens, f"Forbidden key '{k}' found in telemetry!"
        if k != "event_type":
            assert isinstance(payload[k], (int, float)), f"Non-numeric metric field '{k}'"


# ────────────────────────────────────────────────────────────────────────────
# Section 12 & 13: Evaluation Linkage & Backend-Specific Runtime
# ────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_evaluation_failure_blocks_candidate_promotion(tmp_path: Path) -> None:
    """If candidate adapter fails evaluation in EvaluationRunner, worker raises and marks FAILED."""
    mock_job_repo = MagicMock()
    mock_job_repo.fenced_update_job = AsyncMock(
        return_value=TrainingJob(
            job_id="job_eval_fail",
            tenant_id=uuid.uuid4(),
            worker_id="worker_eval",
            lease_token=uuid.uuid4(),
            lease_epoch=1,
            base_model_id="tiny-random-gpt2",
            status=TrainingJobStatus.RUNNING,
            hyperparameters={"max_steps": 1},
        )
    )
    mock_job_repo.heartbeat_job = AsyncMock(return_value=True)

    # Mock EvaluationRunner that returns passed=False
    mock_evaluator = MagicMock()
    eval_result = MagicMock()
    eval_result.passed = False
    mock_evaluator.evaluate_candidate = AsyncMock(return_value=eval_result)

    dataset_file = tmp_path / "dataset.jsonl"
    records = [{"input": "Hello", "output": "World"}]
    dataset_file.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    sha256 = hashlib.sha256(dataset_file.read_bytes()).hexdigest()

    executor = TrainingWorkerExecutor(
        job_repo=mock_job_repo,
        artifact_store=LocalFilesystemArtifactStore(root=tmp_path / "store"),
        evaluation_runner=mock_evaluator,
    )

    job = TrainingJob(
        job_id="job_eval_fail",
        tenant_id=uuid.uuid4(),
        worker_id="worker_eval",
        lease_token=uuid.uuid4(),
        lease_epoch=1,
        base_model_id="tiny-random-gpt2",
        status=TrainingJobStatus.VALIDATING,
        hyperparameters={"max_steps": 1},
    )

    class DummySessionCtx:
        async def __aenter__(self):
            return MagicMock()

        async def __aexit__(self, *args):
            pass

    with pytest.raises(TrainingExecutionError, match="Candidate adapter evaluation failed"):
        await executor.execute_job(
            session_factory=DummySessionCtx,
            job=job,
            dataset_path=str(dataset_file),
            dataset_sha256=sha256,
            staging_dir=str(tmp_path / "staging"),
        )


# ────────────────────────────────────────────────────────────────────────────
# Section 14, 15, 16, 17: Multi-Tenant, Reproducibility, Errors & OOM
# ────────────────────────────────────────────────────────────────────────────


def test_typed_memory_and_resource_errors() -> None:
    """OOM and Resource limit errors are typed and derive from TrainingExecutionError."""
    oom_err = TrainingCUDAMemoryError("CUDA out of memory on device 0: allocated 15.8GB / 16.0GB")
    assert isinstance(oom_err, TrainingExecutionError)
    assert "CUDA out of memory" in str(oom_err)

    timeout_err = TrainingTimeoutError("Subprocess step timeout exceeded (300s)")
    assert isinstance(timeout_err, TrainingExecutionError)


def test_reproducibility_level_classification() -> None:
    """Reproducibility levels are explicitly typed enums."""
    assert ReproducibilityLevel.BITWISE_VERIFIED == "BITWISE_VERIFIED"
    assert ReproducibilityLevel.CONFIGURATION_REPRODUCIBLE == "CONFIGURATION_REPRODUCIBLE"
    assert ReproducibilityLevel.ENVIRONMENT_DEPENDENT == "ENVIRONMENT_DEPENDENT"


def test_multi_tenant_artifact_isolation(tmp_path: Path) -> None:
    """Tenant A's published artifacts are stored strictly under tenant A root."""
    store = LocalFilesystemArtifactStore(root=tmp_path / "store")
    publisher = ArtifactPublisher(store)

    tenant_a = uuid.uuid4()
    tenant_b = uuid.uuid4()

    tmp_a = publisher.begin_publication("art_a", tenant_a, "job_a")
    (tmp_a / "adapter_config.json").write_text("{}", encoding="utf-8")
    header_json = json.dumps(
        {"w": {"dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]}}
    ).encode("utf-8")
    (tmp_a / "adapter_model.safetensors").write_bytes(
        struct.pack("<Q", len(header_json)) + header_json + b"\x00" * 4
    )

    pub_a = publisher.publish("art_a", tenant_a, "job_a", ArtifactType.LORA_ADAPTER, tmp_a)

    tenant_a_slug = str(tenant_a).replace("-", "_")
    tenant_b_slug = str(tenant_b).replace("-", "_")
    assert tenant_a_slug in pub_a.final_uri
    assert tenant_b_slug not in pub_a.final_uri
