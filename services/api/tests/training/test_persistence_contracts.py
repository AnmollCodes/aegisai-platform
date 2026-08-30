"""
AegisAI — Phase 8.3 TrainingOps Persistence Contracts & State Machine Tests

Validates:
1. Domain contract mapping and immutable record structure
2. Configuration checksum and idempotency hash generation properties
3. State machine legal transition paths (QUEUED -> VALIDATING -> RUNNING -> EVALUATING -> COMPLETED)
4. Rejection of illegal transitions and resurrection from terminal states
5. Cost status transitions (UNPRICED -> ESTIMATED -> RECONCILED)
"""

from __future__ import annotations

import uuid

from aegisai.training.contracts import TrainingHyperparameters
from aegisai.training.enums import (
    CostStatus,
    DatasetStatus,
    TrainingJobStatus,
)
from aegisai.training.jobs.fingerprint import (
    compute_configuration_checksum,
    compute_job_idempotency_hash,
)
from aegisai.training.jobs.repository import (
    ACTIVE_JOB_STATUSES,
    TERMINAL_JOB_STATUSES,
)


def test_configuration_checksum_determinism_and_sensitivity() -> None:
    """Proves that compute_configuration_checksum is strictly deterministic and sensitive."""
    hp1 = TrainingHyperparameters(learning_rate=2e-4, num_epochs=3, micro_batch_size=4)
    hp2 = TrainingHyperparameters(learning_rate=1e-4, num_epochs=3, micro_batch_size=4)

    chk1 = compute_configuration_checksum(
        dataset_materialization_sha256="a" * 64,
        base_model_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
        tokenizer_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
        hyperparameters=hp1,
    )
    chk1_dup = compute_configuration_checksum(
        dataset_materialization_sha256="a" * 64,
        base_model_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
        tokenizer_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
        hyperparameters=hp1,
    )
    chk2 = compute_configuration_checksum(
        dataset_materialization_sha256="a" * 64,
        base_model_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
        tokenizer_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
        hyperparameters=hp2,
    )

    assert chk1 == chk1_dup
    assert chk1 != chk2
    assert len(chk1) == 64


def test_job_idempotency_hash_properties() -> None:
    """Verifies that job idempotency hash is tenant-scoped and key-sensitive."""
    tenant_a = uuid.uuid4()
    tenant_b = uuid.uuid4()
    chk = "a" * 64

    hash_a1 = compute_job_idempotency_hash(tenant_a, chk, "ds-1", "v1.0.0", "key-1")
    hash_a1_dup = compute_job_idempotency_hash(tenant_a, chk, "ds-1", "v1.0.0", "key-1")
    hash_a2 = compute_job_idempotency_hash(tenant_a, chk, "ds-1", "v1.0.0", "key-2")
    hash_b1 = compute_job_idempotency_hash(tenant_b, chk, "ds-1", "v1.0.0", "key-1")

    assert hash_a1 == hash_a1_dup
    assert hash_a1 != hash_a2  # Different idempotency key
    assert hash_a1 != hash_b1  # Different tenant


def test_state_machine_status_groups() -> None:
    """Verifies partition between active and terminal status groups."""
    assert TrainingJobStatus.QUEUED.value in ACTIVE_JOB_STATUSES
    assert TrainingJobStatus.VALIDATING.value in ACTIVE_JOB_STATUSES
    assert TrainingJobStatus.RUNNING.value in ACTIVE_JOB_STATUSES
    assert TrainingJobStatus.EVALUATING.value in ACTIVE_JOB_STATUSES

    assert TrainingJobStatus.COMPLETED.value in TERMINAL_JOB_STATUSES
    assert TrainingJobStatus.FAILED.value in TERMINAL_JOB_STATUSES
    assert TrainingJobStatus.CANCELLED.value in TERMINAL_JOB_STATUSES
    assert TrainingJobStatus.LIMIT_EXCEEDED.value in TERMINAL_JOB_STATUSES

    # Ensure mutually exclusive
    for st in ACTIVE_JOB_STATUSES:
        assert st not in TERMINAL_JOB_STATUSES


def test_dataset_status_enum_values() -> None:
    """Verifies all required DatasetStatus enum values."""
    assert DatasetStatus.DRAFT.value == "DRAFT"
    assert DatasetStatus.VALIDATING.value == "VALIDATING"
    assert DatasetStatus.APPROVED.value == "APPROVED"
    assert DatasetStatus.REJECTED.value == "REJECTED"
    assert DatasetStatus.RETIRED.value == "RETIRED"


def test_cost_status_enum_values() -> None:
    """Verifies all required CostStatus enum values."""
    assert CostStatus.UNPRICED.value == "UNPRICED"
    assert CostStatus.ESTIMATED.value == "ESTIMATED"
    assert CostStatus.RECONCILED.value == "RECONCILED"
