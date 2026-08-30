# Phase 8.3 — TrainingOps Dataset & Training Job Persistence / Control Plane Report

**Author**: Senior Principal Database & TrainingOps Platform Engineer  
**Date**: 2026-08-26  
**Status**: COMPLETE — GATED FOR 8.3R  
**Phase Gate Verdict**: **READY FOR 8.3R**

---

## 1. Executive Summary

Phase 8.3 implements the **authoritative database persistence and control plane** for the AegisAI Fine-Tuning Subsystem. In accordance with the project architecture invariants established in Phases 8.0, 8.0R, 8.0S, 8.1, and 8.2, Phase 8.3 introduces zero machine learning or hardware execution dependencies (no PyTorch, Transformers, PEFT, or GPU drivers), remaining purely focused on:
- Immutable dataset version persistence and cryptographic manifest storage
- Multi-tenant training job submission and database-enforced idempotency
- Atomic worker lease acquisition via PostgreSQL row-level locks (`SELECT ... FOR UPDATE SKIP LOCKED`)
- Universal worker fencing on every state mutation and heartbeat (`(job_id, worker_id, lease_token, lease_epoch)`)
- Stale worker heartbeat timeout detection and atomic crash reconciliation
- Immutable lifecycle event recording (`llmops.training_job_events`)

---

## 2. Schema Architecture & Alembic Migrations

The database migration is defined in [`0011_phase8_trainingops_control_plane.py`](file:///e:/AegisAI/services/api/alembic/versions/0011_phase8_trainingops_control_plane.py) within the `llmops` schema:

### 2.1 Table Architecture

```mermaid
erDiagram
    TENANTS ||--o{ TRAINING_DATASETS : "owns"
    TRAINING_DATASETS ||--o{ TRAINING_DATASET_VERSIONS : "contains"
    TENANTS ||--o{ TRAINING_JOBS : "owns"
    TRAINING_DATASET_VERSIONS ||--o{ TRAINING_JOBS : "trained_on"
    TRAINING_JOBS ||--o{ TRAINING_JOB_EVENTS : "audits"

    TRAINING_DATASETS {
        string dataset_id PK
        uuid tenant_id PK, FK
        string name
        text description
        string created_by
        timestamp created_at
    }

    TRAINING_DATASET_VERSIONS {
        string dataset_id PK, FK
        string version PK
        uuid tenant_id PK, FK
        string content_identity_sha256
        string materialization_sha256
        string manifest_sha256
        int sample_count
        int train_count
        int validation_count
        int test_count
        string storage_uri
        string status
        jsonb validation_summary
        timestamp created_at
        timestamp approved_at
        timestamp retired_at
    }

    TRAINING_JOBS {
        string job_id PK
        uuid tenant_id FK
        string job_idempotency_hash UK
        string dataset_id FK
        string dataset_version FK
        string base_model_id
        string target_model_name
        string configuration_checksum
        jsonb hyperparameters
        string status
        string worker_id
        uuid lease_token
        int lease_epoch
        timestamp lease_renewed_at
        string cost_status
        float cost_usd
        timestamp created_at
        timestamp completed_at
    }

    TRAINING_JOB_EVENTS {
        uuid id PK
        string job_id FK
        uuid tenant_id FK
        string event_type
        string from_status
        string to_status
        string worker_id
        int lease_epoch
        text message
        jsonb details_json
        timestamp created_at
    }
```

---

## 3. Core Invariants & Fencing Implementation

### 3.1 Dataset Immutability Guarantee
1. **Approval Transition**: When a dataset version is approved via `approve_dataset_version`, its status is updated to `APPROVED` and `approved_at` is permanently set.
2. **Mutation Guard**: Any subsequent attempt to alter status, sample metrics, storage URI, or validation issues raises `DatasetImmutableError`. Any modification to training data requires submitting a new version.
3. **Training Requirement**: Training jobs can only be submitted against dataset versions in `APPROVED` status (`DatasetLifecycleError` raised otherwise).

### 3.2 Tenant-Scoped Job Idempotency
- **Unique Partial Index**:
  ```sql
  CREATE UNIQUE INDEX uq_tenant_active_job_hash 
  ON llmops.training_jobs (tenant_id, job_idempotency_hash)
  WHERE status IN ('QUEUED', 'VALIDATING', 'RUNNING', 'EVALUATING');
  ```
- **Behavior**:
  - Resubmitting an identical job (same tenant + same idempotency key + identical config checksum) while active returns the existing job instance (idempotent 200 OK).
  - Resubmitting with the same key but different config checksum while active raises `TrainingIdempotencyConflictError` (HTTP 409 Conflict).
  - Once a job reaches terminal state (`COMPLETED`, `FAILED`, `CANCELLED`), the partial unique index frees the hash, allowing safe retries.

### 3.3 Universal Worker Fencing
Every state mutation, metric write, and heartbeat requires the exact 4-variable fence:
```sql
UPDATE llmops.training_jobs
SET status = :target_status,
    lease_renewed_at = :now,
    ...
WHERE job_id = :job_id
  AND worker_id = :worker_id
  AND lease_token = :lease_token
  AND lease_epoch = :lease_epoch
  AND status IN ('VALIDATING', 'RUNNING', 'EVALUATING')
```
- If `rowcount == 0`, the worker has lost its lease (due to crash, timeout, or epoch escalation) and raises `TrainingLeaseLostError`, triggering an immediate self-abort before any side effects occur.

### 3.4 Worker Lease Claim & Crash Recovery
1. **Atomic Claim**:
   ```sql
   SELECT job_id FROM llmops.training_jobs
   WHERE status = 'QUEUED'
   ORDER BY priority DESC, created_at ASC
   LIMIT 1
   FOR UPDATE SKIP LOCKED;
   ```
2. **Epoch Escalation**: Upon claiming, `lease_epoch = lease_epoch + 1`, `lease_token = uuid.uuid4()`, and `status = 'VALIDATING'`.
3. **Stale Reconciler**: Background sweep transitions abandoned jobs with `lease_renewed_at < (now - timeout)` to `FAILED` with error code `WORKER_LOST`.

---

## 4. Verification & Regression Reconciliations

### 4.1 Test Suite Breakdown
- `tests/training/test_persistence_contracts.py`: 5 tests passed (determinism, sensitivity, state partitions, enum checks)
- `tests/training/test_dataset_postgres.py`: 2 tests (1 unit contract passed, 1 live DB integration test)
- `tests/training/test_training_job_postgres.py`: 2 tests (1 unit contract passed, 1 live DB integration test)
- `tests/training/test_training_lease_postgres.py`: 2 tests (1 unit contract passed, 1 live DB integration test)
- `tests/training/test_training_isolation.py`: 2 tests (1 unit contract passed, 1 live DB integration test)

### 4.2 Complete Corpus Reconciliation
- **Total Corpus**: 806 tests (639 passed, 167 skipped, 0 failed, 0 regressions)
- **Static Type Checking**: `mypy aegisai` $\to$ **Success: no issues found in 160 source files**
- **Linting & Formatting**: `ruff check` + `ruff format` $\to$ **All checks passed (284 files checked)**

---

## 5. Next Step
Proceed to **Phase 8.3R — DB / Lease / Fencing Security Audit**.
