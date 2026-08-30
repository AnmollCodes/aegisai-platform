# Phase 8.6.0S — TrainingOps Integration & Orchestration Low-Level Design (LLD)

---

## 1. Existing Interface Reconciliation (Actual vs Proposed)

Before defining the orchestration contracts, every collaborator signature was verified directly from the Python codebase.

| Subsystem Component | Source File | Actual Method Signature in Code | Role in Orchestration |
| :--- | :--- | :--- | :--- |
| **`TrainingService`** | `aegisai/training/service.py` | `submit_training_job(session, *, tenant_id, job_id, dataset_id, dataset_version, base_model_id, target_model_name, hyperparameters, ...)`<br>`claim_training_job(session, *, worker_id, worker_pid, allocated_gpu_index, tenant_id)`<br>`heartbeat(session, *, job_id, worker_id, lease_token, lease_epoch)`<br>`fenced_transition(session, *, job_id, worker_id, lease_token, lease_epoch, target_status, ...)`<br>`reconcile_stale_jobs(session, *, now=None)`<br>`execute_claimed_job(session_factory, job, *, artifact_store, dataset_path, dataset_sha256, staging_dir, ...)` | High-level control-plane service. Orchestrator delegates job creation and stale reconciliation to it. |
| **`TrainingJobRepository`** | `aegisai/training/jobs/repository.py` | `create_job(session, *, job_id, tenant_id, job_idempotency_hash, ...)`<br>`claim_job_for_worker(session, *, worker_id, ...)`<br>`heartbeat_job(session, *, job_id, worker_id, lease_token, lease_epoch, now=None)`<br>`fenced_update_job(session, *, job_id, worker_id, lease_token, lease_epoch, target_status, ...)`<br>`find_stale_jobs(session, *, stale_threshold)`<br>`reconcile_stale_job(session, *, job_id, stale_threshold, error_code, error_message, now=None)` | PostgreSQL persistence, atomicity with `FOR UPDATE SKIP LOCKED`, and universal 4-tuple lease fencing. |
| **`TrainingWorkerExecutor`** | `aegisai/training/execution/worker.py` | `__init__(job_repo, artifact_store, evaluation_runner=None, heartbeat_interval_seconds=10.0)`<br>`execute_job(session_factory, job, *, dataset_path, dataset_sha256, staging_dir, telemetry_sink=None)` | Worker subprocess supervision, background heartbeat loop, SafeTensors publication handoff, evaluation trigger. |
| **`TrainingCapabilityResolver`**| `aegisai/training/execution/capability.py` | `detect_capabilities() -> CapabilityReport`<br>`resolve_backend(plan: TrainingJobPlan) -> TrainingBackend` | Hardware preflight check and deterministic backend resolution with zero silent downgrades. |
| **`ArtifactPublisher`** | `aegisai/training/artifacts/publisher.py` | `begin_publication(artifact_id, tenant_id, job_id) -> Path`<br>`publish(artifact_id, tenant_id, job_id, artifact_type, tmp_dir) -> PublicationResult` | Two-phase atomic directory rename (`.tmp_chk_*`), streaming SHA-256 calculation, SafeTensors header validation. |
| **`LocalFilesystemArtifactStore`**| `aegisai/training/artifacts/store.py` | `prepare_tmp_dir(artifact_id, tenant_id, job_id) -> Path`<br>`atomic_publish(artifact_id, tenant_id, job_id, tmp_dir) -> Path`<br>`get_artifact(tenant_id, job_id, artifact_id) -> Path`<br>`verify_artifact(tenant_id, job_id, artifact_id) -> tuple[bool, str]` | Tenant-isolated filesystem paths (`root / tenant_slug / job_id / art_id`). Path safety invariants. |
| **`EvaluationRunner`** | `aegisai/llmops/evals/runner.py` | `execute_evaluation(session, experiment, variant, dataset, gate_policy, evaluation_mode) -> tuple[EvaluationRunRecord, GateEvaluationResult, list[TypedMetricRecord]]` | Candidate quality benchmark against test cases. Pass/Fail gating. |
| **`LLMOpsGovernanceService`** | `aegisai/llmops/governance/service.py` | `create_promotion_request(session, *, tenant_id, artifact_type, artifact_id, target_version, ...)`<br>`approve_promotion(session, *, promotion_id, approver_id, decision, ...)`<br>`activate_promoted_artifact(session, *, promotion_id, actor_id, ...)` | Dual-approval human governance and active model gateway routing. |
| **`NumericTelemetryEmitter`** | `aegisai/training/execution/telemetry.py` | `serialize_metric(metric: StepMetrics) -> str`<br>`parse_metric(line: str) -> StepMetrics | None` | Secret-safe numeric telemetry serialization across subprocess IPC. |

---

## 2. Thin Orchestrator Contract

The `TrainingOrchestrator` coordinates operations across these existing components without absorbing their responsibilities.

```python
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from aegisai.database.models import TrainingJob
from aegisai.training.contracts import (
    TrainingHyperparameters,
    TrainingJobSubmissionRequest,
    TrainingJobResponse,
)
from aegisai.training.enums import ReproducibilityLevel, TrainingJobStatus


@dataclass(frozen=True)
class OrchestrationCycleResult:
    """Summary of a single worker orchestration loop pass."""
    claimed_jobs: int
    completed_jobs: int
    failed_jobs: int
    reconciled_jobs: int


@runtime_checkable
class TrainingOrchestrator(Protocol):
    """Thin orchestration coordinator interface."""

    async def submit_training_job(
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
    ) -> TrainingJob | None:
        """Claims a QUEUED job and orchestrates execution through completion."""
        ...

    async def cancel_training_job(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID,
        job_id: str,
        reason: str,
    ) -> bool:
        """Sets cancellation intent and signals active workers."""
        ...

    async def reconcile_orphans_and_stale_leases(
        self,
        session: AsyncSession,
        *,
        now: datetime | None = None,
    ) -> int:
        """Runs the zombie reaper sweep using configuration-driven lease timeouts."""
        ...
```

---

## 3. State Machine Contract & Allowed Transitions

```
[QUEUED] ──claim──> [VALIDATING] ──preflight_ok──> [RUNNING] ──eval_ready──> [EVALUATING] ──eval_ok──> [COMPLETED]
   │                      │                            │                          │
   │cancel                │error/cancel                │error/cancel/oom          │eval_fail/error
   ▼                      ▼                            ▼                          ▼
[CANCELLED]            [FAILED]                     [FAILED]                   [FAILED]
```

### Transition Rule Matrix

| From State | Allowed To State | Authoritative Owner | Entry Condition | Transaction Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **`QUEUED`** | `VALIDATING` | `TrainingJobRepository` | Worker claims lease via `FOR UPDATE SKIP LOCKED` | `TX_CLAIM` (~5ms) |
| **`QUEUED`** | `CANCELLED` | `TrainingService` | User/Admin issues cancel API | `TX_CANCEL` (~3ms) |
| **`VALIDATING`** | `RUNNING` | `TrainingWorkerExecutor` | Dataset hash, config hash, capability preflight pass | `TX_START` (~2ms) |
| **`VALIDATING`** | `FAILED` | `TrainingWorkerExecutor` | Dataset hash mismatch, unsupported hardware, bad config | `TX_FAIL` (~3ms) |
| **`VALIDATING`** | `CANCELLED` | `TrainingWorkerExecutor` | `cancellation_requested == True` detected | `TX_CANCEL_ACK` (~3ms) |
| **`RUNNING`** | `EVALUATING` | `TrainingWorkerExecutor` | Subprocess exits 0, SafeTensors published to CAS store | `TX_EVAL_START` (~3ms) |
| **`RUNNING`** | `COMPLETED` | `TrainingWorkerExecutor` | Subprocess exits 0, SafeTensors published (if no eval configured) | `TX_COMPLETE` (~5ms) |
| **`RUNNING`** | `FAILED` | `TrainingWorkerExecutor` / Reaper | OOM, timeout, process crash, or expired lease | `TX_FAIL` (~3ms) |
| **`RUNNING`** | `LIMIT_EXCEEDED`| `TrainingWorkerExecutor` | Max runtime or memory ceiling breached | `TX_LIMIT` (~3ms) |
| **`RUNNING`** | `CANCELLED` | `TrainingWorkerExecutor` | Subprocess terminated following cancellation request | `TX_CANCEL_ACK` (~3ms) |
| **`EVALUATING`** | `COMPLETED` | `TrainingWorkerExecutor` | `EvaluationRunner` returns `passed == True` | `TX_COMPLETE` (~5ms) |
| **`EVALUATING`** | `FAILED` | `TrainingWorkerExecutor` | `EvaluationRunner` returns `passed == False` or execution error | `TX_FAIL` (~3ms) |
| **`COMPLETED`** | *(None)* | *(Terminal)* | Immutable terminal state | N/A |
| **`FAILED`** | *(None)* | *(Terminal)* | Immutable terminal state | N/A |
| **`CANCELLED`** | *(None)* | *(Terminal)* | Immutable terminal state | N/A |
| **`LIMIT_EXCEEDED`**| *(None)* | *(Terminal)* | Immutable terminal state | N/A |

---

## 4. Lease Timing Mechanics & Configuration Safety Margin

### 4.1 The Heartbeat vs Lease Expiration Invariant
To prevent false-positive reclamation caused by temporary I/O stalls, Python garbage collection, or database latency, the lease expiration threshold must maintain a substantial safety margin over the heartbeat interval.

$$\text{heartbeat\_interval} \times 6 \le \text{lease\_timeout}$$

### 4.2 Configuration Parameters
```python
@dataclass(frozen=True)
class TrainingOrchestrationConfig:
    """Explicit configuration parameters for TrainingOps orchestration timing."""

    heartbeat_interval_seconds: float = 10.0
    """Frequency at which active workers issue fenced lease renewal heartbeats."""

    lease_timeout_seconds: int = 300
    """Time without a heartbeat before a job is considered abandoned (5 minutes)."""

    reconciliation_interval_seconds: int = 60
    """Frequency of the background zombie reaper sweep."""

    max_claim_batch_size: int = 1
    """Number of jobs a single worker may claim per cycle."""

    staging_base_dir: str = "/tmp/aegisai/training_staging"
    """Base directory for worker-exclusive scratch environments."""
```

### 4.3 Timing Hierarchy & Reaper Logic
1. **Active Heartbeat:** The worker runs a background loop executing `heartbeat_job()` every **10 seconds**.
2. **Reconciliation Sweep:** The control plane executes `reconcile_stale_jobs()` every **60 seconds**.
3. **Reclamation Query:** The query strictly identifies jobs where `lease_renewed_at < NOW() - 300 seconds`:
   ```sql
   SELECT job_id, worker_id, lease_epoch
   FROM llmops.training_jobs
   WHERE status IN ('VALIDATING', 'RUNNING', 'EVALUATING')
     AND lease_renewed_at < (NOW() - INTERVAL '300 seconds')
   FOR UPDATE SKIP LOCKED;
   ```
4. **Safety Margin:** A worker must miss **30 consecutive heartbeats** before its lease is revoked.

---

## 5. Database Transaction Boundaries

Database connections are scarce resources. Transactions must be microscopic and cover metadata transitions only.

```
       Step                         DB Transaction?   Duration    Held Locks
────────────────────────────────────────────────────────────────────────────────
1. Claim Job                        YES (TX_CLAIM)    ~5ms        Row lock on QUEUED job
2. Verify Dataset Lineage           NO                ~20ms       None
3. Verify Config Checksum           NO                ~1ms        None
4. Capability Resolution            NO                ~50ms       None
5. Transition to RUNNING            YES (TX_START)    ~2ms        Row lock on job
6. Subprocess Training Execution    NO                1m - 4h     None (Worker sends HB)
   └─ Periodic Heartbeats           YES (TX_HB)       ~2ms each   Row lock during update
7. SafeTensors CAS Publication      NO                500ms - 5s  None
8. Register Checkpoint in DB        YES (TX_CHK)      ~5ms        Row lock on job + checkpoint insert
9. Transition to EVALUATING         YES (TX_EVAL)     ~2ms        Row lock on job
10. EvaluationRunner Benchmark      NO                10s - 2m    None
11. Finalize COMPLETED / FAILED     YES (TX_FINISH)   ~5ms        Row lock on job
```

---

## 6. Universal Lease-Fenced Orchestration

Every authoritative worker mutation executes the 4-tuple fencing clause:
```sql
UPDATE llmops.training_jobs
SET status = :target_status,
    lease_renewed_at = NOW(),
    updated_at = NOW()
WHERE job_id = :job_id
  AND worker_id = :worker_id
  AND lease_token = :lease_token
  AND lease_epoch = :lease_epoch;
```

### Failure Behavior when Fence Validation Fails (`rowcount == 0`):
1. **Immediate Exception:** `TrainingJobRepository` raises `TrainingLeaseLostError`.
2. **Halt Subprocess:** `TrainingWorkerExecutor` catches the error, cancels the heartbeat task, and forces immediate SIGKILL on the training subprocess.
3. **Block Publication:** Artifact publication is skipped; local staging directories are purged.
4. **No DB Corruption:** The worker aborts execution silently or logs a structured error; it does **not** attempt to overwrite the job's state.

---

## 7. Idempotency Contract & Duplicate Prevention

### 7.1 Submission Idempotency
- Fingerprint:
  $$\text{idempotency\_hash} = \text{SHA256}(\text{tenant\_id} \,\|\, \text{dataset\_id} \,\|\, \text{dataset\_version} \,\|\, \text{config\_checksum} \,\|\, \text{idempotency\_key})$$
- DB Constraint: `UNIQUE(tenant_id, job_idempotency_hash) WHERE status IN ('QUEUED', 'VALIDATING', 'RUNNING', 'EVALUATING')`.
- Re-submission of identical parameters returns the existing active job without creating a duplicate.

### 7.2 Publication Idempotency
- Checkpoint directory path: `root / tenant_slug / job_id / art_lora_<job_id>`.
- Re-publishing the identical checkpoint computes the streaming SHA-256 CAS manifest. If the manifest checksum matches, the operation succeeds idempotently.

---

## 8. Typed Retry Matrix

| Failure Condition | Retryable? | Max Attempts | Backoff Strategy | Action / Outcome |
| :--- | :---: | :---: | :--- | :--- |
| **PostgreSQL Operational Error** | `YES` | 3 | Exponential (100ms, 400ms, 1600ms) | Retry transaction; if exhausted, worker logs error. |
| **Transient Artifact Store Disk I/O** | `YES` | 3 | Linear (500ms) | Retry file copy/rename in staging directory. |
| **Dataset SHA-256 Hash Mismatch** | `NO` | 0 | None | Permanent fatal error $\to$ `FAILED`. |
| **Hardware Capability Mismatch** | `NO` | 0 | None | Fast failure $\to$ `FAILED` (`CAPABILITY_MISMATCH`). |
| **Invalid Hyperparameters** | `NO` | 0 | None | Validation failure $\to$ `FAILED` (`INVALID_CONFIG`). |
| **Worker Subprocess OOM** | `NO` | 0 | None | Device memory exhausted $\to$ `FAILED` (`OOM`). |
| **Lease Preemption / Revocation** | `NO` | 0 | None | Worker loses lease $\to$ Worker exits cleanly. |
| **SafeTensors Format Corruption** | `NO` | 0 | None | Security violation $\to$ `FAILED` (`ARTIFACT_CORRUPT`). |
| **Evaluation Quality Gate Failure** | `NO` | 0 | None | Model quality rejected $\to$ `FAILED` (`EVAL_FAIL`). |

---

## 9. Crash Recovery & Failure Handling

```
+──────────────────────────+──────────────────────────────+─────────────────────────────────────────+
| Event                    | Detection                    | Recovery Action                         |
+──────────────────────────+──────────────────────────────+─────────────────────────────────────────+
| Worker Process Crash     | Heartbeat stops; lease       | Zombie reaper reclaims job; marks       |
|                          | expires (> 300s)             | FAILED (WORKER_TIMEOUT_ABANDONED).      |
+──────────────────────────+──────────────────────────────+─────────────────────────────────────────+
| Subprocess Crash (SIGSEGV| Subprocess exits non-zero;   | Supervisor catches non-zero exit;       |
| / Unhandled Exception)   | supervisor yields error      | worker updates job to FAILED.           |
+──────────────────────────+──────────────────────────────+─────────────────────────────────────────+
| API Node Restart         | In-flight HTTP request drops | Job remains QUEUED in DB; claimed       |
|                          |                              | by next available worker.               |
+──────────────────────────+──────────────────────────────+─────────────────────────────────────────+
| Database Disconnect      | SQLAlchemy OperationalError  | Worker retries 3x; if lease expires,    |
|                          |                              | worker terminates subprocess cleanly.   |
+──────────────────────────+──────────────────────────────+─────────────────────────────────────────+
| Artifact Store Storage   | Disk full or write error in  | Worker fails publication; staging       |
| Disruption               | publisher.publish()          | cleaned; job marked FAILED.             |
+──────────────────────────+──────────────────────────────+─────────────────────────────────────────+
```

---

## 10. Cancellation Semantics & Race Resolution

```python
async def cancel_job_flow(job_id: str, tenant_id: UUID) -> bool:
    # 1. Update cancellation flag in DB
    # 2. If QUEUED, transition directly to CANCELLED
    # 3. If VALIDATING/RUNNING/EVALUATING, worker heartbeat observes flag
    # 4. Worker executes supervisor.terminate(force=True)
    # 5. Worker acknowledges transition to CANCELLED under fence
```

### Racing Cancellation vs Completion Winner Rules:
- If `job.status == COMPLETED` is committed before the cancellation query runs, cancellation is rejected with `JobAlreadyCompletedError`. Terminal states cannot be cancelled.
- If cancellation commits while the worker is in final evaluation, the worker's final completion update matches 0 rows (because `status == CANCELLED`), and the job remains `CANCELLED`.

---

## 11. Checkpoint & Artifact Handoff Protocol

```
Training Subprocess ──produces──> Staging Dir (/tmp/.../staging)
                                        │
                                        ▼
                              ArtifactPublisher (8.4)
                                        │ (begin_publication: .tmp_chk_*)
                                        ▼
                                 fsync() files
                                        │
                                        ▼
                           validate_safetensors_header()
                                        │
                                        ▼
                             compute_sha256_streaming()
                                        │
                                        ▼
                              write manifest.json
                                        │
                                        ▼
                            os.replace() (Atomic Rename)
                                        │
                                        ▼
                     Final CAS Store: root/tenant/job/art_lora_job
```

---

## 12. Candidate Evaluation & Quality Linkage

The orchestrator guarantees that training completion does not bypass quality validation:
1. Checkpoint is published and registered in DB (`status = REGISTERED`).
2. Job transitions to `EVALUATING`.
3. `EvaluationRunner` executes against the held-out validation slice.
4. If `eval_result.passed == True`, job transitions to `COMPLETED`.
5. If `eval_result.passed == False`, job transitions to `FAILED` with `error_code = 'EVALUATION_FAILED'`.

---

## 13. Governance Boundary & Active Model Routing

The `TrainingOrchestrator` strictly obeys the governance boundary:
- **What TrainingOps Does:** Creates dataset versions, trains adapters, publishes SafeTensors CAS artifacts, runs evaluation benchmarks, and records candidate linkages.
- **What TrainingOps NEVER Does:** It **never** invokes `activate_promoted_artifact()`, **never** alters Model Gateway routing tables, and **never** bypasses dual human approval.

---

## 14. Telemetry Correlation & Privacy Invariant

### 14.1 Correlation Context
Every telemetry span and event emitted during the lifecycle propagates the canonical correlation context:
```json
{
  "request_id": "req-9b1deb4d3b7d",
  "trace_id": "trace-4a8b2c1d",
  "tenant_id": "2b759971-a683-4506-94fb-4aa8254ff1eb",
  "job_id": "job_lora_20260827_001",
  "worker_id": "worker_gpu_node_04",
  "checkpoint_id": "art_lora_job_lora_20260827_001",
  "evaluation_run_id": "eval-run-7f9a2b4c"
}
```

### 14.2 Privacy Guarantee
Only numeric floating-point values are emitted in `StepMetrics` (`loss`, `learning_rate`, `grad_norm`, `tokens_per_sec`, `gpu_memory_allocated_mb`, `elapsed_ms`). All string prompts, user messages, and model weights are strictly forbidden from telemetry streams.

---

## 15. Complete Failure Taxonomy

| Error Class | Persisted Status | Operator Error Code | Retry Category | Security Severity |
| :--- | :--- | :--- | :--- | :--- |
| `TrainingHardwareCapabilityError` | `FAILED` | `HARDWARE_CAPABILITY_UNSUPPORTED` | `FATAL_NON_RETRYABLE` | Low (Config) |
| `DatasetChecksumMismatchError` | `FAILED` | `DATASET_HASH_MISMATCH` | `FATAL_NON_RETRYABLE` | High (Tampering) |
| `TrainingLeaseLostError` | *(Unchanged)* | `LEASE_LOST_PREEMPTED` | `FATAL_WORKER_LOCAL` | Medium (Liveness) |
| `TrainingCUDAMemoryError` | `FAILED` | `CUDA_OUT_OF_MEMORY` | `FATAL_NON_RETRYABLE` | Low (Resource) |
| `TrainingTimeoutError` | `LIMIT_EXCEEDED`| `MAX_RUNTIME_EXCEEDED` | `FATAL_NON_RETRYABLE` | Low (Resource) |
| `SafeTensorsValidationError` | `FAILED` | `SAFETENSORS_HEADER_INVALID` | `FATAL_NON_RETRYABLE` | High (Corrupt/Exploit)|
| `ArtifactPublicationError` | `FAILED` | `ARTIFACT_STORE_PUBLISH_ERROR` | `RETRYABLE_TRANSIENT` | Low (I/O) |
| `CandidateEvaluationError` | `FAILED` | `EVALUATION_THRESHOLD_FAILED` | `FATAL_NON_RETRYABLE` | Low (Quality) |
| `TrainingCancelledError` | `CANCELLED` | `USER_REQUESTED_CANCELLATION` | `FATAL_NON_RETRYABLE` | Low (Operator) |
| `DatabaseOperationalError` | *(Unchanged)* | `DB_CONNECTION_TIMEOUT` | `RETRYABLE_TRANSIENT` | Medium (Infra) |

---

## 16. Multi-Tenant Cryptographic Isolation

1. **Database Queries:** All `SELECT`, `UPDATE`, and `INSERT` statements filter strictly on `tenant_id`.
2. **Filesystem Roots:** Artifacts are saved to `root / tenant_slug / job_id / art_id`.
3. **Tenant Slug Sanitization:** `tenant_slug = str(tenant_id).replace("-", "_")` validated against `^[a-z0-9_]+$`.

---

## 17. Resource Governance

- **Training Resource Limits (Enforced by Worker Supervisor):**
  - `max_runtime_seconds`: Process hard kill after timeout.
  - `max_steps` / `max_epochs`: Verified during plan creation.
  - `max_memory_mb`: Process RSS monitored.
- **Agent Limits (Enforced by API Gateway):**
  - Tenant concurrency quotas and API request rate limiting.

---

## 18. Reconciliation Responsibilities

To avoid overlapping recovery mechanisms:
- **`TrainingService.reconcile_stale_jobs()`**: Authoritative for `llmops.training_jobs`. Reclaims abandoned jobs where `lease_renewed_at < NOW() - 300s`.
- **`ArtifactReconciler.sweep()`**: Authoritative for `LocalFilesystemArtifactStore`. Reconciles orphaned `.tmp_chk_*` folders and validates CAS consistency.

---

## 19. API Boundary & Route Surface

**Zero New Public APIs Required.**
Existing endpoints in `services/api/aegisai/training/` and `services/api/aegisai/llmops/` fully support the orchestration lifecycle:
- `POST /api/v1/training/jobs` (Job submission)
- `GET /api/v1/training/jobs/{job_id}` (Status & progress polling)
- `POST /api/v1/training/jobs/{job_id}/cancel` (Cancellation)
- `GET /api/v1/training/jobs/{job_id}/checkpoints` (Artifact retrieval)

---

## 20. Concurrency Contract & Scale Model

- **Worker Coordination:** 50+ concurrent workers poll `claim_training_job()` using `SELECT ... FOR UPDATE SKIP LOCKED`.
- **Lock Contention:** Zero lock contention across workers; each worker claims a unique job row in $O(1)$ time.

---

## 21. Security & Threat Modeling

- **Subprocess Escape:** Subprocesses execute in isolated directories with scrubbed environment variables and no inherited credentials.
- **Path Traversal:** Identifiers strictly validated against `[a-z0-9_\-]+`. Traversal sequences (`../`, null bytes) rejected immediately.
- **Supply Chain Protection:** Only SafeTensors format allowed; pure-Python header verification blocks Python pickle exploits.

---

## 22. Observability & Telemetry Signals

- `training_job_submission_total`
- `training_job_claim_total`
- `training_job_duration_seconds`
- `training_heartbeat_failures_total`
- `training_lease_losses_total`
- `training_eval_gate_failures_total`

---

## 23. Concrete Implementation Classes (No Proliferation)

```python
class DefaultTrainingOrchestrator:
    """Concrete implementation coordinating TrainingService, WorkerExecutor, and Repositories."""

    def __init__(
        self,
        training_service: TrainingService,
        job_repo: TrainingJobRepository,
        artifact_store: LocalFilesystemArtifactStore,
        config: TrainingOrchestrationConfig | None = None,
    ) -> None:
        self.service = training_service
        self.job_repo = job_repo
        self.artifact_store = artifact_store
        self.config = config or TrainingOrchestrationConfig()
```

---

## 24. Database Impact Assessment

**Zero Schema Migrations Required.**
The existing physical schema introduced in Migration 0011 (`training_jobs`, `training_job_events`, `training_datasets`, `training_dataset_versions`) and Migration 0012 (`training_checkpoints`, `training_artifact_publications`, `training_artifact_files`) completely satisfies all Phase 8.6 requirements.

---

## 25. Test Design & Verification Suite

A comprehensive test suite (`tests/training/test_orchestration_8_6.py`) will cover:
1. `test_orchestrator_submit_and_idempotency`
2. `test_worker_claim_and_fenced_lifecycle`
3. `test_lease_timing_and_zombie_reaper_safety_margin`
4. `test_cancellation_race_during_training`
5. `test_cancellation_race_during_evaluation`
6. `test_evaluation_failure_blocks_job_completion`
7. `test_safetensors_artifact_publication_handoff`
8. `test_zero_silent_downgrade_under_orchestrator`
9. `test_multi_tenant_isolation_under_concurrency`
10. `test_full_e2e_orchestration_standard_lora`
