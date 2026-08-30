# Phase 8.6.0 — TrainingOps Integration & Orchestration High-Level Design (HLD)

---

## 1. Executive Summary & Architectural Mission

### 1.1 Objective & Context
Phase 8.1 through Phase 8.5C-R built and verified the individual, isolated building blocks of the AegisAI Fine-Tuning Subsystem:
- **Phase 8.1 / 8.1R:** Domain contracts, strict immutable data classes, and hash fingerprints.
- **Phase 8.2 / 8.2R:** Dataset ingestion, SHA-256 materialization, contamination detection, and data security.
- **Phase 8.3 / 8.3R:** PostgreSQL control plane persistence, optimistic concurrency control, and universal 4-tuple lease fencing (`job_id`, `worker_id`, `lease_token`, `lease_epoch`).
- **Phase 8.4 / 8.4R:** Pure-Python SafeTensors validation, streaming SHA-256 CAS, atomic two-phase publication, and post-crash reconciliation.
- **Phase 8.5A–8.5C-R:** Multi-backend execution runtime, capability-driven zero-silent-fallback resolution, continuous lease heartbeat, numeric telemetry IPC, and local CPU StandardLoRA training.

**Phase 8.6 is the Orchestration Layer.** Its mission is to bind these independently proven subsystems into a unified, resilient, recoverable, and observable production lifecycle without duplicating any underlying subsystem functionality.

```
+─────────────────────────────────────────────────────────────────────────────────────────+
|                                    CONTROL PLANE                                        |
|  +───────────────────────────────────────────────────────────────────────────────────+  |
|  |                              TrainingOrchestrator                                 |  |
|  |     (Thin Coordinator: Coordinates lifecycle, enforces gates, dispatches tasks)   |  |
|  +───────────────────┬───────────────────────────────┬───────────────────────────────+  |
|                      │                               │                                  |
|         ┌────────────┴────────────┐     ┌────────────┴────────────┐                     |
|         ▼                         ▼     ▼                         ▼                     |
|  +──────────────+         +──────────────+         +──────────────+         +────────+  |
|  |   Training   |         |  Capability  |         |  Evaluation  |         | LLMOps |  |
|  | JobRepo(8.3) |         |Resolver(8.5) |         | Runner(7/8.5)|         | Gov(7) |  |
|  +──────────────+         +──────────────+         +──────────────+         +────────+  |
+──────────────────────────────────┼──────────────────────────────────────────────────────+
                                   │ (Subprocess / IPC Boundary)
+──────────────────────────────────▼──────────────────────────────────────────────────────+
|                                  WORKER PLANE                                           |
|  +───────────────────────────────────────────────────────────────────────────────────+  |
|  |                              TrainingWorkerExecutor                               |  |
|  |         (Continuous Heartbeat Lease Monitor, Subprocess Supervisor, OOM Traps)    |  |
|  +───────────────────────────────────────┬───────────────────────────────────────────+  |
|                                          │ (Atomic Output Handoff)                      |
|                                          ▼                                              |
|                           +──────────────────────────────+                              |
|                           |    ArtifactPublisher (8.4)   |                              |
|                           | (SafeTensors Streaming CAS)  |                              |
|                           +──────────────────────────────+                              |
+─────────────────────────────────────────────────────────────────────────────────────────+
```

### 1.2 Core Architectural Principles
1. **Thin Orchestrator Boundary:** `TrainingOrchestrator` coordinates services. It **never** directly implements lease SQL, SafeTensors byte parsing, training loops, gradient steps, candidate evaluation scoring, or model promotion.
2. **Authority Separation:** `TrainingOps != Promotion Authority`. TrainingOps validates, trains, creates checkpoints, and invokes quality evaluation. It registers a candidate checkpoint in status `REGISTERED`. It **never** activates production routing or bypasses dual-approval governance.
3. **Universal Lease Fencing:** Every state transition and heartbeat query enforces the 4-tuple lease token. Stale workers are fenced immediately (`rowcount = 0` $\to$ `TrainingLeaseLostError`).
4. **Zero-Silent-Fallback:** Requested hardware or quantization configurations that cannot be satisfied natively fail fast via `TrainingHardwareCapabilityError`. No silent precision downgrades.
5. **Zero-Prompt Telemetry Privacy:** Only structured, numeric scalar metrics flow over IPC/event streams. No raw dataset rows, prompts, model weights, or secrets are ever emitted.
6. **Zero Long-Lived Transactions:** PostgreSQL transactions cover only rapid metadata transitions and audit records. Database connections are **never** held open during model downloads, fine-tuning epochs, GPU matrix math, or artifact hashing.

---

## 2. End-to-End Orchestration State Machine

### 2.1 State Transition Diagram

```
                 +-------------------+
                 |      QUEUED       | <── (API Submission with Idempotency Key)
                 +---------┬---------+
                           │ (Worker Claims Lease: FOR UPDATE SKIP LOCKED)
                           ▼
                 +-------------------+
        ┌──────> |    VALIDATING     | ─── (Dataset Hash / Config / Hardware Preflight Fail) ───┐
        │        +---------┬---------+                                                          │
        │                  │ (Preflight Checks PASS, Subprocess Spawned)                        │
        │                  ▼                                                                    │
(Lease Lost/     +-------------------+                                                          │
 Preempted)      |      RUNNING      | ─── (Subprocess Crash / Fatal OOM / Timeout Exceeded) ───┤
        │        +---------┬---------+                                                          │
        │                  │ (Training Finished, Weights Saved to Staging)                      │
        │                  ▼                                                                    │
        │        +-------------------+                                                          │
        │        |   CHECKPOINTING   | ─── (SafeTensors Corruption / Hashing Failure) ──────────┤
        │        +---------┬---------+                                                          │
        │                  │ (Atomic Store Publish, CAS DB Register -> REGISTERED)              │
        │                  ▼                                                                    │
        │        +-------------------+                                                          │
        └─────── |    EVALUATING     | ─── (Eval Runner Error / Threshold Failure) ─────────────┤
                 +---------┬---------+                                                          │
                           │ (Evaluation Completed, Metrics Linked)                             │
                           ▼                                                                    │
                 +-------------------+                                                          ▼
                 |     COMPLETED     |                                                +-------------------+
                 +-------------------+                                                |      FAILED       |
                                                                                      +-------------------+

                 +-------------------+                                                +-------------------+
                 |     CANCELLED     | <── (User/Admin Cancel from QUEUED/VALID/RUN)  |  LIMIT_EXCEEDED   | <── (Resource Ceiling)
                 +-------------------+                                                +-------------------+
```

### 2.2 State Semantics & Persistence Classification
- **`QUEUED` (Persisted):** Job created with deterministic `idempotency_hash`. Awaiting an available worker.
- **`VALIDATING` (Persisted):** Claimed by worker (`worker_id`, `lease_token`, `lease_epoch`). Dataset hash, config hash, and hardware preflight verified.
- **`RUNNING` (Persisted):** Training subprocess active. Heartbeat thread renewing lease every 5s. Numeric metrics streaming.
- **`CHECKPOINTING` (Internal Execution Phase):** Subprocess completed; `ArtifactPublisher` is validating SafeTensors headers, computing streaming SHA-256 CAS, and atomically moving to final storage. *Note on DB Persistence:* The job status remains `RUNNING` or transitions to `CHECKPOINTING` in DB metadata; upon atomic filesystem rename, the CAS checkpoint record is inserted into `llmops.training_checkpoints` with status `REGISTERED`.
- **`EVALUATING` (Persisted):** Checkpoint published and registered. Worker invokes `EvaluationRunner` to benchmark the candidate adapter against the validation dataset slice.
- **`COMPLETED` (Terminal State):** Training and candidate evaluation succeeded. Checkpoint is candidate-ready for Governance promotion.
- **`FAILED` (Terminal State):** Irrecoverable execution error, capability error, dataset mismatch, or evaluation failure.
- **`CANCELLED` (Terminal State):** Explicit cancellation acknowledged and subprocess terminated.
- **`LIMIT_EXCEEDED` (Terminal State):** Max runtime, max tokens, or tenant quota ceiling breached.

---

## 3. Responsibility & Authority Matrix

To guarantee clean maintainability, exactly **one** subsystem owns each critical action:

| Action / Lifecycle Event | Authoritative Subsystem | Secondary Collaborators | Invariant Enforced |
| :--- | :--- | :--- | :--- |
| **Dataset Ingestion & Validation** | `TrainingDatasetService` (8.2) | `DatasetHasher` | Cryptographic SHA-256 integrity, UTF-8 JSONL schema |
| **Dataset Approval** | `DatasetGovernanceService` (8.2) | PostgreSQL DB | Only `APPROVED` datasets eligible for job creation |
| **Job Submission & Idempotency** | `TrainingService` (8.3) | `TrainingJobRepository` | Unique `(tenant_id, idempotency_hash)` prevents duplicates |
| **Worker Job Claiming & Leasing** | `TrainingJobRepository` (8.3) | PostgreSQL Engine | `FOR UPDATE SKIP LOCKED` atomic lease acquisition |
| **Hardware Discovery & Preflight** | `TrainingCapabilityResolver` (8.5) | Host Runtime / OS | Hardware matrix discovery; zero silent precision fallbacks |
| **Training Subprocess Execution** | `TrainingWorkerExecutor` (8.5) | Subprocess Supervisor | Process isolation, SIGTERM escalation, env scrubbing |
| **Continuous Lease Heartbeat** | `TrainingWorkerExecutor` (8.5) | `TrainingJobRepository` | Background task; loss of lease triggers process suicide |
| **Numeric Telemetry Emitting** | `NumericTelemetryEmitter` (8.5) | Subprocess IPC Pipe | Zero prompt/data leakage; floating-point validation |
| **Checkpoint CAS & Publication** | `ArtifactPublisher` (8.4) | `SafeTensorsVerifier` | Streaming SHA-256, pure-Python SafeTensors check, atomic rename |
| **Checkpoint DB Registration** | `ArtifactRepository` (8.4) | PostgreSQL DB | Checkpoint status CAS: `PENDING` $\to$ `REGISTERED` |
| **Candidate Quality Evaluation** | `EvaluationRunner` (7.x / 8.5) | Test Dataset Provider | Objective quality benchmark; pass/fail gating |
| **Audit Event Emitting** | `TrainingJobRepository` (8.3) | `training_job_events` | Immutable append-only audit trail for every state change |
| **Orchestration & Workflow Coordination** | `TrainingOrchestrator` (8.6) | All Subsystems | Thin coordinator linking stages; owns zero domain math |
| **Model Promotion & Active Routing** | `LLMOpsGovernanceService` (7.x) | Model Gateway | Dual-approval required; TrainingOps strictly excluded |

---

## 4. Orchestrator Contract & Thin Coordinator Interface

### 4.1 Protocol Definition
```python
from typing import Protocol, runtime_checkable
from uuid import UUID
from aegisai.training.contracts import (
    TrainingJobPlan,
    TrainingJobSubmissionRequest,
    TrainingJobResponse,
    EvaluationOutcome,
)
from aegisai.training.enums import TrainingJobStatus

@runtime_checkable
class TrainingOrchestratorProtocol(Protocol):
    """Thin orchestration coordinator interface for TrainingOps."""

    async def submit_job(
        self,
        tenant_id: UUID,
        request: TrainingJobSubmissionRequest,
    ) -> TrainingJobResponse:
        """Validate request and enqueue training job idempotently."""
        ...

    async def run_worker_cycle(
        self,
        worker_id: str,
        claim_limit: int = 1,
    ) -> int:
        """Claim queued jobs and orchestrate execution through completion."""
        ...

    async def orchestrate_job_execution(
        self,
        job_id: str,
        worker_id: str,
    ) -> TrainingJobStatus:
        """Coordinate execution lifecycle from VALIDATING through EVALUATING/COMPLETED."""
        ...

    async def request_cancellation(
        self,
        tenant_id: UUID,
        job_id: str,
        reason: str,
    ) -> bool:
        """Request graceful cancellation across control plane and active workers."""
        ...

    async def run_zombie_reconciliation(
        self,
        stale_threshold_seconds: int = 30,
    ) -> int:
        """Identify expired leases and transition abandoned jobs to FAILED/RECONCILED."""
        ...
```

---

## 5. Exact 16-Step Orchestration Lifecycle & Transaction Boundaries

```
[ Step 1: Load Job & Claim Lease ]
   │  TX 1: SELECT FOR UPDATE SKIP LOCKED -> UPDATE status=VALIDATING, epoch=e+1, lease_token=tau
   ▼
[ Step 2: Validate Dataset Lineage ]
   │  No DB TX: Read dataset manifest, verify status==APPROVED, check local file SHA-256
   ▼
[ Step 3: Validate Configuration & Idempotency ]
   │  No DB TX: Compute config_hash, verify hyperparameter bounds
   ▼
[ Step 4: Hardware Discovery & Capability Preflight ]
   │  No DB TX: CapabilityResolver detects device, resolves backend (StandardLoRA, CUDA, XPU)
   ▼
[ Step 5: Transition to RUNNING ]
   │  TX 2: Fenced UPDATE status=RUNNING, emit EVENT_STATUS_CHANGE
   ▼
[ Step 6: Spawn Isolated Training Subprocess ]
   │  Subprocess Supervisor sets unbuffered stdout, scrubs environment variables
   ▼
[ Step 7: Launch Background Lease Heartbeat ]
   │  Periodic async task: Fenced UPDATE lease_renewed_at every 5.0s (No long TX)
   ▼
[ Step 8: Stream & Ingest Numeric Telemetry ]
   │  IPC Stream: Parse JSONL StepMetrics -> Forward to LLMOps Collector (Zero prompts)
   ▼
[ Step 9: Enforce Resource Ceilings ]
   │  Worker Supervisor checks step_count, max_runtime, process RSS memory limit
   ▼
[ Step 10: Subprocess Completion & Output Verification ]
   │  Subprocess exits 0. Staging directory contains adapter_model.safetensors & config
   ▼
[ Step 11: Atomic Checkpoint SafeTensors CAS Publication ]
   │  ArtifactPublisher validates SafeTensors header, hashes streaming SHA-256, renames atomically
   ▼
[ Step 12: Fenced Checkpoint DB Registration ]
   │  TX 3: INSERT llmops.training_checkpoints (status=REGISTERED, manifest_checksum, sha256)
   ▼
[ Step 13: Transition to EVALUATING ]
   │  TX 4: Fenced UPDATE status=EVALUATING, emit EVENT_STATUS_CHANGE
   ▼
[ Step 14: Execute Candidate Quality Evaluation ]
   │  No DB TX: Invoke EvaluationRunner.evaluate_candidate() against evaluation dataset slice
   ▼
[ Step 15: Record Evaluation Results & Finalize Job Status ]
   │  TX 5: Fenced UPDATE status=COMPLETED (if eval passed) or FAILED (if eval failed)
   ▼
[ Step 16: Stop Heartbeat & Release Local Resources ]
   │  Cancel heartbeat task, clean staging directory, return worker to idle pool
```

### Database Transaction Boundary Rules:
1. **Rule 1 (Zero Long Transactions):** Transactions exist only in Steps 1, 5, 12, 13, and 15.
2. **Rule 2 (No Work Inside Transactions):** Subprocess training (Step 6–10), SafeTensors hashing (Step 11), and evaluation runs (Step 14) **never** run within a PostgreSQL transaction.
3. **Rule 3 (Isolation Level):** Standard `READ COMMITTED` with explicit `FOR UPDATE SKIP LOCKED` for claims and atomic CAS `UPDATE ... WHERE lease_epoch = :e` for mutations.

---

## 6. Retries, Idempotency & Failure Taxonomy

### 6.1 Retry Taxonomy

| Failure Mode | Classification | Orchestrator Action | Duplicate Execution Defense |
| :--- | :--- | :--- | :--- |
| **Transient Database Disconnect** | `RETRYABLE_TRANSIENT` | Exponential backoff (max 3 retries, 100ms-2s) | Idempotent queries; lease fencing prevents stale execution |
| **Transient Telemetry Write Error** | `RETRYABLE_TRANSIENT` | Drop non-critical metric or buffer in memory | Non-fatal; does not kill training execution |
| **Temporary Local Disk I/O Glitch** | `RETRYABLE_TRANSIENT` | Retry directory creation/file write (3 attempts) | Staging dir is worker-exclusive |
| **Dataset SHA-256 Hash Mismatch** | `FATAL_NON_RETRYABLE` | Transition immediately to `FAILED` | Lineage compromised; retry strictly forbidden |
| **Hardware Capability Mismatch** | `FATAL_NON_RETRYABLE` | Transition immediately to `FAILED` | Unsupported hardware; no silent fallback |
| **Hyperparameter Bounds Error** | `FATAL_NON_RETRYABLE` | Reject at submission or `VALIDATING` | Invalid config; retry would produce same error |
| **Subprocess Out-Of-Memory (OOM)** | `FATAL_NON_RETRYABLE` | Transition immediately to `FAILED` (`OOM`) | Batch size too large for device memory |
| **Worker Lease Preemption / Revocation**| `FATAL_WORKER_LOCAL` | Worker immediately self-terminates | Higher epoch worker owns the job; worker exits cleanly |
| **Checkpoint SafeTensors Corruption** | `FATAL_NON_RETRYABLE` | Transition immediately to `FAILED` | Checkpoint rejected; invalid weights |
| **Candidate Evaluation Quality Failure**| `QUALITY_REJECTION` | Transition to `FAILED` (`EVAL_FAIL`) | Model failed quality gates; candidate cannot be promoted |

### 6.2 Idempotency & Replay Resistance
- **Submission Idempotency:** The client supplies an `idempotency_key`, or the orchestrator computes:
  $$\text{idempotency\_hash} = \text{SHA256}(\text{tenant\_id} \,\|\, \text{dataset\_version\_id} \,\|\, \text{config\_hash} \,\|\, \text{training\_method})$$
  A partial unique index on `(tenant_id, idempotency_hash) WHERE status NOT IN ('FAILED', 'CANCELLED')` guarantees that duplicate submissions return the existing active job without spawning redundant workloads.
- **Worker Claim Idempotency:** `SELECT ... FOR UPDATE SKIP LOCKED` guarantees exactly one worker claims a job.
- **Publication Idempotency:** Checkpoint artifacts are keyed by `(tenant_id, job_id, artifact_id)`. Re-publishing the identical directory re-verifies the streaming SHA-256 and updates metadata idempotently.

---

## 7. Universal Lease Fencing & Worker Recovery

### 7.1 The 4-Tuple Lease Invariant
Every state update and heartbeat execution in `TrainingJobRepository` executes the fencing clause:
```sql
UPDATE llmops.training_jobs
SET status = :new_status,
    lease_renewed_at = NOW(),
    updated_at = NOW()
WHERE job_id = :job_id
  AND worker_id = :worker_id
  AND lease_token = :lease_token
  AND lease_epoch = :lease_epoch;
```
If `rowcount == 0`, `TrainingLeaseLostError` is raised.

### 7.2 Zombie & Crash Recovery (Zombie Reaper)
If a worker node crashes, experiences a kernel panic, or suffers a network partition:
1. **Heartbeat Ceases:** The worker stops renewing `lease_renewed_at`.
2. **Reconciliation Task:** A periodic control plane reaper runs:
   ```sql
   SELECT job_id, worker_id, lease_epoch
   FROM llmops.training_jobs
   WHERE status IN ('VALIDATING', 'RUNNING', 'EVALUATING')
     AND lease_renewed_at < (NOW() - INTERVAL '30 seconds')
   FOR UPDATE SKIP LOCKED;
   ```
3. **Fenced Reclaim or Fail:** The reconciler increments `lease_epoch = lease_epoch + 1`, logs an `EVENT_RECONCILED` audit event, and transitions the job to `FAILED` (with reason `WORKER_TIMEOUT_ABANDONED`) or re-queues it if retries are configured.
4. **Resurrected Worker Fenced:** If the old worker wakes up, its next heartbeat or state transition hits `lease_epoch != current_epoch` $\to$ `rowcount = 0` $\to$ `TrainingLeaseLostError` $\to$ clean shutdown.

---

## 8. Checkpoint Policy & Storage Offload

1. **Format:** Checkpoints are stored strictly as **SafeTensors** (`adapter_model.safetensors` + `adapter_config.json` + `manifest.json`). No Python pickles (`.bin` / `.pt`) are permitted.
2. **Intermediate vs Final Checkpoints:**
   - *Intermediate Checkpoints:* Saved locally during multi-epoch runs. Verified via header validation; purged upon job completion to conserve storage.
   - *Final Checkpoint:* Published via Phase 8.4 `ArtifactPublisher` into `LocalFilesystemArtifactStore` under `root / tenant_slug / job_id / art_id`.
3. **Database Offload:** Zero tensor binary data is stored in PostgreSQL. The database stores strictly:
   - `manifest_checksum` (SHA-256 of canonical manifest JSON)
   - `file_manifest` (JSONB mapping filenames to individual SHA-256 hashes and byte sizes)
   - `safetensors_headers` (JSONB metadata describing tensor shapes and datatypes)
   - `total_size_bytes` and `file_count`

---

## 9. Evaluation Contract & Governance Boundary

### 9.1 Quality Gating
Training completion is **not** model success.
```
               Subprocess Training Finished (Weights OK)
                                  │
                                  ▼
                     Checkpoint Published to CAS
                                  │
                                  ▼
               Checkpoint Registered in DB (REGISTERED)
                                  │
                                  ▼
                     Invoke EvaluationRunner
                                  │
               ┌──────────────────┴──────────────────┐
               ▼                                     ▼
        Evaluation PASS                       Evaluation FAIL
               │                                     │
               ▼                                     ▼
       TrainingJob Status:                   TrainingJob Status:
           COMPLETED                               FAILED
     (Eligible for Gov Req)                 (Rejection Recorded)
```
- **`PASS`:** Candidate accuracy/loss improves baseline $\to$ Job marked `COMPLETED`.
- **`FAIL`:** Candidate degrades accuracy or breaches regression threshold $\to$ Job marked `FAILED` (`EVALUATION_THRESHOLD_BREACH`).
- **`INSUFFICIENT_DATA` / `ERROR`:** Evaluation failed to execute $\to$ Job marked `FAILED` (`EVALUATION_EXECUTION_ERROR`).

### 9.2 Strict Governance Boundary
- `TrainingOrchestrator` creates the `CandidateEvaluationLinkage` record.
- `TrainingOrchestrator` **cannot** call `activate_model()`, **cannot** modify Gateway routing tables, and **cannot** approve promotion requests.
- Only the `LLMOpsGovernanceService` with dual-approval human signatures can transition a candidate adapter to `ACTIVE`.

---

## 10. Cancellation & Concurrency Race Analysis

### 10.1 Cancellation State Handling
- **Cancel in `QUEUED`:** Atomic `UPDATE status=CANCELLED WHERE status='QUEUED'` $\to$ Job never claimed by worker.
- **Cancel in `VALIDATING` / `RUNNING`:** User requests cancellation $\to$ `cancellation_requested` flag set in DB $\to$ Worker heartbeat detects flag $\to$ Worker terminates subprocess with SIGTERM $\to$ Escalate to SIGKILL after 5s $\to$ Fenced update transitions job to `CANCELLED`.
- **Cancel in `CHECKPOINTING` / `EVALUATING`:** Cancellation flag halts evaluation step $\to$ Job marked `CANCELLED`.
- **Cancel after `COMPLETED` / `FAILED`:** Mutation rejected; terminal states are immutable.

### 10.2 Concurrency Matrix (10 to 50 Workers)
- **Contention Point:** Worker fleet claiming queued jobs.
- **Resolution:** PostgreSQL `SELECT ... FOR UPDATE SKIP LOCKED` guarantees $O(1)$ zero-contention job dispatch across 50 concurrent worker threads without deadlocks.

---

## 11. Resource Governance, Cost Accounting & Observability

### 11.1 Resource Controls
- `AgentLimitsEngine` governs API-level query rate limits and tenant quotas.
- `TrainingResourceGovernor` enforces fine-tuning specific constraints:
  - `max_runtime_seconds` (Default: 3600s; hard timeout kills subprocess)
  - `max_steps` (Default: 1000; validated during plan generation)
  - `max_memory_mb` (Host/Device memory ceiling monitored via supervisor)

### 11.2 Honest Cost Accounting
Emitted audit records report exact measured physical execution metrics:
- `gpu_execution_seconds` (Float; measured duration of active GPU execution)
- `cpu_execution_seconds` (Float; host CPU time)
- `tokens_processed` (Integer; total input/output tokens trained)
- `estimated_cost_usd` (Float or `None`; if pricing catalog is unavailable, left `None` / `UNKNOWN`. **Never manufactured as $0.00**).

### 11.3 Observability Signals & Metrics
- `training_jobs_queued_total` (Gauge)
- `training_jobs_active_total` (Gauge by backend: StandardLoRA, CUDA, XPU)
- `training_job_duration_seconds` (Histogram by model & dataset size)
- `training_lease_losses_total` (Counter; alert if > 0 in steady state)
- `training_eval_failure_rate` (Counter / Ratio)
- `training_orphan_reconciled_total` (Counter)

---

## 12. Multi-Tenant Cryptographic Isolation & Security

1. **Tenant Namespace Separation:** Every database row, API route, audit event, and filesystem path incorporates `tenant_id`.
2. **Filesystem Path Safety:** Artifact storage uses strict allowlisted paths (`root / tenant_slug / job_id / art_id`). Absolute paths, UNC paths (`\\server\share`), null bytes (`\x00`), and path traversal sequences (`../`) are rejected with `ArtifactPublicationError`.
3. **Subprocess Isolation:** Subprocesses run in clean temporary staging directories. Environment variables are scrubbed; no credentials or API tokens are passed in environment or command-line arguments.

---

## 13. Deployment Topology & Scale Ladder

```
+───────────────────────────+         +───────────────────────────+
|      API Control Plane    |         |       GPU Worker Nodes    |
|   (FastAPI, Orchestrator, |         |  (WorkerExecutor, PyTorch,|
|     No GPU Requirement)   |         |   CUDA / Arc / Subprocess)|
+─────────────┬─────────────+         +─────────────┬─────────────+
              │                                     │
              │         +─────────────────+         │
              ├────────>|  PostgreSQL 16  |<────────┤
              │         |  (SKIP LOCKED)  |         │
              │         +─────────────────+         │
              │                                     │
              │         +─────────────────+         │
              └────────>| Shared Artifact |<────────┘
                        |  Storage (CAS)  |
                        +─────────────────+
```

### Scale Ladder:
- **Stage 1 (Single Node / Local Dev):** Single worker, StandardLoRA CPU backend, local filesystem artifact store.
- **Stage 2 (Multi-Worker Small Cluster):** 5–25 workers, PostgreSQL `SKIP LOCKED` dispatch, network NFS/SMB artifact store.
- **Stage 3 (Heterogeneous GPU Worker Pools):** Dedicated NVIDIA CUDA nodes and Intel Arc nodes registered via CapabilityResolver.
- **Stage 4 (Cloud Object Storage):** S3/GCS backed `ArtifactStore` protocol implementation.
- **Stage 5 (Dedicated Distributed Orchestration):** Introduced only when job concurrency exceeds 10,000 active concurrent runs.

---

## 14. Deliverable Verification & Next Step Gate

| Document | Path | Status |
| :--- | :--- | :--- |
| **High-Level Design (HLD)** | `docs/finetuning_phase_8_6_hld.md` | **COMPLETE** |
| **Architecture Review & Challenge** | `docs/finetuning_phase_8_6_hld_review.md` | **COMPLETE** |

**Final Assessment:** **`READY FOR 8.6S (Low-Level Design)`**
