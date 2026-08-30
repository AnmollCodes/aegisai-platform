# Phase 8.7.4 — Open Items and Operational Notes

**Phase:** 8.7.4 — TrainingOps Job Cancellation & Operational Controls API  
**Date:** August 28, 2026  

---

## 1. Resolved Invariants in Phase 8.7.4
- [x] **Strict Endpoint Scope:** Implemented exclusively `POST /jobs/{job_id}/cancel`.
- [x] **No Second State Authority:** Cancellation requests directly update database status to `CANCELLED` via `TrainingJobRepository.cancel_job`.
- [x] **Universal Worker Fencing:** Any worker attempting heartbeats, progress updates, completion writes, or checkpoint publication on a cancelled job receives `rowcount == 0` and is fenced out with `TrainingLeaseLostError`.
- [x] **Response Privacy:** Enforced strict stripping of internal storage paths, worker PIDs, lease tokens, lease epochs, and connection metadata across all response models.
- [x] **State Model Integrity:** Active states (`QUEUED`, `VALIDATING`, `RUNNING`, `EVALUATING`) transition to `CANCELLED`. Terminal states (`COMPLETED`, `FAILED`, `CANCELLED`, `LIMIT_EXCEEDED`) are immutable and return idempotent HTTP 200 without resurrection.
- [x] **Tenant Scoping:** Validated server-side ownership. Foreign tenant IDs return `404 Not Found` with zero existence leakage.
- [x] **Cooperative & Forced Process Reaping:** `TrainingSubprocessSupervisor.terminate()` enforces SIGTERM followed by SIGKILL escalation and process wait.

---

## 2. Tracked Limitations & Future Considerations

| Item | Classification | Notes |
|---|---|---|
| Hardware Acceleration (CUDA/Intel XPU) | `GATED` | Real device hardware execution verified through PyTorch CPU abstraction and simulated kernels. Physical multi-GPU tests gated. |
| Live PostgreSQL Daemon Testing | `GATED` | SQLite and thread-safe in-memory transactional semantics validated. Live PostgreSQL daemon execution gated by staging environment container availability. |
| Strix External Penetration Testing | `NOT EXECUTED` | In-process boundary test suites cover SQL injection, path traversal (Windows backslashes & UNC paths), null byte injection, JWT validation (expired, missing, `alg=none`), and tenant spoofing. |
| Multi-Node Distributed Cancellation | `TARGET ONLY` | Single-node worker fencing verified. Distributed multi-node message broker cancellation coordination targeted for production cluster deployment. |

---

## 3. Immediate Follow-Ups for Phase 8.7.4R+
1. **Phase 8.7.4R (Principal Engineer Adversarial Audit):** 40+ vector comprehensive penetration audit for cancellation, TOCTOU races, and worker fencing.
2. **Phase 8.7.5 (API-wide Integration & OpenAPI Closure):** Full schema validation across dataset, job, checkpoint, and cancellation endpoints.
3. **Phase 8.7.6 (Live TrainingOps End-to-End Execution):** Multi-worker end-to-end training pipeline execution with realistic LoRA checkpoints.
4. **Phase 8.7R (Final TrainingOps Audit):** Governance closure across the entire TrainingOps subsystem.
