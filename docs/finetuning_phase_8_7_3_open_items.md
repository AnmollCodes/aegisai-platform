# Phase 8.7.3 / 8.7.3R — Open Items and Operational Notes

**Phase:** 8.7.3 / 8.7.3R — TrainingOps Artifact & Checkpoint REST API Security & Integrity Audit  
**Date:** August 28, 2026  

---

## 1. Resolved Invariants in Phase 8.7.3 & 8.7.3R
- [x] **Strict Endpoint Scope:** Implemented exclusively `GET /jobs/{job_id}/checkpoints`, `GET /checkpoints/{checkpoint_id}`, and `POST /checkpoints/{checkpoint_id}/verify`.
- [x] **No Domain Logic in Routers:** Routers translate HTTP parameters and delegate completely to `TrainingService`, `ArtifactRepository`, and `ArtifactStore`.
- [x] **Response Privacy:** Enforced strict stripping of internal storage paths, worker PIDs, lease tokens, and connection metadata across all response models.
- [x] **State Model Integrity:** Retained `training_checkpoints.status` as authoritative lifecycle state. Cryptographic verification failures raise `409 Conflict` without mutating historical DB records.
- [x] **Tenant Scoping:** Validated server-side ownership. Foreign tenant IDs return `404 Not Found` across all 3 endpoints.
- [x] **41-Vector Adversarial Penetration Audit:** Validated in `tests/training/api/test_checkpoint_api_adversarial_8_7_3r.py` (41/41 passing).
- [x] **Section 18 Large Artifact Streaming:** Benchmarked 10 MB and 50 MB synthetic SafeTensors verification (>300 MB/s streaming throughput with flat memory overhead).
- [x] **Physical Checkpoint Directory Lockdown:** Enforced rogue file rejection and blocked serialization extension (`.bin`, `.pkl`, `.pt`) rejection in `verify_artifact`.

---

## 2. Tracked Limitations & Future Considerations

| Item | Classification | Notes |
|---|---|---|
| Hardware Acceleration (CUDA/Intel XPU) | `GATED` | Real device hardware execution verified through PyTorch CPU abstraction and simulated kernels. Physical multi-GPU tests gated. |
| 500 MB+ Multi-GB Capacity Scaling | `TARGET ONLY` | 10 MB and 50 MB streaming CAS verification validated. Multi-gigabyte full model scaling targeted for Phase 8.7.6 live TrainingOps E2E validation. |
| Strix External Penetration Testing | `NOT EXECUTED` | In-process boundary test suites cover SQL injection, path traversal (Windows backslashes & UNC paths), null byte injection, JWT validation (expired, missing, `alg=none`), and tenant spoofing. |
| Live PostgreSQL Daemon Testing | `GATED` | SQLite and in-memory transactional semantics validated. Live PostgreSQL execution gated by staging environment container availability. |

---

## 3. Immediate Follow-Ups for Phase 8.7.4+
1. **Phase 8.7.4 (Training Job Cancellation & Operational Controls API):** Graceful worker cancellation signals, cancellation states (`CANCELLED`, `CANCELLING`), lease termination.
2. **Phase 8.7.5 (API-wide Integration & OpenAPI Closure):** Full schema validation across dataset, job, and checkpoint endpoints.
3. **Phase 8.7.6 (Live TrainingOps End-to-End Execution):** End-to-end multi-worker execution pipeline.
4. **Phase 8.7R (Final Principal Engineer API Audit):** Comprehensive governance audit of complete API suite.
