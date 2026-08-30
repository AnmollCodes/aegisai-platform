# Phase 8.3 — TrainingOps Persistence Open Items & Audit Scope (Phase 8.3R)

**Author**: Senior Principal Database & TrainingOps Platform Engineer  
**Date**: 2026-08-26  
**Status**: ACTIVE — HANDOFF TO 8.3R AUDIT

---

## 1. Scope Boundaries for Phase 8.3R Audit

The Phase 8.3R audit MUST verify the persistence and control plane against the following critical threat models and boundary constraints:

| Invariant / Risk Area | Verification Target | Phase 8.3 Implementation Reference |
| :--- | :--- | :--- |
| **Worker Fencing** | Stale worker write rejection (Epoch $N$ vs $N+1$) | `WHERE job_id = :id AND worker_id = :worker_id AND lease_token = :token AND lease_epoch = :epoch` in `TrainingJobRepository.fenced_update_job` |
| **Active Idempotency** | Simultaneous duplicate job submission | Partial unique index `uq_tenant_active_job_hash` on `(tenant_id, job_idempotency_hash)` |
| **Dataset Immutability** | Alteration of approved dataset versions | `TrainingDatasetRepository.approve_version` and `reject_version` raising `DatasetImmutableError` |
| **Crash Recovery** | Abandoned worker lease expiration | `TrainingJobRepository.reconcile_stale_job` with atomic heartbeat timestamp check |
| **Tenant Boundary** | Cross-tenant data exfiltration / manipulation | Explicit `tenant_id` WHERE clauses on all repository queries |

---

## 2. Deferred Capabilities (Scheduled for Later Phases)

The following items are intentionally out of scope for Phase 8.3 and Phase 8.3R:

1. **Artifact Storage & SafeTensors Validation** $\to$ **Phase 8.4**
   - S3/MinIO dual-write publication
   - SafeTensors header and tensor structure verification
   - Model Registry artifact registration
2. **GPU Worker & LoRA/QLoRA Fine-Tuning Execution** $\to$ **Phase 8.5**
   - Subprocess lifecycle management (`spawn_training_worker`)
   - PyTorch / Unsloth / PEFT / bitsandbytes execution
   - NVML VRAM telemetry and CUDA OOM recovery
3. **Model Evaluation & Promotion Gates** $\to$ **Phase 8.6**
   - Automated benchmark evaluation against baseline models
   - LLMOps Model Registry promotion and rollback
