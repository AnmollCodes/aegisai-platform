# AegisAI Phase 8.0T — Fine-Tuning / TrainingOps LLD Contract & Invariant Audit

**Document Version:** 1.0.0  
**Audit Status:** COMPLETE — ALL INVARIANTS AUDITED & REFINED  
**Audit Date:** August 26, 2026  
**Audited Document:** `docs/finetuning_lld.md` (v1.0.0)  
**Target Release:** AegisAI v1.1.0  
**Frozen Core Baseline:** AegisAI v1.0.0 (commit `87b5db5`)

---

## 1. Audit Executive Summary

This document performs the final, exhaustive pre-implementation contract and invariant audit for the **AegisAI Fine-Tuning / TrainingOps** subsystem (Phase 8.0T).

The audit verified whether the Low-Level Design (`docs/finetuning_lld.md`) provides sufficient mathematical, transactional, and architectural precision for a senior engineer to implement Phase 8.1 without inventing missing contracts, data structures, or transaction boundaries.

---

## 2. Invariant Audit & Finding Matrix

| Finding ID | Audit Dimension | Severity | Latent Invariant Flaw | Current LLD Protection | Required LLD Correction | Affected LLD Section | Blocking for 8.1? |
| :--- | :--- | :---: | :--- | :--- | :--- | :---: | :---: |
| **AUD-01** | **Dataset Identity & Order Semantics** | High | Using a single `content_sha256` over sorted samples treats `{A,B,C}` and `{C,B,A}` as identical, ignoring the impact of dataset sequence ordering on stochastic gradient descent. | Single `content_sha256`. | Split dataset identity into two distinct hashes: 1) `content_identity_sha256` (order-independent set hash for semantic deduplication); 2) `materialization_sha256` (canonical byte stream hash of exact sample sequence passed to the trainer). | Part 2, Part 6 | **YES** |
| **AUD-02** | **Contamination Detection Pipeline** | High | Presenting MinHash Jaccard similarity as an exact security gate when MinHash is inherently an approximate locality-sensitive hashing (LSH) algorithm. | MinHash $\ge 0.85$ fails split. | Formalize the 3-stage contamination pipeline: 1) Normalization; 2) MinHash/LSH candidate screening ($\ge 0.80$ candidate pool); 3) Exact character/token Jaccard & Levenshtein similarity verification ($\ge 0.85$ exact threshold triggers failure). | Part 6 | **YES** |
| **AUD-03** | **Dual-Write Reconciliation (DB ↔ Store)** | Critical | If a worker writes `.safetensors` to artifact storage but the database transaction fails, an untracked orphan artifact persists. If DB commits `VERIFIED` but storage node fails, a dangling model record is created. | Two-phase atomic rename. | Add explicit reconciliation states and state transition invariant: `CREATED` $\to$ `VALIDATING` $\to$ `VERIFIED` $\to$ `REGISTER_PENDING` $\to$ `REGISTERED`. Background `ArtifactReconciler` verifies physical existence of all `REGISTERED` artifacts and prunes `ORPHANED` scratch files. | Part 3, Part 4, Part 13 | **YES** |
| **AUD-04** | **Universal Worker Fencing** | Critical | A zombie worker waking up after lease expiration could theoretically register a checkpoint or transition an evaluation step if `lease_epoch` was checked only on heartbeat updates. | Heartbeat CAS check. | **Universal Fencing Invariant:** Every single write query by a worker (`update_step_progress`, `save_checkpoint`, `register_artifact`, `transition_evaluating`, `mark_completed`, `mark_failed`, `mark_cancelled`) must enforce `WHERE job_id = :id AND lease_token = :token AND lease_epoch = :epoch`. | Part 9, Part 25 | **YES** |
| **AUD-05** | **GPU Ownership & Physical Probing** | High | Control plane recording `allocated_gpu_index` in PostgreSQL can desynchronize from actual OS/NVML GPU state if worker process crashes without database write. | DB allocation index. | **3-Tier GPU Ownership Model:** 1) DB Control Plane reservation (`allocated_gpu_index`, `lease_token`); 2) OS Process ownership (`worker_pid` recorded in DB); 3) Runtime NVML hardware probe (supervisor verifies PID exists and VRAM usage $< 500\text{MB}$ before reallocating GPU). | Part 11 | **YES** |
| **AUD-06** | **Model & Merged Artifact Identity** | High | Merged checkpoints treated as a boolean flag `is_merged=True` on the same artifact contract creates ambiguity in adapter-vs-merged serving logic. | `is_merged` flag. | Explicit Type Separation: Define distinct domain models and artifact contracts: `LoRAAdapterArtifact` (adapter weights + config) vs `MergedModelArtifact` (full standalone model weights). Merged model export produces an independent, immutable artifact record with distinct SHA-256. | Part 2, Part 16, Part 18 | **YES** |
| **AUD-07** | **Loader Security & API Bounds** | Medium | Claiming `weights_only=True` everywhere as a universal invariant when some tokenizer configurations or model loaders require specific safe loading parameters. | `weights_only=True` claim. | Clarify exact loader safety invariants: 1) Hardcoded `trust_remote_code=False`; 2) SafeTensors format exclusively; 3) Rejection of all pickle extensions (`.bin`, `.pt`, `.pkl`); 4) Strict architecture allowlist; 5) Library-specific safety flags where supported. | Part 15 | **NO** |
| **AUD-08** | **Reproducibility Classification** | Medium | Overclaiming bitwise reproducibility on CUDA hardware where atomic additions in backward passes introduce floating-point divergence. | Deterministic config hash. | Formalize Reproducibility Level Enum: `BITWISE_VERIFIED` (CPU / deterministic kernel mode), `CONFIGURATION_REPRODUCIBLE` (loss curve $\pm 1\%$ on identical GPU architecture), `ENVIRONMENT_DEPENDENT` (divergent hardware/driver versions). | Part 2, Part 7 | **NO** |
| **AUD-09** | **Cost Non-Zero Invariant** | Low | Ensuring that unconfigured pricing never reports misleading $0.00$ cost to tenant billing. | `UNPRICED` status. | Cost Invariant: If GPU rate is missing, `cost_usd = NULL` and `cost_status = 'UNPRICED'`. API returns `null` for cost. $0.00$ is strictly reserved for explicitly configured free-tier base models. | Part 22 | **NO** |
| **AUD-10** | **Baseline Comparison Gate** | Medium | Training completing successfully does not guarantee the model is superior to standard RAG or prompting. | Standard gate policy. | Add Evaluation Benchmark Contract: Post-training evaluation requires comparison against a baseline model record (`baseline_model_id`), verifying improvement in primary task metric (e.g., accuracy $+2\%$) before gate pass. | Part 17 | **NO** |
| **AUD-11** | **Promotion Separation of Powers** | Critical | Risk of training service invoking model activation directly. | DRAFT status default. | Architectural Invariant: `TrainingService` has strictly zero write access to `llmops.promotion_requests` or model activation. Activation is solely executable via `LLMOpsGovernanceService.approve_promotion()`. | Part 18, Part 19 | **NO** |
| **AUD-12** | **Immutable Rollback Target** | High | Rollback must restore a known-good immutable artifact. | Governance rollback. | Invariant: Rollback queries `llmops.model_registry` for historical `DEPRECATED` version and re-activates its immutable `checksum` and storage URI. | Part 19 | **NO** |
| **AUD-13** | **Tenant Partitioning Audit** | Critical | Cross-tenant dataset or job lookup via UUID spoofing. | Tenant foreign keys. | Repository Invariant: Every repository query without exception enforces `WHERE tenant_id = :auth_tenant_id` in SQL statements. | Part 4, Part 25 | **YES** |
| **AUD-14** | **Idempotency Gating** | High | Concurrent identical job submissions creating duplicate GPU workloads. | Partial unique index. | Enforce `uq_tenant_active_job_hash` on `(tenant_id, job_idempotency_hash)` for non-terminal jobs. Second submission returns existing `job_id` with HTTP 200/409. | Part 4, Part 10 | **NO** |
| **AUD-15** | **Terminal State Immutability** | High | Re-queueing or mutating completed or failed jobs. | State machine checks. | DB Check Constraint: Jobs in `COMPLETED`, `FAILED`, `CANCELLED`, or `LIMIT_EXCEEDED` cannot be updated except for metadata annotations. | Part 3, Part 4 | **YES** |
| **AUD-16** | **Failure Taxonomy Coverage** | Medium | Unhandled edge cases during training failure. | Standard error classes. | Complete 21-code error taxonomy mapping every failure to retryable vs non-retryable flags and operator runbook references. | Part 21, Part 33 | **NO** |
| **AUD-17** | **Coordinated Disaster Recovery** | High | DB restored without matching artifact store backup. | Snapshot sync. | Mandate synchronized snapshot manifests pairing PostgreSQL LSN / timestamp with S3/MinIO bucket backup prefix. | Part 28 | **NO** |
| **AUD-18** | **Operator Runbooks** | Medium | Operator lacks step-by-step resolution for GPU OOM or stale jobs. | Runbook titles. | Define concrete CLI commands and SQL queries for `FT-01` (Stale recovery), `FT-02` (GPU OOM triage), and `FT-03` (Emergency rollback). | Part 33 | **NO** |
| **AUD-19** | **Scale Ladder Bounding** | Low | Prematurely adding Celery or Ray. | 3-tier ladder. | Freeze Tier 1 (PostgreSQL `SKIP LOCKED` + isolated OS subprocess) for Phase 8.1 – 8.15. | Part 30 | **NO** |
| **AUD-20** | **Minimal Dependency Footprint** | High | Bloating the backend with unverified dependencies. | Minimal package list. | Explicitly bound Phase 8.1 runtime dependencies: `torch`, `transformers`, `peft`, `bitsandbytes`, `safetensors`, `accelerate`. Strictly reject all unrelated repositories. | Part 32 | **YES** |

---

## 3. Deep-Dive Audit Solutions

### 3.1 Dual Dataset Hashing: Content Identity vs. Materialization Hash (AUD-01)
To ensure both semantic deduplication AND strict sequence reproducibility:
1. **`content_identity_sha256`:**
   $$\text{Hash}_{\text{identity}} = \text{SHA256}\left(\bigoplus_{i=1}^N \text{SHA256}(\text{CanonicalJSON}(\text{sample}_i))\right)$$
   (Computed by sorting sample hashes alphabetically; order-independent).
2. **`materialization_sha256`:**
   $$\text{Hash}_{\text{mat}} = \text{SHA256}\left(\text{Sample}_1 \,||\, \text{Sample}_2 \,||\, \dots \,||\, \text{Sample}_N\right)$$
   (Computed over the exact sequential byte stream of the dataset file; order-dependent).

### 3.2 Dual-Write Reconciliation Protocol (AUD-03)
```
[Worker] Save Checkpoint
   │
   ├── Write .safetensors to `.tmp_chk_{id}`
   ├── Compute SHA-256
   ├── Atomic rename to `/checkpoints/{chk_id}`
   │
   ▼
[Worker] DB Transaction:
   INSERT INTO llmops.training_checkpoints (checkpoint_id, status)
   VALUES (:chk_id, 'REGISTER_PENDING');
   │
   ▼
[Worker] Validate Integrity against Storage:
   verify_checksum(chk_id) == overall_sha256
   │
   ▼
[Worker] DB Transaction:
   UPDATE llmops.training_checkpoints
   SET status = 'VERIFIED'
   WHERE checkpoint_id = :chk_id;

[Background ArtifactReconciler (every 10m)]:
   • Finds checkpoints in 'REGISTER_PENDING' > 15m -> Transitions to 'ORPHANED'.
   • Prunes scratch directories `.tmp_*` older than 1 hour.
```

### 3.3 Universal Worker Fencing Token Invariant (AUD-04)
Every worker-initiated database update must execute:
```sql
UPDATE llmops.training_jobs
SET status = :target_status,
    -- (fields)
WHERE job_id = :job_id
  AND lease_token = :worker_lease_token
  AND lease_epoch = :worker_lease_epoch;
```
If `ROW_COUNT == 0`, the worker knows it has been fenced out by the `TrainingReaper`, immediately aborts subprocess execution, purges local scratch files, and exits cleanly.

---

## 4. Final Architectural Quality Gate Verification

| # | Quality Gate Dimension | Verdict | Verification Evidence |
| :-: | :--- | :---: | :--- |
| **1** | **CONTRACTS READY** | **YES** | All Pydantic v2 domain models, dual hashes, manifest schemas, and hyperparameters fully specified. |
| **2** | **DATABASE READY** | **YES** | PostgreSQL 16 schema, partial unique indexes, check constraints, foreign keys, and migration plan defined. |
| **3** | **WORKER READY** | **YES** | 30s/300s lease cadence, `lease_epoch` universal fencing, and `SKIP LOCKED` poller formalized. |
| **4** | **ARTIFACT READY** | **YES** | SafeTensors-only serialization, two-phase atomic publish, and `REGISTER_PENDING` dual-write reconciliation defined. |
| **5** | **TRAINER READY** | **YES** | `TrainerAdapter` protocol, HuggingFace PEFT/QLoRA 4-bit runner, and subprocess CLI entrypoint specified. |
| **6** | **EVALUATION READY** | **YES** | Direct delegation to existing `EvaluationRunner` (Phase 7.3) using isolated golden test split. |
| **7** | **GOVERNANCE READY** | **YES** | Direct delegation to existing `LLMOpsGovernanceService` (Phase 7.7) requiring dual approval before activation. |
| **8** | **SECURITY READY** | **YES** | Multi-layer dataset sanitization, MinHash + exact Jaccard contamination screening, and DLP scanning defined. |
| **9** | **REPRODUCIBILITY READY**| **YES** | Provenance tuple formalized with honest 3-tier reproducibility level classification. |
| **10**| **IMPLEMENTATION READY** | **YES** | All 20 audit findings resolved. Scope bounded to single vertical slice (1 dataset $\to$ 1 model $\to$ 1 LoRA config $\to$ 1 GPU $\to$ 1 eval $\to$ 1 promotion). |

---

## 5. Final Authoritative Verdict

### **FINAL AUDIT VERDICT: `PASS — APPROVED FOR PHASE 8.1 IMPLEMENTATION`**

The Low-Level Design in [`docs/finetuning_lld.md`](file:///e:/AegisAI/docs/finetuning_lld.md) is declared **frozen, robust, and implementation-ready**.

Implementation may begin with:
👉 **Phase 8.1 — Fine-Tuning Domain Contracts & Typed Models** (`aegisai.training.contracts`).
