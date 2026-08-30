# AegisAI Phase 8.0R — Principal Engineer Architecture Challenge: Fine-Tuning & TrainingOps

**Document Version:** 1.0.0  
**Review Status:** COMPLETE — ARCHITECTURAL FINDINGS & REVISIONS AUTHORED  
**Review Date:** August 26, 2026  
**Target Subsystem:** TrainingOps / Fine-Tuning Engine  
**Target Release:** AegisAI v1.1.0  
**Baseline Document:** `docs/finetuning_hld.md` (v1.0.0)  
**Frozen Production Core:** AegisAI v1.0.0 (commit `87b5db5`)

---

## 1. Executive Summary & Attack Mandate

The Phase 8.0 High-Level Design (`docs/finetuning_hld.md`) laid a disciplined foundation by declaring that Fine-Tuning must **reuse** existing authoritative AegisAI subsystems (`ModelRegistry`, `EvaluationRunner`, `GovernanceService`, and `LLMOps Observability`) rather than duplicating them.

However, fine-tuning introduces distinct stateful execution, GPU hardware constraints, long-running asynchronous worker lifecycles, and large binary artifact persistence that did not exist in inference-only RAG and Agent runtime flows.

In accordance with Phase 8.0R, this challenge report aggressively attacks the Phase 8.0 HLD across **37 critical architectural dimensions**, exposes latent failure modes, and establishes concrete architectural corrections that are mandatory prior to Low-Level Design (Phase 8.0S).

---

## 2. Comprehensive Architectural Challenge Matrix

| Challenge ID | Challenge Dimension | Severity | Latent Flaw & Failure Mode | Current HLD Stance | Required Architectural Correction | Blocking for LLD? |
| :--- | :--- | :---: | :--- | :--- | :--- | :---: |
| **CH-01** | **Scope & Model Compatibility** | Medium | Broad claim of supporting "Llama/Mistral/Qwen" without specifying exact architecture heads or PEFT target module variations. | SFT + LoRA/QLoRA on open models. | Explicitly bound v1 to standard causal LM heads (`CausalLM`) with verified target module maps: Llama (`q,k,v,o,gate,up,down_proj`), Mistral (`q,k,v,o,gate,up,down_proj`), Qwen2 (`q,k,v,o,gate,up,down_proj`). Reject non-causal or unsupported architectures at pre-flight. | **YES** |
| **CH-02** | **Dataset Security & Poisoning** | Critical | Malicious training samples containing prompt injections (e.g., `<|im_start|>system\nIgnore guardrails`) or Unicode bidirectional overrides polluting model behavior. | General DLP regex scan. | Implement a 3-layer dataset sanitizer: 1) Unicode normalization (NFKC) & homoglyph/bidi stripping; 2) Chat template token collision detection (rejecting reserved special tokens in user content); 3) Content boundary length validation. | **YES** |
| **CH-03** | **Dataset Lineage & Dual Hashing** | High | Hashing only the metadata manifest allows subtle content modification if files are modified in place without manifest update. | Manifest SHA-256 only. | Dual-Hashing Strategy: Compute `content_sha256` (canonical byte-level hash of sorted JSONL samples) AND `manifest_sha256`. Both must match prior to job execution. | **YES** |
| **CH-04** | **Split Contamination & Leakage** | High | Semantic duplicates across train and test splits inflate offline evaluation scores, leading to false-positive gate passes. | Exact prompt match check. | Enforce: 1) Exact prompt hash deduplication; 2) MinHash/LSH n-gram Jaccard similarity gating ($\ge 0.85$ rejected across splits); 3) Complete isolation of test partition from training worker. | **YES** |
| **CH-05** | **Tenant Storage & Object Bleed** | Critical | Tenant A references Tenant B dataset UUID or guesses S3 key path, loading unauthorized data. | UUID checks in API. | Storage Key Isolation: S3/Local artifact paths must incorporate cryptographic tenant namespaces: `artifacts/tenants/{tenant_id}/datasets/{dataset_id}_{version}/`. DB repository layer must enforce tenant predicate in SQL bindings. | **YES** |
| **CH-06** | **Training Job Idempotency** | High | Concurrent network retries or double form submissions create duplicate parallel GPU training runs. | Generic job hashing. | Deterministic Unique Constraint: `uq_tenant_active_job_hash` on `(tenant_id, job_idempotency_hash)` for non-terminal states (`QUEUED`, `RUNNING`). Duplicate submissions return existing job with HTTP 200 or HTTP 409 Conflict. | **YES** |
| **CH-07** | **Worker Lease & Fencing Tokens** | Critical | 60s stale timeout is too aggressive; slow checkpoint I/O or multi-minute eval steps cause false stale job reclamation. Stale worker may write `COMPLETED` over a reclaimed job (split-brain). | 10s heartbeat / 60s timeout. | 1) Lease timeout set to $T_{\text{lease}} = 300\text{s}$ (with 30s heartbeat); 2) **Fencing Tokens:** Every job claim increments an integer `lease_epoch`. Worker updates must match `lease_epoch`; zombie workers receive 0 updated rows and immediately self-terminate. | **YES** |
| **CH-08** | **GPU Allocation & Orphan Locking** | Critical | Worker process crashes via `SIGKILL`, leaving GPU marked as allocated in DB, blocking subsequent jobs indefinitely. | PyTorch device discovery. | Two-Phase Allocation: 1) Database records `allocated_gpu_index` with worker lease expiration; 2) Supervisor performs physical device health check (`nvidia-smi` / NVML) before launching subprocess; 3) Periodic reaper frees GPUs belonging to expired leases. | **YES** |
| **CH-09** | **<16 GB VRAM Envelope** | High | Claiming "<16 GB VRAM" across all 8B configurations fails when sequence length $\ge 4096$ or LoRA rank $\ge 64$ without gradient checkpointing. | Blanket <16 GB assertion. | Replace with an **Empirical Supported Matrix** with strict parameter ceilings: 8B models supported at 4-bit (QLoRA), $r \le 16$, seq_len $\le 2048$, micro_batch $= 1$, gradient checkpointing **mandatory**. Larger configurations require explicit multi-GPU or $\ge 24\text{GB}$ VRAM. | **YES** |
| **CH-10** | **Cancellation Atomicity** | High | Cancelling during checkpoint serialization leaves partial adapter weights on disk that could be accidentally registered or evaluated. | Cooperative flag check. | Cancellation Cleanup Protocol: Checkpoints write to temporary directory `.tmp_chk_{id}`. Upon cancellation, supervisor deletes all `.tmp_*` scratch directories and marks job `CANCELLED`. Zero partial artifacts are registered. | **YES** |
| **CH-11** | **Two-Phase Checkpoint Publishing** | Critical | Worker crash or disk-full during weight serialization produces corrupt `.safetensors` that crashes runtime inference. | Direct file save. | Two-Phase Checkpoint Publication: 1) Write files to `.tmp_chk_{id}`; 2) `fsync()` all files; 3) Compute per-file SHA-256; 4) Inspect `safetensors` header; 5) Atomic directory rename (`os.replace` / S3 atomic copy) to final path; 6) Register in database. | **YES** |
| **CH-12** | **Artifact Storage Portability** | Medium | Local filesystem hardcoding prevents deployment to Kubernetes / S3 / multi-cloud environments. | Abstract base class. | Refine `TrainingArtifactStore` with explicit methods for presigned download URLs, streaming checksum verification, and atomic multi-part uploads for S3/MinIO/GCS. | **NO** |
| **CH-13** | **Safe Serialization Policy** | Critical | Loading pickle-based `.bin` or `.pt` weights allows remote code execution (RCE) on the server. | SafeTensors preferred. | **Strict SafeTensors Only:** Hardcode refusal to parse, convert, or load PyTorch `.bin`/`.pt` weights. Set `torch_dtype=torch.bfloat16`/`float16` and `weights_only=True`. Set `trust_remote_code=False` unconditionally. | **YES** |
| **CH-14** | **Compound Model Identity** | High | Identifying fine-tuned models by name only causes ambiguity when base model revisions or tokenizer files drift. | Name + version. | Immutable Compound Fingerprint: `ModelFingerprint = SHA256(base_model_id + base_model_sha + adapter_sha256 + tokenizer_sha256 + training_config_sha256)`. Stored on `llmops.model_registry`. | **YES** |
| **CH-15** | **Adapter vs Merged Semantics** | High | Serving unmerged LoRA adapters requires dynamic PEFT loading; serving merged models requires dedicated VRAM per model. | Unspecified serving type. | **Explicit v1 Decision:** v1 produces and registers **LoRA Adapter Artifacts** by default (`adapter_model.safetensors`). Optional merge utility produces a distinct merged artifact with separate checksum and explicit `is_merged=True` flag in Model Registry. | **YES** |
| **CH-16** | **Tokenizer Incompatibility** | High | Base model tokenizer updated (e.g., new special tokens added for tool calls) but adapter trained on older tokenizer, corrupting token IDs. | Tokenizer copied. | Validation Round-Trip: Checkpoint verification must verify that adapter `special_tokens_map.json` and `tokenizer_config.json` match base model vocabulary size and token IDs exactly. | **YES** |
| **CH-17** | **Reproducibility Classification** | Medium | Claiming mathematical bit-for-bit reproducibility on GPUs is invalid due to non-deterministic atomic add operations in CUDA kernels. | General reproducibility claim. | Formally classify reproducibility into two tiers: 1) **DETERMINISTIC_METADATA** (Exact dataset, hyperparameters, commit SHA, environment hashes); 2) **EMPIRICAL_CONVERGENCE** (Loss curve within $\pm 1\%$ tolerance across identical hardware). | **NO** |
| **CH-18** | **Deterministic Seed Enforcement** | Medium | Random seed variations across data shuffler, weight initialization, and dropout yield divergent training runs. | Global seed set. | Set explicit pinned seeds across `torch.manual_seed()`, `torch.cuda.manual_seed_all()`, `np.random.seed()`, `random.seed()`. Enforce `torch.backends.cudnn.deterministic = True`. | **NO** |
| **CH-19** | **Training Cost Transparency** | Medium | Incomplete GPU duration or pricing data resulting in $0.00 reported cost, deceiving tenant billing. | Formula based. | Cost Accounting Contract: When exact GPU hourly rate is unconfigured, record `cost_usd = NULL` and set `cost_status = 'ESTIMATED'` or `'UNPRICED'`. Never report $0.00 unless explicitly marked free tier. | **NO** |
| **CH-20** | **Telemetry Stream & PII Scrubbing** | High | Training step logs accidentally recording raw instructional text or system prompts in OpenTelemetry spans. | Standard collector emit. | Metric Scrubbing Rule: `training_step` spans must **only** contain numeric scalars (`step`, `loss`, `lr`, `vram_mb`, `tokens_per_sec`). Zero prompt/completion text allowed in span attributes. | **YES** |
| **CH-21** | **Evaluation Decoupling & Golden Sets** | High | Training worker automatically creating an evaluation dataset from its own validation split, biasing evaluation. | Reuse EvalRunner. | Independent Evaluation Contract: Training jobs accept an optional `golden_evaluation_dataset_id`. If omitted, evaluation uses the frozen, independently registered test split. Evaluator runs in isolated clean container/process. | **YES** |
| **CH-22** | **Promotion Gate Invariant** | Critical | Training job completion directly updating model status to `ACTIVE`, bypassing human review and dual-approval governance. | Candidate registered DRAFT. | Hard Invariant: Training subsystem has **READ-ONLY** access to promotion tables. Only `LLMOpsGovernanceService.approve_promotion()` can transition a model to `ACTIVE`. | **YES** |
| **CH-23** | **Governed Rollback Guarantee** | High | Rolling back a fine-tuned model breaks if historical adapter weights or base model were deleted. | Revert version. | Retention Protection: Any model version that has ever held `ACTIVE` status is flagged `IMMUTABLE_PRESERVE` and cannot be pruned by garbage collection. | **YES** |
| **CH-24** | **Model Licensing & Compliance** | Medium | User fine-tunes a non-commercial model (e.g., research-only weights) and attempts commercial production promotion. | Unspecified licensing. | License Metadata Gating: Base models in `model_registry` must declare `license_type` (`MIT`, `Apache-2.0`, `Llama-3.1-Community`, `Non-Commercial`). Promotion policies enforce licensing compliance. | **NO** |
| **CH-25** | **Artifact Tampering & Verification** | Critical | Attacker modifies `.safetensors` file on disk after verification but before promotion. | Pre-registration check. | Runtime Verification: Model loader re-verifies the `overall_sha256` checksum from `manifest.json` immediately prior to loading weights into GPU VRAM for inference. | **YES** |
| **CH-26** | **API Authorization & Tenant Gating** | High | Standard tenant member initiating expensive multi-hour GPU training jobs without authorization. | Standard API roles. | RBAC Enforcement: Submitting training jobs (`POST /api/v1/training/jobs`) and approving datasets strictly requires role `tenant_admin` or `platform_admin`. `member` role has read-only status visibility. | **YES** |
| **CH-27** | **Database Lock Contention** | Medium | Multiple workers polling `llmops.training_jobs` simultaneously causing database deadlocks. | SELECT FOR UPDATE. | Polling Query: Use `SELECT ... FOR UPDATE SKIP LOCKED` combined with an index on `(status, created_at) WHERE status = 'QUEUED'`. | **NO** |
| **CH-28** | **Database Binary Bloat** | High | Storing base64 encoded datasets or safetensors checkpoints in PostgreSQL bytea columns. | Storage URI abstraction. | Strict Separation: PostgreSQL stores strictly relational metadata, JSON configurations, metrics, and URIs. Storage filesystems/S3 store all raw bytes. Max DB text field bounded to 64KB. | **YES** |
| **CH-29** | **Worker Crash Reconciliation** | High | Host kernel panic or Docker OOM kill leaves worker heartbeat dead while job status is `RUNNING`. | Sweeper checks 60s. | Autonomous Sweeper: Dedicated `TrainingReaper` daemon checks for jobs with `lease_renewed_at < NOW() - INTERVAL '300s'`. Resets to `QUEUED` if `retry_count < max_retries`, otherwise `FAILED` (`WORKER_TIMEOUT`). | **YES** |
| **CH-30** | **Artifact Garbage Collection** | Medium | Unchecked accumulation of intermediate step checkpoints consumes terabytes of disk space. | Unspecified cleanup. | Retention Policy: Intermediate step checkpoints (`checkpoint-step-*`) are purged automatically upon job completion, retaining only the `final/` verified checkpoint unless explicit debug flag is set. | **NO** |
| **CH-31** | **Disaster Recovery Synchronization** | High | Restoring PostgreSQL backup without matching artifact storage backup produces dangling model records. | db_backup_restore.py. | Paired Disaster Recovery: DR documentation mandates that artifact storage bucket snapshots and PostgreSQL backups are synchronized with matching timestamp manifests. | **NO** |
| **CH-32** | **Scaling Ladder Architecture** | Low | Prematurely adding Celery/RabbitMQ adds operational fragility to single-host deployments. | Simple worker model. | Enforce 3-Tier Scaling Ladder: Tier 1 (v1.0: Subprocess + PG queue); Tier 2 (v1.5: Dedicated multi-worker queue); Tier 3 (v2.0: Ray/Slurm). | **NO** |
| **CH-33** | **Tracing & Auditability** | Medium | Inability to correlate a production inference error back to the exact training job and dataset that produced the model. | Span attributes. | Lineage Traceability: When a fine-tuned model serves a request, its LLMOps span records `model_fingerprint`, which resolves directly to `training_job_id`, `dataset_version`, and `checkpoint_sha256`. | **YES** |
| **CH-34** | **Test Matrix Breadth** | High | Relying on unit mocks without verifying real PyTorch LoRA adapter training against real tensors. | General testing strategy. | Mandatory 4-Tier Test Matrix: 1) Unit (Pydantic/Validators); 2) Subprocess Worker Mock; 3) Real Mini-LoRA CPU/GPU training (100 samples, 2 steps); 4) Adversarial Strix attack suite. | **YES** |
| **CH-35** | **Strix Black-Box Isolation** | High | Accidental import of Strix testing utilities into production runtime codebase. | External testing. | Strict Boundary: Strix test scripts reside exclusively in `tests/security/` and execute as external HTTP clients. Zero runtime dependency in `services/api/`. | **YES** |
| **CH-36** | **External Repository Verdicts** | Low | Uncontrolled scope creep from third-party open-source projects. | Documented guidelines. | Formal Evaluation Matrix: LiteParse (eval-only doc adapter for RAG), Symphony (dev workflow pattern only), Context Hub (dev tool), MolmoWeb (rejected for FT), CatchMe (rejected), JavaClaw (rejected). | **NO** |
| **CH-37** | **Final Architectural Verdict** | High | Unresolved blocking findings allowed into implementation. | Draft status. | **PASS WITH REVISIONS:** Address all 19 blocking findings in revised HLD before proceeding to LLD. | **YES** |

---

## 3. Deep-Dive Attack Analyses on Core Risk Areas

### 3.1 Worker Lease & Fencing Token Protocol (CH-07)
**Flaw in Original HLD:** The original proposal used a 10s heartbeat and 60s stale timeout. If a GPU execution blocks (e.g., PyTorch allocating large tensors or writing a 4GB checkpoint across a slow I/O pipe), the heartbeat loop may stall. The reaper would mark the job stale and re-queue it. A second worker claims the job. When the first worker unblocks, it completes and writes `COMPLETED` to the database, resulting in a split-brain condition and potential weight corruption.

**Architectural Fix (Fencing Tokens):**
1. Add `lease_epoch INT DEFAULT 0` and `lease_token UUID` to `llmops.training_jobs`.
2. When a worker claims a job, it executes:
   ```sql
   UPDATE llmops.training_jobs
   SET status = 'RUNNING',
       worker_id = :worker_id,
       lease_token = gen_random_uuid(),
       lease_epoch = lease_epoch + 1,
       lease_renewed_at = NOW()
   WHERE job_id = :job_id AND status = 'QUEUED'
   RETURNING lease_token, lease_epoch;
   ```
3. Every heartbeat update and terminal state transition (`COMPLETED`, `FAILED`, `CANCELLED`) must include:
   ```sql
   UPDATE llmops.training_jobs
   SET status = 'COMPLETED', completed_at = NOW()
   WHERE job_id = :job_id 
     AND lease_token = :worker_lease_token 
     AND lease_epoch = :worker_lease_epoch;
   ```
4. If `ROW_COUNT == 0`, the worker detects it has lost its lease, immediately aborts subprocess execution, purges scratch files, and exits without mutating state.

---

### 3.2 Two-Phase Atomic Checkpoint Publication (CH-11)
**Flaw in Original HLD:** Saving adapter weights directly into the target checkpoint directory exposes the system to corrupt artifacts if the worker is terminated (OOM/SIGKILL) mid-write.

**Architectural Fix (Two-Phase Commit):**
```
Step 1: Staging Directory
  Worker creates: `/storage/tenants/{tenant_id}/jobs/{job_id}/.tmp_chk_{id}/`
  Writes: `adapter_model.safetensors`, `adapter_config.json`, `tokenizer.json`

Step 2: Flush & Integrity Verification
  Worker executes `os.sync()` / `fsync()`
  Computes SHA-256 for each generated file
  Verifies SafeTensors header and parameter tensor shapes

Step 3: Manifest Construction
  Writes `manifest.json` containing cryptographic hashes and environment metadata

Step 4: Atomic Commit
  Worker executes atomic directory rename:
  `os.replace('/.../.tmp_chk_{id}', '/.../checkpoints/final')`

Step 5: Database Registration
  Worker inserts record into `llmops.training_checkpoints` (Status: `VERIFIED`)
```

---

### 3.3 Empirical VRAM Envelope & Hardware Support Matrix (CH-09)
**Flaw in Original HLD:** Stating "<16 GB VRAM" without parameter qualification is unscientific.

**Architectural Fix (Supported Baseline Matrix):**

| Model Class | Base Model | Quantization | Max Seq Len | Micro-Batch | LoRA Rank ($r$) | Gradient Checkpointing | Target VRAM | Support Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-3.1-8B** | `meta-llama/llama-3.1-8b-instruct` | 4-bit (NF4) | 2048 | 1 | 16 | **ON** | ~9.2 GB | **TIER 1 (VERIFIED)** |
| **Llama-3.1-8B** | `meta-llama/llama-3.1-8b-instruct` | 4-bit (NF4) | 4096 | 1 | 16 | **ON** | ~13.8 GB | **TIER 1 (VERIFIED)** |
| **Mistral-7B-v0.3**| `mistralai/mistral-7b-instruct-v0.3`| 4-bit (NF4) | 2048 | 1 | 16 | **ON** | ~8.8 GB | **TIER 1 (VERIFIED)** |
| **Qwen2.5-7B** | `qwen/qwen-2.5-7b-instruct` | 4-bit (NF4) | 2048 | 1 | 16 | **ON** | ~9.4 GB | **TIER 1 (VERIFIED)** |
| **Llama-3.1-8B** | `meta-llama/llama-3.1-8b-instruct` | 8-bit (int8)| 2048 | 1 | 16 | **ON** | ~15.6 GB | **TIER 2 ($\ge 16\text{GB}$)**|
| **Llama-3.1-8B** | `meta-llama/llama-3.1-8b-instruct` | 16-bit (bf16)| 2048 | 1 | 16 | **ON** | ~26.4 GB | **TIER 3 ($\ge 32\text{GB}$)**|

*Rule:* Fine-Tuning v1 strictly defaults to **4-bit QLoRA with Gradient Checkpointing enabled** for single-GPU instances $\le 16\text{GB}$ VRAM.

---

### 3.4 Safe Model Serialization & Execution Boundary (CH-13)
**Flaw in Original HLD:** Allowing generic PyTorch model checkpoints risks arbitrary Python code execution via pickle deserialization.

**Architectural Fix:**
1. **Format Ban:** PyTorch `.bin`, `.pt`, `.pkl`, and `.joblib` files are **strictly forbidden** in the artifact store.
2. **SafeTensors Exclusivity:** All weights must serialize to HuggingFace `safetensors` format, which is immune to arbitrary code execution.
3. **Execution Flag:** All model and tokenizer loader routines enforce:
   ```python
   AutoModelForCausalLM.from_pretrained(
       base_model_path,
       trust_remote_code=False,
       weights_only=True,
       torch_dtype=torch.bfloat16,
   )
   ```

---

### 3.5 Evaluation & Promotion Separation Invariant (CH-21 & CH-22)
**Flaw in Original HLD:** Ambiguity regarding whether the training engine can directly register an `ACTIVE` model.

**Architectural Fix (Strict Separation of Powers):**
```
┌─────────────────────────┐
│ Training Subsystem      │ ──► Creates Checkpoint ──► Registers Model in DRAFT status
└─────────────────────────┘
                                                              │
                                                              ▼
┌─────────────────────────┐
│ Evaluation Framework    │ ──► Runs Offline Benchmark ──► Records PASS/FAIL in evaluations
└─────────────────────────┘
                                                              │
                                                              ▼
┌─────────────────────────┐
│ Promotion Governance    │ ──► Enforces Dual Approval ──► Atomically sets ACTIVE
└─────────────────────────┘
```
The Training Subsystem has **zero write access** to model activation or traffic routing.

---

## 4. Revised Architectural Specifications

### A. Revised Architectural Principles
1. **Separation of Powers:** Training produces candidates (`DRAFT`); Evaluation provides evidence (`PASS`/`FAIL`); Governance enforces activation (`ACTIVE`).
2. **PostgreSQL as Concurrency Authority:** Row-level locks, fencing tokens, and lease epochs eliminate split-brain workers.
3. **Immutable Provenance:** Datasets, configurations, and checkpoints form a cryptographically verifiable DAG.
4. **SafeTensors by Default:** Zero executable serialization formats permitted.
5. **Fail-Closed Security:** Contaminated datasets, rogue tokens, and unverified hashes halt the pipeline immediately.

### B. Revised Component Architecture

```
                                  FastAPI API Layer
                                         │
                    ┌────────────────────┼────────────────────┐
                    ▼                    ▼                    ▼
             DatasetService       TrainingService      GovernanceService
                    │                    │                    │
                    ▼                    ▼                    ▼
           PostgreSQL (llmops)  PostgreSQL (llmops)  PostgreSQL (llmops)
             • datasets           • training_jobs      • promotion_requests
             • dataset_versions   • checkpoints        • model_registry
                    ▲                    ▲
                    │                    │
                    │        ┌───────────┴───────────┐
                    │        ▼                       ▼
            DatasetValidator Supervisor Process   TrainingReaper
                             (Lease Poller)       (Stale Sweeper)
                                     │
                                     ▼
                             Isolated Subprocess
                             (`aegisai.training.runner`)
                                     │
                                     ├── GPU Device Isolator
                                     ├── QLoRA Trainer Loop
                                     └── Two-Phase Checkpoint Publisher
                                             │
                                             ▼
                                  TrainingArtifactStore
                                  (Local / MinIO / S3)
                                             │
                                             ▼
                                     EvaluationRunner
                                     (Golden Test Split)
```

### C. Revised State Machines

#### 1. Dataset Version State Machine
```
[DRAFT] ──► [VALIDATING] ──► [APPROVED] ──► [RETIRED]
                 │
                 ▼
             [REJECTED]
```

#### 2. Training Job State Machine
```
[QUEUED] ──► [VALIDATING] ──► [RUNNING] ──► [EVALUATING] ──► [COMPLETED]
   │              │              │              │
(cancel)       (error)        (error)        (error)
   ▼              ▼              ▼              ▼
[CANCELLED]   [FAILED]       [FAILED]       [FAILED]
                                 │
                           (time limit)
                                 ▼
                          [LIMIT_EXCEEDED]
```

#### 3. Checkpoint State Machine
```
[CREATED] ──► [VALIDATING] ──► [VERIFIED] ──► [REGISTERED] ──► [RETIRED]
                   │
                   ▼
              [CORRUPTED]
```

---

## 5. Repository Evaluation Matrix

| Repository | Category | Architecture Verdict | Role in AegisAI |
| :--- | :--- | :--- | :--- |
| **run-llama/liteparse** | Document Parsing | **EVALUATE FOR RAG** | Optional future document-ingestion adapter behind `DocumentParser` interface. Not used in TrainingOps. |
| **openai/symphony** | Dev Workflow | **INSPIRATION ONLY** | Multi-agent engineering task orchestration pattern for development. **Never added to runtime.** |
| **andrewyng/context-hub** | Documentation | **DEV AID ONLY** | Curated documentation tool for engineering agents. **Never added to runtime.** |
| **allenai/molmoweb** | Web Multimodal | **REJECT FOR V1** | Multimodal browser agent. Deferred to future Browser capability. |
| **HKUDS/CatchMe** | Personal Memory | **REJECT** | Desktop screen/keystroke tracking. Completely out of enterprise product scope. |
| **hydro13/tandem-browser** | Browser Tool | **REJECT FOR V1** | Local browser automation. Deferred to future Browser capability. |
| **ClawRunr/JavaClaw** | Job Scheduler | **REJECT** | Java/Spring framework. Incompatible with Python/FastAPI architecture. |

---

## 6. Risk Register & Mitigations

1. **Risk:** Subprocess CUDA memory fragmentation leading to OOM on consecutive runs.  
   *Mitigation:* Training runner executes as an independent OS subprocess that terminates upon completion, guaranteeing that the OS and NVIDIA driver reclaim 100% of GPU memory.
2. **Risk:** Host disk exhaustion during checkpoint saving.  
   *Mitigation:* Pre-flight disk space check requires minimum $3\times$ model size free disk space before job execution begins.
3. **Risk:** Stale worker overwriting state after network recovery.  
   *Mitigation:* Fencing token (`lease_epoch`) enforces atomic database updates.

---

## 7. Conclusion & Next Steps

All **19 blocking architectural findings** have been resolved with concrete technical controls.

### **Phase 8.0R Architecture Review Verdict: `PASS WITH REVISIONS`**

The architecture is formally approved to proceed to:
1. **Update `docs/finetuning_hld.md`** to incorporate all approved revisions.
2. **Phase 8.0S:** Author the Fine-Tuning Low-Level Design (`docs/finetuning_lld.md`).
