# Phase 8.7.0 — TrainingOps API Gateway High-Level Design (HLD)
## Public REST Interface & Security Boundary

**Status:** `DESIGN ONLY`  
**Phase:** 8.7.0 (TrainingOps API Gateway HLD)  
**Security & Authority Model:** JWT Authenticated Principal $\to$ Tenant Scope $\to$ RBAC $\to$ Contract Validation $\to$ `TrainingService` / `TrainingOrchestrator`  
**Timing Constant Invariant:** $T_{\text{hb}} = 10\text{s}, T_{\text{lease}} = 300\text{s}, T_{\text{reap}} = 60\text{s} \implies T_{\text{lease}} / T_{\text{hb}} = 30\times$

---

## 1. Executive Summary & Architecture Overview

The **TrainingOps API Gateway** establishes the public HTTP interface for dataset ingestion, fine-tuning job lifecycle management, checkpoint verification, and operations monitoring in AegisAI.

### Architectural Principle: The Thin Gateway
The API layer adheres strictly to the **Thin Gateway** pattern:
- **Routers are stateless protocol translators.** They handle HTTP protocol parsing, JWT extraction, strict schema validation, rate-limiting, and error normalization.
- **Zero domain/database logic in routers.** Routers never issue SQL queries, never compute cryptographic hashes directly, never manipulate worker leases, and never execute ML training or benchmark mathematics.
- **Authoritative Subsystem Delegation.** All operations delegate to the existing, verified authorities:
  - Dataset Authority: `TrainingDatasetRepository` & `DatasetValidator` (Phase 8.2)
  - Control Plane & Fencing Authority: `TrainingJobRepository` & `TrainingService` (Phase 8.3)
  - Content-Addressed Artifact Authority: `ArtifactStore` & `ArtifactRepository` (Phase 8.4)
  - Orchestration & Execution Authority: `TrainingOrchestrator` & `TrainingWorkerExecutor` (Phases 8.5/8.6)
  - Quality & Governance Authority: `EvaluationRunner` (Phase 8.3/8.4) & LLMOps Governance (Phase 7.6)

```
                            CLIENT / SDK
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │   FastAPI /api/v1     │
                     │  - Bearer JWT Verify  │
                     │  - Request ID / Trace │
                     │  - Pydantic v2 Strict │
                     │  - Rate & Size Bounds │
                     └───────────┬───────────┘
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │   Training Service    │
                     │  - Tenant Isolation   │
                     │  - RBAC Enforcement   │
                     │  - Idempotency Guard  │
                     └───────────┬───────────┘
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │  TrainingOrchestrator │
                     └───────┬───────┬───────┘
                             │       │
              ┌──────────────▼───┐ ┌─▼─────────────────┐
              │ Control Plane DB │ │ Training Worker   │
              │ - Row Locks      │ │ - Capability Gating│
              │ - 4-Tuple Fence  │ │ - Subprocess LoRA │
              └──────────────────┘ └─────────┬─────────┘
                                             │
                                   ┌─────────▼─────────┐
                                   │  ArtifactStore    │
                                   │  - CAS SafeTensors│
                                   │  - Manifest HMAC  │
                                   └─────────┬─────────┘
                                             │
                                   ┌─────────▼─────────┐
                                   │ EvaluationRunner  │
                                   │ Quality Threshold │
                                   └───────────────────┘
```

---

## 2. Product & API Scope

The TrainingOps API exposes four cohesive resource groups under the `/api/v1/training` path prefix:

| Resource Path | HTTP Method | Operation Description | RBAC Requirement |
| :--- | :--- | :--- | :--- |
| `/api/v1/training/datasets` | `POST` | Create dataset parent entity | `admin`, `operator`, `member` |
| `/api/v1/training/datasets` | `GET` | List tenant datasets (paginated) | `viewer` and above |
| `/api/v1/training/datasets/{dataset_id}` | `GET` | Retrieve dataset details | `viewer` and above |
| `/api/v1/training/datasets/{dataset_id}/versions` | `POST` | Upload and validate JSONL dataset version | `admin`, `operator`, `member` |
| `/api/v1/training/datasets/{dataset_id}/versions` | `GET` | List versions for a dataset | `viewer` and above |
| `/api/v1/training/datasets/{dataset_id}/versions/{version}` | `GET` | Retrieve version manifest & validation summary | `viewer` and above |
| `/api/v1/training/datasets/{dataset_id}/versions/{version}/approve` | `POST` | Approve dataset version (makes it immutable) | `admin`, `operator` |
| `/api/v1/training/jobs` | `POST` | Submit a fine-tuning job | `admin`, `operator`, `member` |
| `/api/v1/training/jobs` | `GET` | List training jobs with status/date filters | `viewer` and above |
| `/api/v1/training/jobs/{job_id}` | `GET` | Retrieve job status, progress, metrics, and logs | `viewer` and above |
| `/api/v1/training/jobs/{job_id}/cancel` | `POST` | Request cooperative cancellation of a running job | `admin`, `operator`, `member` |
| `/api/v1/training/jobs/{job_id}/checkpoints` | `GET` | List checkpoint metadata for a training job | `viewer` and above |
| `/api/v1/training/checkpoints/{checkpoint_id}` | `GET` | Retrieve checkpoint details and manifest checksum | `viewer` and above |
| `/api/v1/training/checkpoints/{checkpoint_id}/verify` | `POST` | Trigger cryptographic SHA-256 CAS verification | `admin`, `operator` |

---

## 3. API Authority & Authentication Model

### A. Authoritative Identity Hierarchy
1. **Cryptographic Identity Extraction:**
   - Identity is resolved exclusively via `get_current_identity` dependency inspecting the `Authorization: Bearer <JWT>` header.
   - `AuthenticatedIdentity` produces:
     - `tenant_id`: Verified organization UUID.
     - `user_id`: Verified user/principal ID.
     - `roles`: Verified list of role assignments (`admin`, `operator`, `member`, `viewer`).
2. **Zero Trust for Client-Supplied Context:**
   - The API strictly ignores any client attempt to supply or override `tenant_id` via query parameters, URL path, or JSON request bodies.
   - Client requests cannot specify internal server state fields (`status`, `worker_id`, `lease_token`, `lease_epoch`, `checksum`, `created_at`, `updated_at`). Any unknown fields are rejected with HTTP 422 (`extra="forbid"`).

---

## 4. Role-Based Access Control (RBAC) Matrix

| Operation | Platform Admin | Tenant Admin | Tenant Operator | Tenant Member | Tenant Viewer |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dataset Create** | ✅ | ✅ | ✅ | ✅ | ❌ (403) |
| **Dataset Version Upload** | ✅ | ✅ | ✅ | ✅ | ❌ (403) |
| **Dataset Version Approve**| ✅ | ✅ | ✅ | ❌ (403) | ❌ (403) |
| **Dataset View / List** | ✅ | ✅ | ✅ | ✅ | ✅ |
| **Training Job Submit** | ✅ | ✅ | ✅ | ✅ | ❌ (403) |
| **Training Job View / List**| ✅ | ✅ | ✅ | ✅ | ✅ |
| **Training Job Cancel** | ✅ | ✅ | ✅ | ✅ (Own) / ❌ (Other) | ❌ (403) |
| **Checkpoint View / List** | ✅ | ✅ | ✅ | ✅ | ✅ |
| **Artifact CAS Verify** | ✅ | ✅ | ✅ | ❌ (403) | ❌ (403) |

---

## 5. Multi-Tenant Isolation Specifications

1. **Database Row Gating:** Every database query issued by the service layer includes `tenant_id == identity.tenant_id`.
2. **Foreign Identifier Handling:**
   - Querying a non-existent ID or an ID belonging to a different tenant returns HTTP 404 (`NotFoundError`), preventing tenant existence enumeration.
   - Submitting a training job targeting another tenant's dataset version returns HTTP 404 (`Dataset not found`).
3. **Artifact Store Path Isolation:** CAS artifacts are stored in `cas/{tenant_id}/{job_id}/{artifact_id}/`. Path traversal attempts (e.g. `../../tenant-b`) are sanitized and rejected with HTTP 400.

---

## 6. HTTP API Contract & Schema Design

### A. Dataset Request & Response Models

```python
class DatasetCreateRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    dataset_id: str = Field(..., min_length=3, max_length=64, pattern=r"^[a-z0-9_\-]+$")
    name: str = Field(..., min_length=1, max_length=128)
    description: str = Field(default="", max_length=1024)

class DatasetResponse(BaseModel):
    model_config = ConfigDict(frozen=True)
    dataset_id: str
    tenant_id: str
    name: str
    description: str
    created_by: str
    created_at: datetime
    updated_at: datetime

class DatasetVersionResponse(BaseModel):
    model_config = ConfigDict(frozen=True)
    dataset_id: str
    version: str
    status: str
    sample_count: int
    train_count: int
    validation_count: int
    test_count: int
    content_identity_sha256: str
    materialization_sha256: str
    manifest_sha256: str
    created_at: datetime
```

### B. Training Job Request & Response Models

```python
class HyperparametersRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    learning_rate: float = Field(default=2e-4, gt=0.0, le=1.0)
    batch_size: int = Field(default=4, ge=1, le=128)
    micro_batch_size: int = Field(default=1, ge=1, le=32)
    gradient_accumulation_steps: int = Field(default=4, ge=1, le=64)
    max_steps: int = Field(default=100, ge=1, le=50000)
    max_seq_length: int = Field(default=512, ge=64, le=4096)
    warmup_steps: int = Field(default=10, ge=0, le=1000)
    lora_r: int = Field(default=16, ge=1, le=256)
    lora_alpha: int = Field(default=32, ge=1, le=512)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=0.5)
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "v_proj"])

class TrainingJobSubmitRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    dataset_id: str = Field(..., min_length=3, max_length=64)
    dataset_version: str = Field(..., min_length=1, max_length=32)
    base_model_id: str = Field(..., min_length=1, max_length=128)
    target_model_name: str = Field(..., min_length=1, max_length=128)
    baseline_model_id: str | None = Field(default=None, max_length=128)
    hyperparameters: HyperparametersRequest = Field(default_factory=HyperparametersRequest)
    requested_runtime_profile: str = Field(default="gpu_standard", max_length=64)
    priority: int = Field(default=100, ge=1, le=1000)

class TrainingJobResponse(BaseModel):
    model_config = ConfigDict(frozen=True)
    job_id: str
    tenant_id: str
    dataset_id: str
    dataset_version: str
    base_model_id: str
    target_model_name: str
    status: str
    priority: int
    requested_runtime_profile: str
    hyperparameters: dict[str, Any]
    current_step: int | None
    max_steps: int | None
    latest_loss: float | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    error_code: str | None = None
    error_message: str | None = None
```

---

## 7. Dataset Ingestion & Streaming Boundary

### Ingestion Flow & Security Controls
1. **Multipart/Stream Ingestion:** Endpoint receives `UploadFile` (stream) with chunked processing (64KB buffers) to prevent memory ballooning.
2. **Body Size Limits:** Enforces max file size (default: 500MB, configurable via `TRAINING_MAX_DATASET_UPLOAD_BYTES`).
3. **Streaming Validation:** Stream piped directly into `DatasetValidator.validate_stream` (Phase 8.2).
4. **Temporary Spool Protection:** Temp files created in isolated secure temp directories with strict mode `0600` and guaranteed cleanup on failure via `try...finally`.
5. **DLP & PII Redaction:** PII and prompt injection checks executed during streaming parse.

---

## 8. Idempotency Architecture

- **Idempotency Key Protocol:** API accepts `Idempotency-Key: <string>` header on `POST /api/v1/training/jobs`.
- **Deterministic Hashing:** `compute_job_idempotency_hash` computes SHA-256 over `(tenant_id, idempotency_key, dataset_sha256, config_checksum)`.
- **Handling Matrix:**
  - **Identical Replay:** Returns HTTP 200/201 with existing `TrainingJobResponse`.
  - **Conflict (Same key, different payload):** Returns HTTP 409 Conflict (`TrainingIdempotencyConflictError`).
  - **Concurrent Replays:** Handled by database unique constraint `uq_training_jobs_tenant_idempotency`.

---

## 9. Error Normalization & Status Code Contract

All error responses strictly adhere to the established AegisAI error schema:

```json
{
  "error": {
    "code": "ERROR_CODE",
    "message": "Sanitized descriptive error message",
    "request_id": "req-uuid",
    "details": {}
  }
}
```

### HTTP Status Code Mapping

| Status Code | Platform Error Code | Trigger Scenario |
| :--- | :--- | :--- |
| **`400 Bad Request`** | `BAD_REQUEST` | Malformed JSON, unparseable parameters, invalid path traversal |
| **`401 Unauthorized`** | `UNAUTHORIZED` | Missing or invalid Bearer JWT token |
| **`403 Forbidden`** | `FORBIDDEN` | Insufficient role permissions (e.g. Viewer attempting job submission) |
| **`404 Not Found`** | `NOT_FOUND` | Dataset, job, or checkpoint ID not found within tenant scope |
| **`409 Conflict`** | `CONFLICT` | Mutating immutable dataset version; idempotency key payload conflict |
| **`413 Payload Too Large`**| `PAYLOAD_TOO_LARGE` | Dataset upload exceeds size ceiling (500MB) |
| **`422 Unprocessable`** | `VALIDATION_ERROR` | Schema validation error; unknown fields in request body |
| **`429 Rate Limited`** | `RATE_LIMITED` | Tenant exceeded concurrent submission rate limit |
| **`500 Internal Error`** | `INTERNAL_SERVER_ERROR`| Uncaught system exception (sanitized in response) |

---

## 10. Non-Blocking Async Execution Model

1. **Immediate Admission:** `POST /api/v1/training/jobs` verifies dataset approval, acquires lock, commits the job in `QUEUED` state, and immediately returns `HTTP 201 Created` with job payload.
2. **Background Orchestration:** The training worker pool picks up `QUEUED` jobs asynchronously via `DefaultTrainingOrchestrator.process_next_job()`.
3. **Zero Long-Running API Requests:** No HTTP request blocks on subprocess model training, GPU weight compilation, or evaluation benchmarking.

---

## 11. Concurrency & Rate Protection

1. **Tenant Concurrency Limits:** Configurable max concurrent running jobs per tenant (e.g., `MAX_CONCURRENT_JOBS_PER_TENANT = 5`).
2. **Pagination Bounds:** All list endpoints enforce `limit: int = Query(default=20, ge=1, le=100)` with deterministic cursor-based ordering by `(created_at DESC, id DESC)`.
3. **Database Connection Pool Safety:** API endpoints use short-lived sessions (`async with get_db() as session:`) with query timeouts (10s max).

---

## 12. Security & Threat Mitigation (25+ Vectors)

| Threat ID | Threat Vector | Gateway Mitigation Strategy | HTTP Result |
| :--- | :--- | :--- | :--- |
| **TV-01** | Tenant Spoofing (`X-Tenant-ID`) | Sourced exclusively from cryptographically verified JWT claims | Ignored / 401 |
| **TV-02** | ID Enumeration (Job/Dataset) | Strict tenant-scoping on all WHERE clauses; returns 404 on missing/foreign ID | 404 Not Found |
| **TV-03** | Mass Assignment | Pydantic v2 `extra="forbid"`; server-owned state fields stripped | 422 Unprocessable |
| **TV-04** | Large Upload Memory DOS | Chunked streaming read with 500MB byte counter limit | 413 Payload Too Large |
| **TV-05** | Malformed JSONL Payload | Line-by-line streaming parse with syntax error capture | 422 Unprocessable |
| **TV-06** | Stale Idempotency Replay | Hash check returns existing job record without re-executing | 200 OK |
| **TV-07** | Idempotency Key Collision | Different config with same key raises `TrainingIdempotencyConflictError` | 409 Conflict |
| **TV-08** | Path Traversal in Uploads | Strict regex on filenames (`^[a-zA-Z0-9_\-\.]+$`) | 400 Bad Request |
| **TV-09** | Symlink / Temp Directory Escape | Canonical path resolution verifying child directory within storage root | 400 Bad Request |
| **TV-10** | SQL Injection in Filters | SQLAlchemy 2.0 parameterized queries exclusively | 400 Bad Request |
| **TV-11** | Unapproved Dataset Fine-Tuning| Service checks `status == APPROVED`; rejects `DRAFT`/`REJECTED` | 409 Conflict |
| **TV-12** | Immutable Dataset Overwrite | Re-uploading existing approved version raises `DatasetImmutableError` | 409 Conflict |
| **TV-13** | Cancellation Race on Completed | Cancellation request on `COMPLETED` job is a safe no-op | 200 OK |
| **TV-14** | Foreign Job Cancellation | Verified tenant scope check prevents cancelling other tenant's jobs | 404 Not Found |
| **TV-15** | Role Privilege Escalation | `require_role()` dependency gating before route execution | 403 Forbidden |
| **TV-16** | Unbounded List Query DOS | Max `limit=100` enforced on all list queries | 422 Unprocessable |
| **TV-17** | Raw Artifact Path Exposure | API returns abstract `artifact_id` and SafeTensors metadata, never disk paths | 200 OK |
| **TV-18** | Secret Leakage in Logs | Structured logging redacts authorization headers, tokens, and dataset text | N/A |
| **TV-19** | Subprocess Execution Injection | Command line constructed exclusively from sanitized internal enums | N/A |
| **TV-20** | Long DB Transaction Locking | API requests close sessions immediately after metadata reads/writes | N/A |
| **TV-21** | Hyperparameter Out of Bounds | Pydantic bounds validation on `learning_rate`, `batch_size`, `max_steps` | 422 Unprocessable |
| **TV-22** | Non-Existent Base Model | Validation against supported base model registry | 422 Unprocessable |
| **TV-23** | Unsupported Runtime Profile | Validated against `TrainingCapabilityResolver`; zero silent fallback | 422 Unprocessable |
| **TV-24** | Corrupted Checkpoint Verification| SHA-256 CAS verification failure transitions status to `CORRUPTED` | 200 OK (verified=False)|
| **TV-25** | OpenAPI Schema Information Leak | OpenAPI schema documentation sanitizes internal table names and credentials | 200 OK |

---

## 13. Observability & Metadata Correlation

Every HTTP request passing through the TrainingOps gateway binds:
- `X-Request-ID`: Generated by `RequestIDMiddleware` or accepted from upstream.
- `X-Trace-ID`: Distributed tracing identifier.
- Metadata logs: Structured JSON emitting `{tenant_id, user_id, job_id, dataset_id, latency_ms, status_code}`.
- Zero raw prompts, token text, or secrets emitted in logs.
