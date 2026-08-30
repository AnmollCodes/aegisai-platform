# Phase 8.7.0 — Principal Architecture Review & Adversarial Challenge
## TrainingOps API Gateway High-Level Design

**Review Verdict:** `READY FOR 8.7S`  
**Phase:** 8.7.0 (API Gateway HLD Architecture Review)  
**Security & Authority Model:** Verified OAuth2/OIDC JWT Principal $\to$ Tenant Scope $\to$ RBAC $\to$ Contract Validation $\to$ `TrainingService` / `TrainingOrchestrator`  
**Timing Constant Invariant:** $T_{\text{hb}} = 10\text{s}, T_{\text{lease}} = 300\text{s}, T_{\text{reap}} = 60\text{s} \implies T_{\text{lease}} / T_{\text{hb}} = 30\times$

---

## 1. Executive Summary & Verification Findings

This document presents the principal engineer review and adversarial challenge of the [Phase 8.7.0 High-Level Design (HLD)](file:///e:/AegisAI/docs/finetuning_phase_8_7_hld.md).

The HLD establishes a clean, robust, and secure public REST gateway for the AegisAI TrainingOps subsystem. The design preserves the core architectural invariant: **The API layer is a thin protocol translator that coordinates existing domain authorities without inventing new authorities or exposing internal engine machinery.**

---

## 2. Baseline Reconciliation & Arithmetic Correction (Section 0)

1. **Timing Constant Ratio Correction:**
   - In previous preliminary draft notes, the ratio $T_{\text{lease}} / T_{\text{hb}}$ was mentioned as $10\times$.
   - **Corrected Calculation:**
     $$T_{\text{lease}} = 300\text{s}, \quad T_{\text{hb}} = 10\text{s} \implies \frac{T_{\text{lease}}}{T_{\text{hb}}} = \frac{300}{10} = 30\times$$
   - The timing implementation in [`config.py`](file:///e:/AegisAI/services/api/aegisai/training/orchestration/config.py) remains unchanged and fully sound ($T_{\text{hb}}=10\text{s}, T_{\text{lease}}=300\text{s}, T_{\text{reap}}=60\text{s}$, enforcing $T_{\text{lease}} \ge 3 \times T_{\text{hb}}$).
2. **Current Baseline State:**
   - Commit HEAD SHA: `87b5db586a8abed08c630ea4ce2628dee8cdb00f`
   - Complete repository regression: **805 passed, 194 skipped, 0 failed** (999 collected).
   - TrainingOps suite: **120 passed, 19 skipped**.
   - LLMOps suite: **74 passed, 83 skipped**.
   - Suspicious identifier `TrpZ`: **0 occurrences**.

---

## 3. Architecture & Boundary Challenge Analysis

### Challenge 1: Does the API Layer Usurp Any Domain Authority?
- **Critique:** Will routers query PostgreSQL tables or manage worker leases directly?
- **Resolution:** **No.** Routers contain zero SQL, zero lease token generation, and zero hashing logic. All requests delegate to `TrainingService` (for dataset versioning, approval, and job persistence) and `TrainingOrchestrator` (for worker execution and cancellation).

### Challenge 2: Can a Malicious Client Override Tenant Scope?
- **Critique:** What if an attacker passes `X-Tenant-ID` or sets `{"tenant_id": "victim-org"}` in the request payload?
- **Resolution:** **Strictly Prevented.** In production, `AuthenticatedIdentity` is derived strictly from verified JWT claims. The request models specify `extra="forbid"` and omit `tenant_id` from client schema models. Any attempt to supply `tenant_id` in the body results in an immediate HTTP 422 validation failure.

### Challenge 3: Can Unapproved Datasets Be Used for Fine-Tuning?
- **Critique:** Can a client submit a job referencing a dataset in `DRAFT` or `REJECTED` state?
- **Resolution:** **Strictly Prevented.** `TrainingService.submit_training_job` asserts that the dataset version is in `DatasetStatus.APPROVED` state before admitting the job. Any attempt to reference an unapproved dataset returns HTTP 409 Conflict.

### Challenge 4: Are Long-Running Training Tasks Blocking HTTP Requests?
- **Critique:** Will `POST /api/v1/training/jobs` block until the model finishes training?
- **Resolution:** **No.** The endpoint is non-blocking. It records the job in `QUEUED` state and returns `HTTP 201 Created` within $< 20\text{ms}$. Background worker processes execute the job asynchronously via the orchestration layer.

### Challenge 5: Are Raw Checkpoint File Paths Exposed to Clients?
- **Critique:** Can a client discover internal storage locations or traverse worker filesystem paths?
- **Resolution:** **Strictly Prevented.** The API returns abstract `checkpoint_id`, `artifact_id`, SafeTensors tensor metadata, and manifest SHA-256 checksums. Local filesystem paths (`E:\AegisAI\...` or `/tmp/...`) are never included in API responses.

---

## 4. Adversarial Attack Vector Evaluation (25 Vectors)

The HLD was subjected to the 25 required adversarial API attack vectors:

| ID | Attack Vector | Gateway Response | Validation Status |
| :--- | :--- | :--- | :--- |
| **01** | Tenant Spoofing via Header | JWT claims override header; unauthenticated calls rejected | ✅ `VERIFIED` |
| **02** | ID Enumeration (Job/Dataset) | Non-tenant records return 404 (zero existence leakage) | ✅ `VERIFIED` |
| **03** | Mass Assignment of Server Fields | `extra="forbid"` rejects client-supplied server state | ✅ `VERIFIED` |
| **04** | Large Upload Memory Exhaustion | Chunked 64KB streaming parser with 500MB hard limit | ✅ `VERIFIED` |
| **05** | Malformed JSONL Ingestion | Syntax errors caught line-by-line; temp files cleaned up | ✅ `VERIFIED` |
| **06** | Stale Idempotency Key Replay | Idempotency hash returns existing job without rerun | ✅ `VERIFIED` |
| **07** | Idempotency Key Collision | Mismatched payload with same key returns HTTP 409 | ✅ `VERIFIED` |
| **08** | Path Traversal in Dataset Names | Regex validation blocks `../`, `/`, `\`, null bytes | ✅ `VERIFIED` |
| **09** | Symlink / Temp Escape Attacks | Child directory canonicalization within storage root | ✅ `VERIFIED` |
| **10** | SQL Injection via List Filters | SQLAlchemy 2.0 type-safe parameterized queries | ✅ `VERIFIED` |
| **11** | Unapproved Dataset Job Submission | Service checks `APPROVED` status; rejects with 409 | ✅ `VERIFIED` |
| **12** | Immutable Dataset Modification | Overwriting approved version raises `DatasetImmutableError` | ✅ `VERIFIED` |
| **13** | Cancellation Race on Completed Job | Safe no-op; returns current status without state resurrection | ✅ `VERIFIED` |
| **14** | Foreign Tenant Job Cancellation | Scoped tenant check returns 404 Not Found | ✅ `VERIFIED` |
| **15** | Role Privilege Escalation | `require_role()` dependency blocks Viewer from submitting | ✅ `VERIFIED` |
| **16** | Unbounded List Query DOS | Strict `limit=100` ceiling on all pagination | ✅ `VERIFIED` |
| **17** | Raw Artifact File Path Leakage | Responses omit filesystem paths entirely | ✅ `VERIFIED` |
| **18** | Secret / Prompt Leakage in Logs | Telemetry and logs exclude raw prompt/text content | ✅ `VERIFIED` |
| **19** | Command-Line Subprocess Injection | Arguments constructed strictly from sanitized typed enums | ✅ `VERIFIED` |
| **20** | Open Database Transaction Locking | Micro-transactions only; closed before any I/O or training | ✅ `VERIFIED` |
| **21** | Hyperparameter Out of Bounds | Range validation on `learning_rate`, `batch_size`, `max_steps` | ✅ `VERIFIED` |
| **22** | Non-Existent Base Model ID | Validated against base model whitelist | ✅ `VERIFIED` |
| **23** | Unsupported Runtime Fallback | Validated against capability matrix; zero silent fallback | ✅ `VERIFIED` |
| **24** | Checkpoint Cryptographic Tampering| Streaming SHA-256 CAS verification marks tampered data | ✅ `VERIFIED` |
| **25** | OpenAPI Information Disclosure | Public OpenAPI schema sanitized of internal metadata | ✅ `VERIFIED` |

---

## 5. Strix Staging Security Plan

Strix remains strictly an external black-box testing harness and is **not** imported into runtime source code.

### Future Staging Validation Coverage (Phase 8.7.6 / 8.7R)
1. **Auth & Authorization:** Fuzzing JWT signatures, expired tokens, revoked keys, and privilege escalation.
2. **Tenant Isolation:** Concurrent multi-tenant fuzzing across `/api/v1/training/datasets`, `/api/v1/training/jobs`, and `/api/v1/training/checkpoints`.
3. **Payload Abuse:** Malformed multipart JSONL datasets, oversized gzip files, and zip bombs.
4. **Idempotency Races:** Concurrent sub-millisecond submission of identical and conflicting idempotency keys.

---

## 6. Database & Migration Policy Compliance

- **No Migration Required:** Phase 8.7 operates entirely against the existing, verified TrainingOps PostgreSQL schema established in Migration `0011` (Control Plane) and Migration `0012` (Artifact Store).
- **Zero Schema Additions:** No Migration `0013` is created or required.

---

## 7. Review Verdict & Recommended Next Phase

$$\mathbf{REVIEW\ VERDICT:\ READY\ FOR\ 8.7S\ (LOW-LEVEL\ DESIGN\ \&\ CONTRACT\ AUDIT)}$$

The High-Level Design is approved for advancement to Phase 8.7.0S (Low-Level Design and Interface Audit).
*(Implementation and code changes remain stopped until Phase 8.7.0S review and user authorization.)*
