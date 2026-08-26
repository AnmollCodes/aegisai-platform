# AegisAI — LLMOps Phase 7.7 Promotion & Rollback Governance Controls Report

**Phase:** LLMOps Phase 7.7 — Promotion & Rollback Governance Controls  
**Status:** COMPLETE  
**Repository Test Suite:** 701 passed, 23 skipped, 0 failures (100% clean)  
**LLMOps Subsystem Tests:** 147 passed, 0 failures  
**Date:** August 26, 2026  

---

## 1. Executive Summary & Core Principles

Phase 7.7 establishes the **human-in-the-loop and policy-governed promotion and rollback control plane** for versioned artifacts in AegisAI (`models`, `prompts`, `retrieval_configs`, `guardrail_policies`).

### 1.1 Core Invariants Upheld

1. **Evaluation Decoupling:** Passing evaluation runs and gate approvals **NEVER** automatically trigger production state mutations. All production activations require explicit governed promotion requests, evidence validation, policy authorization, and atomic activation.
2. **Clear Ownership Boundaries:**
   - **LLMOps Governance:** Governs policy rules, validates immutable evidence manifests, tracks reviewer decisions, and writes append-only audit event trails.
   - **Versioned Registries:** Owns immutable artifact records, owns the production `ACTIVE` pointer, and executes atomic state transitions via PostgreSQL row-locks.
   - **Guardrails / AgentLimits / ModelGateway:** Consumer subsystems that strictly observe the registry's active version without orchestrating lifecycle mutations.
3. **Rollback Safety & Atomicity:** Rollback restores previously approved, immutable historical versions (`DEPRECATED` $\to$ `ACTIVE`), never rewriting past history or editing existing configuration in place.
4. **Dangerous Concurrency Race Resolution:** Concurrent promotion attempts on competing versions serialize cleanly through PostgreSQL row-level locks and unique partial indexes (`WHERE status = 'ACTIVE'`), guaranteeing **EXACTLY ONE ACTIVE** production version at all times with zero data corruption.

---

## 2. PostgreSQL Schema & Alembic Migration

Alembic migration `0010_llmops_promotion_and_rollback.py` applied 5 dedicated governance tables in the `llmops` schema:

```
                                  PostgreSQL llmops Schema (Phase 7.7)
 ┌──────────────────────────────────┐
 │    llmops.promotion_policies     │
 ├──────────────────────────────────┤
 │ id: UUID (PK)                    │
 │ name, description: VARCHAR, TEXT │
 │ scope, tenant_id: VARCHAR, UUID  │
 │ artifact_type: VARCHAR(64)       │
 │ approval_mode: VARCHAR(32)       │  ("SINGLE_APPROVER" / "DUAL_APPROVAL")
 │ require_evaluation: BOOLEAN      │
 │ require_gate_pass: BOOLEAN       │
 │ disallow_insufficient_data: BOOL │
 │ require_two_person_separation    │
 └─────────────────┬────────────────┘
                   │ 1:N
 ┌─────────────────▼────────────────┐          ┌──────────────────────────────────┐
 │    llmops.promotion_requests     │ 1:N      │    llmops.promotion_approvals    │
 ├──────────────────────────────────┼──────────┤──────────────────────────────────┤
 │ id: UUID (PK)                    │          │ id: UUID (PK)                    │
 │ policy_id: UUID (FK)             │          │ promotion_id: UUID (FK CASCADE)  │
 │ artifact_type, artifact_id       │          │ approver_id: VARCHAR(128)        │
 │ candidate_version: VARCHAR(64)   │          │ decision: VARCHAR ("APPROVED"..) │
 │ scope, tenant_id                 │          │ reason: TEXT                     │
 │ evaluation_run_id: VARCHAR(FK)   │          │ approved_at: TIMESTAMPTZ         │
 │ idempotency_key: VARCHAR UNIQUE  │          │ details_json: JSONB              │
 │ evidence_fingerprint: VARCHAR(64)│          └──────────────────────────────────┘
 │ status: VARCHAR(32)              │
 │ details_json: JSONB              │
 └─────────────────┬────────────────┘
                   │
                   ▼ (1:N audit trail)
 ┌──────────────────────────────────┐          ┌──────────────────────────────────┐
 │  llmops.promotion_audit_events   │          │     llmops.rollback_requests     │
 ├──────────────────────────────────┤          ├──────────────────────────────────┤
 │ id: UUID (PK)                    │          │ id: UUID (PK)                    │
 │ event_type: VARCHAR(64)          │          │ artifact_type, artifact_id       │
 │ promotion_id / rollback_id       │          │ current_version, target_version  │
 │ artifact_type, artifact_id       │          │ scope, tenant_id                 │
 │ actor, decision, reason          │          │ requested_by, approved_by        │
 │ details_json: JSONB              │          │ status: VARCHAR(32)              │
 │ timestamp: TIMESTAMPTZ           │          │ created_at, completed_at         │
 └──────────────────────────────────┘          └──────────────────────────────────┘
```

---

## 3. Promotion & Rollback State Machines

### 3.1 Promotion Request State Machine

```
      [REQUESTED] ────► [CANCELLED] (Terminal)
           │
           ▼
      [VALIDATING] ───► [REJECTED] (Terminal)
           │
           ▼
      [APPROVED] ─────► [ACTIVATED] (Terminal)
           │
           ▼
      [CANCELLED] (Terminal)
```

- **Enforced Rules:**
  - `REQUESTED` $\to$ `VALIDATING` $\to$ `APPROVED` $\to$ `ACTIVATED`.
  - `ACTIVATED`, `REJECTED`, and `CANCELLED` are immutable terminal states and can never transition.

### 3.2 Rollback Request State Machine

```
      [REQUESTED] ────► [ACTIVATED] (Terminal)
           │
           ├──────────► [REJECTED] (Terminal)
           │
           └──────────► [FAILED]    (Terminal)
```

- **Rollback Target Rule:** Target version must be a previously validated and known-good version (`DEPRECATED` or `APPROVED`). Rolling back to an active version or an unapproved `DRAFT` is rejected with `BadRequestError`.

---

## 4. Evidence Fingerprinting & Precondition Validation

Deterministic evidence fingerprints are calculated over canonical JSON representations of the immutable evaluation tuple:

$$\text{EvidenceFingerprint} = \text{SHA256}\Big(\text{CanonicalJSON}\big(C_{\text{art}}, C_{\text{cfg}}, R_{\text{eval}}, C_{\text{data}}, C_{\text{gate}}, S_{\text{commit}}\big)\Big)$$

### 4.1 Strict Preconditions Enforced by `PromotionValidator`:

1. **Artifact Verification:** Candidate version exists in registry and is immutable.
2. **Lifecycle Gate:** Candidate status must permit promotion (`DRAFT`, `EVALUATING`, `APPROVED`).
3. **Evaluation Completeness:** Evaluation run must exist and be in status `COMPLETED`.
4. **Gate PASS Enforcement:** Gate evaluation decision must be `PASS`. Rejects `FAIL`.
5. **Sample Size Discipline ($N \ge 30$):** Rejects any evaluation outcome with `INSUFFICIENT_DATA`.
6. **Checksum Integrity:** Candidate checksum, variant configuration checksum, dataset checksum, and gate policy checksum must match evaluation manifest.
7. **Commit Binding:** Runtime commit SHA matches the evaluation reproducibility manifest.
8. **RBAC Matrix:** Platform Admin for Global and Tenant promotions; Tenant Admin strictly for their own tenant; Members and Viewers strictly forbidden (`403 Forbidden`).

---

## 5. Dual-Approval & Two-Person Separation

For sensitive global and tenant policies:
- **Approval Mode:** `DUAL_APPROVAL` requires $\ge 2$ distinct authorized reviewer decisions before activation.
- **Two-Person Separation:** If `require_two_person_separation = True` or `DUAL_APPROVAL`, the requester **cannot approve their own promotion request** (`Self-approval is forbidden`).
- **Duplicate Prevention:** A single reviewer cannot submit multiple approval decisions on the same promotion request (`ConflictError`).

---

## 6. Dangerous Concurrency Race Verification

### Real PostgreSQL Concurrency Proof

Under high-concurrency race conditions where two administrators simultaneously attempt to promote competing candidate versions ($v2$ and $v3$) for the same artifact:

1. Both transactions acquire row-level locks via `with_for_update()`.
2. PostgreSQL transaction isolation and partial unique index `uq_active_model_version` (`WHERE status = 'ACTIVE'`) serialize the updates:
   - Worker 1 successfully updates $v1 \to \text{DEPRECATED}$ and $v2 \to \text{ACTIVE}$.
   - Worker 2's concurrent execution either conflicts on locked rows or is serialized cleanly.
3. **Post-Condition Check:** Database invariant verification against live PostgreSQL confirmed:
   - **Active Count:** Exactly **1** version in status `ACTIVE`.
   - **Dual-Active States:** **0** rows.
   - **Audit Trail:** Both promotion attempts and activation records are preserved in `llmops.promotion_audit_events`.

---

## 7. Operational API Surface

Mounted at `/api/v1/llmops`:

| Method | Endpoint | Description | Auth / Scope |
|---|---|---|---|
| `POST` | `/promotions` | Submit governed promotion request | Admin (Global / Tenant) |
| `GET` | `/promotions` | List promotion requests (paginated) | Admin / Tenant-isolated |
| `GET` | `/promotions/{id}` | Get single promotion request | Admin / Tenant-isolated |
| `POST` | `/promotions/{id}/approve` | Review & approve promotion (triggers atomic activation on pass) | Authorized Reviewer |
| `POST` | `/promotions/{id}/reject` | Review & reject promotion | Authorized Reviewer |
| `POST` | `/promotions/{id}/cancel` | Cancel pending promotion request | Requester / Admin |
| `POST` | `/rollbacks` | Execute version rollback to historical target | Admin (Global / Tenant) |
| `GET` | `/rollbacks` | List rollback history (paginated) | Admin / Tenant-isolated |
| `GET` | `/rollbacks/{id}` | Get rollback request details | Admin / Tenant-isolated |

---

## 8. Verification & Test Evidence

### 8.1 LLMOps Subsystem Tests (`pytest tests/llmops/`)
```
============================ 147 passed in 15.14s =============================
```

- **Phase 7.1 Telemetry & Privacy:** 31 tests passed
- **Phase 7.2 Governance Registries:** 13 tests passed
- **Phase 7.3 & 7.3R Experiments & Evals:** 44 tests passed
- **Phase 7.4 & 7.5 Analytics & API:** 24 tests passed
- **Phase 7.6 Alerting & SLOs:** 15 tests passed
- **Phase 7.7 Promotion & Rollback Governance:** 20 tests passed
  - `test_governance_contracts.py` (5 tests)
  - `test_governance_validator.py` (4 tests)
  - `test_governance_postgres.py` (6 integration tests)
  - `test_governance_api.py` (5 API integration tests)

### 8.2 Full Repository Regression Run
```
====================== 701 passed, 23 skipped in 54.62s =======================
```

### 8.3 Static Analysis & Secret Safety
- `ruff check aegisai tests`: **All checks passed (0 errors)**
- `ruff format --check aegisai tests`: **254 files formatted**
- `mypy aegisai`: **Success: no issues found in 144 source files**
- **Secret Safety Audit:** Automated inspection across `llmops.promotion_requests`, `llmops.promotion_approvals`, `llmops.rollback_requests`, `llmops.promotion_audit_events`, and all API JSON responses confirmed **zero raw API keys, bearer tokens, or plaintext credentials**.

---

## 9. Conclusion & Readiness

Phase 7.7 is complete, verified, and adheres strictly to all governance boundaries and non-bypassable database invariants.

READY FOR 7.8
