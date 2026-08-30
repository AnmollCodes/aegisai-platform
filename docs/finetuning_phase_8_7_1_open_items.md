# Phase 8.7.1 Open Items & Roadmap Tracking

**Current Phase:** 8.7.1R (Principal Adversarial Review of Dataset API)  
**Status:** COMPLETE (Verdict: PASS WITH DOCUMENTED LIMITATIONS)  
**Next Gate:** 8.7.2 (Training Job Submission & Retrieval API)  

---

## 1. Phase 8.7 Sub-Phase Progress

| Sub-Phase | Scope / Deliverable | Status | Tests | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **8.7.0** | TrainingOps API Gateway High-Level Design (HLD) | ✅ COMPLETE | N/A | Architecture, threat model, RBAC matrix |
| **8.7.0S** | Low-Level Design (LLD) & Interface Audit | ✅ COMPLETE | N/A | Full interface mapping, Pydantic contracts |
| **8.7.1** | Dataset API Vertical Slice Implementation | ✅ COMPLETE | 32 new | 7 REST endpoints |
| **8.7.1R** | **Dataset API Adversarial Audit & Review** | ✅ **COMPLETE** | **70 API tests** | 35-vector security attack matrix |
| **8.7.2** | Training Job Submission & Retrieval API | 🟡 NEXT | TBD | Gated on 8.7.1R sign-off |
| **8.7.2R** | Job Submission Adversarial Audit | ⏳ QUEUED | TBD | Gated on 8.7.2 sign-off |
| **8.7.3** | Checkpoint, Artifact & Operational Control API | ⏳ QUEUED | TBD | Gated on 8.7.2R sign-off |
| **8.7.3R** | Checkpoint/Artifact Adversarial Audit | ⏳ QUEUED | TBD | Gated on 8.7.3 sign-off |
| **8.7.4** | Live E2E Integration & Performance Verification | ⏳ QUEUED | TBD | Gated on 8.7.3R sign-off |
| **8.7.4R** | Phase 8.7 Final Security & Compliance Audit | ⏳ QUEUED | TBD | Full gateway sign-off |

---

## 2. Invariants & Guardrails Carried Forward

1. **Zero Database Migrations:**
   - No migration beyond `0012` is allowed. The database schema in Migration `0011` and `0012` satisfies all requirements for Phase 8.7.
2. **Deterministic Checksum Provenance:**
   - Checksums remain deterministic SHA-256 (`content_identity_sha256`, `materialization_sha256`, `manifest_sha256`).
3. **No Internal Path Disclosure:**
   - Abstract URIs must be returned in public API payloads (e.g. `datasets/...` or `artifacts/...`). Host disk directories (`E:\...`, `/tmp/...`) are strictly forbidden in public contracts.
4. **Strict Tenant Authority:**
   - Multi-tenant query isolation must filter on `tenant_id` from the authenticated security context, never from client-supplied parameters.
5. **Zero Suspicious Identifiers:**
   - Zero occurrences of `TrpZ` across all new code, schemas, tests, and documentation.
