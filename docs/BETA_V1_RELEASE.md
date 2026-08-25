# AegisAI — Development Beta v1 Release Notes

**Version:** `v0.1.0-beta.1`  
**Classification:** Development Beta v1 — Live Path Verified  
**Date:** August 25, 2026

---

## 1. Verified in Beta v1

The core agent and RAG platform has been verified across 385 automated tests, including live end-to-end execution with zero test doubles:

* **Authentication & Boundaries:** Production OAuth2/OIDC JWT & JWKS token verification with algorithm allowlisting, header spoofing rejection when `APP_ENV=production`, and strict tenant isolation.
* **Production RAG Subsystem:**
  * Dense vector indexing via local BGE embeddings (`BAAI/bge-small-en-v1.5`, 384-dim).
  * Full-Text Search (FTS) in PostgreSQL 16 with Reciprocal Rank Fusion (RRF).
  * Cross-Encoder semantic reranking (`BAAI/bge-reranker-v2-m3`) with explicit fallback governance.
  * Deterministic citation integrity and hallucination/grounding classification.
* **Agent Runtime & Governance:**
  * Explicit, deterministic state machine loop (`thinking` $\rightarrow$ `tool_validating` $\rightarrow$ `tool_authorizing` $\rightarrow$ `tool_executing` $\rightarrow$ `evaluating_limits` $\rightarrow$ `finalizing`).
  * In-loop asynchronous lease heartbeat renewal prior to each reasoning model call.
  * Role-based tool authorization and argument validation.
  * Action-based run cancellation endpoint (`POST /api/v1/agents/runs/{run_id}/cancel`).
* **Persistence & Recovery:**
  * Complete trajectory persistence in PostgreSQL (`agent_runs`, `agent_steps`, `tool_executions`).
  * Database-level idempotency via unique `(tenant_id, idempotency_key)` constraints.
  * Atomic lease-based stale run recovery with optimistic locking (5 concurrent race invariants verified).
* **Evaluation & Operations:**
  * Versioned evaluation benchmark runner with deterministic and model-backed scoring.
  * Automated backup and restore verification utility (`scripts/db_backup_restore.py`) with SHA-256 checksums.
  * GitHub Actions CI workflows for static analysis, unit tests, and PostgreSQL integration.

---

## 2. Known Limitations & Operational Boundary

* **Scale & Throughput:** Current architecture is optimized for correctness and deterministic safety; high-concurrency throughput is not benchmarked for public multi-tenant load.
* **Model Rate Limits:** Free-tier model endpoints (`nvidia/nemotron-3.5-lightning:free`) are subject to upstream OpenRouter provider availability.
* **Execution Latency:** Live Cross-Encoder inference executes locally on CPU; GPU acceleration is recommended for high-volume deployments.
* **Background Worker Decoupling:** Ingestion and execution currently execute within the API service lifecycle; distributed queue workers (Celery/Temporal) are deferred to production scaling.
* **External IdP Deployment:** Token verification is fully verified against OIDC/JWKS standards; operational integration requires wiring the specific enterprise IdP JWKS URL.
