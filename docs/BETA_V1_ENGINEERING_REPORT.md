# AegisAI — Beta v1 Engineering & Architecture Report

**Version:** `v0.1.0-beta.1`  
**Commit SHA:** `aa56a9dd523d083397f6886b110dd824b3444f33`  
**Classification:** Development Beta v1 — Live Path Verified  
**Date:** August 25, 2026

---

## 1. System Architecture Overview

AegisAI is a multi-tenant enterprise intelligence platform engineered without framework wrappers (e.g. LangChain), providing explicit, verifiable implementations across six core AI capabilities.

```
┌────────────────────────────────────────────────────────────────────────────┐
│                             CLIENT LAYER                                   │
│            Next.js 14 Web Console (TypeScript + Strict Typing)             │
└─────────────────────────────────────┬──────────────────────────────────────┘
                                      │ REST
                                      ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                           API GATEWAY (FastAPI)                            │
│  ├── RequestIDMiddleware (X-Request-ID propagation)                        │
│  ├── RequestLoggingMiddleware (Structured JSON logging & redaction)        │
│  └── CORSMiddleware & Typed Error Handlers                                 │
└─────────────────────────────────────┬──────────────────────────────────────┘
                                      │
                                      ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                    AUTHENTICATION BOUNDARY (JWT/JWKS)                      │
│  ├── Production Mode: Bearer JWT verification against standard OIDC JWKS   │
│  │   (RS256/HS256 allowlist, algorithm 'none' rejected, exp/iss enforced)  │
│  └── Development Mode: Fallback headers explicitly rejected in production  │
└─────────────────────────────────────┬──────────────────────────────────────┘
                                      │ AuthenticatedIdentity
                                      ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                        AGENT SERVICE & RUNTIME                             │
│  ├── Idempotency Engine (PostgreSQL unique constraints)                    │
│  ├── Lease Ownership & In-Loop Heartbeat Renewal                           │
│  ├── AgentExecutionEngine (Explicit 11-status State Machine Loop)          │
│  ├── ToolExecutor (Role-based authorization & Pydantic schema validation)  │
│  └── ModelGateway (OpenRouter provider, retry backoff, cost tracking)      │
└──────────────────┬──────────────────────────────────────┬──────────────────┘
                   │                                      │
                   ▼                                      ▼
┌──────────────────────────────────────┐  ┌──────────────────────────────────┐
│            RAG SUBSYSTEM             │  │       POSTGRESQL 16 + PGVECTOR   │
│  ├── Local Dense Embedding           │  │  ├── tenants (Isolation)         │
│  │   (BAAI/bge-small-en-v1.5, 384d)  │  │  ├── documents & document_chunks │
│  ├── Full-Text Search (tsvector+GIN) │  │  ├── agent_runs (Lease+Metrics)  │
│  ├── Reciprocal Rank Fusion (RRF)    │  │  ├── agent_steps (Trajectory)    │
│  ├── Semantic Cross-Encoder Reranker │  │  └── tool_executions (Audit)     │
│  │   (BAAI/bge-reranker-v2-m3)       │  └──────────────────────────────────┘
│  └── Deterministic Citation Verifier │
└──────────────────────────────────────┘
```

---

## 2. Core Subsystem Deep Dives

### A. Authentication & Tenant Isolation
* **Boundary Principle:** Authentication resolves upstream into an immutable `AuthenticatedIdentity` containing `tenant_id`, `user_id`, and `primary_role`.
* **Zero Secret Leakage:** Redaction filters strip bearer tokens, API keys, and sensitive payload parameters from structured telemetry.
* **Spoofing Resistance:** Development headers (`X-Tenant-ID`) raise `HTTP 401 Unauthorized` when `APP_ENV=production`.

### B. Enterprise Hybrid RAG Subsystem
* **Dual-Channel Retrieval:** Combines cosine similarity over 384-dimensional dense vectors with PostgreSQL full-text search.
* **Reciprocal Rank Fusion:**
  $$RRF(d) = \sum_{m \in \{\text{dense}, \text{fts}\}} \frac{1}{60 + r_m(d)}$$
* **Cross-Encoder Semantic Reranking:** Computes deep passage relevance without heuristic degradation (`allow_heuristic_fallback=False` in production).
* **Citation Integrity:** Answers are parsed and validated against retrieved quote snippets before emission.

### C. Agent Execution Engine & State Machine
* **Lifecycle Transitions:** Bounded progression through `received` $\rightarrow$ `validating` $\rightarrow$ `thinking` $\rightarrow$ `tool_validating` $\rightarrow$ `tool_authorizing` $\rightarrow$ `tool_executing` $\rightarrow$ `tool_succeeded` $\rightarrow$ `evaluating_limits` $\rightarrow$ `finalizing` $\rightarrow$ `completed`.
* **Governance Limits:** Dynamic bounds on maximum iterations, tool calls, token usage, and cumulative cost.
* **Cancellation:** `POST /api/v1/agents/runs/{run_id}/cancel` allows operators to signal termination idempotently.

### D. Lease Reliability & Stale Run Recovery
* **Ownership Invariant:** Every active run holds a lease (`owner_id`, `heartbeat_at`, `lease_timeout_seconds`).
* **In-Loop Heartbeat:** The engine triggers an asynchronous heartbeat callback prior to every model reasoning dispatch.
* **Atomic Reconciliation:** Stale runs with expired leases are transitioned to `failed` using conditional PostgreSQL `UPDATE` queries with optimistic concurrency:
  $$\text{UPDATE agent\_runs SET status='failed' WHERE id=:id AND status='running' AND heartbeat\_at < :cutoff}$$

---

## 3. Verification & Evidence Matrix

| Dimension | Scope | Verification Evidence |
|---|---|---|
| **Deterministic Unit Tests** | 385 tests | In-memory providers, state machine invariants, token parsing, pricing calculators |
| **PostgreSQL Integration** | Real DB | ACID transactions, foreign key cascades, unique idempotency constraints |
| **Concurrency & Races** | 50 concurrent races | 5 atomic lease reconciliation races verified under simultaneous execution |
| **Security & Adversarial** | Adversarial suite | Prompt injection resistance, unauthorized tool calls, cross-tenant isolation |
| **AI Evaluation Framework** | Versioned benchmark | Deterministic gold sets, regression scoring, metric comparators |
| **Live OpenRouter E2E** | Live API | Real model generation (`nvidia/nemotron-3.5-lightning:free`) with local BGE embeddings & Cross-Encoder |

---

## 4. Beta Exit Criteria (Operational Gate)

To exit the Beta Operations phase into Production Readiness, the system must achieve:
1. **Zero P0/P1 Security Vulnerabilities:** No cross-tenant data leakage or authentication bypass.
2. **Persistence Integrity:** 100% trajectory recording consistency across all completed and terminated runs.
3. **Stale Recovery Verification:** Zero un-reconciled orphan runs during worker restarts or process terminations.
4. **Reliability:** $>99\%$ agent run completion rate on well-formed enterprise tasks.
5. **Operational Drills:** Successful execution of backup and restore verification drill on live staging data.
