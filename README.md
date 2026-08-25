# =============================================================================
# AegisAI — README
# =============================================================================

<div align="center">
  <h1>🛡️ AegisAI</h1>
  <p><strong>Enterprise Agent Intelligence Platform</strong></p>
  <p>
    RAG · Tool-using Agents · AI Evaluation · Safety Guardrails · LLMOps
  </p>
  <p>
    <img alt="Python" src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white">
    <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white">
    <img alt="PostgreSQL" src="https://img.shields.io/badge/PostgreSQL-16+pgvector-336791?logo=postgresql&logoColor=white">
    <img alt="Tests" src="https://img.shields.io/badge/Tests-400+%20Passing-brightgreen">
    <img alt="Status" src="https://img.shields.io/badge/Status-Development%20Beta%20v1-blue">
  </p>
</div>

---

## What is AegisAI?

AegisAI is an **enterprise agent intelligence platform** built to demonstrate production-grade engineering across six AI capabilities:

| Capability | Description | Status |
|-----------|-------------|--------|
| **RAG Subsystem** | Hybrid Dense (BGE) + FTS (PostgreSQL) + RRF + Cross-Encoder Reranking | ✅ Verified |
| **Agent Runtime** | Bounded state machine loop, tool governance, lease-based heartbeat recovery | ✅ Verified |
| **Authentication** | Production OAuth2/OIDC JWT + JWKS verification + strict tenant isolation | ✅ Verified |
| **Persistence & Audit** | PostgreSQL ACID persistence, DB-level idempotency, step trajectory logs | ✅ Verified |
| **Evaluation Framework** | Automated quality benchmarking, deterministic gold sets, regression gates | ✅ Verified |
| **Reliability & Recovery** | Lease-heartbeat recovery, atomic stale run reconciliation, cancellation API | ✅ Verified |

**This is not a LangChain wrapper.** Core mechanisms (agent loop, retriever, tool registry, guardrail pipeline, evaluation runner, tracing) are built explicitly so every engineering decision can be explained.

---

## Architecture

```
                        ┌─────────────────┐
                        │  Next.js Web    │  apps/web (TypeScript)
                        │  Console        │
                        └────────┬────────┘
                                 │ REST
                                 ▼
              ┌──────────────────────────────────────────┐
              │  FastAPI Application                      │
              │  ├── RequestIDMiddleware                  │
              │  ├── RequestLoggingMiddleware             │
              │  └── CORSMiddleware                       │
              │                                           │
              │  /api/v1/agents/runs          (POST/GET)  │
              │  /api/v1/agents/runs/{id}/cancel   (POST) │
              │  /api/v1/rag/search           (POST)      │
              │  /health   /ready             (GET)       │
              └─────────────────┬────────────────────────┘
                                │
              ┌─────────────────▼────────────────────────┐
              │  get_current_identity()  [Auth Boundary]  │
              │  ├── Production: Bearer JWT → JWKS/HMAC  │
              │  └── Development: X-Tenant-ID fallback    │
              │      (blocked when APP_ENV=production)    │
              └─────────────────┬────────────────────────┘
                                │ AuthenticatedIdentity
                                ▼
              ┌─────────────────────────────────────────┐
              │  AgentService                            │
              │  ├── Idempotency check (DB-level unique)│
              │  ├── record_run_created (lease + owner) │
              │  ├── AgentExecutionEngine.run()          │
              │  │   ├── in-loop heartbeat before model  │
              │  │   ├── ModelGateway (OpenRouter/Retry) │
              │  │   └── ToolExecutor (Registry/Auth)    │
              │  └── record_run_completed                │
              └──────────┬────────────────────┬─────────┘
                         │                    │
         ┌───────────────▼──────┐   ┌─────────▼──────────────┐
         │  RAGPipeline         │   │  PostgreSQL 16         │
         │  ├── LocalEmbedding  │   │  + pgvector            │
         │  │   (BGE-small-en)  │   │  ├── tenants           │
         │  ├── PGVectorStore   │   │  ├── agent_runs        │
         │  └── CrossEncoder    │   │  ├── agent_steps       │
         │      Reranker        │   │  ├── tool_executions   │
         └──────────────────────┘   │  └── documents         │
                                    └────────────────────────┘
```

---

## Build Status & Milestones

| Milestone | Scope | Status |
|-----------|-------|--------|
| **Phase 0–3.5** | Core Foundation, Database, PGVector RAG, Cross-Encoder | ✅ Verified |
| **Phase 4.1–4.5** | Agent Runtime, Tool Registry, PostgreSQL Persistence | ✅ Verified |
| **Phase 4.6** | Adversarial Security Hardening (50-race concurrency, prompt injection) | ✅ Verified |
| **Phase 4.7** | AI Quality Evaluation Benchmark & Regression Framework | ✅ Verified |
| **Phase 5.1A** | Production JWT/JWKS Auth Boundary & Header Spoofing Resistance | ✅ Verified |
| **Phase 5.2** | Lease-Heartbeat Stale Run Recovery (5 PostgreSQL atomic race tests) | ✅ Verified |
| **Beta Closure** | Cancel Endpoint, In-Loop Heartbeat, CI/CD, Backup Utilities | ✅ Verified |
| **Live Staging** | Live OpenRouter E2E Generation & Real RAG Execution | ✅ Verified |

---

## Verified in Beta v1

* **Real JWT/JWKS Authentication:** Strict production bearer verification, algorithm allowlisting, header spoofing rejection when `APP_ENV=production`.
* **Multi-Tenant Isolation:** Tenant boundary enforcement at database and retrieval layers.
* **Production RAG Pipeline:** Local dense embedding (`BAAI/bge-small-en-v1.5`), PostgreSQL 16 + `pgvector`, Full-Text Search with Reciprocal Rank Fusion (RRF), Cross-Encoder reranking (`BAAI/bge-reranker-v2-m3`).
* **Agent Execution Engine:** Explicit bounded state machine with model reasoning loop, tool governance, role authorization, and argument schema enforcement.
* **Lease-Based Reliability:** In-loop lease heartbeat renewal and optimistic concurrency stale run recovery.
* **Cancellation & Idempotency:** Tenant-scoped action-based cancellation endpoint and database-level idempotency constraints.
* **Persistence & Audit:** PostgreSQL ACID persistence of runs, steps, and tool executions.
* **Evaluation Framework:** Deterministic and model-backed quality benchmarks with regression gating.
* **CI/CD & Operations:** GitHub Actions workflow matrix and automated backup/restore verification script with SHA-256 checksums.

---

## Known Limitations

* **Scale & Concurrency:** Current version is optimized for correctness and safety; capacity is not benchmarked for public multi-tenant volume.
* **Free Model Availability:** Free-tier model endpoints are subject to upstream OpenRouter rate limits.
* **Synchronous Workloads:** Ingestion and agent execution run within the API request lifecycle; background distributed worker queues (e.g. Celery/Temporal) are deferred to production scaling.
* **External IdP Deployment:** Token verification is fully implemented for OIDC/JWKS; wiring a live external IdP (Auth0/Cognito) requires setting the production JWKS URL.

---

## Engineering Principles

1. **No fake functionality** — no mocks in production paths, no hardcoded responses
2. **No secrets in code** — all config via environment variables
3. **AI output is untrusted** — validate all model-generated data before use
4. **Explicit architecture** — agent loop, retriever, guardrails are readable code, not black-box frameworks
5. **Observability from day one** — every AI call traced with request ID, model, tokens, cost
6. **Testing is first-class** — unit, integration, API, security tests per phase
7. **Typed throughout** — Pydantic + mypy strict (Python), TypeScript strict + Zod (frontend)
8. **No silent failures** — structured errors with HTTP status, error code, request ID

---

## License

Proprietary — AegisAI portfolio project.

