# AegisAI LLMOps Phase 7.5 — Operational Read API Report

## Executive Summary

Phase 7.5 establishes the **Authenticated, Tenant-Safe Operational Read API Layer** over the verified Phase 7.4 analytics rollup engine.
The API strictly serves operational metrics from pre-aggregated, typed first-class PostgreSQL rollups (`llmops.rollups`) without performing ad-hoc aggregation over raw spans (`llmops.spans`), preventing high-cost table scans during dashboard and operational queries.

All endpoints strictly enforce:
1. **Cryptographic Identity Verification**: Extracts `AuthenticatedIdentity` from OAuth2/OIDC JWT tokens.
2. **Tenant Scoping & Anti-Spoofing**: Enforces that tenant users can only access their authenticated organization's rollups. `X-Tenant-ID` or request params targeting foreign organizations return `403 Forbidden`.
3. **No-Computation Invariant**: Routers contain **zero SQL queries, zero percentile calculations, and zero cost aggregation logic**; they delegate directly to `LLMOpsAnalyticsService`.
4. **Statistical Discipline ($N \ge 30$)**: Insufficient sample sizes ($N < 30$) strictly surface `is_percentile_sample_valid = False` with `None` percentiles, distinguishing 0 from unknown and insufficient data.
5. **Time Window Guardrails**: Prevents excessive query ranges with configuration-driven limits (`llmops_max_query_window_days = 90`) and validates timezone-aware UTC bounds ($start < end$).

---

## Architectural Data Flow

```
┌────────────────────────────────────────────────────────────────────────┐
│                        AUTHENTICATED CLIENT                            │
│           (HTTP GET Request + Bearer <OAuth2/OIDC JWT>)                │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│               FASTAPI INGRESS & AUTH DEPENDENCY INJECTION              │
│       - aegisai.auth.dependencies.get_current_identity                 │
│       - Cryptographic signature & claims verification                  │
│       - Produces immutable AuthenticatedIdentity                       │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│               LLMOPS OPERATIONAL ROUTER (/api/v1/llmops)               │
│       - Scope Resolution (_validate_and_resolve_scope)                 │
│       - Time Range & Max Window Validation (_validate_time_window)     │
│       - Parameter Validation (granularity, filters, pagination)        │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     LLMOPS ANALYTICS SERVICE                           │
│                 (aegisai.llmops.analytics.service)                     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                    LLMOPS ANALYTICS REPOSITORY                         │
│               - Parameterized SQL over llmops.rollups                  │
│               - Zero raw span scans for summary queries                │
│               - First-Class Typed Column Filtering                     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                       TYPED RESPONSE SERIALIZATION                     │
│               - CostSummaryResponse, LatencySummaryResponse            │
│               - ReliabilitySummaryResponse, ProvidersResponse          │
│               - ModelsResponse, ToolsResponse, RAGSummaryResponse      │
│               - GuardrailSummaryResponse, CombinedSummaryResponse      │
└────────────────────────────────────────────────────────────────────────┘
```

---

## Endpoint Specifications

All endpoints are mounted under `/api/v1/llmops`:

| HTTP Method | Path | Summary | Auth Role | Description |
|---|---|---|---|---|
| `GET` | `/health` | LLMOps Health | Public | Subsystem operational status and server UTC timestamp |
| `GET` | `/summary` | Combined Overview | Member / Admin | Consolidated overview covering cost, latency, reliability, RAG, and guardrails |
| `GET` | `/cost` | Cost Analytics | Member / Admin | Aggregated known, estimated, reconciled costs and token consumption |
| `GET` | `/latency` | Latency Analytics | Member / Admin | Latency percentiles (p50..p99) and stage breakdowns with $N \ge 30$ sample guards |
| `GET` | `/reliability` | Reliability Analytics | Member / Admin | Execution success, failure, 429, 5xx, timeout, and fallback rates |
| `GET` | `/providers` | Provider Health | Member / Admin | Paginated per-provider operational metrics and SLA rates |
| `GET` | `/models` | Model Health | Member / Admin | Paginated model health preserving requested vs actual models independently |
| `GET` | `/tools` | Tool Health | Member / Admin | Paginated tool invocation counts, errors, and authorization denies |
| `GET` | `/rag` | RAG Health | Member / Admin | RAG stage latency percentiles, chunk averages, and citation validity |
| `GET` | `/guardrails` | Guardrail Telemetry | Member / Admin | Observational security block counts and DLP findings |

---

## Security & Tenant Authorization Model

### Role Hierarchy & Scope Resolution

1. **Tenant Member / Viewer (`role = "member" | "viewer"`)**:
   - Authorized **only** for their verified `identity.tenant_id`.
   - Any query attempting `scope="global"` returns `403 Forbidden` (`Forbidden: tenant members are not authorized to query platform-wide metrics.`).
   - Any attempt to query a foreign `tenant_id` returns `403 Forbidden` (`Forbidden: cannot access operational analytics for another organization.`).
   - Forged headers (e.g. `X-Tenant-ID`) are ignored when Bearer JWT is present.

2. **Tenant Admin / Platform Admin (`role = "admin" | "operator"`)**:
   - Authorized to query specific `tenant_id` or platform-wide aggregates (`scope="global"`).
   - Global queries aggregate only pre-computed anonymous rollups without exposing raw cross-tenant identifiers or private payloads.

---

## Statistical & Semantic Guarantees

1. **Zero vs Unknown vs Insufficient Data**:
   - **Zero ($0$)**: True observed metric count is zero (e.g., `sample_count = 0`, `failure_count = 0`).
   - **Unknown**: Cost for unpriced / free-tier model invocations is explicitly tracked in `unknown_cost_count` and is never coerced to `$0.00`.
   - **Insufficient Data ($N < 30$)**: When sample size is below 30, `is_percentile_sample_valid = False` and `p50_ms / p90_ms / p95_ms / p99_ms = None`.
2. **Model Identity Non-Synthesis**:
   - `requested_model` and `actual_model` are preserved independently in `ModelSummaryItem`.
   - When the actual executed model is unexposed by the upstream provider, `actual_model` remains `None`.

---

## Verification & Test Results

### Test Execution Summary

```
============================= test session starts =============================
platform win32 -- Python 3.11.9, pytest-9.1.1, pluggy-1.6.0
rootdir: E:\AegisAI\services\api
configfile: pyproject.toml
plugins: anyio-4.14.2, Faker-40.37.0, asyncio-1.4.0, cov-7.1.0

collected 680 items

tests/agent/ ...                                                         [ 23%]
tests/guardrails/ ...                                                    [ 46%]
tests/llmops/test_analytics_api.py ...............                       [ 48%]
tests/llmops/test_analytics_contracts.py .........                       [ 50%]
tests/llmops/test_analytics_postgres.py ........                         [ 51%]
tests/llmops/test_collector.py ....                                      [ 52%]
tests/llmops/test_contracts.py .....                                     [ 52%]
tests/llmops/test_evals_audit.py ...........................             [ 56%]
tests/llmops/test_evals_contracts.py .....                               [ 57%]
tests/llmops/test_evals_postgres.py .....                                [ 58%]
tests/llmops/test_postgres_integration.py .....                          [ 58%]
tests/llmops/test_privacy.py .......                                     [ 60%]
tests/llmops/test_registries.py .......                                  [ 61%]
tests/llmops/test_registry_postgres.py ......                            [ 61%]
tests/rag/ ...                                                           [ 79%]
tests/security/ ...                                                      [ 82%]
tests/test_auth_jwt.py ... test_ready.py                                 [100%]

====================== 657 passed, 23 skipped in 47.83s =======================
```

### Static Analysis & Type Checking

- **Ruff Linter**: `ruff check aegisai tests` $\to$ **All checks passed!**
- **Ruff Formatter**: `ruff format --check aegisai tests` $\to$ **234 files already formatted!**
- **Mypy Type Checker**: `mypy aegisai` $\to$ **Success: no issues found in 132 source files!**

---

## Final Gate Verdict

```
================================================================================
                               FINAL GATE VERDICT
================================================================================
  [✅] Phase 7.5 Implementation: COMPLETE
  [✅] Authenticated Operational Read APIs: IMPLEMENTED (/api/v1/llmops/*)
  [✅] Tenant Authorization & Spoofing Protection: VERIFIED
  [✅] Zero-Computation in Routers (Delegated to Service): ENFORCED
  [✅] Direct Rollup Querying (Zero Raw Span Scans): VERIFIED
  [✅] Statistical Discipline (N < 30 -> None, N >= 30 -> Valid): VERIFIED
  [✅] Time Window Validation & Max Bounds Guard: VERIFIED
  [✅] Secret Audit: 0 SECRETS EXPOSED
  [✅] LLMOps Test Suite: 103 PASSED, 0 FAILED
  [✅] Repository Regression Suite: 657 PASSED, 23 SKIPPED, 0 FAILED
  [✅] Static Analysis (Ruff & Mypy): 100% CLEAN
================================================================================

READY FOR 7.6
```
