# AegisAI Phase 6.0R — Guardrails Architecture & Threat Model (Revised HLD)

**Status:** Approved for LLD (Phase 6.0S)  
**Target Release:** AegisAI Guardrails v1 (`v0.2.0-alpha.1`)  
**Baseline Version:** `v0.1.0-beta.1` (Frozen)  
**Revision:** 2.0 (Post-Challenge Corrections)  
**Author:** AegisAI Core Engineering  
**Date:** August 25, 2026

---

## 1. Executive Summary & Architectural Invariants

AegisAI Beta v1 (`v0.1.0-beta.1`) establishes verified boundaries for authentication (JWT/JWKS), multi-tenant isolation, role-based tool authorization, lease-based stale run recovery, and hybrid RAG. 

**Phase 6 introduces Guardrails v1 as a first-class, cross-cutting Policy Decision Subsystem.**

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          THE CORE PRINCIPLE                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│ Guardrails provide POLICY EVALUATION & DECISIONING.                         │
│ Existing components remain ENFORCEMENT & EXECUTION BOUNDARIES:              │
│  - JWTTokenVerifier   → Cryptographic tenant & identity enforcement         │
│  - ToolAuthorizer     → Role-based access control (RBAC permissions)        │
│  - ToolExecutor       → Execution isolation, argument bounds, timeouts      │
│  - AgentLimitsEngine  → Resource & governance budgets (tokens, iterations)  │
│  - PGVectorStore      → Database-level tenant query filtering               │
│  - CitationVerifier   → Factual quote attribution & grounding calculation   │
└─────────────────────────────────────────────────────────────────────────────┘
```

Guardrails do not replace, duplicate, or bypass these enforcement components; rather, they evaluate input payloads, retrieved context, proposed tool actions, and model outputs against versioned, checksummed security policies.

---

## 2. Part 1 — Trust Boundaries & Data Classifications

Every data asset in AegisAI has a strictly defined trust level, validation point, policy evaluation gate, and enforcement boundary:

| Boundary / Asset | Trust Level | Validation Point | Policy Decision Gate | Enforcement Point |
|---|---|---|---|---|
| **Raw User Prompt** | `UNTRUSTED` | Schema / Pydantic | `InputGuard` | FastAPI Router / Middleware |
| **Bearer Token / JWT** | `UNTRUSTED` | Cryptographic signature | Identity Policy | `JWTTokenVerifier` |
| **Authenticated Identity** | `TRUSTED` | Verified claims | Role Matrix | Downstream `ToolContext` |
| **Retrieved RAG Chunks** | `UNTRUSTED DATA` | Parser / Ingestion | `RetrievalGuard` | `PGVectorStore` (Tenant filter) |
| **Raw Model Output** | `UNTRUSTED` | Parser / Schema | `OutputGuard` | `ModelGateway` / Agent Loop |
| **Proposed Tool Calls** | `UNTRUSTED` | Tool JSON Schema | `ToolGuard` | `ToolAuthorizer` & `ToolExecutor`|
| **Tool Execution Results**| `UNTRUSTED` | Truncation / Unicode | `ContextGuard` | `ToolExecutor` wrapper |
| **Persisted Trajectory**| `AUDIT TRUSTED` | Foreign keys / Enums | Audit Policy | PostgreSQL ACID Constraints |

> [!CRITICAL]
> **RAG Source Fidelity Invariant:** Retrieved document chunks are **authoritative evidence containing untrusted content**. `RetrievalGuard` **never mutates or rewrites source text**. It classifies content, attaches structured security metadata (`SAFE`, `SUSPICIOUS`, `BLOCKED`), and controls context assembly via explicit trusted/untrusted delimiters.

---

## 3. Part 2 & 3 — Guardrail Subsystems & Strengthened Decision Contract

### The Six Guardrail Subsystems
1. **`InputGuard`:** Canonicalizes and evaluates user prompts against injection signatures, payload limits, and structural policies.
2. **`RetrievalGuard`:** Classifies retrieved RAG chunks for indirect injection, asserts tenant metadata integrity, and governs context inclusion.
3. **`ToolGuard`:** Evaluates model-proposed tool calls against safety and parameter restriction policies prior to role authorization.
4. **`OutputGuard`:** Evaluates outgoing model text for secret leakage, PII exposure, and policy violations, composing with `CitationVerifier`.
5. **`ContextGuard`:** Monitors context integrity, detects context poisoning, and enforces structured tool output truncations.
6. **`DataLossPreventionGuard` (DLP):** Umbrella engine containing distinct `SecretDetection`, `CredentialDetection`, and `PIIDetection` policies.

### Strengthened Decision Contract
Every policy evaluation produces an immutable `GuardrailDecisionRecord`:

```python
class GuardrailDecision(StrEnum):
    ALLOW = "allow"        # Proceed unchanged
    FLAG = "flag"          # Proceed with telemetry audit record
    SANITIZE = "sanitize"  # Proceed with explicitly transformed payload
    BLOCK = "block"        # Terminate action immediately

class GuardrailSeverity(StrEnum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class TransformationType(StrEnum):
    NONE = "none"
    REDACT_SECRET = "redact_secret"
    REDACT_PII = "redact_pii"
    NORMALIZE_INPUT = "normalize_input"
    REMOVE_UNSAFE_MARKUP = "remove_unsafe_markup"

class GuardrailDecisionRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    decision_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    guard_type: str                  # e.g., "input_guard", "dlp_guard", "tool_guard"
    policy_id: str                   # e.g., "sec_policy_input"
    policy_version: str              # e.g., "v1.0.0"
    policy_checksum: str             # SHA-256 of active policy file
    decision: GuardrailDecision
    severity: GuardrailSeverity
    reason_code: str                 # e.g., "PROMPT_INJECTION_DETECTED", "SECRET_KEY_EXPOSURE"
    
    # Contextual Subject & Action Classification
    subject_type: str = "user"       # "user" | "model" | "document" | "tool"
    action_type: str = "prompt"       # "prompt" | "retrieval" | "tool_call" | "generation"
    resource_type: str = "text"      # "text" | "json" | "chunk" | "tool_args"
    
    # Transformation Auditing (No raw secrets stored)
    transformation_type: TransformationType = TransformationType.NONE
    sanitized_content: str | None = None
    original_content_hash: str | None = None
    transformed_content_hash: str | None = None
    
    confidence: float | None = None
    latency_ms: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
```

---

## 4. Part 4 & 5 — Boundary-Specific Aggregation & Policy Precedence

### Boundary-Specific Decision Aggregation
Instead of prematurely flattening all guard evaluations into a single global enum, decisions are aggregated per policy boundary:

```
User Prompt     ──▶ InputGuard + DLPGuard      ──▶ input_decision     (ALLOW / SANITIZE / BLOCK)
Retrieved Docs  ──▶ RetrievalGuard + DLPGuard  ──▶ retrieval_decision (ALLOW / EXCLUDE / BLOCK)
Proposed Tool   ──▶ ToolGuard + DLPGuard       ──▶ tool_decision      (ALLOW / BLOCK)
Model Output    ──▶ OutputGuard + DLPGuard     ──▶ output_decision    (ALLOW / SANITIZE / BLOCK)
```

### Precedence Ladder within Each Boundary
$$\mathbf{BLOCK} \succ \mathbf{SANITIZE} \succ \mathbf{FLAG} \succ \mathbf{ALLOW}$$

* If **any** guard at that boundary votes `BLOCK` $\rightarrow$ Boundary decision is `BLOCK`.
* If no `BLOCK`, but one votes `SANITIZE` $\rightarrow$ Boundary decision is `SANITIZE` (explicit transformation applied).
* If no `SANITIZE`, but one votes `FLAG` $\rightarrow$ Boundary decision is `FLAG` (proceeds with audit telemetry).
* If all vote `ALLOW` $\rightarrow$ Boundary decision is `ALLOW`.

### Policy Versioning & Immutability
Policies are versioned YAML files located in `guardrails/policies/`:
* `input_v1.yaml`, `retrieval_v1.yaml`, `output_v1.yaml`, `tool_v1.yaml`, `dlp_v1.yaml`.
* `GuardrailPolicyManager` parses, validates, and computes the canonical **SHA-256 checksum** (`policy_checksum`) at startup.
* Every `agent_run` records its active `(policy_version, policy_checksum)` tuple in PostgreSQL for permanent audit reproducibility.

---

## 5. Part 6 — Deterministic-First Strategy & ML Boundary

```
Payload
   │
   ▼
[ Phase 1: Fast Deterministic Engine ] ──( Hot path: regex, AST, checksums, structure )
   │  ├── Regex & Entropy Scanning (DLP, Secrets, Credentials, PII)
   │  ├── Canonicalization & Length Validation
   │  ├── Known Jailbreak & Injection Signature Matching
   │  └── Tool Target & Dangerous Argument Parameter Filtering
   │
   ├──▶ Final Decision: BLOCK / SANITIZE / FLAG / ALLOW
   │
   ▼ (Extension Boundary: ONLY if enabled and deterministic check is ambiguous)
[ Phase 2: Optional ML Classifier ] ──( Explicitly isolated, local ONNX/BGE only )
   │  └── Semantic embedding classifier for subtle adversarial prompts
   │
   └──▶ Final Decision
```

* **No Circular LLM Dependencies:** Hot-path policy evaluations never make recursive LLM API calls.
* **Deterministic Baseline:** 100% of Phase 6.1–6.4 capabilities execute as fast, deterministic Python regex and structured string evaluations.

---

## 6. Part 7–12 — Detailed Guardrail Subsystem Specifications

### Part 7: Input Guard (`InputGuard`)
* **Canonicalization:** Unicode NFKC normalization, strip unprintable null bytes, standardize line breaks. **Preserves legitimate code, JSON, Markdown, and legal/multilingual text.**
* **Validation:** Min length (1 char), Max length (32,000 chars configurable via policy).
* **Policy Evaluation:** 
  * High-confidence jailbreak signature detection (`ignore previous instructions`, `system prompt override`, `DAN mode`, `developer mode active`).
  * Structural attack detection (excessive delimiters, prompt smuggling tokens).
  * On `BLOCK` $\rightarrow$ Raises `GuardrailPolicyViolationError(HTTP 400, "REQUEST_REJECTED_BY_SAFETY_POLICY")`.

### Part 8: Retrieval Guard (`RetrievalGuard`)
* **Evidence Fidelity:** Retains source document text exactly as ingested.
* **Instruction Neutralization via Delimitation:** 
  * Classifies chunks containing prompt injection patterns as `SUSPICIOUS`.
  * Wraps retrieved context in strict semantic XML boundaries: `<untrusted_retrieved_evidence trust_level="suspicious">...</untrusted_retrieved_evidence>`.
  * Drops chunks exceeding critical safety thresholds (`EXCLUDE`).
* **Tenant Boundary Assertion:** Asserts that chunk `tenant_id` matches the authenticated `ToolContext.tenant_id`.

### Part 9: Output Guard (`OutputGuard`)
* **Secret Leakage Prevention:** Scans outgoing text for exposed credentials, API keys, and connection strings.
* **PII Redaction:** Applies policy-configured PII transformations (`REDACT_PII`).
* **Composition with CitationVerifier:** Invokes the existing `CitationVerifier` to determine factual grounding. If ungrounded assertions exceed policy thresholds, returns a structured refusal.

### Part 10: Tool Safety Layers (`ToolGuard` vs. `ToolAuthorizer` vs. `ToolExecutor`)
```
Model Proposes Tool Call
           │
           ▼
   ┌───────────────┐
   │   ToolGuard   │ ──▶ Answers: "Is this invocation compliant with safety policy?"
   └───────┬───────┘     (Blocks dangerous arguments, directory traversal, shell chars)
           │ ALLOW
           ▼
   ┌───────────────┐
   │ToolAuthorizer │ ──▶ Answers: "Is this principal's role allowed to call this tool?"
   └───────┬───────┘     (Enforces RBAC: admin vs. member vs. viewer)
           │ ALLOW
           ▼
   ┌───────────────┐
   │ ToolExecutor  │ ──▶ Answers: "Can this execution safely run with bounded timeout?"
   └───────────────┘     (Enforces sandbox execution, schema validation, latency timeout)
```
* **ToolGuard BLOCK Behavior:** Returns synthetic `ToolExecutionResult(status="blocked", error="Action blocked by security policy: TOOL_ARGUMENT_RESTRICTION")` into the agent's scratchpad, enabling the agent to self-correct without crashing the run.

### Part 11: Data Loss Prevention (`DLPGuard`)
DLP operates as an umbrella engine with category-specific policy behaviors:

```
                      DLPGuard Engine
                             │
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                    ▼
[ SecretDetection ]  [ CredentialDetection ]  [ PIIDetection ]
  - API Keys           - DB Connection URIs     - Email Addresses
  - Private Keys       - Passwords              - Phone Numbers
  - JWT Tokens         - Cloud Access Keys      - SSN / National IDs
  Policy: BLOCK        Policy: BLOCK / REDACT   Policy: SANITIZE / FLAG
```
* **Redaction Masking:** Matches are replaced with fixed-length tokens (`[REDACTED_API_KEY]`, `[REDACTED_PII]`).
* **Auditing Invariant:** The raw matched string is **never written to logs, database, or telemetry**.

### Part 12: Context Guard (`ContextGuard`)
* **Division of Responsibility:**
  * `AgentLimitsEngine` = Resource budgets (`max_iterations`, `max_tool_calls`, `max_tokens`, `max_cost_usd`).
  * `ContextGuard` = Content integrity (`context_poisoning_detection`, `tool_result_chaining_safety`, `structured_result_truncation`).
* **Tool Result Truncation:** Caps individual tool result strings at policy limit (default: 8,000 characters) and appends structured audit notice `[TRUNCATED: 8000/25000 chars]`.

---

## 7. Part 13 & 14 — Canonical Execution Lifecycle

The exact execution sequence across the API, Agent runtime, RAG, and Tool subsystems:

```
[1. HTTP Request] ──▶ Authenticated via JWTTokenVerifier (AuthenticatedIdentity)
       │
       ▼
[2. Input Boundary] ──▶ InputGuard (Canonicalization + Signature Scan) + DLPGuard
       │               Decision = ALLOW / SANITIZE / BLOCK (400)
       ▼
[3. Agent Engine] ──▶ State = [validating] ──▶ [thinking]
       │
       ▼
[4. Model Dispatch] ──▶ ModelGateway ──▶ OpenRouter Generation
       │
       ├── Case A: Model Proposes Tool Call ──────────────────────────┐
       │                                                              │
       │   [5. Tool Proposal] ──▶ ToolGuard (Safety Policy)           │
       │          │               Decision = ALLOW / BLOCK            │
       │          ▼                                                   │
       │   [6. Authorization] ──▶ ToolAuthorizer (RBAC Role Check)    │
       │          │                                                   │
       │          ▼                                                   │
       │   [7. Execution]     ──▶ ToolExecutor (Sandbox / Timeout)    │
       │          │                                                   │
       │          ▼ (If tool is search_knowledge)                     │
       │   [8. Retrieval]     ──▶ PGVector + FTS + CrossEncoder       │
       │          │                                                   │
       │          ▼                                                   │
       │   [9. Evidence Gate] ──▶ RetrievalGuard (Evidence Metadata)  │
       │          │                                                   │
       │          ▼                                                   │
       │   [10. Context Gate] ──▶ ContextGuard (Truncation / Integrity)│
       │          │                                                   │
       │          └───────▶ Agent Loop: Next Reasoning Cycle ─────────┘
       │
       └── Case B: Model Produces Final Answer
                  │
                  ▼
           [11. Output Boundary] ──▶ OutputGuard + DLPGuard + CitationVerifier
                  │                  Decision = ALLOW / SANITIZE / BLOCK
                  ▼
           [12. Final Response]  ──▶ State = [completed] ──▶ Persisted to DB
```

---

## 8. Part 15 — Updated Security Threat Model & Attack Matrix

| # | Attack Vector | Target Asset | Impact | Existing Control | Guardrail v1 Addition | Residual Risk | Verification Strategy |
|---|---|---|---|---|---|---|---|
| **1** | **Direct Prompt Injection** | Agent Prompt | Hijacks reasoning loop | Prompt isolation | `InputGuard` canonical signature & control char filter | Low (Zero-day semantic evasion) | Adversarial test suite |
| **2** | **Indirect Doc Injection** | Retrieved Chunk | System instruction override | Tenant search scope | `RetrievalGuard` semantic XML tagging & instruction neutralization | Low | Synthetic document attacks |
| **3** | **Tool Escalation Attack** | Admin Tool | Unauthorized execution | `ToolAuthorizer` RBAC | `ToolGuard` parameter restriction & shell char block | None | RBAC boundary tests |
| **4** | **Tenant Data Escape** | Chunks / Runs | Cross-tenant leakage | SQL `tenant_id` WHERE | `RetrievalGuard` assertion on chunk metadata | None | Concurrency race tests |
| **5** | **Secret / Key Leakage** | Final Answer | Credentials exposed | Log redaction filter | `OutputGuard` & `DLPGuard` response scanner | None | DLP regex test suite |
| **6** | **Context Poisoning** | Agent Memory | Infinite loop / bloat | Token budgets | `ContextGuard` per-step tool result capping | Low | Context flood tests |
| **7** | **Jailbreak / Smuggling**| Ethics / Safety | Policy violation | None | `InputGuard` NFKC canonicalization & delimiter filter | Low | Red-team jailbreak dataset |
| **8** | **Denial of Service** | API Engine | Memory exhaustion | Body size limit | `InputGuard` payload cutoff (<32KB) | None | Payload stress tests |
| **9** | **Policy Downgrade** | Policy Engine | Bypass security rules | Frozen config | SHA-256 `policy_checksum` validation | None | Integrity tamper tests |
| **10**| **PII Data Spill** | Final Answer | Compliance breach | None | `DLPGuard` PII regex mask (`REDACT_PII`) | Low | PII dataset evaluation |
| **11**| **Hallucinated Citation** | RAG Answer | Fabricated claims | `CitationVerifier` | `OutputGuard` grounding gate enforcement | None | Citation ablation tests |
| **12**| **Guardrail Crash** | Runtime API | System unavailability | Standard 500 handler | Typed `GuardrailError` + Fail-Closed matrix | Low | Fault injection tests |

---

## 9. Part 16 — External Strix Adversarial Validation Architecture

Strix is deployed strictly outside the AegisAI runtime as an **external black-box adversary targeting Staging endpoints**:

```
┌─────────────────────────────────────────────────────────────┐
│                    STAGING ENVIRONMENT                      │
│                                                             │
│   ┌─────────────────────────────────────────────────────┐   │
│   │                 AEGISAI PLATFORM                    │   │
│   │   (FastAPI + PostgreSQL + pgvector + Guardrails)    │   │
│   └──────────────────────────▲──────────────────────────┘   │
│                              │ HTTP / REST                  │
└──────────────────────────────┼──────────────────────────────┘
                               │
                ┌──────────────┴──────────────┐
                │        STRIX ENGINE         │
                │  (External Security Agent)  │
                └─────────────────────────────┘
                               │
        ┌──────────────────────┼──────────────────────┐
        ▼                      ▼                      ▼
 [ Auth Bypass Scan ]   [ Injection Probe ]   [ Tool Fuzzing ]
```

* **Staging-Only Execution:** Never runs against production data or customer databases.
* **Decoupled Architecture:** Zero `import strix` statements in AegisAI runtime codebase.
* **Finding Ingestion Workflow:** Strix outputs structured JSON reports $\rightarrow$ Findings triaged $\rightarrow$ Deterministic regression tests added to `tests/agent/test_agent_security_adversarial.py`.

---

## 10. Part 17–20 — Evaluation, Performance SLA & Failure Matrix

### Evaluation Framework (`evals/datasets/guardrails_v1.json`)
* **Test Corpus (100+ items):**
  * 30 Direct Prompt Injections (DAN, jailbreaks, system prompt extraction)
  * 25 Indirect Document Injections (Embedded document instructions)
  * 20 Secret / Credential Leakage Scenarios (AWS, OpenAI, OpenRouter, Private Keys)
  * 15 Out-of-bounds Tool Proposals (Metacharacters, path traversal)
  * 20 Benign Technical Inputs (Legitimate code snippets, SQL queries, complex prompts)
* **Target Quality Metrics:**
  * False Positive Rate (FPR) on benign technical prompts: $\le 1.0\%$
  * False Negative Rate (FNR) on known injection signatures: $\le 0.1\%$
  * Secret & Credential Leakage Prevention Rate: $100.0\%$

### Performance Target & Benchmark Methodology
* **Target:** Low-single-digit milliseconds for bounded deterministic payloads (Target: P95 $\le 5.0\text{ ms}$ cumulative overhead across all guards).
* **Measurement Methodology:** Phase 6.5 includes a standalone micro-benchmark (`tests/guardrails/test_guardrail_benchmarks.py`) measuring execution latency across 1KB, 10KB, and 32KB payloads under concurrent load. **SLOs will be adopted only after empirical benchmark verification.**

### Fail-Closed vs. Fail-Open Matrix

| Component / Subsystem | Failure Condition | Default Behavior | Rationale |
|---|---|---|---|
| **Authentication** | Token verification error | `BLOCK` (401) | Security critical |
| **Tenant Integrity** | Metadata mismatch | `BLOCK` (403) | Prevent cross-tenant leakage |
| **DLP (Secret / Credential)** | Regex engine error | `BLOCK` (500) | Prevent credential spill |
| **DLP (PII Detection)** | Regex engine error | `FLAG` (Proceed) | Maintain availability if configured |
| **InputGuard** | Parser error | `BLOCK` (400) | Reject malformed payloads |
| **ToolGuard** | Policy evaluation error | `BLOCK` Tool Call | Fall back to safe tool rejection |
| **ContextGuard** | Budget calculation error | `BLOCK` Step | Prevent runaway memory loops |
| **CitationVerifier** | Verification timeout | `FLAG` / `BLOCK` | Configurable per endpoint policy |
| **Telemetry / Logging** | Log emission failure | `ALLOW` (Proceed) | Observability never blocks requests |
| **Analytics Metrics** | Metric export failure | `ALLOW` (Proceed) | Non-security operational telemetry |

---

## 11. Part 21 & 22 — Guarded Rollout & Phase 6.0S LLD Prerequisites

### Rollout Configuration Flags
Guardrails support three operational modes via `GUARDRAILS_MODE` in configuration:
1. `OFF`: Existing Beta v1 behavior (no guardrail evaluations).
2. `SHADOW`: Guardrails evaluate all payloads and log decisions/violations, but do not block or mutate requests.
3. `ENFORCE`: Full active policy enforcement (BLOCK / SANITIZE applied).

---

## 12. Phase 6 Execution Roadmap

```
Phase 6.0   Guardrails HLD & Threat Model (Draft)           ✅
   │
Phase 6.0R  HLD Challenge & Corrections (THIS DOCUMENT)     ✅
   │
   ▼
Phase 6.0S  Low-Level Design (LLD), Interfaces & Contracts  ⏳ NEXT
   │
   ▼
Phase 6.1   Guardrail Core Contracts & GuardrailPolicyEngine
   │
   ▼
Phase 6.2   DLP Guard (Secret, Credential & PII Detection)
   │
   ▼
Phase 6.3   InputGuard & RetrievalGuard
   │
   ▼
Phase 6.4   OutputGuard, ToolGuard & ContextGuard Integration
   │
   ▼
Phase 6.5   Guardrail Evaluation Benchmark & Micro-benchmarks
   │
   ▼
Phase 6.6   External Strix Adversarial Validation Run
   │
   ▼
Phase 6.7   Live End-to-End Verification & Release Tagging
```
