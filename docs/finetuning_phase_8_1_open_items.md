# Phase 8.1 — TrainingOps Open Items & Scope Firewall Log

**Subsystem:** TrainingOps / Fine-Tuning  
**Phase:** 8.1 (Domain Contracts & Typed Models)  
**Status:** ALL PHASE 8.1 REQUIREMENTS COMPLETE — CONTRACT BOUNDARY PRESERVED  

This document logs all identified considerations, downstream constraints, and non-blocking architectural items deferred to subsequent phases in strict adherence to the Phase 8.1 Scope Firewall.

---

## Open Items Table

| Item ID | Issue / Consideration | Affected Phase | Severity | Rationale / Mitigation | Recommended Next Action |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **OI-8.1-01** | **Dataset Ingestion Chunk Streaming** | Phase 8.2 | Low | Ingestion of large JSONL files (> 100MB) requires stream parsing with constant memory rather than loading entire payload into RAM. | Implement chunked iterator and stream hasher in `aegisai.training.datasets.validator`. |
| **OI-8.1-02** | **MinHash LSH Performance at Scale** | Phase 8.2 | Low | LSH screening across large prompt corpora (> 50k samples) will benefit from vectorized 64-bit permutations. | Use vectorized MinHash array generator with fixed random seeds for exact determinism. |
| **OI-8.1-03** | **Alembic Enum vs String Column Strategy** | Phase 8.3 | Medium | PostgreSQL native enum types can complicate schema alterations; schema 0011 uses `VARCHAR` with SQL `CHECK` constraints to ensure seamless migration. | Maintain `VARCHAR(32)` with explicit `CHECK (status IN (...))` in migration script `0011`. |
| **OI-8.1-04** | **NVML Hardware Mocking for CI** | Phase 8.4 / 8.5 | Medium | Non-GPU CI/CD runners must gracefully execute unit and integration tests using CPU fallback without failing on missing NVML drivers. | Implement mock NVML probe in `aegisai.training.runtime.device` returning synthetic `HardwareGPUProfile` when CUDA is unavailable. |
| **OI-8.1-05** | **SafeTensors Tensor Deserialization Limits** | Phase 8.4 | Low | Verification of `.safetensors` headers must only parse the JSON header string and tensor shape dict without loading full tensor arrays into CPU memory. | Read first 8 bytes for header length, slice JSON buffer, and parse header metadata with zero tensor allocation. |
| **OI-8.1-06** | **Subprocess Stderr Redaction Safety** | Phase 8.5 | Medium | Training subprocess crashes could output Python exception traces containing sample prompt snippets if not properly sanitized before writing to `failure_message_safe`. | Pass subprocess stderr through regex DLP filter before populating `failure_message_safe` on the job record. |

---

## Scope Firewall Compliance Statement

During Phase 8.1, zero implementation code was created outside the domain contracts and typed models layer:
- **Zero** GPU / CUDA execution code written.
- **Zero** HuggingFace / Transformers / PEFT / BitsAndBytes imports introduced into runtime paths.
- **Zero** subprocess workers or daemon threads spawned.
- **Zero** database migrations or SQLAlchemy models generated.
- **Zero** mutations to existing Guardrails, Agent, or LLMOps evaluation / promotion logic.

**Verdict: `FIREWALL PRESERVED — READY FOR PHASE 8.1R / 8.2`**
