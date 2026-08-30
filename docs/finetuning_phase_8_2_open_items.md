# Phase 8.2 — TrainingOps Open Items & Scope Firewall Log

**Subsystem:** TrainingOps / Fine-Tuning  
**Phase:** 8.2 (Dataset Ingestion & Validation)  
**Status:** ALL PHASE 8.2 REQUIREMENTS COMPLETE — CONTRACT BOUNDARY PRESERVED  

This document logs all identified considerations, downstream constraints, and non-blocking architectural items deferred to subsequent phases in strict adherence to the Phase 8.2 Scope Firewall.

---

## Open Items Table

| Item ID | Issue / Consideration | Affected Phase | Severity | Rationale / Mitigation | Recommended Next Action |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **OI-8.2-01** | **Parquet & Arrow Ingestion Formats** | Phase 8.3 / Post-v1.1 | Low | While JSONL is the authoritative V1 standard for chat/instruction tuning, large enterprise pipelines often store datasets in Apache Parquet or Arrow IPC format. | Add optional Parquet parser adapter in `aegisai.training.datasets.adapters` when enterprise dataset volumes exceed 1GB. |
| **OI-8.2-02** | **PostgreSQL Dataset Version Storage Indexing** | Phase 8.3 | Medium | Fast lookup of dataset versions by `tenant_id`, `dataset_id`, `version`, and `content_identity_sha256` requires composite B-tree indices in migration `0011`. | Include `ix_training_dataset_versions_lookup` on `(tenant_id, dataset_id, version)` and `ix_training_dataset_versions_hash` on `(content_identity_sha256)`. |
| **OI-8.2-03** | **MinHash Shingle Caching for Incremental Datasets** | Phase 8.3 | Low | When a tenant uploads incremental dataset versions (e.g. adding 100 samples to an existing 10k sample corpus), precomputed train split signatures can be cached. | Store train split MinHash signature matrix as binary attachment in S3 manifest metadata. |
| **OI-8.2-04** | **Custom Delimiter Blacklists per Base Model Family** | Phase 8.5 | Low | Specific custom fine-tuned base models may define novel control tokens (e.g. `<|start_thought|>`, `<|end_thought|>`). | Allow base-model specific delimiter extension lists in `TrainingConfigurationRecord`. |

---

## Scope Firewall Compliance Statement

During Phase 8.2, zero implementation code was created outside dataset ingestion, normalization, DLP screening, split validation, contamination screening, and dual-hashing:
- **Zero** GPU / CUDA execution code written.
- **Zero** HuggingFace / Transformers / PEFT / BitsAndBytes imports introduced into runtime paths.
- **Zero** training subprocesses, worker leases, or daemon threads spawned.
- **Zero** database migrations or SQLAlchemy persistence models written.
- **Zero** mutations to existing Guardrails, Agent, or LLMOps evaluation / promotion logic.

**Verdict: `FIREWALL PRESERVED — READY FOR PHASE 8.2R`**
