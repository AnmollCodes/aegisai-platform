# AegisAI Phase 8.4 — Open Items & Forward Tracking

**Document Version:** 1.0.0  
**Phase:** 8.4 (Artifact Store & SafeTensors)  
**Status:** ALL PHASE 8.4 REQUIREMENTS CLOSED  

---

## 1. Phase 8.4 Completed Items
- [x] Pure-Python SafeTensors header parser with zero tensor deserialization.
- [x] Chunked streaming SHA-256 computation and deterministic order-invariant manifest hashing.
- [x] Local filesystem two-phase staging (`.tmp_chk_<id>`) and atomic publication (`os.replace`).
- [x] PostgreSQL migration `0012` adding `training_checkpoints`, `training_artifact_publications`, and `training_artifact_files`.
- [x] Worker lease fencing verification during checkpoint registration.
- [x] Dual-write background reconciler handling crash cases A through G.
- [x] Post-registration file tampering detection maintaining historical metadata integrity.

---

## 2. Deferred Items (Explicit Non-Blockers for Phase 8.5)
1. **Remote Object Store Implementation (`S3ArtifactStore` / `GCSArtifactStore` / `AzureBlobArtifactStore`):**
   - *Status:* Deferred by design. The `TrainingArtifactStore` abstract protocol defines the clean boundary (`put_file`, `get_file`, `verify_artifact`). Multi-node distributed clusters will provide an S3/MinIO backend without modifying the control plane or publisher protocol.
2. **GPU Execution Runtime & Subprocess CLI (Phase 8.5):**
   - *Status:* Scope of Phase 8.5. PyTorch, HuggingFace `peft`, `transformers`, `bitsandbytes`, and CUDA runtime will be introduced exclusively in Phase 8.5.
3. **Evaluation Adapter Bridge (Phase 8.6):**
   - *Status:* Scope of Phase 8.6. Checkpoints produced by 8.5 will bridge to `EvaluationRunner` (Phase 7.3).
4. **Governance Candidate Promotion (Phase 8.7):**
   - *Status:* Scope of Phase 8.7. `DRAFT` models will bridge to `ModelRegistry` (Phase 7.2) and dual-approval activation (Phase 7.7).
