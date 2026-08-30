# Phase 8.6.1 — Open Items & Future Roadmap

**Status:** `READY FOR 8.6.1R`  
**Subsystem:** TrainingOps Orchestration & Runtime

---

## 1. Resolved Invariants in Phase 8.6.1

1. **Thin Orchestrator Coordination:** Completed without creating duplicate domain authorities.
2. **Lease Timing Margins:** Configured with $T_{\text{hb}} = 10\text{s}$, $T_{\text{lease}} = 300\text{s}$, $T_{\text{reap}} = 60\text{s}$.
3. **Universal 4-Tuple Fencing:** Guarded on all worker state transitions with `TrainingLeaseLostError` handling.
4. **Evaluation Gating:** Connected to Phase 8.3 `EvaluationRunner` before terminal `COMPLETED` state.
5. **SafeTensors CAS Artifact Publication:** Connected to Phase 8.4 `LocalFilesystemArtifactStore`.

---

## 2. Open Items for Phase 8.6.1R (Adversarial Audit) and Future Phases

| Item ID | Component | Description | Target Phase |
| :--- | :--- | :--- | :--- |
| **OI-8.6.1-1** | Distributed Orchestration | Multi-node worker clustering and Redis/Celery queue bridging when scaling beyond single-node worker pools. | Phase 9.0 |
| **OI-8.6.1-2** | Production GPU Validation | End-to-end execution of CUDA QLoRA on a dedicated NVIDIA Ampere/Hopper cluster node. | Phase 9.1 |
| **OI-8.6.1-3** | Intel XPU Validation | Intel Arc Lunar Lake driver stack validation once native Windows PyTorch XPU runtime binaries are finalized. | Phase 9.2 |
| **OI-8.6.1-4** | Dynamic Batching & Spot Preemption | Proactive checkpointing on spot instance SIGTERM notifications during orchestrated fine-tuning. | Phase 9.3 |
