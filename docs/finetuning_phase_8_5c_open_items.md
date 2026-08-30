# AegisAI Phase 8.5C — Documented Limitations & Open Items

**Document Version:** 1.0.0  
**Phase:** 8.5C (TrainingOps Multi-Backend Runtime Implementation)  
**Date:** 2026-08-27  

---

## 1. Documented Limitations

1. **Hardware-Gated Validation Constraints:**
   - `CUDAQLoRABackend`: The implementation is architecturally complete, but actual 4-bit CUDA execution tests require an NVIDIA GPU node and are gated by `AEGIS_TRAINING_GPU_TEST=1`.
   - `IntelXPULoRABackend`: The implementation is complete for standard LoRA, but execution is gated until an official PyTorch Windows/Linux wheel with compiled `torch.xpu` binary support is available in the deployment environment.
   - `StandardLoRABackend`: Validated and verified on CPU with real forward/backward passes and SafeTensors checkpoint generation.

2. **Distributed Training Scope:**
   - Multi-node distributed training (e.g. FSDP, DeepSpeed) is out of scope for Phase 8.5 single-node worker topology and will be addressed in future phases if required.

3. **Storage Abstraction Boundary:**
   - Storage uses Phase 8.4 `LocalFilesystemArtifactStore` with content-addressable storage (CAS). Cloud object store backends (S3/GCS) preserve the identical interface for future migration.

---

## 2. Gate Verification Summary

- **Gate Status:** **`READY FOR 8.5C-R WITH DOCUMENTED LIMITATIONS`**
- **Action Required:** Proceed to Phase 8.5C-R Adversarial Audit & Invariant Review when authorized by governance.
