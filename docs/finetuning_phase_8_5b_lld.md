# AegisAI Phase 8.5B — TrainingOps Multi-Backend Training Runtime Low-Level Design (LLD)

**Document Version:** 1.0.0  
**Phase:** 8.5B (TrainingOps Multi-Backend Training Runtime Detailed Design)  
**Status:** **PROPOSED DETAILED SPECIFICATION**  
**Author:** Principal Engineer & Product Architect  
**Subsystem:** TrainingOps / ML Execution Engine  
**Target Codebase Location:** `services/api/aegisai/training/execution/`  

---

## 1. Module Architecture & File Layout

```
services/api/aegisai/training/execution/
├── __init__.py                     # Package exports
├── protocols.py                    # TrainingBackend, CapabilityResolver protocols
├── enums.py                        # Execution status, backend identifiers, method types
├── config.py                       # Immutable TrainingConfig & canonical hashing
├── capability.py                   # Dynamic capability detection & resolver
├── backends/
│   ├── __init__.py
│   ├── base.py                     # Common base utilities
│   ├── cuda_qlora.py               # NVIDIA CUDA + 4-bit QLoRA implementation
│   ├── intel_xpu_lora.py           # Intel XPU + unquantized LoRA implementation
│   └── standard_lora.py            # Generic CPU/portable LoRA implementation
├── supervisor.py                   # Subprocess lifecycle, pipes, signal management
├── runner.py                       # CLI entrypoint for training subprocess
├── telemetry.py                    # Privacy-preserving numeric metric streaming
└── errors.py                       # Typed domain exceptions & exit code mappings
```

---

## 2. Core Enums & Data Structures (`enums.py`, `config.py`)

### 2.1 Enums (`enums.py`)
```python
from enum import Enum

class TrainingMethod(str, Enum):
    LORA = "LORA"
    QLORA = "QLORA"

class QuantizationType(str, Enum):
    NONE = "NONE"
    FOUR_BIT = "4BIT"
    EIGHT_BIT = "8BIT"

class BackendIdentifier(str, Enum):
    CUDA_QLORA = "CUDA_QLORA"
    CUDA_LORA = "CUDA_LORA"
    INTEL_XPU_LORA = "INTEL_XPU_LORA"
    STANDARD_LORA = "STANDARD_LORA"

class BackendStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    GATED = "GATED"
    BLOCKED = "BLOCKED"
    DEV_ONLY = "DEV_ONLY"

class ReproducibilityLevel(str, Enum):
    BITWISE_VERIFIED = "BITWISE_VERIFIED"
    CONFIGURATION_REPRODUCIBLE = "CONFIGURATION_REPRODUCIBLE"
    ENVIRONMENT_DEPENDENT = "ENVIRONMENT_DEPENDENT"
```

### 2.2 Immutable Training Configuration (`config.py`)
```python
import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any
import uuid

@dataclass(frozen=True)
class TrainingHyperparameters:
    learning_rate: float = 2e-4
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 2048
    max_steps: int = 500
    max_epochs: int = 3
    warmup_steps: int = 20
    weight_decay: float = 0.01
    seed: int = 42
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "v_proj", "k_proj", "o_proj")
    gradient_checkpointing: bool = True
    optimizer: str = "adamw_torch"
    lr_scheduler_type: str = "cosine"

@dataclass(frozen=True)
class TrainingJobPlan:
    job_id: str
    tenant_id: uuid.UUID
    base_model: str
    tokenizer: str
    training_method: TrainingMethod
    quantization: QuantizationType
    hyperparameters: TrainingHyperparameters
    dataset_version_id: uuid.UUID
    dataset_materialization_sha256: str
    dataset_materialized_path: str
    output_staging_dir: str

    def compute_config_hash(self) -> str:
        """Compute deterministic SHA-256 hash of canonical configuration representation."""
        raw_dict = {
            "base_model": self.base_model,
            "tokenizer": self.tokenizer,
            "training_method": self.training_method.value,
            "quantization": self.quantization.value,
            "hyperparameters": asdict(self.hyperparameters),
            "dataset_version_id": str(self.dataset_version_id),
            "dataset_materialization_sha256": self.dataset_materialization_sha256,
        }
        canonical_json = json.dumps(raw_dict, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
```

---

## 3. Protocol Definitions (`protocols.py`)

```python
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

@dataclass(frozen=True)
class CapabilityReport:
    backend_id: BackendIdentifier
    status: BackendStatus
    device_name: str
    device_memory_gb: float
    cuda_version: str | None
    driver_version: str | None
    supports_quantization: bool
    supports_lora: bool
    supports_qlora: bool
    rejection_reason: str | None = None

@dataclass(frozen=True)
class StepMetrics:
    step: int
    epoch: int
    loss: float
    learning_rate: float
    grad_norm: float
    tokens_per_sec: float
    gpu_memory_allocated_mb: float
    elapsed_ms: float

class TrainingBackend(Protocol):
    """Contract for concrete ML execution backends."""

    @property
    def identifier(self) -> BackendIdentifier: ...

    def preflight_check(self, plan: TrainingJobPlan) -> CapabilityReport: ...

    def prepare_model(self, plan: TrainingJobPlan) -> Any: ...

    def prepare_peft(self, model: Any, plan: TrainingJobPlan) -> Any: ...

    def execute_train_loop(
        self,
        model: Any,
        tokenizer: Any,
        dataset_path: Path,
        plan: TrainingJobPlan,
        telemetry_callback: Any,
    ) -> Path: ...

    def cleanup(self) -> None: ...
```

---

## 4. Capability Detection & Resolver (`capability.py`)

```python
class TrainingCapabilityResolver:
    """Discovers host hardware and resolves execution backend deterministically."""

    @classmethod
    def detect_capabilities(cls) -> CapabilityReport:
        import torch

        # Check NVIDIA CUDA
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            dev_name = torch.cuda.get_device_name(0)
            mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            # Check bitsandbytes 4-bit support
            has_bnb = cls._check_bitsandbytes_cuda()
            return CapabilityReport(
                backend_id=BackendIdentifier.CUDA_QLORA if has_bnb else BackendIdentifier.CUDA_LORA,
                status=BackendStatus.SUPPORTED,
                device_name=dev_name,
                device_memory_gb=mem_gb,
                cuda_version=torch.version.cuda,
                driver_version=None,
                supports_quantization=has_bnb,
                supports_lora=True,
                supports_qlora=has_bnb,
            )

        # Check Intel XPU
        if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
            dev_name = torch.xpu.get_device_name(0)
            props = torch.xpu.get_device_properties(0)
            mem_gb = getattr(props, "total_memory", 0) / (1024**3)
            return CapabilityReport(
                backend_id=BackendIdentifier.INTEL_XPU_LORA,
                status=BackendStatus.GATED,
                device_name=dev_name,
                device_memory_gb=mem_gb,
                cuda_version=None,
                driver_version=None,
                supports_quantization=False,  # Unproven on XPU
                supports_lora=True,
                supports_qlora=False,
            )

        # Fallback to Standard CPU
        return CapabilityReport(
            backend_id=BackendIdentifier.STANDARD_LORA,
            status=BackendStatus.DEV_ONLY,
            device_name="Generic CPU",
            device_memory_gb=0.0,
            cuda_version=None,
            driver_version=None,
            supports_quantization=False,
            supports_lora=True,
            supports_qlora=False,
        )

    @classmethod
    def resolve_backend(cls, plan: TrainingJobPlan) -> TrainingBackend:
        cap = cls.detect_capabilities()

        if plan.training_method == TrainingMethod.QLORA:
            if not cap.supports_qlora:
                raise TrainingHardwareCapabilityError(
                    f"Requested QLoRA training requires a validated CUDA 4-bit backend, "
                    f"but detected: {cap.device_name} ({cap.backend_id.value}). "
                    f"Rejection: {cap.rejection_reason or 'No 4-bit quantization support'}"
                )
            from aegisai.training.execution.backends.cuda_qlora import CUDAQLoRABackend
            return CUDAQLoRABackend()

        if plan.training_method == TrainingMethod.LORA:
            if cap.backend_id == BackendIdentifier.CUDA_LORA or cap.backend_id == BackendIdentifier.CUDA_QLORA:
                from aegisai.training.execution.backends.cuda_qlora import CUDALoRABackend
                return CUDALoRABackend()
            elif cap.backend_id == BackendIdentifier.INTEL_XPU_LORA:
                from aegisai.training.execution.backends.intel_xpu_lora import IntelXPULoRABackend
                return IntelXPULoRABackend()
            else:
                from aegisai.training.execution.backends.standard_lora import StandardLoRABackend
                return StandardLoRABackend()

        raise TrainingHardwareCapabilityError(f"Unsupported method: {plan.training_method}")
```

---

## 5. Subprocess Supervisor & IPC Protocol (`supervisor.py`)

### 5.1 Subprocess Launch & Streaming
```python
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import AsyncGenerator

class TrainingSubprocessSupervisor:
    """Supervises the execution of an isolated training subprocess."""

    def __init__(self, plan: TrainingJobPlan):
        self.plan = plan
        self.process: asyncio.subprocess.Process | None = None

    async def execute(self, timeout_seconds: int = 7200) -> AsyncGenerator[dict[str, Any], None]:
        # 1. Write plan to temporary JSON file
        plan_path = Path(self.plan.output_staging_dir) / "training_plan.json"
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        with open(plan_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(asdict(self.plan), default=str))

        # 2. Build scrubbed environment
        clean_env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "TEMP": os.environ.get("TEMP", ""),
            "TMP": os.environ.get("TMP", ""),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
            "AEGIS_TRAINING_PLAN": str(plan_path),
        }

        # 3. Spawn subprocess
        cmd = [sys.executable, "-m", "aegisai.training.execution.runner", "--plan", str(plan_path)]
        self.process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=clean_env,
        )

        try:
            # 4. Stream stdout JSON lines
            assert self.process.stdout is not None
            while True:
                line = await asyncio.wait_for(
                    self.process.stdout.readline(),
                    timeout=300.0,  # 5 min max between steps
                )
                if not line:
                    break
                decoded = line.decode("utf-8").strip()
                if decoded.startswith("{") and decoded.endswith("}"):
                    try:
                        event = json.loads(decoded)
                        yield event
                    except json.JSONDecodeError:
                        pass

            # 5. Await process exit
            exit_code = await asyncio.wait_for(self.process.wait(), timeout=30.0)
            if exit_code != 0:
                assert self.process.stderr is not None
                err_bytes = await self.process.stderr.read()
                raise TrainingSubprocessCrashError(
                    f"Training subprocess exited with code {exit_code}: {err_bytes.decode('utf-8')[:500]}"
                )

        except asyncio.TimeoutError:
            await self.terminate(force=True)
            raise TrainingTimeoutError(f"Training job {self.plan.job_id} exceeded deadline of {timeout_seconds}s")

    async def terminate(self, force: bool = False) -> None:
        if self.process and self.process.returncode is None:
            if force:
                self.process.kill()
            else:
                self.process.terminate()
            await self.process.wait()
```

---

## 6. Training Subprocess CLI Entrypoint (`runner.py`)

The runner executes strictly inside the subprocess:
```python
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()

    # 1. Load Plan
    with open(args.plan, "r", encoding="utf-8") as f:
        data = json.load(f)
    plan = deserialize_plan(data)

    # 2. Materialization Dataset Checksum Verification
    verify_dataset_checksum(plan.dataset_materialized_path, plan.dataset_materialization_sha256)

    # 3. Resolve Backend
    backend = TrainingCapabilityResolver.resolve_backend(plan)

    # 4. Telemetry Emitter (Writes pure JSON to stdout)
    def emit_telemetry(metrics: StepMetrics) -> None:
        payload = asdict(metrics)
        payload["event_type"] = "STEP_METRICS"
        sys.stdout.write(json.dumps(payload) + "\n")
        sys.stdout.flush()

    # 5. Execute Training Loop
    tokenizer = AutoTokenizer.from_pretrained(plan.tokenizer, trust_remote_code=False)
    model = backend.prepare_model(plan)
    peft_model = backend.prepare_peft(model, plan)

    adapter_path = backend.execute_train_loop(
        model=peft_model,
        tokenizer=tokenizer,
        dataset_path=Path(plan.dataset_materialized_path),
        plan=plan,
        telemetry_callback=emit_telemetry,
    )

    # 6. Validate SafeTensors Checkpoint Header
    validate_safetensors_header(adapter_path / "adapter_model.safetensors")
    backend.cleanup()
    sys.exit(0)
```

---

## 7. Artifact Publication Integration with Phase 8.4

Upon clean subprocess completion, the parent worker publishes the verified adapter artifact through the Phase 8.4 pipeline:

```python
async def publish_training_artifact(
    store: LocalFilesystemArtifactStore,
    plan: TrainingJobPlan,
    staging_adapter_dir: Path,
) -> ArtifactRecord:
    publisher = ArtifactPublisher(store)
    artifact_id = f"art_lora_{plan.job_id}"
    
    # 1. Begin staging
    pub_tmp = publisher.begin_publication(
        artifact_id=artifact_id,
        tenant_id=plan.tenant_id,
        job_id=plan.job_id,
    )
    
    # 2. Copy SafeTensors files
    for item in staging_adapter_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, pub_tmp / item.name)
            
    # 3. Atomic publication with SHA-256 manifest
    result = publisher.publish(
        artifact_id=artifact_id,
        tenant_id=plan.tenant_id,
        job_id=plan.job_id,
        artifact_type=ArtifactType.LORA_ADAPTER,
        tmp_dir=pub_tmp,
    )
    
    # 4. Assert integrity
    assert store.verify_artifact(result.final_uri, result.manifest_checksum)
    return result
```

---

## 8. Typed Domain Error Hierarchy (`errors.py`)

```python
class TrainingError(Exception):
    """Base exception for all TrainingOps runtime errors."""

class TrainingHardwareCapabilityError(TrainingError):
    """Raised when the requested backend/hardware is missing or unsupported."""

class DatasetChecksumMismatchError(TrainingError):
    """Raised when materialized dataset content does not match the approved hash."""

class TrainingCUDAMemoryError(TrainingError):
    """Raised on GPU VRAM exhaustion (OOM)."""

class TrainingTimeoutError(TrainingError):
    """Raised when training exceeds the maximum allowed wall-clock time."""

class TrainingLeaseLostError(TrainingError):
    """Raised when a worker's lease epoch is superseded by another worker."""

class TrainingSubprocessCrashError(TrainingError):
    """Raised when the training subprocess exits with a non-zero code."""

class SafeTensorsValidationError(TrainingError):
    """Raised when the generated checkpoint header or tensor keys are corrupt."""
```

---

## 9. Test Architecture & Tiering Matrix

| Test Tier | Scope & Purpose | Hardware Needed | Gating Flag |
|---|---|---|---|
| **Tier 1: `FAST`** | Configuration serialization, canonical JSON hashing, capability resolver decision logic, failure error mapping, lease fencing CAS queries, SafeTensors header validation. | Any CPU | Always Enabled (CI default) |
| **Tier 2: `LIVE_GPU`** | Real forward/backward passes, LoRA gradient isolation, optimizer step, CUDA memory tracking on real hardware. | NVIDIA CUDA / Intel XPU | `AEGIS_TRAINING_GPU_TEST=1` |
| **Tier 3: `LIVE_MODEL`** | Full-scale HuggingFace model download and multi-step convergence smoke test. | GPU + Network | `AEGIS_TRAINING_MODEL_TEST=1` |
