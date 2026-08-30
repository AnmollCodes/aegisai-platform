"""
test_xpu_preflight.py — Phase 8.5A Intel XPU Training Feasibility Suite

Tests native Intel XPU hardware capabilities, memory allocation reality,
transformers model loading, PEFT standard LoRA execution on XPU, and
Phase 8.4 SafeTensors artifact handoff.
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

import pytest

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────────────────
# 1. Device Discovery & Hardware Properties
# ────────────────────────────────────────────────────────────────────────────


def test_xpu_discovery_and_properties() -> None:
    """Verify torch.xpu device detection and query device properties."""
    import torch

    print("\n=== PyTorch Runtime & XPU Discovery ===")
    print(f"PyTorch Version: {torch.__version__}")
    xpu_avail = getattr(torch, "xpu", None) is not None and torch.xpu.is_available()
    print(f"torch.xpu.is_available(): {xpu_avail}")

    if not xpu_avail:
        pytest.skip("Intel XPU backend is not available on this environment.")

    dev_count = torch.xpu.device_count()
    print(f"XPU Device Count: {dev_count}")
    assert dev_count >= 1

    for i in range(dev_count):
        dev_name = torch.xpu.get_device_name(i)
        props = torch.xpu.get_device_properties(i)
        total_mem_gb = getattr(props, "total_memory", 0) / (1024**3)
        max_compute_units = getattr(props, "max_compute_units", "N/A")
        print(f"  [XPU:{i}] Name: {dev_name}")
        print(f"  [XPU:{i}] Total Memory: {total_mem_gb:.2f} GB")
        print(f"  [XPU:{i}] Max Compute Units: {max_compute_units}")

        assert dev_name != ""


# ────────────────────────────────────────────────────────────────────────────
# 2. Tensor Math & Hardware Synchronization
# ────────────────────────────────────────────────────────────────────────────


def test_xpu_tensor_math_and_sync() -> None:
    """Execute real matrix multiplication on Intel XPU and verify mathematical correctness."""
    import torch

    if not (getattr(torch, "xpu", None) and torch.xpu.is_available()):
        pytest.skip("Intel XPU not available.")

    device = torch.device("xpu:0")
    dim = 1024

    torch.manual_seed(42)
    a_cpu = torch.randn(dim, dim, dtype=torch.float32)
    b_cpu = torch.randn(dim, dim, dtype=torch.float32)
    c_cpu_expected = a_cpu @ b_cpu

    a_xpu = a_cpu.to(device)
    b_xpu = b_cpu.to(device)

    assert a_xpu.device.type == "xpu"
    assert b_xpu.device.type == "xpu"

    t0 = time.perf_counter()
    c_xpu = a_xpu @ b_xpu
    torch.xpu.synchronize()
    elapsed = time.perf_counter() - t0

    assert c_xpu.device.type == "xpu"
    c_xpu_cpu = c_xpu.to("cpu")

    assert torch.allclose(c_xpu_cpu, c_cpu_expected, atol=1e-4)
    print(f"\n[XPU Math] 1024x1024 MatMul time: {elapsed * 1000:.2f} ms")


# ────────────────────────────────────────────────────────────────────────────
# 3. Incremental Memory Reality Benchmark
# ────────────────────────────────────────────────────────────────────────────


def test_xpu_memory_allocation_reality() -> None:
    """Incrementally allocate memory on XPU to measure real usable limits without OOM."""
    import torch

    if not (getattr(torch, "xpu", None) and torch.xpu.is_available()):
        pytest.skip("Intel XPU not available.")

    device = torch.device("xpu:0")
    allocations: list[torch.Tensor] = []
    chunk_mb = 128
    max_test_mb = 1024

    print("\n=== XPU Memory Allocation Reality Test ===")
    allocated_so_far = 0

    try:
        while allocated_so_far < max_test_mb:
            elements = (chunk_mb * 1024 * 1024) // 4
            t = torch.empty(elements, dtype=torch.float32, device=device)
            t.fill_(1.0)
            torch.xpu.synchronize()
            allocations.append(t)
            allocated_so_far += chunk_mb

            curr_alloc = (
                torch.xpu.memory_allocated(device) / (1024 * 1024)
                if hasattr(torch.xpu, "memory_allocated")
                else allocated_so_far
            )
            print(
                f"  Allocated chunk +{chunk_mb}MB | "
                f"Total: {allocated_so_far}MB (Reported: {curr_alloc:.1f}MB)"
            )

        assert allocated_so_far >= max_test_mb
    finally:
        allocations.clear()
        if hasattr(torch.xpu, "empty_cache"):
            torch.xpu.empty_cache()
            torch.xpu.synchronize()
        print("  Cleaned up all allocated memory buffers.")


# ────────────────────────────────────────────────────────────────────────────
# 4. Transformers Model Inference Smoke Test
# ────────────────────────────────────────────────────────────────────────────


def test_xpu_transformers_inference_smoke() -> None:
    """Load a small transformer model on XPU, execute forward pass, verify output."""
    import torch

    if not (getattr(torch, "xpu", None) and torch.xpu.is_available()):
        pytest.skip("Intel XPU not available.")

    try:
        from transformers import GPT2Config, GPT2LMHeadModel
    except ImportError:
        pytest.skip("transformers is not installed in this environment.")

    local_cfg = GPT2Config(vocab_size=500, n_positions=64, n_embd=64, n_layer=2, n_head=2)
    model = GPT2LMHeadModel(local_cfg)
    device = torch.device("xpu:0")
    model = model.to(device)

    input_ids = torch.randint(0, 500, (2, 16), dtype=torch.long, device=device)
    labels = input_ids.clone()

    t0 = time.perf_counter()
    output = model(input_ids=input_ids, labels=labels)
    torch.xpu.synchronize()
    latency = time.perf_counter() - t0

    assert output.logits.device.type == "xpu"
    assert output.loss is not None
    assert output.loss.item() > 0.0
    print(
        f"\n[Transformers XPU] Forward latency: {latency * 1000:.2f} ms | "
        f"Loss: {output.loss.item():.4f}"
    )


# ────────────────────────────────────────────────────────────────────────────
# 5. PEFT Standard LoRA Training Step on XPU
# ────────────────────────────────────────────────────────────────────────────


def test_xpu_peft_lora_training_step() -> None:
    """Wrap transformer with PEFT LoRA, execute backward pass and optimizer step on XPU."""
    import torch

    if not (getattr(torch, "xpu", None) and torch.xpu.is_available()):
        pytest.skip("Intel XPU not available.")

    try:
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import GPT2Config, GPT2LMHeadModel
    except ImportError as e:
        pytest.skip(f"PEFT / Transformers not available: {e}")

    device = torch.device("xpu:0")
    base_model = GPT2LMHeadModel(
        GPT2Config(vocab_size=500, n_positions=64, n_embd=64, n_layer=2, n_head=2)
    )

    lora_config = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["c_attn"],
        lora_dropout=0.0,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    peft_model = get_peft_model(base_model, lora_config)
    peft_model = peft_model.to(device)

    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())
    pct = 100 * trainable_params / total_params
    print(
        f"\n[PEFT LoRA XPU] Trainable: {trainable_params:,} / Total: {total_params:,} ({pct:.2f}%)"
    )
    assert trainable_params < total_params

    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=1e-3)
    input_ids = torch.randint(0, 500, (2, 16), dtype=torch.long, device=device)
    labels = input_ids.clone()

    peft_model.train()
    optimizer.zero_grad()
    out = peft_model(input_ids=input_ids, labels=labels)
    loss = out.loss
    assert loss is not None
    initial_loss = loss.item()

    loss.backward()
    torch.xpu.synchronize()

    has_grad = False
    for name, param in peft_model.named_parameters():
        if "lora" in name and param.requires_grad:
            assert param.grad is not None
            has_grad = True
    assert has_grad is True

    optimizer.step()
    torch.xpu.synchronize()
    print(
        f"  Initial Loss: {initial_loss:.4f} | "
        f"Gradients on XPU: {has_grad} | "
        "Optimizer step succeeded."
    )


# ────────────────────────────────────────────────────────────────────────────
# 6. Checkpoint Hand-off to Phase 8.4 ArtifactStore
# ────────────────────────────────────────────────────────────────────────────


def test_xpu_lora_checkpoint_to_artifact_store(tmp_path: Path) -> None:
    """Save trained PEFT LoRA adapter, validate SafeTensors header and publish to store."""
    import torch

    if not (getattr(torch, "xpu", None) and torch.xpu.is_available()):
        pytest.skip("Intel XPU not available.")

    try:
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import GPT2Config, GPT2LMHeadModel
    except ImportError as e:
        pytest.skip(f"PEFT / Transformers not available: {e}")

    device = torch.device("xpu:0")
    base_model = GPT2LMHeadModel(
        GPT2Config(vocab_size=500, n_positions=64, n_embd=64, n_layer=2, n_head=2)
    )
    lora_config = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["c_attn"],
        task_type=TaskType.CAUSAL_LM,
    )
    peft_model = get_peft_model(base_model, lora_config).to(device)

    staging_save_dir = tmp_path / "staging_peft"
    peft_model.save_pretrained(str(staging_save_dir), safe_serialization=True)

    adapter_file = staging_save_dir / "adapter_model.safetensors"
    assert adapter_file.exists()
    assert (staging_save_dir / "adapter_config.json").exists()

    from aegisai.training.artifacts.publisher import ArtifactPublisher
    from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
    from aegisai.training.artifacts.verifier import validate_safetensors_header
    from aegisai.training.enums import ArtifactType

    header = validate_safetensors_header(adapter_file)
    assert header is not None
    assert len(header.tensor_keys) > 0
    print(f"\n[SafeTensors Header] Parsed {len(header.tensor_keys)} tensors from LoRA adapter.")

    store = LocalFilesystemArtifactStore(tmp_path / "artifact_root")
    publisher = ArtifactPublisher(store)
    t_id = uuid.uuid4()
    job_id = "job_xpu_proof"
    art_id = "art_xpu_proof"

    pub_tmp = publisher.begin_publication(art_id, t_id, job_id)
    import shutil

    for item in staging_save_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, pub_tmp / item.name)

    pub_res = publisher.publish(
        artifact_id=art_id,
        tenant_id=t_id,
        job_id=job_id,
        artifact_type=ArtifactType.LORA_ADAPTER,
        tmp_dir=pub_tmp,
    )

    assert store.verify_artifact(pub_res.final_uri, pub_res.manifest_checksum) is True
    print(f"  Published to ArtifactStore: {pub_res.final_uri}")
    print(f"  Manifest Checksum: {pub_res.manifest_checksum}")
