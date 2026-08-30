"""
verify_lora_pipeline.py — Verification of Transformer + PEFT LoRA execution & SafeTensors export.
"""

import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import GPT2Config, GPT2LMHeadModel

print("=== Verifying PEFT LoRA Pipeline ===")
device = torch.device("cpu")

# 1. Base Model
cfg = GPT2Config(vocab_size=500, n_positions=64, n_embd=64, n_layer=2, n_head=2)
base_model = GPT2LMHeadModel(cfg).to(device)

# 2. PEFT LoRA Wrapping
lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"], task_type=TaskType.CAUSAL_LM)
model = get_peft_model(base_model, lora_cfg).to(device)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Trainable Params: {trainable:,} / Total: {total:,} ({100*trainable/total:.2f}%)")

# 3. Forward + Backward + Optimizer Step
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
input_ids = torch.randint(0, 500, (2, 16), dtype=torch.long, device=device)
labels = input_ids.clone()

model.train()
optimizer.zero_grad()
out = model(input_ids=input_ids, labels=labels)
loss = out.loss
print(f"Step 0 Loss: {loss.item():.4f}")
loss.backward()

# Verify gradients exist exclusively on LoRA weights
lora_grads = [p.grad is not None for n, p in model.named_parameters() if "lora" in n and p.requires_grad]
base_grads = [p.grad is not None for n, p in model.named_parameters() if "lora" not in n]
assert all(lora_grads), "All LoRA parameters must have gradients"
assert not any(base_grads), "Base model parameters must NOT have gradients"
print("Gradient isolation verified: strictly LoRA parameters receive gradients.")

optimizer.step()
print("Optimizer step completed successfully.")

# 4. Save to SafeTensors
tmp_dir = Path(tempfile.mkdtemp(prefix="aegis_peft_"))
try:
    model.save_pretrained(str(tmp_dir), safe_serialization=True)
    sf_file = tmp_dir / "adapter_model.safetensors"
    cfg_file = tmp_dir / "adapter_config.json"
    assert sf_file.exists(), "adapter_model.safetensors must exist"
    assert cfg_file.exists(), "adapter_config.json must exist"
    print(f"Saved SafeTensors adapter checkpoint: {sf_file.stat().st_size:,} bytes")
finally:
    shutil.rmtree(tmp_dir, ignore_errors=True)

print("ALL PEFT LoRA PIPELINE CHECKS PASSED.")
