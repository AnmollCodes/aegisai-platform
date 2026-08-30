"""
capability.py — Dynamic hardware discovery and deterministic backend capability resolution.
"""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING

from aegisai.training.execution.config import TrainingJobPlan
from aegisai.training.execution.enums import BackendIdentifier, BackendStatus, TrainingMethod
from aegisai.training.execution.errors import TrainingHardwareCapabilityError
from aegisai.training.execution.protocols import CapabilityReport

if TYPE_CHECKING:
    from aegisai.training.execution.protocols import TrainingBackend

logger = logging.getLogger(__name__)


class TrainingCapabilityResolver:
    """Discovers host hardware and resolves execution backend deterministically."""

    @classmethod
    def _check_bitsandbytes_cuda(cls) -> bool:
        """Check whether bitsandbytes is installed and operational with CUDA."""
        with contextlib.suppress(Exception):
            import bitsandbytes as bnb  # type: ignore[import-not-found]
            import torch

            if torch.cuda.is_available() and getattr(bnb.nn, "Linear4bit", None) is not None:
                return True
        return False

    @classmethod
    def detect_capabilities(cls) -> CapabilityReport:
        """Query host environment for available ML accelerators and drivers."""
        try:
            import torch
        except ImportError:
            return CapabilityReport(
                backend_id=BackendIdentifier.STANDARD_LORA,
                status=BackendStatus.BLOCKED,
                device_name="PyTorch Not Installed",
                device_memory_gb=0.0,
                cuda_version=None,
                driver_version=None,
                supports_quantization=False,
                supports_lora=False,
                supports_qlora=False,
                rejection_reason="PyTorch is not installed in the active environment.",
            )

        # 1. Check NVIDIA CUDA Acceleration
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            dev_name = torch.cuda.get_device_name(0)
            mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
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
                rejection_reason=None if has_bnb else "bitsandbytes CUDA 4-bit kernels not found.",
            )

        # 2. Check Intel XPU Acceleration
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
                rejection_reason="Intel XPU gated for standard LoRA; 4-bit QLoRA is unproven.",
            )

        # 3. Standard CPU Fallback
        return CapabilityReport(
            backend_id=BackendIdentifier.STANDARD_LORA,
            status=BackendStatus.DEV_ONLY,
            device_name="Generic Host CPU",
            device_memory_gb=0.0,
            cuda_version=None,
            driver_version=None,
            supports_quantization=False,
            supports_lora=True,
            supports_qlora=False,
            rejection_reason="No GPU accelerator detected; CPU standard LoRA available for dev/CI.",
        )

    @classmethod
    def resolve_backend(cls, plan: TrainingJobPlan) -> TrainingBackend:
        """
        Resolve the requested training plan to an instantiated backend.

        Raises:
            TrainingHardwareCapabilityError: If requested backend or quantization is unsupported.
        """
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
            if cap.backend_id in (BackendIdentifier.CUDA_LORA, BackendIdentifier.CUDA_QLORA):
                from aegisai.training.execution.backends.cuda_qlora import CUDALoRABackend

                return CUDALoRABackend()
            if cap.backend_id == BackendIdentifier.INTEL_XPU_LORA:
                from aegisai.training.execution.backends.intel_xpu_lora import IntelXPULoRABackend

                return IntelXPULoRABackend()
            from aegisai.training.execution.backends.standard_lora import StandardLoRABackend

            return StandardLoRABackend()

        raise (
            TrainingHardwareCapabilityError(f"Unsupported training method: {plan.training_method}")
        )
