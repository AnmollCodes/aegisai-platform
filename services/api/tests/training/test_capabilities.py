"""
test_capabilities.py — Tests for TrainingCapabilityResolver hardware discovery.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from aegisai.training.execution.capability import TrainingCapabilityResolver
from aegisai.training.execution.enums import BackendIdentifier, BackendStatus


def test_detect_capabilities_cpu_fallback() -> None:
    """When CUDA and XPU are unavailable, detector returns STANDARD_LORA DEV_ONLY report."""
    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.cuda.device_count", return_value=0),
    ):
        report = TrainingCapabilityResolver.detect_capabilities()
        assert report.backend_id == BackendIdentifier.STANDARD_LORA
        assert report.status == BackendStatus.DEV_ONLY
        assert report.supports_lora is True
        assert report.supports_qlora is False
        assert report.supports_quantization is False


def test_detect_capabilities_cuda_qlora() -> None:
    """When CUDA is available and bitsandbytes is present, detector returns CUDA_QLORA."""
    mock_props = MagicMock()
    mock_props.total_memory = 24 * (1024**3)

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.device_count", return_value=1),
        patch("torch.cuda.get_device_name", return_value="NVIDIA GeForce RTX 4090"),
        patch("torch.cuda.get_device_properties", return_value=mock_props),
        patch.object(TrainingCapabilityResolver, "_check_bitsandbytes_cuda", return_value=True),
    ):
        report = TrainingCapabilityResolver.detect_capabilities()
        assert report.backend_id == BackendIdentifier.CUDA_QLORA
        assert report.status == BackendStatus.SUPPORTED
        assert report.device_name == "NVIDIA GeForce RTX 4090"
        assert report.device_memory_gb == 24.0
        assert report.supports_qlora is True
        assert report.supports_quantization is True


def test_detect_capabilities_cuda_without_bnb() -> None:
    """When CUDA is available but bitsandbytes is missing, detector returns CUDA_LORA."""
    mock_props = MagicMock()
    mock_props.total_memory = 16 * (1024**3)

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.device_count", return_value=1),
        patch("torch.cuda.get_device_name", return_value="NVIDIA RTX A4000"),
        patch("torch.cuda.get_device_properties", return_value=mock_props),
        patch.object(TrainingCapabilityResolver, "_check_bitsandbytes_cuda", return_value=False),
    ):
        report = TrainingCapabilityResolver.detect_capabilities()
        assert report.backend_id == BackendIdentifier.CUDA_LORA
        assert report.status == BackendStatus.SUPPORTED
        assert report.supports_qlora is False
        assert report.supports_quantization is False


def test_detect_capabilities_intel_xpu() -> None:
    """When XPU is available, detector returns INTEL_XPU_LORA GATED report."""
    mock_xpu = MagicMock()
    mock_xpu.is_available.return_value = True
    mock_xpu.get_device_name.return_value = "Intel Arc 140V GPU"
    mock_props = MagicMock()
    mock_props.total_memory = 16 * (1024**3)
    mock_xpu.get_device_properties.return_value = mock_props

    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.cuda.device_count", return_value=0),
        patch("torch.xpu", mock_xpu, create=True),
    ):
        report = TrainingCapabilityResolver.detect_capabilities()
        assert report.backend_id == BackendIdentifier.INTEL_XPU_LORA
        assert report.status == BackendStatus.GATED
        assert report.device_name == "Intel Arc 140V GPU"
        assert report.supports_lora is True
        assert report.supports_qlora is False
