"""
test_training_telemetry.py — Tests for numeric telemetry and privacy enforcement.
"""

from __future__ import annotations

import json

from aegisai.training.execution.protocols import StepMetrics
from aegisai.training.execution.telemetry import NumericTelemetryEmitter


def test_telemetry_serialization_and_parsing() -> None:
    """StepMetrics serialize to JSONL and parse accurately."""
    metrics = StepMetrics(
        step=50,
        epoch=2,
        loss=1.2345,
        learning_rate=0.0002,
        grad_norm=0.15,
        tokens_per_sec=142.5,
        gpu_memory_allocated_mb=2048.0,
        elapsed_ms=1250.0,
    )
    serialized = NumericTelemetryEmitter.serialize_metric(metrics)
    assert "STEP_METRICS" in serialized
    assert "\n" not in serialized

    parsed = NumericTelemetryEmitter.parse_metric(serialized)
    assert parsed is not None
    assert parsed.step == 50
    assert parsed.epoch == 2
    assert parsed.loss == 1.2345
    assert parsed.learning_rate == 0.0002
    assert parsed.grad_norm == 0.15
    assert parsed.tokens_per_sec == 142.5
    assert parsed.gpu_memory_allocated_mb == 2048.0
    assert parsed.elapsed_ms == 1250.0


def test_telemetry_privacy_invariant() -> None:
    """Telemetry payload contains strictly numeric scalar fields and zero text/prompts."""
    metrics = StepMetrics(
        step=1,
        epoch=1,
        loss=0.5,
        learning_rate=1e-4,
        grad_norm=0.1,
        tokens_per_sec=100.0,
        gpu_memory_allocated_mb=0.0,
        elapsed_ms=50.0,
    )
    serialized = NumericTelemetryEmitter.serialize_metric(metrics)
    data = json.loads(serialized)

    forbidden_keys = {
        "prompt",
        "text",
        "message",
        "sample",
        "input",
        "output",
        "token_str",
        "password",
        "jwt",
    }
    assert not any(k in data for k in forbidden_keys)

    # All metric value fields must be ints or floats
    for k, v in data.items():
        if k == "event_type":
            assert v == "STEP_METRICS"
        else:
            assert isinstance(v, (int, float)), f"Field {k} has non-numeric type {type(v)}"
