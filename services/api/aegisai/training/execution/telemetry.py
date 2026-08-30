"""
telemetry.py — Privacy-enforcing numeric metric streaming and telemetry parsing.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict

from aegisai.training.execution.protocols import StepMetrics

logger = logging.getLogger(__name__)


class NumericTelemetryEmitter:
    """Emits strictly numeric JSON-Lines formatted metrics to a stream."""

    @staticmethod
    def serialize_metric(metric: StepMetrics) -> str:
        """Serialize StepMetrics to a single-line JSON string with event_type tag."""
        payload = asdict(metric)
        payload["event_type"] = "STEP_METRICS"
        return json.dumps(payload, separators=(",", ":"))

    @staticmethod
    def parse_metric(line: str) -> StepMetrics | None:
        """Parse a JSON-Lines formatted telemetry string into StepMetrics if valid."""
        stripped = line.strip()
        if not (stripped.startswith("{") and stripped.endswith("}")):
            return None
        try:
            data = json.loads(stripped)
            if data.get("event_type") == "STEP_METRICS":
                return StepMetrics(
                    step=int(data["step"]),
                    epoch=int(data["epoch"]),
                    loss=float(data["loss"]),
                    learning_rate=float(data["learning_rate"]),
                    grad_norm=float(data.get("grad_norm", 0.0)),
                    tokens_per_sec=float(data.get("tokens_per_sec", 0.0)),
                    gpu_memory_allocated_mb=float(data.get("gpu_memory_allocated_mb", 0.0)),
                    elapsed_ms=float(data.get("elapsed_ms", 0.0)),
                )
        except (ValueError, KeyError, json.JSONDecodeError):
            pass
        return None
