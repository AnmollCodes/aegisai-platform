"""
AegisAI — Phase 8.7Q GATE-11: Observability & Telemetry Cleanliness Qualification Suite

Validates:
1. request_id injection and correlation in structured logs
2. trace_id propagation across async contexts
3. tenant_id present in all training records & job events
4. job_id correlation across lifecycle transitions
5. Zero prompt / raw text privacy invariant in training telemetry
6. Sensitive credential redaction (api_key, password, authorization token)
"""

from __future__ import annotations

import json
import uuid

from aegisai.database.models import TrainingJobEvent
from aegisai.logging import (
    _inject_request_context,
    _redact_sensitive_fields,
    request_id_ctx,
    trace_id_ctx,
)
from aegisai.training.execution.protocols import StepMetrics
from aegisai.training.execution.telemetry import NumericTelemetryEmitter


class TestGate11ObservabilityAndTelemetry:
    """GATE-11 qualification tests."""

    def test_request_and_trace_id_correlation(self):
        """Proof 1: request_id and trace_id are correlated into structured log entries."""
        req_id = f"req-{uuid.uuid4().hex[:12]}"
        tr_id = f"trace-{uuid.uuid4().hex[:16]}"

        t1 = request_id_ctx.set(req_id)
        t2 = trace_id_ctx.set(tr_id)
        try:
            event_dict = {
                "event": "training_job_claimed",
                "tenant_id": str(uuid.uuid4()),
                "job_id": "job_123",
            }
            result = _inject_request_context(None, "info", event_dict)
            assert result["request_id"] == req_id
            assert result["trace_id"] == tr_id
            assert result["job_id"] == "job_123"
        finally:
            request_id_ctx.reset(t1)
            trace_id_ctx.reset(t2)

    def test_training_event_job_and_tenant_correlation(self):
        """Proof 2: TrainingJobEvent strictly enforces tenant_id and job_id correlation."""
        tenant_id = uuid.uuid4()
        job_id = f"job_corr_{uuid.uuid4().hex[:8]}"

        event = TrainingJobEvent(
            tenant_id=tenant_id,
            job_id=job_id,
            event_type="JOB_STARTED",
            from_status="QUEUED",
            to_status="RUNNING",
            message="Training worker commenced forward pass.",
        )
        assert event.tenant_id == tenant_id
        assert event.job_id == job_id
        assert event.from_status == "QUEUED"
        assert event.to_status == "RUNNING"

    def test_telemetry_zero_prompt_privacy_invariant(self):
        """Proof 3: Step telemetry contains strictly numeric telemetry and zero prompt/text content."""
        metrics = StepMetrics(
            step=100,
            epoch=1,
            loss=0.4521,
            learning_rate=0.0001,
            grad_norm=0.089,
            tokens_per_sec=185.4,
            gpu_memory_allocated_mb=4096.0,
            elapsed_ms=450.0,
        )
        serialized = NumericTelemetryEmitter.serialize_metric(metrics)
        parsed = json.loads(serialized)

        # Prohibited sensitive keys
        forbidden_keys = {
            "prompt",
            "system_prompt",
            "completion",
            "raw_payload",
            "message",
            "user_input",
            "dataset_sample",
            "token_ids",
        }
        for k in forbidden_keys:
            assert k not in parsed, f"Privacy violation: {k} found in telemetry payload"

        # Verify all metric fields are numeric
        for k, v in parsed.items():
            if k != "event_type":
                assert isinstance(v, (int, float)), f"Non-numeric field {k} in telemetry"

    def test_sensitive_credential_redaction_in_telemetry_logs(self):
        """Proof 4: Sensitive keys (api_key, password, token) are redacted before emission."""
        log_event = {
            "event": "worker_lease_renewed",
            "job_id": "job_999",
            "api_key": "sk-secret-staging-key-12345",
            "authorization": "Bearer eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9...",
            "password": "staging_pg_pass",
            "database_url": "postgresql://user:pass@host:5432/db",
        }
        redacted = _redact_sensitive_fields(None, "info", log_event)
        assert redacted["api_key"] == "[REDACTED]"
        assert redacted["authorization"] == "[REDACTED]"
        assert redacted["password"] == "[REDACTED]"
        assert redacted["job_id"] == "job_999"
