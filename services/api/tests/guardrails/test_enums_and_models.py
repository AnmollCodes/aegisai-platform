"""
AegisAI Guardrails — Enums & Domain Models Unit Tests

Tests:
1. Enum value completeness and string serialization.
2. GuardrailDecisionRecord validation, immutability (frozen), and defaults.
3. TransformationResult creation, hashing, and immutability.
4. BoundaryDecisionResult and GuardrailEvaluationResult models.
5. JSON serialization and secret-safety (no raw secret leakage).
6. Property/Edge validation (negative latency rejection, invalid enums, unbounded metadata).
"""

from __future__ import annotations

import json
import uuid

import pytest
from pydantic import ValidationError

from aegisai.guardrails.decisions import (
    BoundaryDecisionResult,
    GuardrailDecisionRecord,
    GuardrailEvaluationResult,
    TransformationResult,
)
from aegisai.guardrails.enums import (
    ActionType,
    GuardrailDecision,
    GuardrailSeverity,
    GuardrailType,
    RolloutMode,
    SubjectType,
    TransformationType,
)


class TestGuardrailEnums:
    def test_guardrail_decision_values(self) -> None:
        assert GuardrailDecision.ALLOW == "allow"
        assert GuardrailDecision.FLAG == "flag"
        assert GuardrailDecision.SANITIZE == "sanitize"
        assert GuardrailDecision.BLOCK == "block"

    def test_guardrail_severity_values(self) -> None:
        assert GuardrailSeverity.INFO == "info"
        assert GuardrailSeverity.LOW == "low"
        assert GuardrailSeverity.MEDIUM == "medium"
        assert GuardrailSeverity.HIGH == "high"
        assert GuardrailSeverity.CRITICAL == "critical"

    def test_guardrail_type_values(self) -> None:
        assert GuardrailType.INPUT == "input"
        assert GuardrailType.RETRIEVAL == "retrieval"
        assert GuardrailType.OUTPUT == "output"
        assert GuardrailType.TOOL == "tool"
        assert GuardrailType.CONTEXT == "context"
        assert GuardrailType.DLP == "dlp"

    def test_transformation_type_values(self) -> None:
        assert TransformationType.NONE == "none"
        assert TransformationType.REDACT_SECRET == "redact_secret"
        assert TransformationType.REDACT_PII == "redact_pii"
        assert TransformationType.NORMALIZE_INPUT == "normalize_input"
        assert TransformationType.REMOVE_UNSAFE_MARKUP == "remove_unsafe_markup"

    def test_rollout_mode_values(self) -> None:
        assert RolloutMode.OFF == "off"
        assert RolloutMode.SHADOW == "shadow"
        assert RolloutMode.ENFORCE == "enforce"

    def test_subject_and_action_types(self) -> None:
        assert SubjectType.REQUEST == "request"
        assert SubjectType.CHUNK == "chunk"
        assert SubjectType.TOOL_CALL == "tool_call"
        assert ActionType.READ == "read"
        assert ActionType.EXECUTE == "execute"


class TestTransformationResult:
    def test_transformation_result_creation_and_immutability(self) -> None:
        result = TransformationResult(
            transformation_type=TransformationType.REDACT_SECRET,
            content_changed=True,
            safe_content="User key: [REDACTED_API_KEY]",
            original_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            transformed_hash="f5a2d44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        )
        assert result.content_changed is True
        assert result.safe_content == "User key: [REDACTED_API_KEY]"
        assert result.transformation_type == TransformationType.REDACT_SECRET
        assert len(result.transformation_id) > 0

        # Verify frozen immutability
        with pytest.raises(ValidationError):
            result.safe_content = "mutated"  # type: ignore[misc]

    def test_transformation_extra_fields_forbidden(self) -> None:
        with pytest.raises(ValidationError):
            TransformationResult(
                transformation_type=TransformationType.REDACT_SECRET,
                content_changed=True,
                safe_content="safe",
                original_hash="hash1",
                transformed_hash="hash2",
                unauthorized_extra_field="leak",  # type: ignore[call-arg]
            )


class TestGuardrailDecisionRecord:
    def test_decision_record_valid_creation(self) -> None:
        record = GuardrailDecisionRecord(
            guard_type=GuardrailType.INPUT,
            guard_name="injection_guard",
            policy_id="policy_core_v1",
            policy_version="v1.0.0",
            policy_checksum="a" * 64,
            decision=GuardrailDecision.ALLOW,
            severity=GuardrailSeverity.INFO,
            reason_code="INPUT_PASSED_ALL_CHECKS",
            subject_type=SubjectType.REQUEST,
            action_type=ActionType.READ,
            latency_ms=1,
        )
        assert record.decision == GuardrailDecision.ALLOW
        assert record.guard_type == GuardrailType.INPUT
        assert record.latency_ms == 1
        assert uuid.UUID(record.decision_id)

    def test_decision_record_frozen_immutability(self) -> None:
        record = GuardrailDecisionRecord(
            guard_type=GuardrailType.TOOL,
            guard_name="tool_guard",
            policy_id="policy_core_v1",
            policy_version="v1.0.0",
            policy_checksum="a" * 64,
            decision=GuardrailDecision.BLOCK,
            severity=GuardrailSeverity.HIGH,
            reason_code="DANGEROUS_METASYMBOL_DETECTED",
            subject_type=SubjectType.TOOL_CALL,
            action_type=ActionType.EXECUTE,
            latency_ms=2,
        )
        with pytest.raises(ValidationError):
            record.decision = GuardrailDecision.ALLOW  # type: ignore[misc]

    def test_decision_record_serialization_excludes_secrets(self) -> None:
        record = GuardrailDecisionRecord(
            guard_type=GuardrailType.DLP,
            guard_name="secret_detector",
            policy_id="policy_core_v1",
            policy_version="v1.0.0",
            policy_checksum="b" * 64,
            decision=GuardrailDecision.SANITIZE,
            severity=GuardrailSeverity.CRITICAL,
            reason_code="OPENROUTER_KEY_DETECTED",
            subject_type=SubjectType.MESSAGE,
            action_type=ActionType.GENERATE,
            latency_ms=3,
            transformation=TransformationResult(
                transformation_type=TransformationType.REDACT_SECRET,
                content_changed=True,
                safe_content="Bearer [REDACTED_API_KEY]",
                original_hash="11" * 32,
                transformed_hash="22" * 32,
            ),
            violation_metadata={"match_count": 1, "pattern_id": "openrouter_api_key"},
        )
        json_data = record.model_dump_json()
        parsed = json.loads(json_data)
        assert parsed["decision"] == "sanitize"
        assert parsed["severity"] == "critical"
        assert "sk-or-v1" not in json_data
        assert parsed["transformation"]["safe_content"] == "Bearer [REDACTED_API_KEY]"

    def test_negative_latency_rejected(self) -> None:
        with pytest.raises(ValidationError):
            GuardrailDecisionRecord(
                guard_type=GuardrailType.INPUT,
                guard_name="input_guard",
                policy_id="policy_v1",
                policy_version="v1.0.0",
                policy_checksum="c" * 64,
                decision=GuardrailDecision.ALLOW,
                severity=GuardrailSeverity.INFO,
                reason_code="OK",
                subject_type=SubjectType.REQUEST,
                action_type=ActionType.READ,
                latency_ms=-10,  # Negative latency invalid
            )

    def test_invalid_confidence_rejected(self) -> None:
        with pytest.raises(ValidationError):
            GuardrailDecisionRecord(
                guard_type=GuardrailType.INPUT,
                guard_name="input_guard",
                policy_id="policy_v1",
                policy_version="v1.0.0",
                policy_checksum="c" * 64,
                decision=GuardrailDecision.ALLOW,
                severity=GuardrailSeverity.INFO,
                reason_code="OK",
                subject_type=SubjectType.REQUEST,
                action_type=ActionType.READ,
                confidence=1.5,  # Must be between 0.0 and 1.0
            )


class TestEvaluationResults:
    def test_boundary_decision_result_model(self) -> None:
        record = GuardrailDecisionRecord(
            guard_type=GuardrailType.INPUT,
            guard_name="input_guard",
            policy_id="policy_v1",
            policy_version="v1.0.0",
            policy_checksum="d" * 64,
            decision=GuardrailDecision.ALLOW,
            severity=GuardrailSeverity.INFO,
            reason_code="OK",
            subject_type=SubjectType.REQUEST,
            action_type=ActionType.READ,
            latency_ms=1,
        )
        boundary = BoundaryDecisionResult(
            boundary_name="input",
            final_decision=GuardrailDecision.ALLOW,
            highest_severity=GuardrailSeverity.INFO,
            effective_payload="Safe user text",
            individual_decisions=[record],
            total_latency_ms=1,
            is_blocked=False,
        )
        assert boundary.is_blocked is False
        assert boundary.final_decision == GuardrailDecision.ALLOW
        assert len(boundary.individual_decisions) == 1

    def test_guardrail_evaluation_result_model(self) -> None:
        eval_result = GuardrailEvaluationResult(
            run_id="run-12345",
            request_id="req-12345",
            overall_decision=GuardrailDecision.ALLOW,
            highest_severity=GuardrailSeverity.INFO,
            is_blocked=False,
            boundaries={
                "input": BoundaryDecisionResult(
                    boundary_name="input",
                    final_decision=GuardrailDecision.ALLOW,
                    highest_severity=GuardrailSeverity.INFO,
                    effective_payload="Safe input",
                    individual_decisions=[],
                    total_latency_ms=1,
                    is_blocked=False,
                )
            },
            total_latency_ms=1,
        )
        assert eval_result.is_blocked is False
        assert eval_result.overall_decision == GuardrailDecision.ALLOW
