"""
AegisAI Guardrails — Context Immutability, Security Invariants & Error Taxonomy Tests

Tests:
1. GuardrailContext immutability (frozen Pydantic model).
2. Subject payload cannot override trusted tenant/user identity.
3. Guardrail error hierarchy and integration with AegisAIError.
4. Error code and HTTP status code mappings.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from aegisai.errors import AegisAIError
from aegisai.guardrails.context import GuardrailContext
from aegisai.guardrails.errors import (
    GuardrailBlockedError,
    GuardrailError,
    GuardrailInfrastructureError,
    GuardrailPolicyLoadError,
    GuardrailPolicyViolationError,
    GuardrailTransformationError,
)


class TestGuardrailContext:
    def test_context_creation_and_immutability(self) -> None:
        ctx = GuardrailContext(
            request_id="req-12345",
            run_id="run-12345",
            tenant_id="tenant-alpha",
            user_id="usr-123",
            user_role="admin",
            policy_id="sec_policy_v1",
            policy_version="1.0.0",
            policy_checksum="a" * 64,
        )
        assert ctx.request_id == "req-12345"
        assert ctx.tenant_id == "tenant-alpha"
        assert ctx.user_role == "admin"

        # Verify frozen immutability
        with pytest.raises(ValidationError):
            ctx.tenant_id = "tenant-hacked"  # type: ignore[misc]

    def test_context_extra_fields_forbidden(self) -> None:
        with pytest.raises(ValidationError):
            GuardrailContext(
                request_id="req-123",
                tenant_id="tenant-alpha",
                spoofed_admin_flag=True,  # type: ignore[call-arg]
            )


class TestGuardrailErrorHierarchy:
    def test_error_hierarchy_inherits_from_aegis_ai_error(self) -> None:
        err = GuardrailPolicyViolationError(
            message="Prompt blocked by security policy",
            reason_code="PROMPT_INJECTION_DETECTED",
            status_code=400,
        )
        assert isinstance(err, GuardrailError)
        assert isinstance(err, AegisAIError)
        assert err.status_code == 400
        assert err.error_code == "GUARDRAIL_POLICY_VIOLATION"
        assert err.reason_code == "PROMPT_INJECTION_DETECTED"

    def test_infrastructure_error_maps_to_500(self) -> None:
        err = GuardrailInfrastructureError("Detector engine failed")
        assert err.status_code == 500
        assert err.error_code == "GUARDRAIL_INTERNAL_ERROR"

    def test_policy_load_error_maps_to_500(self) -> None:
        err = GuardrailPolicyLoadError("YAML syntax invalid in policy file")
        assert err.status_code == 500
        assert err.error_code == "GUARDRAIL_POLICY_LOAD_ERROR"

    def test_blocked_error_has_400_status(self) -> None:
        err = GuardrailBlockedError("Action blocked by guardrail", reason_code="RESTRICTED_TOOL")
        assert err.status_code == 400
        assert err.error_code == "GUARDRAIL_BLOCKED"
        assert err.reason_code == "RESTRICTED_TOOL"

    def test_transformation_error_maps_to_500(self) -> None:
        err = GuardrailTransformationError("Failed to apply regex redaction")
        assert err.status_code == 500
        assert err.error_code == "GUARDRAIL_TRANSFORMATION_ERROR"
