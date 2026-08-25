"""Tests for structured logging and sensitive field redaction."""

from __future__ import annotations


class TestSensitiveFieldRedaction:
    """Test that sensitive fields are redacted from log output."""

    def test_api_key_is_redacted(self) -> None:
        """Log entries containing 'api_key' field have value replaced with [REDACTED]."""
        from aegisai.logging import _redact_sensitive_fields

        event_dict = {
            "event": "test_event",
            "api_key": "sk-real-secret-key-12345",
            "user_id": "user-123",
        }
        result = _redact_sensitive_fields(None, "info", event_dict)  # type: ignore
        assert result["api_key"] == "[REDACTED]"
        assert result["user_id"] == "user-123"
        assert result["event"] == "test_event"

    def test_password_is_redacted(self) -> None:
        """Log entries with 'password' field have value replaced."""
        from aegisai.logging import _redact_sensitive_fields

        event_dict = {"event": "login", "password": "supersecret123"}
        result = _redact_sensitive_fields(None, "info", event_dict)  # type: ignore
        assert result["password"] == "[REDACTED]"

    def test_token_is_redacted(self) -> None:
        """Log entries with 'token' field are redacted."""
        from aegisai.logging import _redact_sensitive_fields

        event_dict = {"event": "auth", "access_token": "eyJhbGc...", "user": "alice"}
        result = _redact_sensitive_fields(None, "info", event_dict)  # type: ignore
        assert result["access_token"] == "[REDACTED]"
        assert result["user"] == "alice"

    def test_authorization_header_is_redacted(self) -> None:
        """Log entries with 'authorization' field are redacted."""
        from aegisai.logging import _redact_sensitive_fields

        event_dict = {
            "event": "request",
            "authorization": "Bearer eyJhbGc...",
        }
        result = _redact_sensitive_fields(None, "info", event_dict)  # type: ignore
        assert result["authorization"] == "[REDACTED]"

    def test_event_message_is_never_redacted(self) -> None:
        """The 'event' key itself is never redacted even if it contains 'key'."""
        from aegisai.logging import _redact_sensitive_fields

        event_dict = {"event": "api_key_rotated", "api_key": "secret"}
        result = _redact_sensitive_fields(None, "info", event_dict)  # type: ignore
        # event is preserved (it's the log message)
        assert result["event"] == "api_key_rotated"
        # but the actual key value is redacted
        assert result["api_key"] == "[REDACTED]"

    def test_non_sensitive_fields_preserved(self) -> None:
        """Non-sensitive fields are not touched by redaction."""
        from aegisai.logging import _redact_sensitive_fields

        event_dict = {
            "event": "user_created",
            "user_id": "uuid-123",
            "email": "user@example.com",
            "tenant": "acme",
            "latency_ms": 42,
        }
        result = _redact_sensitive_fields(None, "info", event_dict)  # type: ignore
        assert result["user_id"] == "uuid-123"
        assert result["email"] == "user@example.com"
        assert result["tenant"] == "acme"
        assert result["latency_ms"] == 42


class TestRequestContextInjection:
    """Test that request context is injected into log entries."""

    def test_request_id_injected_from_contextvar(self) -> None:
        """request_id from contextvar appears in log entries."""
        from aegisai.logging import _inject_request_context, request_id_ctx

        token = request_id_ctx.set("test-request-id-999")
        try:
            event_dict = {"event": "test"}
            result = _inject_request_context(None, "info", event_dict)  # type: ignore
            assert result["request_id"] == "test-request-id-999"
        finally:
            request_id_ctx.reset(token)

    def test_empty_request_id_not_injected(self) -> None:
        """Empty request_id is not added to log entries."""
        from aegisai.logging import _inject_request_context, request_id_ctx

        token = request_id_ctx.set("")
        try:
            event_dict = {"event": "test"}
            result = _inject_request_context(None, "info", event_dict)  # type: ignore
            assert "request_id" not in result
        finally:
            request_id_ctx.reset(token)

    def test_trace_id_injected_from_contextvar(self) -> None:
        """trace_id from contextvar appears in log entries."""
        from aegisai.logging import _inject_request_context, trace_id_ctx

        token = trace_id_ctx.set("trace-abc-123")
        try:
            event_dict = {"event": "test"}
            result = _inject_request_context(None, "info", event_dict)  # type: ignore
            assert result["trace_id"] == "trace-abc-123"
        finally:
            trace_id_ctx.reset(token)


class TestIsSensitiveKey:
    """Test the sensitive key detection function."""

    def test_detects_api_key(self) -> None:
        from aegisai.logging import _is_sensitive_key

        assert _is_sensitive_key("api_key") is True
        assert _is_sensitive_key("openrouter_api_key") is True
        assert _is_sensitive_key("OPENROUTER_API_KEY") is True

    def test_detects_password(self) -> None:
        from aegisai.logging import _is_sensitive_key

        assert _is_sensitive_key("password") is True
        assert _is_sensitive_key("hashed_password") is True
        assert _is_sensitive_key("PASSWORD") is True

    def test_detects_secret(self) -> None:
        from aegisai.logging import _is_sensitive_key

        assert _is_sensitive_key("secret") is True
        assert _is_sensitive_key("secret_key") is True

    def test_non_sensitive_keys(self) -> None:
        from aegisai.logging import _is_sensitive_key

        assert _is_sensitive_key("user_id") is False
        assert _is_sensitive_key("email") is False
        assert _is_sensitive_key("latency_ms") is False
        assert _is_sensitive_key("tenant_slug") is False
        assert _is_sensitive_key("request_id") is False
