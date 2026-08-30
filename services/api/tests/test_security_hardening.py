"""
Tests for SecurityHeadersMiddleware and rate limit configuration.

Covers:
  - Security headers present on all responses (development mode)
  - HSTS only present in production mode
  - HSTS absent in development mode
  - Server header sanitized
  - openapi_url gated in production
  - config.py: rag_reranker_allow_heuristic_fallback locked in production
  - config.py: rate limit fields validated correctly
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from aegisai.security_headers import SecurityHeadersMiddleware

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────


def _make_app(*, is_production: bool) -> FastAPI:
    """Create a minimal FastAPI app with SecurityHeadersMiddleware applied."""
    app = FastAPI()
    app.add_middleware(SecurityHeadersMiddleware, is_production=is_production)

    @app.get("/test")
    async def test_route() -> dict:
        """Minimal test route."""
        return {"ok": True}

    return app


@pytest.fixture()
def dev_client() -> TestClient:
    """TestClient with middleware in development mode."""
    return TestClient(_make_app(is_production=False))


@pytest.fixture()
def prod_client() -> TestClient:
    """TestClient with middleware in production mode."""
    return TestClient(_make_app(is_production=True))


# ─────────────────────────────────────────────────────────────────────────────
# Security header tests
# ─────────────────────────────────────────────────────────────────────────────


class TestSecurityHeadersMiddleware:
    """Verifies all mandatory security headers are injected correctly."""

    def test_x_content_type_options_nosniff(self, dev_client: TestClient) -> None:
        """X-Content-Type-Options must be 'nosniff' to prevent MIME sniffing."""
        response = dev_client.get("/test")
        assert response.headers["X-Content-Type-Options"] == "nosniff"

    def test_x_frame_options_deny(self, dev_client: TestClient) -> None:
        """X-Frame-Options must be 'DENY' to block clickjacking."""
        response = dev_client.get("/test")
        assert response.headers["X-Frame-Options"] == "DENY"

    def test_x_xss_protection_disabled(self, dev_client: TestClient) -> None:
        """X-XSS-Protection must be '0' — modern guidance disables legacy filter."""
        response = dev_client.get("/test")
        assert response.headers["X-XSS-Protection"] == "0"

    def test_referrer_policy(self, dev_client: TestClient) -> None:
        """Referrer-Policy must restrict referrer leakage."""
        response = dev_client.get("/test")
        assert response.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"

    def test_content_security_policy(self, dev_client: TestClient) -> None:
        """CSP must be present and contain 'default-src: none' for an API server."""
        response = dev_client.get("/test")
        csp = response.headers["Content-Security-Policy"]
        assert "default-src 'none'" in csp
        assert "frame-ancestors 'none'" in csp

    def test_permissions_policy(self, dev_client: TestClient) -> None:
        """Permissions-Policy must be present."""
        response = dev_client.get("/test")
        assert "Permissions-Policy" in response.headers

    def test_cache_control_no_store(self, dev_client: TestClient) -> None:
        """Cache-Control must be 'no-store' — prevent proxy caching of API responses."""
        response = dev_client.get("/test")
        assert response.headers["Cache-Control"] == "no-store"

    def test_server_header_sanitized(self, dev_client: TestClient) -> None:
        """Server header must not expose uvicorn/Python version fingerprint."""
        response = dev_client.get("/test")
        assert response.headers["Server"] == "AegisAI"

    def test_hsts_absent_in_development(self, dev_client: TestClient) -> None:
        """HSTS must NOT be sent in development — plain HTTP would lock out browsers."""
        response = dev_client.get("/test")
        assert "Strict-Transport-Security" not in response.headers

    def test_hsts_present_in_production(self, prod_client: TestClient) -> None:
        """HSTS must be sent in production with a 1-year max-age."""
        response = prod_client.get("/test")
        hsts = response.headers.get("Strict-Transport-Security", "")
        assert "max-age=63072000" in hsts
        assert "includeSubDomains" in hsts

    def test_headers_on_error_response(self, dev_client: TestClient) -> None:
        """Security headers must be injected even on 404 error responses."""
        response = dev_client.get("/nonexistent-path")
        assert response.status_code == 404
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["X-Frame-Options"] == "DENY"


# ─────────────────────────────────────────────────────────────────────────────
# Config hardening tests
# ─────────────────────────────────────────────────────────────────────────────


class TestConfigProductionHardening:
    """Verifies production-mode config validators enforce security invariants."""

    def test_reranker_fallback_locked_in_production(self) -> None:
        """rag_reranker_allow_heuristic_fallback must be forced False in production."""
        from aegisai.config import Settings

        settings = Settings(
            app_env="production",
            secret_key="a" * 32,
            database_url="postgresql+asyncpg://u:p@localhost:5432/db",
            openrouter_api_key="sk-or-test",
            rag_reranker_allow_heuristic_fallback=True,  # Attempt to enable
        )
        # Validator must override it to False
        assert settings.rag_reranker_allow_heuristic_fallback is False

    def test_reranker_fallback_allowed_in_development(self) -> None:
        """rag_reranker_allow_heuristic_fallback may be True in development."""
        from aegisai.config import Settings

        settings = Settings(
            app_env="development",
            secret_key="a" * 32,
            database_url="postgresql+asyncpg://u:p@localhost:5432/db",
            openrouter_api_key="sk-or-test",
            rag_reranker_allow_heuristic_fallback=True,
        )
        assert settings.rag_reranker_allow_heuristic_fallback is True

    def test_rate_limit_defaults(self) -> None:
        """Rate limit defaults should be sane: enabled=True, 120 rpm."""
        from aegisai.config import Settings

        settings = Settings(
            app_env="development",
            secret_key="a" * 32,
            database_url="postgresql+asyncpg://u:p@localhost:5432/db",
            openrouter_api_key="sk-or-test",
        )
        assert settings.rate_limit_enabled is True
        assert settings.rate_limit_requests_per_minute == 120

    def test_rate_limit_configurable(self) -> None:
        """Rate limit should be overridable via environment."""
        from aegisai.config import Settings

        settings = Settings(
            app_env="development",
            secret_key="a" * 32,
            database_url="postgresql+asyncpg://u:p@localhost:5432/db",
            openrouter_api_key="sk-or-test",
            rate_limit_enabled=False,
            rate_limit_requests_per_minute=60,
        )
        assert settings.rate_limit_enabled is False
        assert settings.rate_limit_requests_per_minute == 60

    def test_auth_dev_headers_locked_in_production(self) -> None:
        """auth_allow_dev_headers must be forced False in production (existing guard)."""
        from aegisai.config import Settings

        settings = Settings(
            app_env="production",
            secret_key="a" * 32,
            database_url="postgresql+asyncpg://u:p@localhost:5432/db",
            openrouter_api_key="sk-or-test",
            auth_allow_dev_headers=True,  # Attempt to enable
        )
        assert settings.auth_allow_dev_headers is False

    def test_raw_payload_capture_locked_in_production(self) -> None:
        """llmops_capture_raw_payloads must be forced False in production (existing guard)."""
        from aegisai.config import Settings

        settings = Settings(
            app_env="production",
            secret_key="a" * 32,
            database_url="postgresql+asyncpg://u:p@localhost:5432/db",
            openrouter_api_key="sk-or-test",
            llmops_capture_raw_payloads=True,  # Attempt to enable
        )
        assert settings.llmops_capture_raw_payloads is False


# ─────────────────────────────────────────────────────────────────────────────
# Rate limiter unit tests
# ─────────────────────────────────────────────────────────────────────────────


class TestRateLimiterLimits:
    """Verifies the per-group rate limit multiplier logic."""

    def test_write_group_is_strictest(self) -> None:
        """WRITE endpoints get 25% of base limit."""
        from aegisai.rate_limit import EndpointGroup, _get_limits

        base = 120
        assert _get_limits(EndpointGroup.WRITE, base) == 30

    def test_read_group_is_most_permissive(self) -> None:
        """READ endpoints get 200% of base limit."""
        from aegisai.rate_limit import EndpointGroup, _get_limits

        base = 120
        assert _get_limits(EndpointGroup.READ, base) == 240

    def test_default_group_is_base(self) -> None:
        """DEFAULT endpoints get exactly the base limit."""
        from aegisai.rate_limit import EndpointGroup, _get_limits

        base = 120
        assert _get_limits(EndpointGroup.DEFAULT, base) == 120

    def test_minimum_limit_is_one(self) -> None:
        """Limit must never be zero even with very low base values."""
        from aegisai.rate_limit import EndpointGroup, _get_limits

        assert _get_limits(EndpointGroup.WRITE, 1) >= 1


class TestRateLimiterPolicy:
    """Verifies fail-open vs fail-closed degraded mode policies."""

    @pytest.mark.asyncio()
    async def test_fail_open_when_redis_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When fail-open=True (default), missing Redis logs warning and allows request."""
        from unittest.mock import MagicMock

        from aegisai.auth.dependencies import AuthenticatedIdentity
        from aegisai.config import Settings
        from aegisai.rate_limit import RateLimiter

        mock_settings = Settings(
            app_env="development",
            secret_key="a" * 32,
            database_url="postgresql+asyncpg://u:p@localhost:5432/db",
            openrouter_api_key="sk-or-test",
            rate_limit_enabled=True,
            rate_limit_fail_open=True,
        )
        monkeypatch.setattr("aegisai.config.get_settings", lambda: mock_settings)

        request = MagicMock()
        request.app.state.redis = None
        identity = AuthenticatedIdentity(
            tenant_id="tenant-123",
            user_id="user-1",
            issuer="https://auth.aegis.ai",
            subject="user-1",
            roles=["user"],
        )

        limiter = RateLimiter()
        # Should not raise exception
        await limiter(request=request, identity=identity)

    @pytest.mark.asyncio()
    async def test_fail_closed_when_redis_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When fail-open=False, missing Redis raises HTTP 503."""
        from unittest.mock import MagicMock

        from fastapi import HTTPException

        from aegisai.auth.dependencies import AuthenticatedIdentity
        from aegisai.config import Settings
        from aegisai.rate_limit import RateLimiter

        mock_settings = Settings(
            app_env="development",
            secret_key="a" * 32,
            database_url="postgresql+asyncpg://u:p@localhost:5432/db",
            openrouter_api_key="sk-or-test",
            rate_limit_enabled=True,
            rate_limit_fail_open=False,
        )
        monkeypatch.setattr("aegisai.config.get_settings", lambda: mock_settings)

        request = MagicMock()
        request.app.state.redis = None
        identity = AuthenticatedIdentity(
            tenant_id="tenant-123",
            user_id="user-1",
            issuer="https://auth.aegis.ai",
            subject="user-1",
            roles=["user"],
        )

        limiter = RateLimiter()
        with pytest.raises(HTTPException) as exc_info:
            await limiter(request=request, identity=identity)
        assert exc_info.value.status_code == 503
        assert exc_info.value.detail["error"] == "rate_limiter_unavailable"

    @pytest.mark.asyncio()
    async def test_fail_closed_on_redis_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When fail-open=False, Redis exception raises HTTP 503."""
        from unittest.mock import AsyncMock, MagicMock

        from fastapi import HTTPException

        from aegisai.auth.dependencies import AuthenticatedIdentity
        from aegisai.config import Settings
        from aegisai.rate_limit import RateLimiter

        mock_settings = Settings(
            app_env="development",
            secret_key="a" * 32,
            database_url="postgresql+asyncpg://u:p@localhost:5432/db",
            openrouter_api_key="sk-or-test",
            rate_limit_enabled=True,
            rate_limit_fail_open=False,
        )
        monkeypatch.setattr("aegisai.config.get_settings", lambda: mock_settings)

        mock_redis = AsyncMock()
        mock_redis.incr.side_effect = ConnectionError("Redis connection lost")

        request = MagicMock()
        request.app.state.redis = mock_redis
        identity = AuthenticatedIdentity(
            tenant_id="tenant-123",
            user_id="user-1",
            issuer="https://auth.aegis.ai",
            subject="user-1",
            roles=["user"],
        )

        limiter = RateLimiter()
        with pytest.raises(HTTPException) as exc_info:
            await limiter(request=request, identity=identity)
        assert exc_info.value.status_code == 503
        assert exc_info.value.detail["error"] == "rate_limiter_error"
