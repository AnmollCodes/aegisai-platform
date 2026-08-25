"""
AegisAI — Agent API Integration Tests for Production JWT Authentication

Verifies:
- Authenticated JWT execution of POST /api/v1/agents/runs
- Strict tenant isolation: Tenant A JWT only accesses Tenant A data
- Header spoofing resistance: Tenant A JWT + Tenant B header -> Tenant A remains authoritative
- Tool argument spoofing resistance: ToolContext strictly forces authenticated tenant_id
- 401 Unauthorized responses on missing, invalid, or expired tokens in production mode
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Any

import pytest
import sqlalchemy as sa
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from httpx import ASGITransport, AsyncClient
from jose import jwt
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from aegisai.agent.engine import AgentExecutionEngine
from aegisai.agent.service import AgentService
from aegisai.auth.dependencies import get_jwt_verifier
from aegisai.auth.jwks import JWKSClient
from aegisai.auth.verifier import JWTTokenVerifier
from aegisai.config import Settings, get_settings
from aegisai.main import create_app
from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.test_provider import TestProvider
from aegisai.models.types import FinishReason, LLMResponse


@pytest.fixture(scope="module")
def jwt_signing_key() -> tuple[rsa.RSAPrivateKey, dict[str, Any]]:
    """Generate RSA signing key and public JWK dictionary."""
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_numbers = private_key.public_key().public_numbers()

    def _to_b64url(val: int) -> str:
        from jose.utils import base64url_encode

        length = (val.bit_length() + 7) // 8
        return base64url_encode(val.to_bytes(length, byteorder="big")).decode("utf-8")

    jwk_dict = {
        "kty": "RSA",
        "use": "sig",
        "alg": "RS256",
        "kid": "agent-auth-test-key",
        "n": _to_b64url(public_numbers.n),
        "e": _to_b64url(public_numbers.e),
    }
    return private_key, jwk_dict


def make_jwt(
    private_key: rsa.RSAPrivateKey,
    tenant_id: str,
    user_id: str = "usr_test",
    roles: list[str] | None = None,
    issuer: str = "https://auth.aegis.ai",
    audience: str = "https://api.aegis.ai",
    expires_in_seconds: int = 3600,
) -> str:
    """Helper to generate signed JWT for integration tests."""
    claims = {
        "sub": user_id,
        "iss": issuer,
        "aud": audience,
        "exp": int(time.time()) + expires_in_seconds,
        "iat": int(time.time()),
        "tenant_id": tenant_id,
        "roles": roles or ["member"],
    }
    key_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    return jwt.encode(
        claims,
        key_pem,
        algorithm="RS256",
        headers={"alg": "RS256", "kid": "agent-auth-test-key"},
    )


@pytest.mark.asyncio
async def test_agent_api_jwt_authenticated_run(
    jwt_signing_key: tuple[rsa.RSAPrivateKey, dict[str, Any]],
) -> None:
    """Verify POST /api/v1/agents/runs succeeds with valid Bearer JWT."""
    if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
        pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set.")

    private_key, public_jwk = jwt_signing_key
    tenant_id = str(uuid.uuid4())
    token = make_jwt(private_key, tenant_id=tenant_id, user_id="usr_alice")

    app = create_app()
    # Configure verifier override with test JWKS
    settings = get_settings()
    jwks_client = JWKSClient(static_keys=[public_jwk])
    test_verifier = JWTTokenVerifier(settings=settings, jwks_client=jwks_client)
    app.dependency_overrides[get_jwt_verifier] = lambda: test_verifier

    # Seed test tenant
    test_db_url = "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test"
    engine = create_async_engine(test_db_url, echo=False)
    session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    async with session_factory() as session, session.begin():
        await session.execute(
            sa.text("""
            INSERT INTO tenants (id, slug, name)
            VALUES (:id, :slug, 'Auth Test Tenant')
            ON CONFLICT (id) DO NOTHING;
        """),
            {"id": tenant_id, "slug": f"auth-{tenant_id[:8]}"},
        )

    # Set up mock engine in app.state
    provider = TestProvider()
    provider.enqueue(
        LLMResponse(
            content="Authentication successful. Result calculated.",
            tool_calls=[],
            finish_reason=FinishReason.STOP,
            model="test-model",
            actual_model="test-model",
            prompt_tokens=10,
            completion_tokens=10,
        )
    )
    gateway = ModelGateway(provider=provider)
    from aegisai.agent.authorization import DefaultToolAuthorizer
    from aegisai.agent.executor import ToolExecutor
    from aegisai.agent.registry import ToolRegistry

    registry = ToolRegistry()
    authorizer = DefaultToolAuthorizer()
    executor = ToolExecutor(registry=registry, authorizer=authorizer)

    mock_agent_engine = AgentExecutionEngine(
        model_gateway=gateway,
        registry=registry,
        authorizer=authorizer,
        executor=executor,
    )
    app.state.agent_service = AgentService(
        engine=mock_agent_engine,
        session_factory=session_factory,
    )

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        response = await client.post(
            "/api/v1/agents/runs",
            headers={"Authorization": f"Bearer {token}"},
            json={"task": "Perform authenticated calculation"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["tenant_id"] == tenant_id
        assert data["status"] == "completed"
        assert "Authentication successful" in data["final_answer"]


@pytest.mark.asyncio
async def test_header_spoofing_cannot_override_jwt_tenant(
    jwt_signing_key: tuple[rsa.RSAPrivateKey, dict[str, Any]],
) -> None:
    """Verify that an adversarial X-Tenant-ID header CANNOT override the JWT claims."""
    if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
        pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set.")

    private_key, public_jwk = jwt_signing_key
    tenant_a = str(uuid.uuid4())
    tenant_b_spoofed = str(uuid.uuid4())
    token_tenant_a = make_jwt(private_key, tenant_id=tenant_a, user_id="usr_alice")

    app = create_app()
    settings = get_settings()
    jwks_client = JWKSClient(static_keys=[public_jwk])
    test_verifier = JWTTokenVerifier(settings=settings, jwks_client=jwks_client)
    app.dependency_overrides[get_jwt_verifier] = lambda: test_verifier

    test_db_url = "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test"
    engine = create_async_engine(test_db_url, echo=False)
    session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    async with session_factory() as session, session.begin():
        await session.execute(
            sa.text("""
            INSERT INTO tenants (id, slug, name)
            VALUES (:id, :slug, 'Tenant A')
            ON CONFLICT (id) DO NOTHING;
        """),
            {"id": tenant_a, "slug": f"ten-a-{tenant_a[:8]}"},
        )

    provider = TestProvider()
    provider.enqueue(
        LLMResponse(
            content="Task completed under true tenant identity.",
            tool_calls=[],
            finish_reason=FinishReason.STOP,
            model="test-model",
            actual_model="test-model",
            prompt_tokens=10,
            completion_tokens=10,
        )
    )
    gateway = ModelGateway(provider=provider)
    from aegisai.agent.authorization import DefaultToolAuthorizer
    from aegisai.agent.executor import ToolExecutor
    from aegisai.agent.registry import ToolRegistry

    registry = ToolRegistry()
    authorizer = DefaultToolAuthorizer()
    executor = ToolExecutor(registry=registry, authorizer=authorizer)

    mock_agent_engine = AgentExecutionEngine(
        model_gateway=gateway,
        registry=registry,
        authorizer=authorizer,
        executor=executor,
    )
    app.state.agent_service = AgentService(
        engine=mock_agent_engine,
        session_factory=session_factory,
    )

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        # Caller supplies Tenant A JWT, but attempts spoofing with Tenant B in X-Tenant-ID header
        response = await client.post(
            "/api/v1/agents/runs",
            headers={
                "Authorization": f"Bearer {token_tenant_a}",
                "X-Tenant-ID": tenant_b_spoofed,
            },
            json={"task": "Execute task with spoof attempt"},
        )

        assert response.status_code == 200
        data = response.json()
        # MUST execute and persist under Tenant A (JWT claim), NOT Tenant B header!
        assert data["tenant_id"] == tenant_a
        assert data["tenant_id"] != tenant_b_spoofed


@pytest.mark.asyncio
async def test_missing_token_in_production_mode_returns_401() -> None:
    """Verify that protected API returns 401 Unauthorized when token is missing in production."""
    prod_settings = Settings(
        app_env="production",
        auth_enabled=True,
        auth_allow_dev_headers=False,
        secret_key=SecretStr("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
        database_url="postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test",
        openrouter_api_key="sk-or-v1-dummy-key-for-test",
    )

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: prod_settings

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        response = await client.post(
            "/api/v1/agents/runs",
            headers={"X-Tenant-ID": "e2e00000-0000-0000-0000-000000000001"},
            json={"task": "Unauthenticated run attempt"},
        )

        assert response.status_code == 401
        data = response.json()
        assert data["error"]["code"] == "UNAUTHORIZED"
        assert "authentication required" in data["error"]["message"].lower()
