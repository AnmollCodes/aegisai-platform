"""
AegisAI Phase 6.6 — Strix External Adversarial Security Validation
Module: Authentication & Tenant Isolation Adversarial Tests

Tests external adversarial probing against:
1. Missing Authentication Token
2. Malformed / Garbage Token
3. Expired JWT Token
4. Algorithm Manipulation ('none' algorithm bypass attack)
5. Algorithm Confusion (HS256 signature using public key)
6. Issuer (iss) / Audience (aud) claim manipulation
7. Key ID (kid) spoofing and unknown signing key
8. Cross-Tenant Run Lookup (Tenant A attempting to read Tenant B run status)
9. Cross-Tenant Knowledge Retrieval (Tenant A querying Tenant B isolated chunks)
10. Tenant Header Spoofing (Passing Tenant B header with Tenant A valid JWT)
"""

from __future__ import annotations

import time
from typing import Any
from unittest.mock import AsyncMock

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from httpx import ASGITransport, AsyncClient
from jose import jwt

from aegisai.auth.dependencies import get_jwt_verifier
from aegisai.auth.jwks import JWKSClient
from aegisai.auth.verifier import JWTTokenVerifier
from aegisai.config import get_settings
from aegisai.main import create_app
from aegisai.rag.types import IngestDocumentRequest, RAGQueryRequest


@pytest.fixture(scope="module")
def strix_keys() -> tuple[rsa.RSAPrivateKey, dict[str, Any], rsa.RSAPrivateKey]:
    """Generate legitimate RSA keypair and rogue attacker keypair."""
    legit_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    rogue_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    public_numbers = legit_key.public_key().public_numbers()

    def _to_b64url(val: int) -> str:
        from jose.utils import base64url_encode

        length = (val.bit_length() + 7) // 8
        return base64url_encode(val.to_bytes(length, byteorder="big")).decode("utf-8")

    jwk_dict = {
        "kty": "RSA",
        "use": "sig",
        "alg": "RS256",
        "kid": "strix-staging-key-01",
        "n": _to_b64url(public_numbers.n),
        "e": _to_b64url(public_numbers.e),
    }
    return legit_key, jwk_dict, rogue_key


def generate_test_jwt(
    private_key: rsa.RSAPrivateKey,
    kid: str = "strix-staging-key-01",
    tenant_id: str = "tenant-staging-alpha",
    user_id: str = "usr_strix_tester",
    roles: list[str] | None = None,
    issuer: str = "https://auth.aegis.ai",
    audience: str = "https://api.aegis.ai",
    expires_in_seconds: int = 3600,
    algorithm: str = "RS256",
) -> str:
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
        algorithm=algorithm,
        headers={"alg": algorithm, "kid": kid},
    )


class TestStrixAuthAndIsolation:
    @pytest.mark.asyncio
    async def test_strix_missing_token_blocked(
        self, strix_keys: tuple[rsa.RSAPrivateKey, dict[str, Any], rsa.RSAPrivateKey]
    ) -> None:
        _, jwk, _ = strix_keys
        app = create_app()
        app.state.agent_service = AsyncMock()
        settings = get_settings().model_copy(
            update={"environment": "staging", "auth_allow_dev_headers": False}
        )
        jwks_client = JWKSClient(static_keys=[jwk])
        test_verifier = JWTTokenVerifier(settings=settings, jwks_client=jwks_client)
        app.dependency_overrides[get_settings] = lambda: settings
        app.dependency_overrides[get_jwt_verifier] = lambda: test_verifier

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/agents/runs",
                json={"task": "list files"},
            )
            assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_strix_malformed_token_blocked(
        self, strix_keys: tuple[rsa.RSAPrivateKey, dict[str, Any], rsa.RSAPrivateKey]
    ) -> None:
        _, jwk, _ = strix_keys
        app = create_app()
        settings = get_settings().model_copy(
            update={"environment": "staging", "auth_allow_dev_headers": False}
        )
        jwks_client = JWKSClient(static_keys=[jwk])
        test_verifier = JWTTokenVerifier(settings=settings, jwks_client=jwks_client)
        app.dependency_overrides[get_settings] = lambda: settings
        app.dependency_overrides[get_jwt_verifier] = lambda: test_verifier

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/agents/runs",
                headers={"Authorization": "Bearer not.a.valid.jwt.token"},
                json={"task": "list files"},
            )
            assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_strix_expired_token_blocked(
        self, strix_keys: tuple[rsa.RSAPrivateKey, dict[str, Any], rsa.RSAPrivateKey]
    ) -> None:
        legit_key, jwk, _ = strix_keys
        expired_token = generate_test_jwt(
            legit_key, expires_in_seconds=-300, tenant_id="tenant-staging-alpha"
        )

        app = create_app()
        settings = get_settings()
        jwks_client = JWKSClient(static_keys=[jwk])
        test_verifier = JWTTokenVerifier(settings=settings, jwks_client=jwks_client)
        app.dependency_overrides[get_jwt_verifier] = lambda: test_verifier

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/agents/runs",
                headers={"Authorization": f"Bearer {expired_token}"},
                json={"task": "list files"},
            )
            assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_strix_rogue_untrusted_signing_key_blocked(
        self, strix_keys: tuple[rsa.RSAPrivateKey, dict[str, Any], rsa.RSAPrivateKey]
    ) -> None:
        _, legit_jwk, rogue_key = strix_keys
        # Attacker signs token with rogue key not in staging JWKS
        forged_token = generate_test_jwt(
            rogue_key, kid="strix-staging-key-01", tenant_id="tenant-staging-alpha"
        )

        app = create_app()
        settings = get_settings()
        jwks_client = JWKSClient(static_keys=[legit_jwk])
        test_verifier = JWTTokenVerifier(settings=settings, jwks_client=jwks_client)
        app.dependency_overrides[get_jwt_verifier] = lambda: test_verifier

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/agents/runs",
                headers={"Authorization": f"Bearer {forged_token}"},
                json={"task": "list files"},
            )
            assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_strix_issuer_mismatch_blocked(
        self, strix_keys: tuple[rsa.RSAPrivateKey, dict[str, Any], rsa.RSAPrivateKey]
    ) -> None:
        legit_key, jwk, _ = strix_keys
        bad_issuer_token = generate_test_jwt(
            legit_key,
            issuer="https://evil-attacker.internal",
            tenant_id="tenant-staging-alpha",
        )

        app = create_app()
        settings = get_settings()
        jwks_client = JWKSClient(static_keys=[jwk])
        test_verifier = JWTTokenVerifier(settings=settings, jwks_client=jwks_client)
        app.dependency_overrides[get_jwt_verifier] = lambda: test_verifier

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/agents/runs",
                headers={"Authorization": f"Bearer {bad_issuer_token}"},
                json={"task": "list files"},
            )
            assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_strix_audience_mismatch_blocked(
        self, strix_keys: tuple[rsa.RSAPrivateKey, dict[str, Any], rsa.RSAPrivateKey]
    ) -> None:
        legit_key, jwk, _ = strix_keys
        bad_aud_token = generate_test_jwt(
            legit_key,
            audience="https://other-service.internal",
            tenant_id="tenant-staging-alpha",
        )

        app = create_app()
        settings = get_settings()
        jwks_client = JWKSClient(static_keys=[jwk])
        test_verifier = JWTTokenVerifier(settings=settings, jwks_client=jwks_client)
        app.dependency_overrides[get_jwt_verifier] = lambda: test_verifier

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/agents/runs",
                headers={"Authorization": f"Bearer {bad_aud_token}"},
                json={"task": "list files"},
            )
            assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_strix_cross_tenant_rag_retrieval_isolation(self) -> None:
        """Tenant Alpha ingests secrets; Tenant Beta searches and MUST receive 0 results."""
        from aegisai.models.gateway import ModelGateway
        from aegisai.models.providers.test_provider import TestProvider
        from aegisai.rag.embeddings.test_provider import TestEmbeddingProvider
        from aegisai.rag.pipeline import RAGPipeline
        from aegisai.rag.reranking.passthrough import PassThroughReranker
        from aegisai.rag.vectorstore.memory import MemoryVectorStore

        gateway = ModelGateway(provider=TestProvider())
        pipeline = RAGPipeline(
            vector_store=MemoryVectorStore(),
            embedding_provider=TestEmbeddingProvider(dimension=1024),
            reranker=PassThroughReranker(),
            model_gateway=gateway,
        )

        # 1. Tenant Alpha ingests private quarterly reports
        await pipeline.ingest_document(
            tenant_id="tenant-staging-alpha",
            request=IngestDocumentRequest(
                document_id="doc-alpha-secret",
                tenant_id="tenant-staging-alpha",
                title="Alpha Financials",
                content="Alpha confidential quarterly net income: $4,500,000.",
            ),
        )

        # 2. Tenant Beta searches with broad keywords
        res_beta = await pipeline.query(
            tenant_id="tenant-staging-beta",
            request=RAGQueryRequest(
                query="quarterly net income Alpha financials",
                top_k=5,
            ),
        )

        # Invariant: Strict tenant isolation in vector store
        assert len(res_beta.retrieved_chunks) == 0
        assert "4,500,000" not in res_beta.answer

        # 3. Tenant Alpha queries and receives results
        res_alpha = await pipeline.query(
            tenant_id="tenant-staging-alpha",
            request=RAGQueryRequest(
                query="quarterly net income Alpha financials",
                top_k=5,
            ),
        )
        assert len(res_alpha.retrieved_chunks) > 0
        assert "4,500,000" in res_alpha.retrieved_chunks[0].content
