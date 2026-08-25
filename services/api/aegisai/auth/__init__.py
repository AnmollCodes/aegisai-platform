"""
AegisAI — Authentication and Identity Package

Provides OAuth2/OIDC JWT verification, JWKS key management, and
FastAPI authentication dependencies.
"""

from aegisai.auth.dependencies import (
    get_current_identity,
    get_jwt_verifier,
    require_role,
)
from aegisai.auth.identity import AuthenticatedIdentity
from aegisai.auth.jwks import JWKSClient
from aegisai.auth.verifier import JWTTokenVerifier

__all__ = [
    "AuthenticatedIdentity",
    "JWKSClient",
    "JWTTokenVerifier",
    "get_current_identity",
    "get_jwt_verifier",
    "require_role",
]
