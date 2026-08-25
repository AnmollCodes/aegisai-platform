"""
AegisAI — API Context & Trusted Tenant/User Dependencies

Extracts and validates runtime execution context from authenticated identity and middleware state.

Architecture Invariants:
- Identity context (tenant_id, user_id, user_role) is sourced exclusively from
  AuthenticatedIdentity (verified OAuth2/OIDC JWT in production, or guarded dev fallback).
- Neither the LLM model nor request body payloads can alter the authenticated context.
"""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import Depends, Header, Request

from aegisai.agent.contracts import ToolContext
from aegisai.auth.dependencies import get_current_identity
from aegisai.auth.identity import AuthenticatedIdentity


def get_tool_context(
    request: Request,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> ToolContext:
    """Construct trusted, immutable ToolContext from authenticated identity."""
    # 1. Request ID from RequestIDMiddleware or header
    request_id = getattr(request.state, "request_id", None)
    if not request_id:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())

    # 2. Idempotency Key sanitization
    clean_idem = idempotency_key.strip() if idempotency_key and idempotency_key.strip() else None
    run_id = str(uuid.uuid4())

    return ToolContext(
        run_id=run_id,
        tenant_id=identity.tenant_id,
        request_id=request_id,
        user_id=identity.user_id,
        user_role=identity.primary_role,
        idempotency_key=clean_idem,
    )
