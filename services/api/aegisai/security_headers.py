"""
AegisAI — Security Headers Middleware

Injects defense-in-depth HTTP security headers on every response.

Headers applied:
  - Strict-Transport-Security (HSTS)   — only in production (requires HTTPS)
  - X-Content-Type-Options             — prevent MIME sniffing
  - X-Frame-Options                    — prevent clickjacking
  - X-XSS-Protection                  — disable browser legacy XSS filter
  - Referrer-Policy                    — control referrer leakage
  - Content-Security-Policy            — restrictive CSP for API responses
  - Permissions-Policy                 — disable unused browser features
  - Cache-Control                      — prevent caching of sensitive API responses

Design decisions:
  - HSTS omitted in development/staging: it requires real TLS. Sending it
    over plain HTTP during staging would lock out browsers.
  - CSP targets an API server (no inline scripts, no frames), not a web app.
  - All headers are minimal strings — no f-strings with user data.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

# Headers are static strings — no user data interpolated.
_SHARED_HEADERS: dict[str, str] = {
    # Prevent MIME-type sniffing attacks
    "X-Content-Type-Options": "nosniff",
    # Deny framing (clickjacking defense)
    "X-Frame-Options": "DENY",
    # Disable legacy IE XSS filter (modern browsers ignore it; disabling avoids
    # certain CSP bypass vectors documented in PortSwigger research)
    "X-XSS-Protection": "0",
    # Restrict referrer to same-origin only
    "Referrer-Policy": "strict-origin-when-cross-origin",
    # Restrictive CSP for a pure API server — no HTML served, no scripts needed
    "Content-Security-Policy": ("default-src 'none'; frame-ancestors 'none'; form-action 'none';"),
    # Disable browser features not needed by an API backend
    "Permissions-Policy": "geolocation=(), camera=(), microphone=()",
    # Prevent intermediate proxy caching of authenticated API responses
    "Cache-Control": "no-store",
    # Remove server fingerprinting
    "Server": "AegisAI",
}

# HSTS: only sent in production over real HTTPS.
# max-age = 1 year (63072000 seconds), includeSubDomains, preload-ready.
_HSTS_HEADER = "max-age=63072000; includeSubDomains; preload"


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Inject HTTP security headers on every API response.

    In production: full header set including HSTS.
    In development / staging: HSTS is omitted (no real TLS).

    Args:
        app: The ASGI application to wrap.
        is_production: When True, HSTS header is included.
    """

    def __init__(self, app: ASGIApp, *, is_production: bool = False) -> None:
        super().__init__(app)
        self._is_production = is_production

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Process request and inject security headers into the response."""
        response = await call_next(request)

        for header, value in _SHARED_HEADERS.items():
            response.headers[header] = value

        if self._is_production:
            response.headers["Strict-Transport-Security"] = _HSTS_HEADER

        return response
