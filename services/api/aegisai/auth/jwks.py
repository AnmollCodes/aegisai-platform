"""
AegisAI — JWKS Public Key Client & Cache

Fetches, validates, and caches JSON Web Key Sets (JWKS) for asymmetric
JWT signature verification (RS256, ES256).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from aegisai.errors import UnauthorizedError
from aegisai.logging import get_logger

logger = get_logger(__name__)


class JWKSClient:
    """Thread-safe and async-safe JWKS key retrieval client with TTL caching.

    Fail-closed policy:
    - If the JWKS endpoint is unreachable or returns malformed keys, token
      verification fails immediately with UnauthorizedError (never accepts unverified tokens).
    - Supports static/test key pre-seeding for deterministic offline testing.
    """

    def __init__(
        self,
        jwks_url: str | None = None,
        cache_ttl_seconds: int = 300,
        static_keys: dict[str, Any] | list[dict[str, Any]] | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.jwks_url = jwks_url
        self.cache_ttl_seconds = cache_ttl_seconds
        self._keys_by_kid: dict[str, dict[str, Any]] = {}
        self._last_fetched_at: float = 0.0
        self._lock = asyncio.Lock()
        self._http_client = http_client

        if static_keys is not None:
            self._load_static_keys(static_keys)

    def _load_static_keys(self, keys: dict[str, Any] | list[dict[str, Any]]) -> None:
        """Seed static keys directly (used for deterministic test suites)."""
        key_list = keys.get("keys", []) if isinstance(keys, dict) else keys
        for k in key_list:
            if isinstance(k, dict) and "kid" in k:
                self._keys_by_kid[k["kid"]] = k
        self._last_fetched_at = time.time() + 86400 * 365  # Far future TTL for static keys

    async def get_key(self, kid: str | None) -> dict[str, Any]:
        """Retrieve the JWK dictionary corresponding to the specified key ID (kid).

        If the kid is not found in cache or cache is expired, fetches the latest JWKS.
        """
        now = time.time()

        # Check in-memory cache first
        if (
            kid
            and kid in self._keys_by_kid
            and (now - self._last_fetched_at < self.cache_ttl_seconds)
        ):
            return self._keys_by_kid[kid]

        # Refresh cache under async lock
        async with self._lock:
            # Re-check cache after acquiring lock
            if (
                kid
                and kid in self._keys_by_kid
                and (time.time() - self._last_fetched_at < self.cache_ttl_seconds)
            ):
                return self._keys_by_kid[kid]

            if not self.jwks_url:
                if kid and kid in self._keys_by_kid:
                    return self._keys_by_kid[kid]
                # If only one key exists and kid is not provided
                if not kid and len(self._keys_by_kid) == 1:
                    return next(iter(self._keys_by_kid.values()))
                logger.warning("jwks_key_not_found_no_url", kid=kid)
                raise UnauthorizedError("Invalid token: signing key not found.")

            await self._refresh_jwks()

            if kid and kid in self._keys_by_kid:
                return self._keys_by_kid[kid]

            if not kid and len(self._keys_by_kid) == 1:
                return next(iter(self._keys_by_kid.values()))

            logger.warning("jwks_kid_unknown_after_refresh", kid=kid)
            raise UnauthorizedError("Invalid token: unknown key ID (kid).")

    async def _refresh_jwks(self) -> None:
        """Fetch remote JWKS from configured jwks_url."""
        if not self.jwks_url:
            return

        client = self._http_client or httpx.AsyncClient(timeout=10.0)
        try:
            resp = await client.get(self.jwks_url)
            if resp.status_code != 200:
                logger.error("jwks_fetch_failed_http_error", status_code=resp.status_code)
                raise UnauthorizedError(
                    "Unable to verify token: identity provider JWKS unavailable."
                )

            data = resp.json()
            raw_keys = data.get("keys", [])
            new_keys: dict[str, dict[str, Any]] = {}
            for k in raw_keys:
                if isinstance(k, dict) and "kid" in k:
                    new_keys[k["kid"]] = k

            if not new_keys:
                logger.error("jwks_empty_or_malformed")
                raise UnauthorizedError("Unable to verify token: identity provider JWKS is empty.")

            self._keys_by_kid = new_keys
            self._last_fetched_at = time.time()
            logger.info("jwks_refreshed_successfully", key_count=len(new_keys))
        except httpx.RequestError as exc:
            logger.error("jwks_fetch_network_error", error=str(exc))
            raise UnauthorizedError(
                "Unable to verify token: identity provider network error."
            ) from exc
        except Exception as exc:
            if isinstance(exc, UnauthorizedError):
                raise
            logger.error("jwks_fetch_unexpected_error", error=str(exc))
            raise UnauthorizedError("Unable to verify token: identity provider error.") from exc
        finally:
            if self._http_client is None:
                await client.aclose()
