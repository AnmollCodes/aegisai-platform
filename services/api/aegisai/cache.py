"""
AegisAI — Redis Client

Provides:
- Async Redis client (redis-py asyncio)
- Module-level singleton initialized once at startup
- Health-check function for /ready endpoint
- Lazy initialization (only errors if you try to use it without calling init_redis())
"""

from __future__ import annotations

import redis.asyncio as aioredis

from aegisai.logging import get_logger

logger = get_logger(__name__)

_redis_client: aioredis.Redis | None = None


def init_redis(redis_url: str) -> aioredis.Redis:
    """Initialize the Redis client.

    Call once at application startup (in lifespan).
    Thread-safe for asyncio (single event loop).

    Args:
        redis_url: Redis connection string (e.g. redis://localhost:6379/0).

    Returns:
        The initialized Redis client.
    """
    global _redis_client  # noqa: PLW0603

    if _redis_client is not None:
        return _redis_client

    _redis_client = aioredis.from_url(  # type: ignore[no-untyped-call]
        redis_url,
        encoding="utf-8",
        decode_responses=True,
        socket_connect_timeout=5,
        socket_timeout=5,
        retry_on_timeout=True,
    )
    logger.info("redis_initialized", url=redis_url.split("@")[-1])  # Don't log credentials
    return _redis_client


def get_redis() -> aioredis.Redis:
    """Return the initialized Redis client.

    Raises:
        RuntimeError: If init_redis() has not been called.
    """
    if _redis_client is None:
        msg = "Redis not initialized. Call init_redis() first."
        raise RuntimeError(msg)
    return _redis_client


async def check_redis_health() -> dict[str, str]:
    """Ping Redis to verify the connection is alive.

    Used by the /ready endpoint.

    Returns:
        Dict with "status": "ok" or "error".

    Raises:
        Never — returns error dict instead of raising.
    """
    try:
        client = get_redis()
        result = await client.ping()  # type: ignore[misc]
        if result is not True:
            return {"status": "error", "detail": f"Unexpected PING response: {result!r}"}
        return {"status": "ok"}
    except RuntimeError as exc:
        return {"status": "error", "detail": str(exc)}
    except Exception as exc:
        logger.error("redis_health_check_failed", error=str(exc))
        return {"status": "error", "detail": "Redis connection failed"}


async def close_redis() -> None:
    """Close the Redis connection pool.

    Call on application shutdown (in lifespan finally block).
    """
    global _redis_client  # noqa: PLW0603

    if _redis_client is not None:
        await _redis_client.aclose()
        logger.info("redis_connections_closed")
        _redis_client = None
