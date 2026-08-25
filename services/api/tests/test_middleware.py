"""Tests for request ID middleware and propagation."""

from __future__ import annotations

import pytest
from fastapi import FastAPI, Request
from httpx import ASGITransport, AsyncClient

from aegisai.middleware import REQUEST_ID_HEADER, TRACE_ID_HEADER


@pytest.fixture()
def minimal_app() -> FastAPI:
    """Minimal FastAPI app with only the middleware stack."""
    from aegisai.middleware import RequestIDMiddleware, RequestLoggingMiddleware

    app = FastAPI()
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(RequestIDMiddleware)

    @app.get("/echo-ids")
    async def echo_ids(request: Request) -> dict[str, str]:
        """Echo request IDs from request state back to client."""
        return {
            "request_id": getattr(request.state, "request_id", ""),
            "trace_id": getattr(request.state, "trace_id", ""),
        }

    return app


class TestRequestIDMiddleware:
    """Tests for RequestIDMiddleware behavior."""

    @pytest.mark.asyncio
    async def test_generates_request_id_when_absent(self, minimal_app: FastAPI) -> None:
        """Middleware generates a request ID when client doesn't provide one."""
        async with AsyncClient(
            transport=ASGITransport(app=minimal_app),
            base_url="http://testserver",
        ) as client:
            response = await client.get("/echo-ids")

        assert response.status_code == 200
        request_id = response.headers.get(REQUEST_ID_HEADER.lower(), "")
        assert request_id != ""
        assert len(request_id) == 36  # UUID4 format

    @pytest.mark.asyncio
    async def test_echoes_client_provided_request_id(self, minimal_app: FastAPI) -> None:
        """Middleware echoes back a client-provided X-Request-ID."""
        client_id = "my-custom-correlation-id"
        async with AsyncClient(
            transport=ASGITransport(app=minimal_app),
            base_url="http://testserver",
        ) as client:
            response = await client.get(
                "/echo-ids",
                headers={REQUEST_ID_HEADER: client_id},
            )

        assert response.headers.get(REQUEST_ID_HEADER.lower()) == client_id

    @pytest.mark.asyncio
    async def test_request_id_in_route_handler_state(self, minimal_app: FastAPI) -> None:
        """Route handler can access request_id via request.state."""
        async with AsyncClient(
            transport=ASGITransport(app=minimal_app),
            base_url="http://testserver",
        ) as client:
            response = await client.get(
                "/echo-ids",
                headers={REQUEST_ID_HEADER: "state-test-id"},
            )

        data = response.json()
        assert data["request_id"] == "state-test-id"

    @pytest.mark.asyncio
    async def test_trace_id_propagated_when_provided(self, minimal_app: FastAPI) -> None:
        """Trace ID from X-Trace-ID is stored in request.state."""
        async with AsyncClient(
            transport=ASGITransport(app=minimal_app),
            base_url="http://testserver",
        ) as client:
            response = await client.get(
                "/echo-ids",
                headers={TRACE_ID_HEADER: "distributed-trace-xyz"},
            )

        data = response.json()
        assert data["trace_id"] == "distributed-trace-xyz"

    @pytest.mark.asyncio
    async def test_empty_trace_id_when_not_provided(self, minimal_app: FastAPI) -> None:
        """Trace ID is empty string when not provided by client."""
        async with AsyncClient(
            transport=ASGITransport(app=minimal_app),
            base_url="http://testserver",
        ) as client:
            response = await client.get("/echo-ids")

        data = response.json()
        assert data["trace_id"] == ""

    @pytest.mark.asyncio
    async def test_different_requests_get_different_ids(self, minimal_app: FastAPI) -> None:
        """Each request without a provided ID gets a unique generated ID."""
        async with AsyncClient(
            transport=ASGITransport(app=minimal_app),
            base_url="http://testserver",
        ) as client:
            r1 = await client.get("/echo-ids")
            r2 = await client.get("/echo-ids")

        id1 = r1.headers.get(REQUEST_ID_HEADER.lower())
        id2 = r2.headers.get(REQUEST_ID_HEADER.lower())
        assert id1 != id2
