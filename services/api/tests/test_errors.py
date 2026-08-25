"""Tests for the API error model and exception handlers."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from aegisai.errors import (
    AegisAIError,
    BadRequestError,
    ErrorCode,
    ForbiddenError,
    GuardrailViolationError,
    NotFoundError,
    UnauthorizedError,
)


class TestErrorModel:
    """Test the typed exception hierarchy."""

    def test_aegisai_error_has_code(self) -> None:
        """Base AegisAIError has error code and message."""
        exc = AegisAIError("Something went wrong")
        assert exc.code == ErrorCode.INTERNAL_ERROR
        assert exc.message == "Something went wrong"

    def test_bad_request_error_has_correct_status(self) -> None:
        """BadRequestError has 400 status code."""
        exc = BadRequestError("Bad input")
        assert exc.status_code == 400
        assert exc.code == ErrorCode.BAD_REQUEST

    def test_not_found_error_has_correct_status(self) -> None:
        """NotFoundError has 404 status code."""
        exc = NotFoundError("Resource not found")
        assert exc.status_code == 404
        assert exc.code == ErrorCode.NOT_FOUND

    def test_unauthorized_error_has_correct_status(self) -> None:
        """UnauthorizedError has 401 status code."""
        exc = UnauthorizedError()
        assert exc.status_code == 401

    def test_forbidden_error_has_correct_status(self) -> None:
        """ForbiddenError has 403 status code."""
        exc = ForbiddenError()
        assert exc.status_code == 403

    def test_guardrail_violation_has_422_status(self) -> None:
        """GuardrailViolationError has 422 status code."""
        exc = GuardrailViolationError("Blocked by safety policy")
        assert exc.status_code == 422
        assert exc.code == ErrorCode.GUARDRAIL_VIOLATION

    def test_error_detail_serialization(self) -> None:
        """to_error_detail() produces correct ErrorDetail."""
        exc = BadRequestError("Invalid email", details={"field": "email"})
        detail = exc.to_error_detail(request_id="req-123")
        assert detail.code == ErrorCode.BAD_REQUEST
        assert detail.message == "Invalid email"
        assert detail.request_id == "req-123"
        assert detail.details == {"field": "email"}

    def test_error_stores_cause(self) -> None:
        """AegisAIError can store the original cause exception."""
        original = ValueError("original error")
        exc = BadRequestError("Wrapped error", cause=original)
        assert exc.__cause__ is original


class TestErrorHandlerIntegration:
    """Integration tests: raise exceptions in routes, verify JSON response shape."""

    @pytest.fixture()
    def error_test_app(self) -> FastAPI:
        """Minimal FastAPI app with error routes for testing handlers."""
        from fastapi import FastAPI
        from fastapi.exceptions import RequestValidationError

        from aegisai.errors import (
            aegisai_error_handler,
            fastapi_validation_error_handler,
            unhandled_error_handler,
        )

        app = FastAPI()
        app.add_exception_handler(AegisAIError, aegisai_error_handler)  # type: ignore
        app.add_exception_handler(RequestValidationError, fastapi_validation_error_handler)  # type: ignore
        app.add_exception_handler(Exception, unhandled_error_handler)  # type: ignore

        # Add test routes that raise different exceptions
        from aegisai.middleware import RequestIDMiddleware

        app.add_middleware(RequestIDMiddleware)

        @app.get("/test/not-found")
        async def raise_not_found() -> None:
            raise NotFoundError("Widget not found")

        @app.get("/test/bad-request")
        async def raise_bad_request() -> None:
            raise BadRequestError("Invalid parameter")

        @app.get("/test/unhandled")
        async def raise_unhandled() -> None:
            raise RuntimeError("Unexpected crash")  # noqa: TRY301

        @app.get("/test/validation")
        async def trigger_validation(required_param: str) -> dict[str, str]:
            return {"param": required_param}

        return app

    @pytest.mark.asyncio
    async def test_not_found_error_returns_404(self, error_test_app: FastAPI) -> None:
        """NotFoundError results in 404 with structured JSON body."""
        async with AsyncClient(
            transport=ASGITransport(app=error_test_app),
            base_url="http://testserver",
        ) as client:
            response = await client.get("/test/not-found")

        assert response.status_code == 404
        data = response.json()
        assert "error" in data
        assert data["error"]["code"] == ErrorCode.NOT_FOUND
        assert data["error"]["message"] == "Widget not found"
        assert "request_id" in data["error"]

    @pytest.mark.asyncio
    async def test_bad_request_error_returns_400(self, error_test_app: FastAPI) -> None:
        """BadRequestError results in 400 with structured JSON body."""
        async with AsyncClient(
            transport=ASGITransport(app=error_test_app),
            base_url="http://testserver",
        ) as client:
            response = await client.get("/test/bad-request")

        assert response.status_code == 400
        data = response.json()
        assert data["error"]["code"] == ErrorCode.BAD_REQUEST

    @pytest.mark.asyncio
    async def test_unhandled_error_returns_500(self, error_test_app: FastAPI) -> None:
        """Unhandled RuntimeError returns 500 without stack trace."""
        async with AsyncClient(
            transport=ASGITransport(app=error_test_app, raise_app_exceptions=False),
            base_url="http://testserver",
        ) as client:
            response = await client.get("/test/unhandled")

        assert response.status_code == 500
        data = response.json()
        assert data["error"]["code"] == ErrorCode.INTERNAL_ERROR
        # Critically: no stack trace in response body
        response_text = response.text
        assert "Traceback" not in response_text
        assert "RuntimeError" not in response_text

    @pytest.mark.asyncio
    async def test_validation_error_returns_422(self, error_test_app: FastAPI) -> None:
        """Missing query param triggers validation error → 422."""
        async with AsyncClient(
            transport=ASGITransport(app=error_test_app),
            base_url="http://testserver",
        ) as client:
            # required_param is missing → FastAPI raises RequestValidationError
            response = await client.get("/test/validation")

        assert response.status_code == 422
        data = response.json()
        assert data["error"]["code"] == ErrorCode.VALIDATION_ERROR

    @pytest.mark.asyncio
    async def test_error_response_includes_request_id(self, error_test_app: FastAPI) -> None:
        """Error responses include request_id in the error body."""
        custom_id = "error-test-request-id"
        async with AsyncClient(
            transport=ASGITransport(app=error_test_app),
            base_url="http://testserver",
        ) as client:
            response = await client.get(
                "/test/not-found",
                headers={"X-Request-ID": custom_id},
            )

        data = response.json()
        assert data["error"]["request_id"] == custom_id
