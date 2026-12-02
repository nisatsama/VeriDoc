"""Unit tests for centralized exception handling and error response envelopes."""

import pytest
from app.core.config import Settings
from app.core.constants import ErrorCode
from app.core.exceptions import BadRequestError, NotFoundError
from app.main import create_app
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel


class _ProbeBody(BaseModel):
    count: int


@pytest.fixture
def error_test_client(test_settings: Settings) -> TestClient:
    """Create a FastAPI client with synthetic routes to verify exception handlers."""
    app: FastAPI = create_app(settings=test_settings)

    @app.get("/_test/not-found")
    async def raise_not_found() -> None:
        raise NotFoundError("Item missing", details={"item_id": "abc"})

    @app.get("/_test/bad-request")
    async def raise_bad_request() -> None:
        raise BadRequestError("Invalid operation", code="CUSTOM_BAD_REQUEST")

    @app.post("/_test/validate")
    async def validate_body(payload: _ProbeBody) -> dict[str, int]:
        return {"count": payload.count}

    @app.get("/_test/crash")
    async def crash() -> None:
        raise RuntimeError("secret-db-password-must-never-leak")

    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.unit
def test_domain_not_found_returns_standard_envelope(error_test_client: TestClient) -> None:
    """VeriDocError subclasses map to their status code and standard error envelope."""
    response = error_test_client.get("/_test/not-found")
    assert response.status_code == 404
    assert response.json() == {
        "error": {
            "code": ErrorCode.NOT_FOUND,
            "message": "Item missing",
            "details": {"item_id": "abc"},
        }
    }


@pytest.mark.unit
def test_domain_bad_request_preserves_custom_code(error_test_client: TestClient) -> None:
    """Custom domain error codes pass through cleanly."""
    response = error_test_client.get("/_test/bad-request")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "CUSTOM_BAD_REQUEST"


@pytest.mark.unit
def test_validation_error_uses_standard_envelope(error_test_client: TestClient) -> None:
    """RequestValidationError is converted into a 422 ErrorResponse."""
    response = error_test_client.post("/_test/validate", json={"count": "not-an-int"})
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == ErrorCode.VALIDATION_ERROR
    assert isinstance(body["error"]["details"], list)


@pytest.mark.unit
def test_unhandled_exception_masks_internal_details(error_test_client: TestClient) -> None:
    """Unhandled exceptions return 500 without leaking internal exception messages."""
    response = error_test_client.get("/_test/crash")
    assert response.status_code == 500
    body = response.json()
    assert body == {
        "error": {
            "code": ErrorCode.INTERNAL_ERROR,
            "message": "An unexpected internal error occurred.",
            "details": None,
        }
    }
    assert "secret-db-password" not in response.text
