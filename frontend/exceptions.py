"""Typed exceptions for the VeriDoc Streamlit frontend."""

from __future__ import annotations

from typing import Any


class FrontendError(Exception):
    """Base exception for errors handled gracefully in the frontend."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class FileValidationError(FrontendError):
    """Raised when a user-selected file fails client-side PDF validation."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


class BackendConnectionError(FrontendError):
    """Raised when the FastAPI backend is unreachable or times out."""


class BackendAPIError(FrontendError):
    """Raised when the FastAPI backend returns a 4xx or 5xx JSON error."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        code: str = "API_ERROR",
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.details = details
