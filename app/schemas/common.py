"""Shared API response schemas."""

from typing import Any

from pydantic import BaseModel


class ErrorDetail(BaseModel):
    """Structured error payload inside ErrorResponse."""

    code: str
    message: str
    details: Any = None


class ErrorResponse(BaseModel):
    """Standardized error envelope returned by all error handlers."""

    error: ErrorDetail
