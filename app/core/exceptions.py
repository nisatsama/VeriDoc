"""Domain exceptions and centralized FastAPI error handlers."""

import logging
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.constants import ErrorCode
from app.core.metrics import metrics
from app.core.middleware import REQUEST_ID_HEADER, resolve_request_id
from app.schemas.common import ErrorDetail, ErrorResponse

logger = logging.getLogger(__name__)


class VeriDocError(Exception):
    """Base application exception mapped deterministically to HTTP error responses."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        code: str = ErrorCode.INTERNAL_ERROR,
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.details = details


class BadRequestError(VeriDocError):
    """Raised when a client request violates business rules."""

    def __init__(
        self,
        message: str,
        *,
        code: str = ErrorCode.BAD_REQUEST,
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_400_BAD_REQUEST,
            code=code,
            details=details,
        )


class UnauthorizedError(VeriDocError):
    """Raised when authentication is required and missing or invalid."""

    def __init__(
        self,
        message: str = "Authentication required.",
        *,
        code: str = ErrorCode.UNAUTHORIZED,
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_401_UNAUTHORIZED,
            code=code,
            details=details,
        )


class ForbiddenError(VeriDocError):
    """Raised when an authenticated caller lacks permission for a resource."""

    def __init__(
        self,
        message: str = "Access denied.",
        *,
        code: str = ErrorCode.FORBIDDEN,
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_403_FORBIDDEN,
            code=code,
            details=details,
        )


class RateLimitExceededError(VeriDocError):
    """Raised when a client exceeds the configured API rate limit."""

    def __init__(
        self,
        message: str = "Rate limit exceeded. Please retry later.",
        *,
        retry_after_seconds: int = 60,
        code: str = ErrorCode.RATE_LIMITED,
        details: Any = None,
    ) -> None:
        self.retry_after_seconds = max(1, int(retry_after_seconds))
        super().__init__(
            message,
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            code=code,
            details=details,
        )


class NotFoundError(VeriDocError):
    """Raised when a requested resource does not exist."""

    def __init__(
        self,
        message: str,
        *,
        code: str = ErrorCode.NOT_FOUND,
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_404_NOT_FOUND,
            code=code,
            details=details,
        )


class ConflictError(VeriDocError):
    """Raised on resource state or uniqueness conflicts."""

    def __init__(
        self,
        message: str,
        *,
        code: str = ErrorCode.CONFLICT,
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_409_CONFLICT,
            code=code,
            details=details,
        )


class PayloadTooLargeError(VeriDocError):
    """Raised when an uploaded file exceeds the configured maximum size."""

    def __init__(
        self,
        message: str,
        *,
        code: str = ErrorCode.FILE_TOO_LARGE,
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            code=code,
            details=details,
        )


class ServiceUnavailableError(VeriDocError):
    """Raised when a required downstream dependency is unavailable."""

    def __init__(
        self,
        message: str,
        *,
        code: str = ErrorCode.SERVICE_UNAVAILABLE,
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code=code,
            details=details,
        )


class PDFParsingError(VeriDocError):
    """Base error raised when extracting text from a PDF document fails."""

    def __init__(
        self,
        message: str,
        *,
        code: str = ErrorCode.PDF_CORRUPTED,
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            code=code,
            details=details,
        )


class EncryptedPDFError(PDFParsingError):
    """Raised when an uploaded PDF requires a password or cannot be decrypted."""

    def __init__(self, message: str = "PDF is encrypted and cannot be processed.") -> None:
        super().__init__(message, code=ErrorCode.PDF_ENCRYPTED)


class EmptyPDFError(PDFParsingError):
    """Raised when a PDF has zero pages or no extractable text."""

    def __init__(self, message: str = "PDF contains no extractable text.") -> None:
        super().__init__(message, code=ErrorCode.PDF_EMPTY)


class CorruptedPDFError(PDFParsingError):
    """Raised when a PDF file is malformed or unreadable."""

    def __init__(self, message: str = "PDF file is corrupted or unreadable.") -> None:
        super().__init__(message, code=ErrorCode.PDF_CORRUPTED)


class DocumentParsingError(VeriDocError):
    """Base error raised when extracting text from non-PDF documents fails."""

    def __init__(
        self,
        message: str,
        *,
        code: str = ErrorCode.DOCUMENT_CORRUPTED,
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            code=code,
            details=details,
        )


class EmptyDocumentError(DocumentParsingError):
    """Raised when a document contains no extractable text."""

    def __init__(self, message: str = "Document contains no extractable text.") -> None:
        super().__init__(message, code=ErrorCode.DOCUMENT_EMPTY)


class CorruptedDocumentError(DocumentParsingError):
    """Raised when a document file is malformed, binary, or unreadable."""

    def __init__(self, message: str = "Document file is corrupted or unreadable.") -> None:
        super().__init__(message, code=ErrorCode.DOCUMENT_CORRUPTED)


class EmbeddingError(VeriDocError):
    """Raised when embedding generation fails or produces invalid vectors."""

    def __init__(
        self,
        message: str = "Failed to generate valid text embeddings.",
        *,
        code: str = ErrorCode.EMBEDDING_ERROR,
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code=code,
            details=details,
        )


class RerankerError(VeriDocError):
    """Raised when an enabled reranker model fails to load or score candidates."""

    def __init__(
        self,
        message: str = "Failed to rerank retrieved candidates.",
        *,
        code: str = ErrorCode.RERANKER_ERROR,
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code=code,
            details=details,
        )


class LLMConfigurationError(VeriDocError):
    """Raised when the configured LLM provider is missing required configuration."""

    def __init__(
        self,
        message: str = "LLM provider configuration is incomplete or invalid.",
        *,
        code: str = ErrorCode.LLM_CONFIG_ERROR,
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code=code,
            details=details,
        )


class LLMProviderError(VeriDocError):
    """Raised when an upstream LLM provider call fails."""

    def __init__(
        self,
        message: str = "Upstream LLM provider request failed.",
        *,
        code: str = ErrorCode.LLM_PROVIDER_ERROR,
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_502_BAD_GATEWAY,
            code=code,
            details=details,
        )


class LLMTimeoutError(VeriDocError):
    """Raised when an upstream LLM provider call exceeds the configured timeout."""

    def __init__(
        self,
        message: str = "LLM provider request timed out.",
        *,
        code: str = ErrorCode.LLM_TIMEOUT,
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            code=code,
            details=details,
        )


class LLMOutputValidationError(VeriDocError):
    """Raised when structured output from the LLM fails strict schema validation."""

    def __init__(
        self,
        message: str = "LLM returned invalid or malformed structured output.",
        *,
        code: str = ErrorCode.LLM_OUTPUT_INVALID,
        details: Any = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_502_BAD_GATEWAY,
            code=code,
            details=details,
        )


def _resolve_error_request_id(request: Request) -> str:
    """Return the active request ID from request.state or sanitize the inbound header."""
    state_id: str | None = getattr(request.state, "request_id", None)
    if state_id:
        return state_id
    return resolve_request_id(request.headers.get(REQUEST_ID_HEADER))


def _error_json_response(
    *,
    status_code: int,
    code: str,
    message: str,
    details: Any = None,
    request_id: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Build a JSONResponse adhering to the standardized ErrorResponse envelope."""
    body = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=message,
            details=details,
        )
    )
    headers: dict[str, str] = {}
    if request_id:
        headers[REQUEST_ID_HEADER] = request_id
    if extra_headers:
        headers.update(extra_headers)
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(),
        headers=headers or None,
    )


async def veridoc_exception_handler(request: Request, exc: VeriDocError) -> JSONResponse:
    """Handle domain exceptions with structured logging and standardized JSON output."""
    request_id = _resolve_error_request_id(request)
    metrics.inc(
        "veridoc_errors_total",
        labels={"code": str(exc.code)},
        help_text="Total handled domain exceptions by error code.",
    )
    logger.warning(
        "Handled domain exception",
        extra={
            "request_id": request_id,
            "error_code": exc.code,
            "status_code": exc.status_code,
            "path": request.url.path,
            "method": request.method,
        },
    )
    extra_headers: dict[str, str] | None = None
    if isinstance(exc, RateLimitExceededError):
        extra_headers = {"Retry-After": str(exc.retry_after_seconds)}
    elif isinstance(exc, UnauthorizedError):
        extra_headers = {"WWW-Authenticate": "Bearer"}
    return _error_json_response(
        status_code=exc.status_code,
        code=exc.code,
        message=exc.message,
        details=exc.details,
        request_id=request_id,
        extra_headers=extra_headers,
    )


async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Handle FastAPI/Pydantic request validation errors in the standard envelope."""
    request_id = _resolve_error_request_id(request)
    sanitized_errors = [
        {
            "loc": list(err.get("loc", ())),
            "msg": err.get("msg", "Invalid value"),
            "type": err.get("type", "value_error"),
        }
        for err in exc.errors()
    ]
    logger.info(
        "Request validation failed",
        extra={
            "request_id": request_id,
            "path": request.url.path,
            "method": request.method,
            "error_count": len(sanitized_errors),
        },
    )
    return _error_json_response(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        code=ErrorCode.VALIDATION_ERROR,
        message="Request validation failed.",
        details=sanitized_errors,
        request_id=request_id,
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch unexpected errors without exposing internal details or credentials."""
    request_id = _resolve_error_request_id(request)
    logger.exception(
        "Unhandled server exception",
        extra={
            "request_id": request_id,
            "path": request.url.path,
            "method": request.method,
        },
    )
    return _error_json_response(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        code=ErrorCode.INTERNAL_ERROR,
        message="An unexpected internal error occurred.",
        details=None,
        request_id=request_id,
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Register all centralized exception handlers on the FastAPI app."""
    app.add_exception_handler(VeriDocError, veridoc_exception_handler)  # type: ignore[arg-type]
    app.add_exception_handler(
        RequestValidationError,
        validation_exception_handler,  # type: ignore[arg-type]
    )
    app.add_exception_handler(Exception, unhandled_exception_handler)
