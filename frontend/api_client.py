"""Configurable HTTP client for communicating with the VeriDoc FastAPI backend."""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

import httpx

from frontend.config import FrontendSettings, get_frontend_settings
from frontend.exceptions import BackendAPIError, BackendConnectionError
from frontend.models import (
    ChatQueryRequestModel,
    ChatQueryResponseModel,
    DocumentListResponseModel,
    DocumentModel,
    DocumentStatus,
    DocumentStatusResponseModel,
    DocumentUploadResponseModel,
    EvaluationRunListResponseModel,
    HealthResponseModel,
)

logger = logging.getLogger(__name__)


class VeriDocAPIClient:
    """HTTP client encapsulating all supported VeriDoc REST API interactions."""

    def __init__(
        self,
        settings: FrontendSettings | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or get_frontend_settings()
        self._transport = transport
        self._external_client = client

    def _build_client(self, *, timeout_seconds: float | None = None) -> httpx.Client:
        if self._external_client is not None:
            return self._external_client
        timeout = timeout_seconds or self.settings.request_timeout_seconds
        return httpx.Client(
            base_url=self.settings.backend_base_url,
            timeout=httpx.Timeout(timeout),
            transport=self._transport,
        )

    def _default_headers(self) -> dict[str, str]:
        if self.settings.veridoc_api_key is None:
            return {}
        raw_key = self.settings.veridoc_api_key.get_secret_value().strip()
        return {"X-API-Key": raw_key} if raw_key else {}

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
        timeout_seconds: float | None = None,
    ) -> httpx.Response:
        headers = self._default_headers()
        if self._external_client is not None:
            try:
                return self._external_client.request(
                    method,
                    path,
                    params=params,
                    json=json,
                    files=files,
                    headers=headers or None,
                )
            except httpx.TimeoutException as exc:
                logger.warning("Backend request timed out", extra={"method": method, "path": path})
                raise BackendConnectionError(
                    "Timed out while waiting for the VeriDoc backend."
                ) from exc
            except httpx.HTTPError as exc:
                logger.warning(
                    "Backend connection failed",
                    extra={"method": method, "path": path, "error_type": type(exc).__name__},
                )
                raise BackendConnectionError(
                    f"Could not connect to the VeriDoc backend at {self.settings.backend_base_url}."
                ) from exc

        with self._build_client(timeout_seconds=timeout_seconds) as http_client:
            try:
                return http_client.request(
                    method,
                    path,
                    params=params,
                    json=json,
                    files=files,
                    headers=headers or None,
                )
            except httpx.TimeoutException as exc:
                logger.warning("Backend request timed out", extra={"method": method, "path": path})
                raise BackendConnectionError(
                    "Timed out while waiting for the VeriDoc backend."
                ) from exc
            except httpx.HTTPError as exc:
                logger.warning(
                    "Backend connection failed",
                    extra={"method": method, "path": path, "error_type": type(exc).__name__},
                )
                raise BackendConnectionError(
                    f"Could not connect to the VeriDoc backend at {self.settings.backend_base_url}."
                ) from exc

    @staticmethod
    def _parse_api_error(response: httpx.Response) -> BackendAPIError:
        """Map structured backend error envelopes or generic HTTP errors to BackendAPIError."""
        status_code = response.status_code
        code = f"HTTP_{status_code}"
        message = f"Backend returned HTTP {status_code}."
        details: Any = None

        try:
            payload = response.json()
        except ValueError:
            return BackendAPIError(message, status_code=status_code, code=code)

        if isinstance(payload, dict):
            error_obj = payload.get("error")
            if isinstance(error_obj, dict):
                code = str(error_obj.get("code") or code)
                message = str(error_obj.get("message") or message)
                details = error_obj.get("details")
            elif isinstance(payload.get("detail"), str):
                message = payload["detail"]
            elif isinstance(payload.get("detail"), list):
                code = "VALIDATION_ERROR"
                message = "Request validation failed."
                details = payload["detail"]

        return BackendAPIError(
            message,
            status_code=status_code,
            code=code,
            details=details,
        )

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.status_code >= 400:
            raise self._parse_api_error(response)

    def check_health(self) -> HealthResponseModel:
        """Call GET /health and return parsed readiness checks (including 503 degraded state)."""
        response = self._request("GET", "/health")
        if response.status_code in (200, 503):
            try:
                return HealthResponseModel.model_validate(response.json())
            except Exception as exc:
                if response.status_code == 200:
                    raise BackendAPIError(
                        "Invalid health payload returned by backend.",
                        status_code=response.status_code,
                        code="INVALID_RESPONSE",
                    ) from exc
        raise self._parse_api_error(response)

    def upload_document(
        self,
        *,
        filename: str,
        content: bytes,
        content_type: str = "application/pdf",
    ) -> DocumentUploadResponseModel:
        """Upload a PDF document via POST /api/v1/documents/upload."""
        response = self._request(
            "POST",
            f"{self.settings.api_v1_prefix}/documents/upload",
            files={"file": (filename, content, content_type)},
            timeout_seconds=self.settings.upload_timeout_seconds,
        )
        self._raise_for_status(response)
        return DocumentUploadResponseModel.model_validate(response.json())

    def list_documents(
        self,
        *,
        status: DocumentStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> DocumentListResponseModel:
        """List documents via GET /api/v1/documents."""
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if status is not None:
            params["status"] = status.value
        response = self._request(
            "GET",
            f"{self.settings.api_v1_prefix}/documents",
            params=params,
        )
        self._raise_for_status(response)
        return DocumentListResponseModel.model_validate(response.json())

    def list_all_documents(
        self,
        *,
        status: DocumentStatus | None = None,
        page_size: int = 100,
        max_items: int = 500,
    ) -> DocumentListResponseModel:
        """Fetch paginated document metadata cleanly up to a bounded cap."""
        all_items: list[DocumentModel] = []
        offset = 0
        total = 0

        while len(all_items) < max_items:
            batch_limit = min(page_size, max_items - len(all_items))
            page = self.list_documents(status=status, limit=batch_limit, offset=offset)
            total = page.total
            if not page.items:
                break
            all_items.extend(page.items)
            offset += len(page.items)
            if offset >= total or len(page.items) < batch_limit:
                break

        return DocumentListResponseModel(items=all_items, total=total)

    def get_document(self, document_id: UUID | str) -> DocumentModel:
        """Fetch metadata for one document via GET /api/v1/documents/{document_id}."""
        response = self._request(
            "GET",
            f"{self.settings.api_v1_prefix}/documents/{document_id}",
        )
        self._raise_for_status(response)
        return DocumentModel.model_validate(response.json())

    def get_document_status(self, document_id: UUID | str) -> DocumentStatusResponseModel:
        """Fetch processing and ingestion job status via GET /api/v1/documents/{id}/status."""
        response = self._request(
            "GET",
            f"{self.settings.api_v1_prefix}/documents/{document_id}/status",
        )
        self._raise_for_status(response)
        return DocumentStatusResponseModel.model_validate(response.json())

    def delete_document(self, document_id: UUID | str) -> None:
        """Delete a document via DELETE /api/v1/documents/{document_id}."""
        response = self._request(
            "DELETE",
            f"{self.settings.api_v1_prefix}/documents/{document_id}",
        )
        self._raise_for_status(response)

    def query_documents(self, request: ChatQueryRequestModel) -> ChatQueryResponseModel:
        """Submit a grounded Q&A request via POST /api/v1/chat/query."""
        payload = request.model_dump(mode="json", exclude_none=True)
        response = self._request(
            "POST",
            f"{self.settings.api_v1_prefix}/chat/query",
            json=payload,
        )
        self._raise_for_status(response)
        return ChatQueryResponseModel.model_validate(response.json())

    def list_evaluation_runs(
        self,
        *,
        dataset_version: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> EvaluationRunListResponseModel:
        """Fetch persisted read-only evaluation runs via GET /api/v1/evaluations/results."""
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if dataset_version:
            params["dataset_version"] = dataset_version
        response = self._request(
            "GET",
            f"{self.settings.api_v1_prefix}/evaluations/results",
            params=params,
        )
        self._raise_for_status(response)
        return EvaluationRunListResponseModel.model_validate(response.json())
