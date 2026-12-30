"""Document management endpoints under /api/v1/documents."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile, status

from app.api.dependencies import get_document_service
from app.core.constants import DocumentStatus
from app.schemas.document import (
    DocumentListResponse,
    DocumentResponse,
    DocumentUploadResponse,
)
from app.schemas.ingestion import DocumentStatusResponse
from app.services.document_service import DocumentService

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a PDF, DOCX, or TXT document and persist initial QUEUED records",
)
async def upload_document(
    file: Annotated[UploadFile, File(...)],
    service: Annotated[DocumentService, Depends(get_document_service)],
) -> DocumentUploadResponse:
    """Validate and store a PDF, DOCX, or TXT document, creating QUEUED rows."""
    return await service.upload_document(file)


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List uploaded documents",
)
async def list_documents(
    service: Annotated[DocumentService, Depends(get_document_service)],
    status_filter: Annotated[DocumentStatus | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentListResponse:
    """Return paginated document metadata ordered by newest first."""
    return await service.list_documents(
        status=status_filter,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Get document metadata",
)
async def get_document(
    document_id: UUID,
    service: Annotated[DocumentService, Depends(get_document_service)],
) -> DocumentResponse:
    """Retrieve metadata for a single document by UUID."""
    return await service.get_document(document_id)


@router.get(
    "/{document_id}/status",
    response_model=DocumentStatusResponse,
    summary="Get document and ingestion job status",
)
async def get_document_status(
    document_id: UUID,
    service: Annotated[DocumentService, Depends(get_document_service)],
) -> DocumentStatusResponse:
    """Retrieve current document status and latest ingestion job state."""
    return await service.get_document_status(document_id)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document and its stored file",
)
async def delete_document(
    document_id: UUID,
    service: Annotated[DocumentService, Depends(get_document_service)],
) -> Response:
    """Delete a document, cascade database dependents, and remove its PDF file."""
    await service.delete_document(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
