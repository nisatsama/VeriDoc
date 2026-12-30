"""Document management endpoints under /api/v1/documents."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Query, Request, Response, UploadFile, status

from app.api.dependencies import (
    enforce_api_rate_limit,
    enforce_upload_rate_limit,
    get_app_settings,
    get_current_principal,
    get_document_service,
)
from app.core.audit import emit_audit_event
from app.core.auth import AuthenticatedPrincipal
from app.core.config import Settings
from app.core.constants import DocumentStatus
from app.core.metrics import metrics
from app.schemas.document import (
    DocumentListResponse,
    DocumentResponse,
    DocumentUploadResponse,
)
from app.schemas.ingestion import DocumentStatusResponse
from app.services.document_service import DocumentService

router = APIRouter(
    prefix="/documents",
    tags=["documents"],
    dependencies=[Depends(enforce_api_rate_limit)],
)


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a PDF, DOCX, or TXT document and persist initial QUEUED records",
    dependencies=[Depends(enforce_upload_rate_limit)],
)
async def upload_document(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    service: Annotated[DocumentService, Depends(get_document_service)],
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_principal)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> DocumentUploadResponse:
    """Validate and store a PDF, DOCX, or TXT document, creating QUEUED rows."""
    owner_id = principal.owner_id
    result = (
        await service.upload_document(file, owner_id=owner_id)
        if owner_id is not None
        else await service.upload_document(file)
    )
    metrics.inc(
        "veridoc_documents_uploaded_total",
        help_text="Total accepted document uploads.",
    )
    emit_audit_event(
        "document.upload",
        outcome="accepted",
        enabled=settings.audit_log_enabled,
        request_id=getattr(request.state, "request_id", None),
        actor=principal.principal_id,
        resource_type="document",
        resource_id=str(result.document_id),
        details={"file_size": result.file_size},
    )
    return result


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List uploaded documents",
)
async def list_documents(
    service: Annotated[DocumentService, Depends(get_document_service)],
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_principal)],
    status_filter: Annotated[DocumentStatus | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentListResponse:
    """Return paginated document metadata ordered by newest first."""
    owner_id = principal.owner_id
    if owner_id is not None:
        return await service.list_documents(
            status=status_filter,
            owner_id=owner_id,
            limit=limit,
            offset=offset,
        )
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
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_principal)],
) -> DocumentResponse:
    """Retrieve metadata for a single document by UUID."""
    owner_id = principal.owner_id
    if owner_id is not None:
        return await service.get_document(document_id, owner_id=owner_id)
    return await service.get_document(document_id)


@router.get(
    "/{document_id}/status",
    response_model=DocumentStatusResponse,
    summary="Get document and ingestion job status",
)
async def get_document_status(
    document_id: UUID,
    service: Annotated[DocumentService, Depends(get_document_service)],
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_principal)],
) -> DocumentStatusResponse:
    """Retrieve current document status and latest ingestion job state."""
    owner_id = principal.owner_id
    if owner_id is not None:
        return await service.get_document_status(document_id, owner_id=owner_id)
    return await service.get_document_status(document_id)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document and its stored file",
)
async def delete_document(
    request: Request,
    document_id: UUID,
    service: Annotated[DocumentService, Depends(get_document_service)],
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_principal)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> Response:
    """Delete a document, cascade database dependents, and remove its stored file."""
    owner_id = principal.owner_id
    if owner_id is not None:
        await service.delete_document(document_id, owner_id=owner_id)
    else:
        await service.delete_document(document_id)
    emit_audit_event(
        "document.delete",
        outcome="deleted",
        enabled=settings.audit_log_enabled,
        request_id=getattr(request.state, "request_id", None),
        actor=principal.principal_id,
        resource_type="document",
        resource_id=str(document_id),
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
