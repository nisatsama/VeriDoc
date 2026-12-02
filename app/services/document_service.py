"""Document validation, UUID storage management, and orchestration service."""

import asyncio
import hashlib
import logging
import re
import uuid
from pathlib import Path
from uuid import UUID

from fastapi import UploadFile
from sqlalchemy.exc import IntegrityError

from app.core.config import Settings
from app.core.constants import (
    ALLOWED_PDF_CONTENT_TYPES,
    ALLOWED_PDF_EXTENSIONS,
    PDF_MAGIC_BYTES,
    DocumentStatus,
    ErrorCode,
    IngestionJobStatus,
)
from app.core.exceptions import (
    BadRequestError,
    ConflictError,
    NotFoundError,
    PayloadTooLargeError,
)
from app.db.models.document import Document
from app.db.models.ingestion_job import IngestionJob
from app.repositories.document_repository import DocumentRepository
from app.schemas.document import (
    DocumentListResponse,
    DocumentResponse,
    DocumentUploadResponse,
)
from app.schemas.ingestion import DocumentStatusResponse

logger = logging.getLogger(__name__)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_READ_CHUNK_BYTES = 64 * 1024


def sanitize_filename(raw_filename: str | None) -> str:
    """Strip directory components and control characters from a client filename."""
    if not raw_filename:
        return "document.pdf"
    base_name = Path(raw_filename.replace("\\", "/")).name
    cleaned = _CONTROL_CHARS_RE.sub("", base_name).strip()
    if not cleaned:
        return "document.pdf"
    return cleaned[:255]


def resolve_safe_storage_path(storage_root: Path, storage_key: str) -> Path:
    """Resolve a storage key inside storage_root while blocking path traversal."""
    root_resolved = storage_root.resolve()
    candidate = (root_resolved / storage_key).resolve()
    if not candidate.is_relative_to(root_resolved) or candidate == root_resolved:
        raise BadRequestError("Invalid storage key path.", code=ErrorCode.BAD_REQUEST)
    return candidate


async def read_and_validate_pdf(
    upload: UploadFile,
    *,
    max_size_bytes: int,
) -> tuple[str, bytes, str, str]:
    """Validate PDF metadata, size, and magic bytes; return (filename, data, sha256, mime)."""
    safe_name = sanitize_filename(upload.filename)
    if not safe_name.lower().endswith(ALLOWED_PDF_EXTENSIONS):
        raise BadRequestError(
            "Only .pdf files are accepted.",
            code=ErrorCode.INVALID_FILE_TYPE,
        )

    content_type = (upload.content_type or "").split(";", 1)[0].strip().lower()
    if content_type not in ALLOWED_PDF_CONTENT_TYPES:
        raise BadRequestError(
            "Unsupported content type; expected application/pdf.",
            code=ErrorCode.INVALID_FILE_TYPE,
        )

    chunks: list[bytes] = []
    total_size = 0
    while True:
        chunk = await upload.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        total_size += len(chunk)
        if total_size > max_size_bytes:
            raise PayloadTooLargeError(
                f"Uploaded file exceeds maximum allowed size of {max_size_bytes} bytes.",
                code=ErrorCode.FILE_TOO_LARGE,
            )
        chunks.append(chunk)

    if total_size == 0:
        raise BadRequestError("Uploaded file is empty.", code=ErrorCode.EMPTY_FILE)

    data = b"".join(chunks)
    if not data.startswith(PDF_MAGIC_BYTES):
        raise BadRequestError(
            "File content does not match a valid PDF header (%PDF-).",
            code=ErrorCode.INVALID_PDF_HEADER,
        )

    checksum = hashlib.sha256(data).hexdigest()
    return safe_name, data, checksum, content_type


class DocumentService:
    """Coordinates document validation, file storage, and repository persistence."""

    def __init__(self, repository: DocumentRepository, settings: Settings) -> None:
        self._repository = repository
        self._settings = settings

    async def upload_document(self, upload: UploadFile) -> DocumentUploadResponse:
        """Validate, deduplicate, store, and record a PDF in QUEUED state."""
        safe_name, data, checksum, content_type = await read_and_validate_pdf(
            upload,
            max_size_bytes=self._settings.max_upload_size_bytes,
        )

        existing = await self._repository.get_by_checksum(checksum)
        if existing is not None:
            raise ConflictError(
                "A document with identical content already exists.",
                code=ErrorCode.DUPLICATE_DOCUMENT,
                details={"existing_document_id": str(existing.id)},
            )

        document_id = uuid.uuid4()
        job_id = uuid.uuid4()
        storage_key = f"{document_id}.pdf"
        storage_root = self._settings.storage_dir
        await asyncio.to_thread(storage_root.mkdir, parents=True, exist_ok=True)
        target_path = resolve_safe_storage_path(storage_root, storage_key)

        await asyncio.to_thread(target_path.write_bytes, data)

        document = Document(
            id=document_id,
            filename=safe_name,
            checksum=checksum,
            storage_path=storage_key,
            file_size=len(data),
            content_type=content_type,
            status=DocumentStatus.QUEUED.value,
        )
        job = IngestionJob(
            id=job_id,
            document_id=document_id,
            status=IngestionJobStatus.QUEUED.value,
            attempts=0,
        )

        try:
            saved_doc, saved_job = await self._repository.create_with_initial_job(document, job)
        except IntegrityError as exc:
            await self._repository.rollback()
            await asyncio.to_thread(target_path.unlink, missing_ok=True)
            conflict_doc = await self._repository.get_by_checksum(checksum)
            if conflict_doc is not None:
                raise ConflictError(
                    "A document with identical content already exists.",
                    code=ErrorCode.DUPLICATE_DOCUMENT,
                    details={"existing_document_id": str(conflict_doc.id)},
                ) from exc
            raise
        except Exception:
            await self._repository.rollback()
            await asyncio.to_thread(target_path.unlink, missing_ok=True)
            raise

        logger.info(
            "Document uploaded and queued",
            extra={
                "document_id": str(saved_doc.id),
                "job_id": str(saved_job.id),
                "file_size": saved_doc.file_size,
            },
        )

        return DocumentUploadResponse(
            document_id=saved_doc.id,
            job_id=saved_job.id,
            filename=saved_doc.filename,
            checksum=saved_doc.checksum,
            file_size=saved_doc.file_size,
            status=DocumentStatus(saved_doc.status),
            created_at=saved_doc.created_at,
        )

    async def list_documents(
        self,
        *,
        status: DocumentStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> DocumentListResponse:
        """List uploaded documents with optional status filtering and pagination."""
        docs, total = await self._repository.list_documents(
            status=status,
            limit=limit,
            offset=offset,
        )
        return DocumentListResponse(
            items=[DocumentResponse.model_validate(doc) for doc in docs],
            total=total,
        )

    async def get_document(self, document_id: UUID) -> DocumentResponse:
        """Return metadata for a single document or raise NotFoundError."""
        doc = await self._repository.get_by_id(document_id)
        if doc is None:
            raise NotFoundError(
                f"Document with ID '{document_id}' was not found.",
                code=ErrorCode.DOCUMENT_NOT_FOUND,
            )
        return DocumentResponse.model_validate(doc)

    async def get_document_status(self, document_id: UUID) -> DocumentStatusResponse:
        """Return current document status and latest ingestion job details."""
        doc = await self._repository.get_by_id(document_id)
        if doc is None:
            raise NotFoundError(
                f"Document with ID '{document_id}' was not found.",
                code=ErrorCode.DOCUMENT_NOT_FOUND,
            )

        job = await self._repository.get_latest_job(document_id)
        if job is None:
            raise NotFoundError(
                f"No ingestion job found for document '{document_id}'.",
                code=ErrorCode.DOCUMENT_NOT_FOUND,
            )

        return DocumentStatusResponse(
            document_id=doc.id,
            document_status=DocumentStatus(doc.status),
            job_id=job.id,
            job_status=IngestionJobStatus(job.status),
            attempts=job.attempts,
            error_message=job.error_message,
            started_at=job.started_at,
            completed_at=job.completed_at,
        )

    async def delete_document(self, document_id: UUID) -> None:
        """Delete a document from PostgreSQL (cascade) and remove its stored PDF file."""
        doc = await self._repository.get_by_id(document_id)
        if doc is None:
            raise NotFoundError(
                f"Document with ID '{document_id}' was not found.",
                code=ErrorCode.DOCUMENT_NOT_FOUND,
            )

        storage_key = doc.storage_path
        await self._repository.delete_document(doc)

        try:
            target_path = resolve_safe_storage_path(self._settings.storage_dir, storage_key)
            existed = await asyncio.to_thread(target_path.exists)
            if existed:
                await asyncio.to_thread(target_path.unlink)
            else:
                logger.warning(
                    "Stored PDF already missing during deletion",
                    extra={"document_id": str(document_id), "storage_key": storage_key},
                )
        except OSError as exc:
            logger.error(
                "Failed to delete stored PDF after database deletion",
                extra={
                    "document_id": str(document_id),
                    "storage_key": storage_key,
                    "error_type": type(exc).__name__,
                },
            )
