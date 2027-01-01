"""Document validation, UUID storage management, and orchestration service."""

import asyncio
import hashlib
import logging
import tempfile
import uuid
from pathlib import Path
from uuid import UUID

from fastapi import UploadFile
from sqlalchemy.exc import IntegrityError

from app.core.cache import CacheBackendProtocol
from app.core.config import Settings
from app.core.constants import (
    ALLOWED_DOCUMENT_CONTENT_TYPES,
    ALLOWED_DOCUMENT_EXTENSIONS,
    ALLOWED_PDF_CONTENT_TYPES,
    ALLOWED_PDF_EXTENSIONS,
    DOCX_CONTENT_TYPE,
    DOCX_MAGIC_BYTES,
    EXTENSION_TO_FORMAT,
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
    ServiceUnavailableError,
)
from app.core.security import (
    resolve_safe_storage_path as resolve_safe_storage_path,
)
from app.core.security import sanitize_filename
from app.core.storage import LocalStorageBackend, StorageBackendProtocol
from app.db.models.document import Document
from app.db.models.ingestion_job import IngestionJob
from app.repositories.document_repository import DocumentRepository
from app.schemas.document import (
    DocumentListResponse,
    DocumentResponse,
    DocumentUploadResponse,
)
from app.schemas.ingestion import DocumentStatusResponse
from app.services.ingestion_service import IngestionQueueProtocol

logger = logging.getLogger(__name__)

_READ_CHUNK_BYTES = 64 * 1024


def _validate_pdf_metadata(upload: UploadFile) -> tuple[str, str]:
    """Validate PDF filename extension and MIME content type."""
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

    return safe_name, content_type


async def read_and_validate_pdf(
    upload: UploadFile,
    *,
    max_size_bytes: int,
) -> tuple[str, bytes, str, str]:
    """Validate PDF metadata, size, and magic bytes; return (filename, data, sha256, mime)."""
    safe_name, content_type = _validate_pdf_metadata(upload)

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


async def stream_and_validate_pdf_to_file(
    upload: UploadFile,
    *,
    target_path: Path,
    max_size_bytes: int,
) -> tuple[str, int, str, str]:
    """Stream upload directly to disk while validating size, header, and SHA-256."""
    safe_name, content_type = _validate_pdf_metadata(upload)

    hasher = hashlib.sha256()
    header_buf = bytearray()
    total_size = 0
    header_checked = False
    file_obj = await asyncio.to_thread(target_path.open, "wb")
    try:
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

            if not header_checked:
                header_buf.extend(chunk[: len(PDF_MAGIC_BYTES) - len(header_buf)])
                if len(header_buf) >= len(PDF_MAGIC_BYTES):
                    if not header_buf.startswith(PDF_MAGIC_BYTES):
                        raise BadRequestError(
                            "File content does not match a valid PDF header (%PDF-).",
                            code=ErrorCode.INVALID_PDF_HEADER,
                        )
                    header_checked = True

            hasher.update(chunk)
            await asyncio.to_thread(file_obj.write, chunk)

        if total_size == 0:
            raise BadRequestError("Uploaded file is empty.", code=ErrorCode.EMPTY_FILE)

        if not header_checked:
            raise BadRequestError(
                "File content does not match a valid PDF header (%PDF-).",
                code=ErrorCode.INVALID_PDF_HEADER,
            )

        await asyncio.to_thread(file_obj.close)
        file_obj = None
        return safe_name, total_size, hasher.hexdigest(), content_type
    except BaseException:
        if file_obj is not None:
            await asyncio.to_thread(file_obj.close)
            file_obj = None
        await asyncio.to_thread(target_path.unlink, missing_ok=True)
        raise


def _validate_document_metadata(upload: UploadFile) -> tuple[str, str, str, str]:
    """Validate extension and MIME type for PDF, DOCX, and TXT uploads."""
    safe_name = sanitize_filename(upload.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_DOCUMENT_EXTENSIONS:
        allowed = ", ".join(ALLOWED_DOCUMENT_EXTENSIONS)
        raise BadRequestError(
            f"Unsupported file type. Accepted extensions: {allowed}.",
            code=ErrorCode.INVALID_FILE_TYPE,
        )

    content_type = (upload.content_type or "").split(";", 1)[0].strip().lower()
    expected_mimes: dict[str, tuple[str, ...]] = {
        ".pdf": ALLOWED_PDF_CONTENT_TYPES,
        ".docx": (DOCX_CONTENT_TYPE, "application/octet-stream"),
        ".txt": ("text/plain",),
    }
    if content_type not in expected_mimes[ext]:
        raise BadRequestError(
            f"Unsupported content type '{content_type}' for '{ext}' upload.",
            code=ErrorCode.INVALID_FILE_TYPE,
        )

    canonical_mime = DOCX_CONTENT_TYPE if ext == ".docx" else content_type
    if canonical_mime not in ALLOWED_DOCUMENT_CONTENT_TYPES:
        raise BadRequestError(
            "Unsupported content type.",
            code=ErrorCode.INVALID_FILE_TYPE,
        )
    return safe_name, ext, EXTENSION_TO_FORMAT[ext], canonical_mime


async def stream_and_validate_document_to_file(
    upload: UploadFile,
    *,
    target_path: Path,
    max_size_bytes: int,
) -> tuple[str, int, str, str, str]:
    """Stream PDF/DOCX/TXT directly to disk with format-specific header checks."""
    safe_name, ext, source_format, content_type = _validate_document_metadata(upload)
    if ext == ".pdf":
        # Preserve exact PDF validation semantics and error codes.
        name, size, checksum, mime = await stream_and_validate_pdf_to_file(
            upload,
            target_path=target_path,
            max_size_bytes=max_size_bytes,
        )
        return name, size, checksum, mime, "pdf"

    hasher = hashlib.sha256()
    header_buf = bytearray()
    total_size = 0
    header_checked = False
    file_obj = await asyncio.to_thread(target_path.open, "wb")
    try:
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

            if ext == ".docx" and not header_checked:
                header_buf.extend(chunk[: len(DOCX_MAGIC_BYTES) - len(header_buf)])
                if len(header_buf) >= len(DOCX_MAGIC_BYTES):
                    if not header_buf.startswith(DOCX_MAGIC_BYTES):
                        raise BadRequestError(
                            "File content does not match a valid DOCX archive header.",
                            code=ErrorCode.INVALID_DOCX,
                        )
                    header_checked = True
            elif ext == ".txt" and b"\x00" in chunk:
                raise BadRequestError(
                    "Uploaded TXT file appears to contain binary data.",
                    code=ErrorCode.INVALID_TXT,
                )

            hasher.update(chunk)
            await asyncio.to_thread(file_obj.write, chunk)

        if total_size == 0:
            raise BadRequestError("Uploaded file is empty.", code=ErrorCode.EMPTY_FILE)

        if ext == ".docx" and not header_checked:
            raise BadRequestError(
                "File content does not match a valid DOCX archive header.",
                code=ErrorCode.INVALID_DOCX,
            )

        await asyncio.to_thread(file_obj.close)
        file_obj = None
        return safe_name, total_size, hasher.hexdigest(), content_type, source_format
    except BaseException:
        if file_obj is not None:
            await asyncio.to_thread(file_obj.close)
            file_obj = None
        await asyncio.to_thread(target_path.unlink, missing_ok=True)
        raise


class DocumentService:
    """Coordinates document validation, file storage, persistence, and job enqueueing."""

    def __init__(
        self,
        repository: DocumentRepository,
        settings: Settings,
        queue: IngestionQueueProtocol | None = None,
        cache: CacheBackendProtocol | None = None,
        storage: StorageBackendProtocol | None = None,
    ) -> None:
        self._repository = repository
        self._settings = settings
        self._queue = queue
        self._cache = cache
        self._storage: StorageBackendProtocol = storage or LocalStorageBackend(settings.storage_dir)

    async def upload_document(
        self,
        upload: UploadFile,
        *,
        owner_id: str | None = None,
    ) -> DocumentUploadResponse:
        """Validate, stream to disk/storage, deduplicate, persist QUEUED rows, and enqueue."""
        safe_name_preview, ext, _fmt_preview, _mime_preview = _validate_document_metadata(upload)
        document_id = uuid.uuid4()
        job_id = uuid.uuid4()
        storage_key = f"{document_id}{ext}"
        direct_local_path = self._storage.get_local_path_if_available(storage_key)
        temp_dir: tempfile.TemporaryDirectory[str] | None = None

        if direct_local_path is not None:
            await asyncio.to_thread(self._settings.storage_dir.mkdir, parents=True, exist_ok=True)
            target_path = direct_local_path
        else:
            temp_dir = tempfile.TemporaryDirectory(prefix="veridoc_upload_")
            target_path = Path(temp_dir.name) / storage_key

        uploaded_to_remote = False
        try:
            (
                safe_name,
                file_size,
                checksum,
                content_type,
                source_format,
            ) = await stream_and_validate_document_to_file(
                upload,
                target_path=target_path,
                max_size_bytes=self._settings.max_upload_size_bytes,
            )

            if owner_id is not None:
                existing = await self._repository.get_by_checksum(checksum, owner_id=owner_id)
            else:
                existing = await self._repository.get_by_checksum(checksum)
            if existing is not None:
                await asyncio.to_thread(target_path.unlink, missing_ok=True)
                raise ConflictError(
                    "A document with identical content already exists.",
                    code=ErrorCode.DUPLICATE_DOCUMENT,
                    details={"existing_document_id": str(existing.id)},
                )

            if self._queue is None:
                await asyncio.to_thread(target_path.unlink, missing_ok=True)
                raise ServiceUnavailableError(
                    "Ingestion queue is temporarily unavailable. Please retry upload.",
                    code=ErrorCode.QUEUE_UNAVAILABLE,
                )

            if direct_local_path is None:
                await self._storage.put_file(
                    storage_key,
                    target_path,
                    content_type=content_type,
                )
                uploaded_to_remote = True

            document = Document(
                id=document_id,
                owner_id=owner_id,
                filename=safe_name or safe_name_preview,
                checksum=checksum,
                storage_path=storage_key,
                file_size=file_size,
                content_type=content_type,
                source_format=source_format,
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
                if uploaded_to_remote:
                    await self._storage.delete_object(storage_key)
                conflict_doc = (
                    await self._repository.get_by_checksum(checksum, owner_id=owner_id)
                    if owner_id is not None
                    else await self._repository.get_by_checksum(checksum)
                )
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
                if uploaded_to_remote:
                    await self._storage.delete_object(storage_key)
                raise

            try:
                await self._queue.enqueue_document_ingestion(saved_doc.id, saved_job.id)
            except Exception as exc:
                logger.error(
                    "Failed to enqueue document ingestion job; rolling back upload",
                    extra={
                        "document_id": str(saved_doc.id),
                        "job_id": str(saved_job.id),
                        "error_type": type(exc).__name__,
                    },
                )
                try:
                    await self._repository.delete_document(saved_doc)
                except Exception as cleanup_exc:
                    logger.error(
                        "Failed to roll back database records after enqueue failure",
                        extra={
                            "document_id": str(saved_doc.id),
                            "error_type": type(cleanup_exc).__name__,
                        },
                    )
                await asyncio.to_thread(target_path.unlink, missing_ok=True)
                if uploaded_to_remote:
                    await self._storage.delete_object(storage_key)
                raise ServiceUnavailableError(
                    "Ingestion queue is temporarily unavailable. Please retry upload.",
                    code=ErrorCode.QUEUE_UNAVAILABLE,
                ) from exc
        finally:
            if temp_dir is not None:
                temp_dir.cleanup()

        logger.info(
            "Document uploaded and enqueued",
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
        owner_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> DocumentListResponse:
        """List uploaded documents with optional status filtering and pagination."""
        if owner_id is not None:
            docs, total = await self._repository.list_documents(
                status=status,
                owner_id=owner_id,
                limit=limit,
                offset=offset,
            )
        else:
            docs, total = await self._repository.list_documents(
                status=status,
                limit=limit,
                offset=offset,
            )
        return DocumentListResponse(
            items=[DocumentResponse.model_validate(doc) for doc in docs],
            total=total,
        )

    async def get_document(
        self,
        document_id: UUID,
        *,
        owner_id: str | None = None,
    ) -> DocumentResponse:
        """Return metadata for a single document or raise NotFoundError."""
        doc = (
            await self._repository.get_by_id(document_id, owner_id=owner_id)
            if owner_id is not None
            else await self._repository.get_by_id(document_id)
        )
        if doc is None:
            raise NotFoundError(
                f"Document with ID '{document_id}' was not found.",
                code=ErrorCode.DOCUMENT_NOT_FOUND,
            )
        return DocumentResponse.model_validate(doc)

    async def get_document_status(
        self,
        document_id: UUID,
        *,
        owner_id: str | None = None,
    ) -> DocumentStatusResponse:
        """Return current document status and latest ingestion job details."""
        doc = (
            await self._repository.get_by_id(document_id, owner_id=owner_id)
            if owner_id is not None
            else await self._repository.get_by_id(document_id)
        )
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

    async def delete_document(
        self,
        document_id: UUID,
        *,
        owner_id: str | None = None,
    ) -> None:
        """Delete a document from PostgreSQL (cascade) and remove its stored PDF file."""
        doc = (
            await self._repository.get_by_id(document_id, owner_id=owner_id)
            if owner_id is not None
            else await self._repository.get_by_id(document_id)
        )
        if doc is None:
            raise NotFoundError(
                f"Document with ID '{document_id}' was not found.",
                code=ErrorCode.DOCUMENT_NOT_FOUND,
            )

        storage_key = doc.storage_path
        cache_ns = owner_id or doc.owner_id or "global"
        await self._repository.delete_document(doc)
        if self._cache is not None:
            await self._cache.bump_version(namespace=cache_ns)

        try:
            existed = await self._storage.delete_object(storage_key)
            if not existed:
                logger.warning(
                    "Stored document was missing or could not be removed during deletion",
                    extra={"document_id": str(document_id), "storage_key": storage_key},
                )
        except OSError as exc:
            logger.error(
                "Failed to delete stored document after database deletion",
                extra={
                    "document_id": str(document_id),
                    "storage_key": storage_key,
                    "error_type": type(exc).__name__,
                },
            )
