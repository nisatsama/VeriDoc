"""Document storage abstraction supporting local disk (default) and S3/Backblaze B2."""

from __future__ import annotations

import asyncio
import logging
import shutil
from pathlib import Path, PurePosixPath
from typing import Any, Protocol, runtime_checkable

from app.core.config import Settings
from app.core.constants import ErrorCode, StorageBackendName
from app.core.exceptions import BadRequestError, ServiceUnavailableError
from app.core.security import resolve_safe_storage_path

logger = logging.getLogger(__name__)


def validate_object_key(storage_key: str) -> str:
    """Ensure storage key is relative and free of traversal segments."""
    cleaned = storage_key.replace("\\", "/").strip()
    if not cleaned or cleaned.startswith("/"):
        raise BadRequestError("Invalid storage key path.", code=ErrorCode.BAD_REQUEST)
    parts = PurePosixPath(cleaned).parts
    if not parts or ".." in parts:
        raise BadRequestError("Invalid storage key path.", code=ErrorCode.BAD_REQUEST)
    return "/".join(parts)


@runtime_checkable
class StorageBackendProtocol(Protocol):
    """Async document blob storage interface."""

    async def put_file(
        self,
        storage_key: str,
        source_path: Path,
        *,
        content_type: str = "application/octet-stream",
    ) -> None:
        """Persist local source_path under storage_key."""

    async def download_to_file(self, storage_key: str, target_path: Path) -> None:
        """Download object identified by storage_key to local target_path."""

    async def delete_object(self, storage_key: str) -> bool:
        """Delete object identified by storage_key; return True if existed/removed."""

    def get_local_path_if_available(self, storage_key: str) -> Path | None:
        """Return direct filesystem path for local backend, else None (remote object store)."""


class LocalStorageBackend:
    """Filesystem storage backend preserving VeriDoc's default local/Docker layout."""

    def __init__(self, storage_root: Path) -> None:
        self._storage_root = storage_root

    async def put_file(
        self,
        storage_key: str,
        source_path: Path,
        *,
        content_type: str = "application/octet-stream",
    ) -> None:
        del content_type
        target_path = resolve_safe_storage_path(self._storage_root, storage_key)
        await asyncio.to_thread(target_path.parent.mkdir, parents=True, exist_ok=True)
        if source_path.resolve() == target_path.resolve():
            return
        await asyncio.to_thread(shutil.copyfile, source_path, target_path)

    async def download_to_file(self, storage_key: str, target_path: Path) -> None:
        source_path = resolve_safe_storage_path(self._storage_root, storage_key)
        if not await asyncio.to_thread(source_path.exists):
            raise FileNotFoundError(f"Stored file '{storage_key}' was not found.")
        await asyncio.to_thread(target_path.parent.mkdir, parents=True, exist_ok=True)
        if source_path.resolve() == target_path.resolve():
            return
        await asyncio.to_thread(shutil.copyfile, source_path, target_path)

    async def delete_object(self, storage_key: str) -> bool:
        target_path = resolve_safe_storage_path(self._storage_root, storage_key)
        existed = await asyncio.to_thread(target_path.exists)
        if existed:
            await asyncio.to_thread(target_path.unlink)
        return existed

    def get_local_path_if_available(self, storage_key: str) -> Path | None:
        return resolve_safe_storage_path(self._storage_root, storage_key)


class S3StorageBackend:
    """S3-compatible object store backend (Backblaze B2, Cloudflare R2, MinIO, AWS S3)."""

    def __init__(
        self,
        *,
        bucket_name: str,
        endpoint_url: str | None = None,
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
        region_name: str = "auto",
        client: Any | None = None,
    ) -> None:
        if not bucket_name or not bucket_name.strip():
            raise ServiceUnavailableError(
                "S3_BUCKET_NAME is required when STORAGE_BACKEND=s3.",
                code=ErrorCode.SERVICE_UNAVAILABLE,
            )
        self._bucket_name = bucket_name.strip()
        self._endpoint_url = endpoint_url.strip() if endpoint_url else None
        self._access_key_id = access_key_id
        self._secret_access_key = secret_access_key
        self._region_name = region_name.strip() or "auto"
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import boto3
            except ImportError as exc:
                raise ServiceUnavailableError(
                    "boto3 is required when STORAGE_BACKEND=s3. Install with `pip install .[s3]`.",
                    code=ErrorCode.SERVICE_UNAVAILABLE,
                ) from exc
            if not self._access_key_id or not self._secret_access_key:
                raise ServiceUnavailableError(
                    "S3_ACCESS_KEY_ID and S3_SECRET_ACCESS_KEY are required "
                    "when STORAGE_BACKEND=s3.",
                    code=ErrorCode.SERVICE_UNAVAILABLE,
                )
            self._client = boto3.client(
                "s3",
                endpoint_url=self._endpoint_url,
                aws_access_key_id=self._access_key_id,
                aws_secret_access_key=self._secret_access_key,
                region_name=self._region_name,
            )
        return self._client

    async def put_file(
        self,
        storage_key: str,
        source_path: Path,
        *,
        content_type: str = "application/octet-stream",
    ) -> None:
        safe_key = validate_object_key(storage_key)
        client = self._get_client()

        def _upload() -> None:
            with source_path.open("rb") as handle:
                client.put_object(
                    Bucket=self._bucket_name,
                    Key=safe_key,
                    Body=handle,
                    ContentType=content_type,
                )

        try:
            await asyncio.to_thread(_upload)
        except Exception as exc:
            logger.error(
                "S3/B2 upload failed",
                extra={"storage_key": safe_key, "error_type": type(exc).__name__},
            )
            raise ServiceUnavailableError(
                "Document storage upload failed.",
                code=ErrorCode.SERVICE_UNAVAILABLE,
            ) from exc

    async def download_to_file(self, storage_key: str, target_path: Path) -> None:
        safe_key = validate_object_key(storage_key)
        client = self._get_client()
        await asyncio.to_thread(target_path.parent.mkdir, parents=True, exist_ok=True)

        def _download() -> None:
            response = client.get_object(Bucket=self._bucket_name, Key=safe_key)
            body = response["Body"]
            try:
                with target_path.open("wb") as handle:
                    while True:
                        chunk = body.read(64 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
            finally:
                close = getattr(body, "close", None)
                if callable(close):
                    close()

        try:
            await asyncio.to_thread(_download)
        except Exception as exc:
            await asyncio.to_thread(target_path.unlink, missing_ok=True)
            raise FileNotFoundError(
                f"Stored object '{safe_key}' could not be retrieved from storage."
            ) from exc

    async def delete_object(self, storage_key: str) -> bool:
        safe_key = validate_object_key(storage_key)
        client = self._get_client()
        try:
            await asyncio.to_thread(
                client.delete_object,
                Bucket=self._bucket_name,
                Key=safe_key,
            )
            return True
        except Exception as exc:
            logger.error(
                "S3/B2 delete failed",
                extra={"storage_key": safe_key, "error_type": type(exc).__name__},
            )
            return False

    def get_local_path_if_available(self, storage_key: str) -> Path | None:
        del storage_key
        return None


def build_storage_backend(settings: Settings) -> StorageBackendProtocol:
    """Construct the configured StorageBackendProtocol (local default or S3/Backblaze B2)."""
    if settings.storage_backend == StorageBackendName.S3:
        if not settings.s3_bucket_name:
            raise ServiceUnavailableError(
                "S3_BUCKET_NAME is required when STORAGE_BACKEND=s3.",
                code=ErrorCode.SERVICE_UNAVAILABLE,
            )
        return S3StorageBackend(
            bucket_name=settings.s3_bucket_name,
            endpoint_url=settings.s3_endpoint_url,
            access_key_id=(
                settings.s3_access_key_id.get_secret_value()
                if settings.s3_access_key_id is not None
                else None
            ),
            secret_access_key=(
                settings.s3_secret_access_key.get_secret_value()
                if settings.s3_secret_access_key is not None
                else None
            ),
            region_name=settings.s3_region,
        )
    return LocalStorageBackend(settings.storage_dir)
