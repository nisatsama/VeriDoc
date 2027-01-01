"""Unit tests for LocalStorageBackend and S3StorageBackend (Backblaze B2 / R2 compatible)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from app.core.exceptions import BadRequestError, ServiceUnavailableError
from app.core.storage import (
    LocalStorageBackend,
    S3StorageBackend,
    validate_object_key,
    validate_s3_endpoint_url,
)


class _FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.content_types: dict[tuple[str, str], str] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: Any, ContentType: str) -> None:  # noqa: N803
        self.objects[(Bucket, Key)] = Body.read()
        self.content_types[(Bucket, Key)] = ContentType

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:  # noqa: N803
        data = self.objects.get((Bucket, Key))
        if data is None:
            raise KeyError("NoSuchKey")
        return {"Body": io.BytesIO(data)}

    def delete_object(self, *, Bucket: str, Key: str) -> None:  # noqa: N803
        self.objects.pop((Bucket, Key), None)


@pytest.mark.unit
def test_validate_object_key_blocks_traversal_and_absolute_paths() -> None:
    """Object key validator rejects traversal and leading slashes."""
    assert validate_object_key("abc.pdf") == "abc.pdf"
    assert validate_object_key("folder/abc.pdf") == "folder/abc.pdf"
    for bad in ("", "../secret.pdf", "/etc/passwd", "a/../../b.pdf"):
        with pytest.raises(BadRequestError):
            validate_object_key(bad)


@pytest.mark.unit
async def test_local_storage_backend_round_trip(tmp_path: Path) -> None:
    """LocalStorageBackend stores, downloads, exposes path, and deletes safely."""
    store_root = tmp_path / "store"
    backend = LocalStorageBackend(store_root)
    src = tmp_path / "source.txt"
    src.write_bytes(b"hello local storage")

    await backend.put_file("doc1.txt", src, content_type="text/plain")
    local_path = backend.get_local_path_if_available("doc1.txt")
    assert local_path is not None and local_path.read_bytes() == b"hello local storage"

    dst = tmp_path / "downloaded.txt"
    await backend.download_to_file("doc1.txt", dst)
    assert dst.read_bytes() == b"hello local storage"

    assert await backend.delete_object("doc1.txt") is True
    assert await backend.delete_object("doc1.txt") is False


@pytest.mark.unit
async def test_s3_storage_backend_round_trip_and_missing_cleanup(tmp_path: Path) -> None:
    """S3StorageBackend uploads, downloads, deletes, and cleans partial target on miss."""
    fake_client = _FakeS3Client()
    backend = S3StorageBackend(
        bucket_name="veridoc-b2-bucket",
        endpoint_url="https://s3.us-west-004.backblazeb2.com",
        region_name="auto",
        client=fake_client,
    )
    assert backend.get_local_path_if_available("doc.pdf") is None

    src = tmp_path / "upload.pdf"
    src.write_bytes(b"%PDF-1.7 sample bytes")
    await backend.put_file("doc-123.pdf", src, content_type="application/pdf")
    assert fake_client.content_types[("veridoc-b2-bucket", "doc-123.pdf")] == "application/pdf"

    dst = tmp_path / "ingest" / "doc-123.pdf"
    await backend.download_to_file("doc-123.pdf", dst)
    assert dst.read_bytes() == b"%PDF-1.7 sample bytes"

    missing_dst = tmp_path / "ingest" / "missing.pdf"
    with pytest.raises(FileNotFoundError):
        await backend.download_to_file("does-not-exist.pdf", missing_dst)
    assert not missing_dst.exists()

    assert await backend.delete_object("doc-123.pdf") is True
    assert ("veridoc-b2-bucket", "doc-123.pdf") not in fake_client.objects

    with pytest.raises(ServiceUnavailableError):
        S3StorageBackend(bucket_name="")


@pytest.mark.unit
def test_validate_s3_endpoint_url_blocks_ssrf_and_insecure_production_urls() -> None:
    """S3 endpoint validator rejects metadata IPs, embedded creds, and HTTP in production."""
    assert (
        validate_s3_endpoint_url("https://s3.us-west-004.backblazeb2.com", require_https=True)
        == "https://s3.us-west-004.backblazeb2.com"
    )
    assert (
        validate_s3_endpoint_url("http://localhost:9000", require_https=False)
        == "http://localhost:9000"
    )
    for bad in (
        "http://s3.us-west-004.backblazeb2.com",
        "https://169.254.169.254/latest/meta-data",
        "http://169.254.169.254/latest/meta-data",
        "https://127.0.0.1:9000",
        "https://user:pass@s3.us-west-004.backblazeb2.com",
    ):
        with pytest.raises(ServiceUnavailableError):
            validate_s3_endpoint_url(bad, require_https=True)
