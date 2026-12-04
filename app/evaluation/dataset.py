"""Versioned evaluation dataset schemas, SHA-256 manifest verification, and PDF synthesis."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import fitz
from pydantic import BaseModel, Field, model_validator

DEFAULT_DATASETS_ROOT = Path(__file__).resolve().parents[2] / "evals" / "datasets"
_SAFE_VERSION_RE = re.compile(r"^[a-zA-Z0-9_-]{1,32}$")
_WHITESPACE_RE = re.compile(r"\s+")

EvalCategory = Literal["answerable", "unanswerable", "difficult_retrieval"]


def normalize_eval_text(text: str) -> str:
    """Normalize whitespace runs for deterministic substring matching."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def sha256_bytes(payload: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest for raw bytes."""
    return hashlib.sha256(payload).hexdigest()


class DatasetIntegrityError(ValueError):
    """Raised when an evaluation dataset fails schema or SHA-256 manifest verification."""


class AnchorSpec(BaseModel):
    """Stable ground-truth evidence anchor independent of ephemeral database UUIDs."""

    anchor_id: str = Field(min_length=1, max_length=120)
    doc_key: str = Field(min_length=1, max_length=120)
    page_number: int = Field(ge=1)
    quote_substring: str = Field(min_length=8, max_length=600)
    relevance_grade: int = Field(default=2, ge=1, le=2)


class EvalCase(BaseModel):
    """Single reproducible RAG evaluation case."""

    case_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=5, max_length=1000)
    category: EvalCategory
    subcategory: str = Field(min_length=1, max_length=64)
    document_keys: list[str] = Field(default_factory=list)
    expected_abstain: bool
    expected_facts: list[str] = Field(default_factory=list)
    relevant_anchors: list[AnchorSpec] = Field(default_factory=list)
    notes: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def validate_case_consistency(self) -> EvalCase:
        """Ensure case ground-truth expectations and anchor IDs are internally consistent."""
        seen_anchor_ids: set[str] = set()
        for anchor in self.relevant_anchors:
            if anchor.anchor_id in seen_anchor_ids:
                raise ValueError(
                    f"Case '{self.case_id}' contains duplicate anchor_id '{anchor.anchor_id}'."
                )
            seen_anchor_ids.add(anchor.anchor_id)

        if self.expected_abstain and self.expected_facts:
            raise ValueError(
                f"Case '{self.case_id}' expects abstention and must not require expected_facts."
            )
        if not self.expected_abstain and not self.relevant_anchors:
            raise ValueError(
                f"Answerable case '{self.case_id}' must define at least one relevant_anchor."
            )
        return self


class DocumentPageSpec(BaseModel):
    """Deterministic page specification inside a synthetic evaluation PDF document."""

    page_number: int = Field(ge=1)
    heading: str = Field(min_length=1, max_length=200)
    paragraphs: list[str] = Field(min_length=1)


class FixtureDocumentSpec(BaseModel):
    """Synthetic PDF fixture metadata and deterministic multi-page text content."""

    doc_key: str = Field(min_length=1, max_length=120)
    filename: str = Field(min_length=5, max_length=160)
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=500)
    pages: list[DocumentPageSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_pages(self) -> FixtureDocumentSpec:
        """Ensure filename is a PDF and page numbers are contiguous starting from 1."""
        if not self.filename.lower().endswith(".pdf"):
            raise ValueError(f"Fixture document '{self.doc_key}' filename must end with .pdf.")
        expected_page_numbers = list(range(1, len(self.pages) + 1))
        actual_page_numbers = [page.page_number for page in self.pages]
        if actual_page_numbers != expected_page_numbers:
            raise ValueError(
                f"Fixture document '{self.doc_key}' pages must be contiguous 1..N; "
                f"got {actual_page_numbers}."
            )
        return self


class DocumentsCatalog(BaseModel):
    """Collection of synthetic fixture documents for a dataset version."""

    dataset_version: str = Field(min_length=1, max_length=32)
    documents: list[FixtureDocumentSpec] = Field(min_length=1)


class EvalDataset(BaseModel):
    """Curated collection of evaluation cases for a dataset version."""

    dataset_version: str = Field(min_length=1, max_length=32)
    description: str = Field(min_length=1, max_length=500)
    cases: list[EvalCase] = Field(min_length=1)


class DatasetManifest(BaseModel):
    """Cryptographic integrity manifest locking dataset files to exact SHA-256 digests."""

    dataset_version: str = Field(min_length=1, max_length=32)
    documents_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    document_count: int = Field(ge=1)
    case_count: int = Field(ge=1)
    category_counts: dict[str, int] = Field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LoadedEvalDataset:
    """Verified, immutable evaluation dataset loaded from disk."""

    version: str
    manifest: DatasetManifest
    documents: tuple[FixtureDocumentSpec, ...]
    cases: tuple[EvalCase, ...]
    documents_by_key: dict[str, FixtureDocumentSpec]


def render_fixture_pdf_bytes(spec: FixtureDocumentSpec) -> bytes:
    """Render a FixtureDocumentSpec into deterministic PDF bytes via PyMuPDF."""
    doc = fitz.open()
    try:
        doc.set_metadata({"title": spec.title, "producer": "VeriDoc-Eval"})
        page_rect = fitz.Rect(54, 54, 558, 738)
        for page_spec in spec.pages:
            page = doc.new_page(width=612, height=792)
            blocks = [f"{spec.title} - Page {page_spec.page_number}", page_spec.heading]
            blocks.extend(page_spec.paragraphs)
            full_text = "\n\n".join(blocks)
            overflow = page.insert_textbox(
                page_rect,
                full_text,
                fontname="helv",
                fontsize=11,
                lineheight=1.35,
            )
            if overflow < 0:
                raise DatasetIntegrityError(
                    f"Fixture PDF '{spec.doc_key}' page {page_spec.page_number} overflowed bounds."
                )
        return doc.tobytes(garbage=0, deflate=True)
    finally:
        doc.close()


def load_eval_dataset(
    version: str = "v1",
    *,
    base_dir: Path | None = None,
) -> LoadedEvalDataset:
    """Load and cryptographically verify a versioned evaluation dataset."""
    if not _SAFE_VERSION_RE.fullmatch(version):
        raise DatasetIntegrityError(f"Unsupported evaluation dataset version '{version}'.")

    root = base_dir or DEFAULT_DATASETS_ROOT
    dataset_dir = root / version
    if not dataset_dir.is_dir():
        raise DatasetIntegrityError(f"Evaluation dataset directory '{dataset_dir}' does not exist.")

    manifest_path = dataset_dir / "manifest.json"
    documents_path = dataset_dir / "documents.json"
    dataset_path = dataset_dir / "dataset.json"
    for required_path in (manifest_path, documents_path, dataset_path):
        if not required_path.is_file():
            raise DatasetIntegrityError(
                f"Missing required dataset artifact '{required_path.name}' for '{version}'."
            )

    manifest = DatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if manifest.dataset_version != version:
        raise DatasetIntegrityError(
            f"Manifest dataset_version '{manifest.dataset_version}' does not match '{version}'."
        )

    documents_raw = documents_path.read_bytes()
    dataset_raw = dataset_path.read_bytes()

    actual_docs_hash = sha256_bytes(documents_raw)
    if actual_docs_hash != manifest.documents_sha256:
        raise DatasetIntegrityError(
            f"SHA-256 verification failed for '{documents_path.name}': "
            f"expected {manifest.documents_sha256}, got {actual_docs_hash}."
        )

    actual_dataset_hash = sha256_bytes(dataset_raw)
    if actual_dataset_hash != manifest.dataset_sha256:
        raise DatasetIntegrityError(
            f"SHA-256 verification failed for '{dataset_path.name}': "
            f"expected {manifest.dataset_sha256}, got {actual_dataset_hash}."
        )

    catalog = DocumentsCatalog.model_validate_json(documents_raw.decode("utf-8"))
    dataset = EvalDataset.model_validate_json(dataset_raw.decode("utf-8"))

    if catalog.dataset_version != version or dataset.dataset_version != version:
        raise DatasetIntegrityError(f"Dataset artifact versions must match '{version}'.")

    docs_by_key: dict[str, FixtureDocumentSpec] = {}
    seen_filenames: set[str] = set()
    page_text_lookup: dict[tuple[str, int], str] = {}
    for doc_spec in catalog.documents:
        if doc_spec.doc_key in docs_by_key:
            raise DatasetIntegrityError(f"Duplicate fixture doc_key '{doc_spec.doc_key}'.")
        if doc_spec.filename in seen_filenames:
            raise DatasetIntegrityError(f"Duplicate fixture filename '{doc_spec.filename}'.")
        docs_by_key[doc_spec.doc_key] = doc_spec
        seen_filenames.add(doc_spec.filename)
        for page in doc_spec.pages:
            joined = "\n\n".join([page.heading, *page.paragraphs])
            page_text_lookup[(doc_spec.doc_key, page.page_number)] = normalize_eval_text(joined)

    seen_case_ids: set[str] = set()
    computed_category_counts: dict[str, int] = {}
    for case in dataset.cases:
        if case.case_id in seen_case_ids:
            raise DatasetIntegrityError(f"Duplicate case_id '{case.case_id}'.")
        seen_case_ids.add(case.case_id)
        computed_category_counts[case.category] = computed_category_counts.get(case.category, 0) + 1

        for doc_key in case.document_keys:
            if doc_key not in docs_by_key:
                raise DatasetIntegrityError(
                    f"Case '{case.case_id}' references unknown doc_key '{doc_key}'."
                )

        for anchor in case.relevant_anchors:
            if anchor.doc_key not in docs_by_key:
                raise DatasetIntegrityError(
                    f"Case '{case.case_id}' anchor '{anchor.anchor_id}' references "
                    f"unknown doc_key '{anchor.doc_key}'."
                )
            page_text = page_text_lookup.get((anchor.doc_key, anchor.page_number))
            if page_text is None:
                raise DatasetIntegrityError(
                    f"Case '{case.case_id}' anchor '{anchor.anchor_id}' references "
                    f"missing page {anchor.page_number} in '{anchor.doc_key}'."
                )
            normalized_quote = normalize_eval_text(anchor.quote_substring)
            if normalized_quote not in page_text:
                raise DatasetIntegrityError(
                    f"Case '{case.case_id}' anchor '{anchor.anchor_id}' quote_substring "
                    f"was not found on {anchor.doc_key} page {anchor.page_number}."
                )

    if len(catalog.documents) != manifest.document_count:
        raise DatasetIntegrityError(
            f"Manifest document_count ({manifest.document_count}) does not match "
            f"{len(catalog.documents)}."
        )
    if len(dataset.cases) != manifest.case_count:
        raise DatasetIntegrityError(
            f"Manifest case_count ({manifest.case_count}) does not match {len(dataset.cases)}."
        )
    if computed_category_counts != manifest.category_counts:
        raise DatasetIntegrityError(
            f"Manifest category_counts ({manifest.category_counts}) do not match "
            f"{computed_category_counts}."
        )

    return LoadedEvalDataset(
        version=version,
        manifest=manifest,
        documents=tuple(catalog.documents),
        cases=tuple(dataset.cases),
        documents_by_key=docs_by_key,
    )


def build_manifest_payload(
    *,
    version: str,
    documents_path: Path,
    dataset_path: Path,
) -> DatasetManifest:
    """Compute a DatasetManifest payload from validated documents.json and dataset.json files."""
    documents_raw = documents_path.read_bytes()
    dataset_raw = dataset_path.read_bytes()
    catalog = DocumentsCatalog.model_validate_json(documents_raw.decode("utf-8"))
    dataset = EvalDataset.model_validate_json(dataset_raw.decode("utf-8"))
    category_counts: dict[str, int] = {}
    for case in dataset.cases:
        category_counts[case.category] = category_counts.get(case.category, 0) + 1
    return DatasetManifest(
        dataset_version=version,
        documents_sha256=sha256_bytes(documents_raw),
        dataset_sha256=sha256_bytes(dataset_raw),
        document_count=len(catalog.documents),
        case_count=len(dataset.cases),
        category_counts=dict(sorted(category_counts.items())),
    )


def canonical_json_dumps(payload: dict[str, object]) -> str:
    """Serialize JSON deterministically for versioned dataset files."""
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
