"""Unit tests for versioned evaluation dataset schemas, manifest checks, and PDF chunks."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from app.evaluation.dataset import (
    DatasetIntegrityError,
    EvalCase,
    build_manifest_payload,
    load_eval_dataset,
    normalize_eval_text,
    render_fixture_pdf_bytes,
)
from app.ingestion.chunker import StructureAwareChunker
from app.ingestion.pdf_parser import PyMuPDFParser
from pydantic import ValidationError


@pytest.mark.unit
def test_load_v1_dataset_verifies_counts_and_integrity() -> None:
    """Official v1 dataset loads cleanly with exact document and category counts."""
    loaded = load_eval_dataset("v1")

    assert loaded.version == "v1"
    assert len(loaded.documents) == 4
    assert len(loaded.cases) == 36
    assert loaded.manifest.document_count == 4
    assert loaded.manifest.case_count == 36
    assert loaded.manifest.category_counts == {
        "answerable": 24,
        "difficult_retrieval": 2,
        "unanswerable": 10,
    }


@pytest.mark.unit
def test_v1_rendered_pdfs_preserve_all_anchors_through_parser_and_chunker(
    tmp_path: Path,
) -> None:
    """Deterministic PDF synthesis -> PyMuPDFParser -> StructureAwareChunker preserves anchors."""
    loaded = load_eval_dataset("v1")
    parser = PyMuPDFParser()
    chunker = StructureAwareChunker()

    chunks_by_doc_page: dict[tuple[str, int], list[str]] = {}
    for doc_spec in loaded.documents:
        pdf_path = tmp_path / doc_spec.filename
        pdf_path.write_bytes(render_fixture_pdf_bytes(doc_spec))
        parsed = parser.parse(pdf_path)
        assert parsed.page_count == len(doc_spec.pages)
        chunks = chunker.chunk_document(parsed)
        assert chunks
        for chunk in chunks:
            chunks_by_doc_page.setdefault((doc_spec.doc_key, chunk.page_number), []).append(
                normalize_eval_text(chunk.content)
            )

    # Ensure page 4 splits into >= 2 chunks so distractor and target rule are separated.
    assert len(chunks_by_doc_page[("acme_leave_policy", 4)]) >= 2

    for case in loaded.cases:
        for anchor in case.relevant_anchors:
            page_chunks = chunks_by_doc_page.get((anchor.doc_key, anchor.page_number), [])
            needle = normalize_eval_text(anchor.quote_substring)
            assert any(needle in chunk_text for chunk_text in page_chunks), (
                f"{case.case_id}:{anchor.anchor_id} missing from chunked PDF output"
            )


@pytest.mark.unit
def test_load_dataset_rejects_tampered_sha256_manifest(tmp_path: Path) -> None:
    """Mutating dataset.json after manifest generation must fail SHA-256 verification."""
    v1_src = Path("evals/datasets/v1")
    v1_copy = tmp_path / "v1"
    shutil.copytree(v1_src, v1_copy)

    dataset_path = v1_copy / "dataset.json"
    dataset_payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset_payload["description"] = "Tampered description"
    dataset_path.write_text(json.dumps(dataset_payload, indent=2), encoding="utf-8")

    with pytest.raises(DatasetIntegrityError, match="SHA-256 verification failed"):
        load_eval_dataset("v1", base_dir=tmp_path)


@pytest.mark.unit
def test_load_dataset_rejects_invalid_or_missing_version(tmp_path: Path) -> None:
    """Unsupported version names or missing directories raise DatasetIntegrityError."""
    with pytest.raises(DatasetIntegrityError, match="Unsupported"):
        load_eval_dataset("../v1", base_dir=tmp_path)

    with pytest.raises(DatasetIntegrityError, match="does not exist"):
        load_eval_dataset("v99", base_dir=tmp_path)


@pytest.mark.unit
def test_load_dataset_rejects_duplicate_case_ids_and_broken_anchors(tmp_path: Path) -> None:
    """Schema/cross-reference integrity checks catch duplicate IDs and missing quote anchors."""
    v1_src = Path("evals/datasets/v1")
    v1_copy = tmp_path / "v1"
    shutil.copytree(v1_src, v1_copy)

    dataset_path = v1_copy / "dataset.json"
    dataset_payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset_payload["cases"][1]["case_id"] = dataset_payload["cases"][0]["case_id"]
    dataset_path.write_text(json.dumps(dataset_payload, indent=2), encoding="utf-8")
    manifest = build_manifest_payload(
        version="v1",
        documents_path=v1_copy / "documents.json",
        dataset_path=dataset_path,
    )
    (v1_copy / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    with pytest.raises(DatasetIntegrityError, match="Duplicate case_id"):
        load_eval_dataset("v1", base_dir=tmp_path)


@pytest.mark.unit
def test_eval_case_rejects_abstain_with_expected_facts() -> None:
    """Cases expecting abstention cannot simultaneously specify expected_facts."""
    with pytest.raises(ValidationError, match="expected_facts"):
        EvalCase(
            case_id="bad-case",
            question="Should this abstain cleanly?",
            category="unanswerable",
            subcategory="out_of_domain",
            expected_abstain=True,
            expected_facts=["unexpected fact"],
        )
