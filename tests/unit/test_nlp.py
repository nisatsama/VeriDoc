"""Unit tests for modular NLP segmentation, NER, keyphrases, categorization, lang, summary."""

import logging

import pytest
from app.core.logging import JsonLogFormatter
from app.nlp.categorizer import ProfileDocumentCategorizer
from app.nlp.enrichment import NLPEnrichmentService
from app.nlp.keyphrases import TfidfKeyphraseExtractor
from app.nlp.language import LangDetectLanguageDetector
from app.nlp.ner import RegexEntityExtractor
from app.nlp.segmentation import split_paragraphs, split_sentences
from app.nlp.summarizer import TextRankSummarizer


@pytest.mark.unit
def test_segmentation_preserves_abbreviations_and_paragraphs() -> None:
    text = (
        "Dr. Alice Smith presented section e.g. 4.2.1 to Acme Corp. on Monday. "
        "Revenue rose 12.5% this quarter.\n\n"
        "Mr. Bob Jones approved the budget."
    )
    paragraphs = split_paragraphs(text)
    assert len(paragraphs) == 2

    sentences = split_sentences(paragraphs[0])
    assert len(sentences) == 2
    assert sentences[0].startswith("Dr. Alice Smith")
    assert sentences[1] == "Revenue rose 12.5% this quarter."


@pytest.mark.unit
def test_regex_entity_extractor_finds_typed_entities_and_counts() -> None:
    sample = (
        "Dr. Alice Smith at Acme Corp. issued policy HR-2026-014 on January 15, 2026. "
        "Travel reimbursement is capped at $280.00 (15% contingency). "
        "Contact hr@acme.example or visit https://docs.acme.example/hr. "
        "HR-2026-014 supersedes ERR_LEGACY_404."
    )
    entities = RegexEntityExtractor().extract(sample)
    by_label = {(e.label, e.text): e.count for e in entities}

    assert by_label[("IDENTIFIER", "HR-2026-014")] == 2
    assert ("IDENTIFIER", "ERR_LEGACY_404") in by_label
    assert ("DATE", "January 15, 2026") in by_label
    assert ("MONEY", "$280.00") in by_label
    assert ("PERCENT", "15%") in by_label
    assert ("EMAIL", "hr@acme.example") in by_label
    assert ("URL", "https://docs.acme.example/hr") in by_label
    assert ("PERSON", "Dr. Alice Smith") in by_label
    assert ("ORGANIZATION", "Acme Corp") in by_label


@pytest.mark.unit
def test_tfidf_keyphrase_extractor_returns_ranked_domain_phrases() -> None:
    text = (
        "Hybrid retrieval combines vector search and full-text search using "
        "Reciprocal Rank Fusion.\n\n"
        "Reciprocal Rank Fusion merges lexical hits and semantic vector hits cleanly.\n\n"
        "Citation verification validates chunk provenance against PostgreSQL records."
    )
    keyphrases = TfidfKeyphraseExtractor().extract(text, max_keyphrases=5)
    assert len(keyphrases) == 5
    assert all(kp.score > 0.0 for kp in keyphrases)
    phrases = {kp.phrase for kp in keyphrases}
    assert any("reciprocal rank" in p or "vector" in p or "citation" in p for p in phrases)
    assert TfidfKeyphraseExtractor().extract("   ") == []


@pytest.mark.unit
def test_profile_categorizer_distinguishes_document_domains() -> None:
    categorizer = ProfileDocumentCategorizer()

    tech = categorizer.categorize(
        "The FastAPI endpoint handles authentication, PostgreSQL database migration, "
        "and Docker deployment with low server latency.",
        title="Backend API Architecture",
    )
    assert tech.category == "technical"
    assert tech.confidence > 0.25

    legal = categorizer.categorize(
        "This agreement includes indemnification, liability limits, confidentiality obligations, "
        "termination clauses, and governing jurisdiction.",
        title="Master Services Contract",
    )
    assert legal.category == "legal"

    unknown = categorizer.categorize("lorem ipsum dolor sit amet")
    assert unknown.category == "general"


@pytest.mark.unit
def test_language_detector_handles_multilingual_and_short_text() -> None:
    detector = LangDetectLanguageDetector()

    en = detector.detect(
        "This document describes the architecture and retrieval pipeline used by VeriDoc."
    )
    assert en.language == "en"
    assert en.confidence > 0.8

    fr = detector.detect(
        "Ce document décrit l'architecture et le système de recherche utilisé par VeriDoc."
    )
    assert fr.language == "fr"

    short = detector.detect("Hi.")
    assert short.language == "unknown"
    assert short.confidence == 0.0


@pytest.mark.unit
def test_textrank_summarizer_returns_verbatim_sentences_in_reading_order() -> None:
    text = (
        "VeriDoc combines PostgreSQL full-text search with pgvector semantic retrieval. "
        "Reciprocal Rank Fusion merges lexical and vector rankings into one ordered list. "
        "Every generated citation is checked deterministically against stored database chunks. "
        "If retrieved evidence is weak or contradictory, the system explicitly abstains. "
        "This footer line mentions routine office snacks on Friday afternoons."
    )
    summary = TextRankSummarizer().summarize(text, max_sentences=2)
    assert len(summary.sentences) == 2
    for sentence in summary.sentences:
        assert sentence in text
    positions = [text.index(s) for s in summary.sentences]
    assert positions == sorted(positions)


@pytest.mark.unit
def test_nlp_enrichment_isolates_stage_failures_without_logging_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _BoomExtractor:
        method_name = "boom-ner"

        def extract(self, _text: str, *, max_entities: int = 100) -> list[object]:  # noqa: ARG002
            raise RuntimeError("SECRET_DOC_BODY_SHOULD_NOT_LEAK")

    service = NLPEnrichmentService(entity_extractor=_BoomExtractor())  # type: ignore[arg-type]
    caplog.set_level(logging.WARNING)
    result = service.enrich(
        "SECRET_DOC_BODY_SHOULD_NOT_LEAK This technical API pipeline uses PostgreSQL and Docker.",
        title="API Pipeline",
    )

    assert "entity_extraction_failed:RuntimeError" in result.warnings
    assert result.entities == []
    assert result.language == "en"
    assert result.category == "technical"
    assert result.summary is not None
    formatted = "\n".join(JsonLogFormatter().format(rec) for rec in caplog.records)
    assert "SECRET_DOC_BODY_SHOULD_NOT_LEAK" not in formatted
