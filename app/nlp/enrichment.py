"""Fault-isolated orchestrator combining modular NLP enrichment components."""

import logging

from app.nlp.categorizer import DocumentCategorizerProtocol, ProfileDocumentCategorizer
from app.nlp.keyphrases import KeyphraseExtractorProtocol, TfidfKeyphraseExtractor
from app.nlp.language import LangDetectLanguageDetector, LanguageDetectorProtocol
from app.nlp.models import NLPEnrichmentResult
from app.nlp.ner import EntityExtractorProtocol, RegexEntityExtractor
from app.nlp.summarizer import SummarizerProtocol, TextRankSummarizer

logger = logging.getLogger(__name__)


class NLPEnrichmentService:
    """Runs optional NLP enrichers with explicit per-stage failure isolation.

    Failures in any single enricher are logged safely (error_type only, never
    document text) and recorded in `result.warnings` without corrupting or
    aborting document ingestion.
    """

    def __init__(
        self,
        *,
        entity_extractor: EntityExtractorProtocol | None = None,
        keyphrase_extractor: KeyphraseExtractorProtocol | None = None,
        categorizer: DocumentCategorizerProtocol | None = None,
        language_detector: LanguageDetectorProtocol | None = None,
        summarizer: SummarizerProtocol | None = None,
        max_keyphrases: int = 10,
        max_entities: int = 100,
        summary_sentences: int = 3,
    ) -> None:
        self._entity_extractor = entity_extractor or RegexEntityExtractor()
        self._keyphrase_extractor = keyphrase_extractor or TfidfKeyphraseExtractor()
        self._categorizer = categorizer or ProfileDocumentCategorizer()
        self._language_detector = language_detector or LangDetectLanguageDetector()
        self._summarizer = summarizer or TextRankSummarizer()
        self._max_keyphrases = max_keyphrases
        self._max_entities = max_entities
        self._summary_sentences = summary_sentences

    def enrich(self, text: str, *, title: str | None = None) -> NLPEnrichmentResult:
        """Execute all NLP enrichers safely and return aggregated metadata."""
        warnings: list[str] = []
        methods: dict[str, str] = {}

        language = "unknown"
        language_confidence = 0.0
        try:
            lang_res = self._language_detector.detect(text)
            language = lang_res.language
            language_confidence = lang_res.confidence
            methods["language"] = lang_res.method
        except Exception as exc:
            warnings.append(f"language_detection_failed:{type(exc).__name__}")
            logger.warning(
                "Optional NLP language detection failed",
                extra={"error_type": type(exc).__name__},
            )

        category = "general"
        category_confidence = 0.0
        try:
            cat_res = self._categorizer.categorize(text, title=title)
            category = cat_res.category
            category_confidence = cat_res.confidence
            methods["category"] = cat_res.method
        except Exception as exc:
            warnings.append(f"categorization_failed:{type(exc).__name__}")
            logger.warning(
                "Optional NLP categorization failed",
                extra={"error_type": type(exc).__name__},
            )

        keywords = []
        try:
            keywords = self._keyphrase_extractor.extract(text, max_keyphrases=self._max_keyphrases)
            methods["keyphrases"] = self._keyphrase_extractor.method_name
        except Exception as exc:
            warnings.append(f"keyphrase_extraction_failed:{type(exc).__name__}")
            logger.warning(
                "Optional NLP keyphrase extraction failed",
                extra={"error_type": type(exc).__name__},
            )

        entities = []
        try:
            entities = self._entity_extractor.extract(text, max_entities=self._max_entities)
            methods["entities"] = self._entity_extractor.method_name
        except Exception as exc:
            warnings.append(f"entity_extraction_failed:{type(exc).__name__}")
            logger.warning(
                "Optional NLP entity extraction failed",
                extra={"error_type": type(exc).__name__},
            )

        summary: str | None = None
        try:
            sum_res = self._summarizer.summarize(text, max_sentences=self._summary_sentences)
            summary = sum_res.text or None
            methods["summary"] = sum_res.method
        except Exception as exc:
            warnings.append(f"summarization_failed:{type(exc).__name__}")
            logger.warning(
                "Optional NLP summarization failed",
                extra={"error_type": type(exc).__name__},
            )

        return NLPEnrichmentResult(
            language=language,
            language_confidence=language_confidence,
            category=category,
            category_confidence=category_confidence,
            summary=summary,
            keywords=keywords,
            entities=entities,
            methods=methods,
            warnings=warnings,
        )
