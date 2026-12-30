"""Modular NLP enrichment package for VeriDoc."""

from app.nlp.categorizer import DocumentCategorizerProtocol, ProfileDocumentCategorizer
from app.nlp.enrichment import NLPEnrichmentService
from app.nlp.keyphrases import KeyphraseExtractorProtocol, TfidfKeyphraseExtractor
from app.nlp.language import LangDetectLanguageDetector, LanguageDetectorProtocol
from app.nlp.models import (
    CategoryPrediction,
    DocumentSummary,
    ExtractedEntity,
    Keyphrase,
    LanguageDetectionResult,
    NLPEnrichmentResult,
)
from app.nlp.ner import EntityExtractorProtocol, RegexEntityExtractor
from app.nlp.segmentation import split_paragraphs, split_sentences
from app.nlp.summarizer import SummarizerProtocol, TextRankSummarizer

__all__ = [
    "CategoryPrediction",
    "DocumentCategorizerProtocol",
    "DocumentSummary",
    "EntityExtractorProtocol",
    "ExtractedEntity",
    "Keyphrase",
    "KeyphraseExtractorProtocol",
    "LangDetectLanguageDetector",
    "LanguageDetectionResult",
    "LanguageDetectorProtocol",
    "NLPEnrichmentResult",
    "NLPEnrichmentService",
    "ProfileDocumentCategorizer",
    "RegexEntityExtractor",
    "SummarizerProtocol",
    "TextRankSummarizer",
    "TfidfKeyphraseExtractor",
    "split_paragraphs",
    "split_sentences",
]
