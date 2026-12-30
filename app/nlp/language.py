"""Language detection interface and deterministic langdetect implementation."""

from typing import Protocol, runtime_checkable

from langdetect import DetectorFactory, LangDetectException, detect_langs

from app.nlp.models import LanguageDetectionResult

# Enforce deterministic language detection probabilities across runs.
DetectorFactory.seed = 0

_MIN_SAMPLE_CHARS = 20
_MAX_SAMPLE_CHARS = 5000


@runtime_checkable
class LanguageDetectorProtocol(Protocol):
    """Interface implemented by document language detection backends."""

    @property
    def method_name(self) -> str:
        """Stable identifier describing the language detector."""

    def detect(self, text: str) -> LanguageDetectionResult:
        """Detect primary ISO 639-1 language code and confidence."""


class LangDetectLanguageDetector:
    """Offline n-gram language detector backed by langdetect."""

    method_name: str = "langdetect-v1"

    def detect(self, text: str) -> LanguageDetectionResult:
        """Detect language from text, returning 'unknown' on short/ambiguous inputs."""
        sample = text.strip()[:_MAX_SAMPLE_CHARS]
        if len(sample) < _MIN_SAMPLE_CHARS:
            return LanguageDetectionResult(
                language="unknown",
                confidence=0.0,
                method=self.method_name,
            )

        try:
            candidates = detect_langs(sample)
        except LangDetectException:
            return LanguageDetectionResult(
                language="unknown",
                confidence=0.0,
                method=self.method_name,
            )

        if not candidates:
            return LanguageDetectionResult(
                language="unknown",
                confidence=0.0,
                method=self.method_name,
            )

        top = candidates[0]
        return LanguageDetectionResult(
            language=str(top.lang),
            confidence=round(max(0.0, min(1.0, float(top.prob))), 4),
            method=self.method_name,
        )
