"""Named Entity Recognition interface and deterministic pattern-based implementation.

Note: RegexEntityExtractor is an offline, deterministic rule-based extractor
(method='pattern-ner-v1') for high-precision structured and suffix-anchored
entities. Neural NER backends (e.g., spaCy or HuggingFace token classifiers)
can be injected behind EntityExtractorProtocol without changing callers.
"""

import re
from collections import Counter
from typing import Protocol, runtime_checkable

from app.nlp.models import ExtractedEntity


@runtime_checkable
class EntityExtractorProtocol(Protocol):
    """Interface implemented by NER backends."""

    @property
    def method_name(self) -> str:
        """Stable identifier describing the extractor implementation."""

    def extract(self, text: str, *, max_entities: int = 100) -> list[ExtractedEntity]:
        """Return deduplicated entities sorted by frequency descending."""


_MONTHS = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
)

_ENTITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("URL", re.compile(r"https?://[^\s<>\"')\]]+")),
    (
        "MONEY",
        re.compile(
            r"(?:(?:\$|€|£|USD\s*|EUR\s*|GBP\s*)\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?"
            r"|\b\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?\s*(?:USD|EUR|GBP|dollars?)\b)"
        ),
    ),
    ("PERCENT", re.compile(r"\b\d+(?:\.\d+)?%")),
    (
        "DATE",
        re.compile(
            rf"\b(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}/\d{{1,2}}/\d{{4}}"
            rf"|{_MONTHS}\s+\d{{1,2}},?\s+\d{{4}}|\d{{1,2}}\s+{_MONTHS}\s+\d{{4}})\b"
        ),
    ),
    (
        "IDENTIFIER",
        re.compile(r"\b(?:[A-Z]{2,}(?:-[A-Z0-9]+)+|[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)\b"),
    ),
    (
        "ORGANIZATION",
        re.compile(
            r"\b(?:[A-Z][A-Za-z0-9&'-]*\s+){1,4}"
            r"(?:Inc\.|Corp\.|LLC|Ltd\.|GmbH|PLC|University|Institute)"
            r"(?=$|[\s,;:!?)])"
        ),
    ),
    (
        "PERSON",
        re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Prof)\.\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b"),
    ),
)


class RegexEntityExtractor:
    """Offline, zero-download pattern-based entity extractor."""

    method_name: str = "pattern-ner-v1"

    def extract(self, text: str, *, max_entities: int = 100) -> list[ExtractedEntity]:
        """Extract typed entities with occurrence counts from text."""
        if not text.strip() or max_entities <= 0:
            return []

        counts: Counter[tuple[str, str]] = Counter()
        for label, pattern in _ENTITY_PATTERNS:
            for match in pattern.finditer(text):
                entity_text = re.sub(r"\s+", " ", match.group(0)).strip(".,;: ")
                if not entity_text or len(entity_text) > 255:
                    continue
                counts[(label, entity_text)] += 1

        ordered = sorted(
            counts.items(),
            key=lambda item: (-item[1], item[0][0], item[0][1].lower()),
        )[:max_entities]

        return [
            ExtractedEntity(text=entity_text, label=label, count=count)
            for (label, entity_text), count in ordered
        ]
