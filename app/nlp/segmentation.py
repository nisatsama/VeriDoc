"""Abbreviation-aware paragraph and sentence segmentation."""

import re

_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")
_CANDIDATE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(A-Z0-9])")

_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "vs",
        "etc",
        "e.g",
        "i.e",
        "fig",
        "sec",
        "no",
        "vol",
        "pp",
        "pg",
        "ch",
        "dept",
        "inc",
        "corp",
        "ltd",
        "llc",
        "co",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    }
)


def split_paragraphs(text: str) -> list[str]:
    """Split normalized text into non-empty paragraphs."""
    return [part.strip() for part in _PARAGRAPH_SPLIT_RE.split(text.strip()) if part.strip()]


def _ends_with_abbreviation(fragment: str) -> bool:
    """Return True when fragment terminates with a known non-terminal abbreviation."""
    stripped = fragment.rstrip().rstrip("\"'")
    if not stripped.endswith("."):
        return False
    without_dot = stripped[:-1]
    token = without_dot.split()[-1] if without_dot.split() else ""
    lowered = token.lower().lstrip("(\"'")
    if lowered in _ABBREVIATIONS:
        return True
    # Single-letter initials like "J." or numbered list markers like "1."
    if len(lowered) == 1 and lowered.isalpha():
        return True
    return bool(lowered.isdigit() and len(lowered) <= 3)


def split_sentences(text: str) -> list[str]:
    """Segment prose into sentences while avoiding splits on common abbreviations."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    raw_parts = _CANDIDATE_BOUNDARY_RE.split(cleaned)
    if len(raw_parts) <= 1:
        return [cleaned]

    sentences: list[str] = []
    buffer = ""
    for part in raw_parts:
        piece = part.strip()
        if not piece:
            continue
        if not buffer:
            buffer = piece
        elif _ends_with_abbreviation(buffer):
            buffer = f"{buffer} {piece}"
        else:
            sentences.append(buffer)
            buffer = piece

    if buffer:
        sentences.append(buffer)
    return sentences
