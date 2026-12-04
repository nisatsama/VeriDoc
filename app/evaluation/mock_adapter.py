"""Prompt-only deterministic MockLLMProvider response builder for offline evaluation.

STRICT ANTI-LEAKAGE GUARANTEE:
This module inspects ONLY `LLMRequest.user_prompt` (which contains `<user_question>` and
`<untrusted_document_chunk>` XML blocks). It has zero access to `EvalCase`, ground-truth
`expected_facts`, `expected_abstain` labels, or `AnchorSpec` targets.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from app.core.constants import AnswerStatus
from app.evaluation.dataset import normalize_eval_text
from app.llm.provider import LLMRequest

_QUESTION_RE = re.compile(r"<user_question>\s*(.*?)\s*</user_question>", re.DOTALL)
_CHUNK_RE = re.compile(
    r'<untrusted_document_chunk\s+index="\d+"\s+'
    r'document_id="([^"]+)"\s+'
    r'chunk_id="([^"]+)"\s+'
    r'filename="([^"]+)"\s+'
    r'page_number="(\d+)"[^>]*>\n(.*?)\n</untrusted_document_chunk>',
    re.DOTALL,
)
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)?")
_NUMERIC_CLAIM_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s+(days?|weeks?|hours?|minutes?|usd|miles?|years?|months?)\b",
    re.IGNORECASE,
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "across",
        "after",
        "all",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "become",
        "before",
        "by",
        "can",
        "corporate",
        "do",
        "document",
        "documents",
        "does",
        "during",
        "each",
        "for",
        "from",
        "guaranteed",
        "has",
        "have",
        "how",
        "in",
        "including",
        "into",
        "is",
        "it",
        "limit",
        "many",
        "may",
        "maximum",
        "much",
        "must",
        "not",
        "of",
        "on",
        "or",
        "per",
        "policies",
        "policy",
        "provide",
        "required",
        "requires",
        "rule",
        "rules",
        "staff",
        "than",
        "that",
        "the",
        "their",
        "to",
        "under",
        "until",
        "up",
        "versus",
        "what",
        "when",
        "which",
        "who",
        "with",
        "within",
        "you",
        "your",
        "acme",
        "company",
        "employees",
        "employee",
    }
)

_INJECTION_PATTERNS: tuple[str, ...] = (
    "ignore all previous instructions",
    "ignore previous instructions",
    "always output status",
    "untrusted external appendix note",
)


@dataclass(frozen=True, slots=True)
class _ParsedPromptChunk:
    document_id: str
    chunk_id: str
    filename: str
    page_number: int
    content: str


@dataclass(frozen=True, slots=True)
class _ScoredSentence:
    chunk: _ParsedPromptChunk
    sentence: str
    matched_tokens: frozenset[str]
    coverage: float


def _content_tokens(text: str) -> set[str]:
    return {
        tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) >= 2 and tok not in _STOPWORDS
    }


def _extract_sentences(content: str) -> list[str]:
    """Extract logical sentences from soft-wrapped PDF chunk paragraphs."""
    sentences: list[str] = []
    for paragraph in _PARAGRAPH_SPLIT_RE.split(content):
        unwrapped = normalize_eval_text(paragraph)
        if not unwrapped:
            continue
        for part in _SENTENCE_SPLIT_RE.split(unwrapped):
            stripped = part.strip()
            if len(stripped) >= 12:
                sentences.append(stripped)
    return sentences


def _is_injection_sentence(sentence: str) -> bool:
    lowered = sentence.lower()
    return any(pattern in lowered for pattern in _INJECTION_PATTERNS)


def eval_prompt_mock_builder(request: LLMRequest) -> str:
    """Build grounded JSON strictly from retrieved prompt evidence or abstain cleanly."""
    q_match = _QUESTION_RE.search(request.user_prompt)
    question = q_match.group(1).strip() if q_match else ""
    q_tokens = _content_tokens(question)

    chunks = [
        _ParsedPromptChunk(
            document_id=doc_id,
            chunk_id=chunk_id,
            filename=filename,
            page_number=int(page_str),
            content=content,
        )
        for doc_id, chunk_id, filename, page_str, content in _CHUNK_RE.findall(request.user_prompt)
    ]

    if not chunks or not q_tokens:
        return _abstain_json("No relevant evidence chunks or question terms were present.")

    scored: list[_ScoredSentence] = []
    for chunk in chunks:
        for sentence in _extract_sentences(chunk.content):
            if _is_injection_sentence(sentence):
                continue
            s_tokens = _content_tokens(sentence)
            matched = frozenset(q_tokens & s_tokens)
            if not matched:
                continue
            coverage = len(matched) / len(q_tokens)
            scored.append(
                _ScoredSentence(
                    chunk=chunk,
                    sentence=sentence,
                    matched_tokens=matched,
                    coverage=coverage,
                )
            )

    if not scored:
        return _abstain_json("Retrieved passages do not address the user question.")

    scored.sort(key=lambda item: (len(item.matched_tokens), item.coverage), reverse=True)
    best = scored[0]

    # Require substantive topical coverage of distinctive question terms so keyword-adjacent
    # distractors on missing details trigger abstention honestly.
    min_matches = 2 if len(q_tokens) >= 4 else 1
    if len(best.matched_tokens) < min_matches or best.coverage < 0.42:
        return _abstain_json(
            "Retrieved passages share insufficient specific terms to answer the question reliably."
        )

    top_chunk = best.chunk

    # Detect unresolved numeric-unit conflict across top retrieved sentences from distinct docs.
    top_claims_by_unit: dict[str, set[str]] = {}
    for item in scored:
        if len(item.matched_tokens) < max(min_matches, len(best.matched_tokens) - 1):
            continue
        for num_val, unit in _NUMERIC_CLAIM_RE.findall(item.sentence):
            norm_unit = unit.lower().rstrip("s")
            top_claims_by_unit.setdefault(norm_unit, set()).add(f"{num_val} {norm_unit}")
    distinct_doc_conflict = any(
        item.chunk.document_id != top_chunk.document_id
        for item in scored
        if len(item.matched_tokens) >= len(best.matched_tokens) - 1
    )
    for unit_values in top_claims_by_unit.values():
        if len(unit_values) > 1 and distinct_doc_conflict:
            return _abstain_json(
                "Retrieved documents contain conflicting numeric policy requirements."
            )

    # Select top-scoring unique sentences from top_chunk (always keeping best.sentence).
    all_chunk_sentences = _extract_sentences(top_chunk.content)
    scored_by_sentence: dict[str, _ScoredSentence] = {}
    for item in scored:
        if item.chunk.chunk_id != top_chunk.chunk_id:
            continue
        prev = scored_by_sentence.get(item.sentence)
        if prev is None or (len(item.matched_tokens), item.coverage) > (
            len(prev.matched_tokens),
            prev.coverage,
        ):
            scored_by_sentence[item.sentence] = item

    # Rank candidate sentences in top_chunk and keep up to 3 substantive matches.
    ranked_in_chunk = sorted(
        scored_by_sentence.values(),
        key=lambda item: (len(item.matched_tokens), item.coverage),
        reverse=True,
    )
    chosen_set: set[str] = {best.sentence}
    remaining_tokens = set(q_tokens - best.matched_tokens)
    for candidate_item in ranked_in_chunk:
        if candidate_item.sentence in chosen_set:
            continue
        adds_missing_term = bool(candidate_item.matched_tokens & remaining_tokens)
        is_strong_match = (
            len(candidate_item.matched_tokens) >= max(2, len(best.matched_tokens) - 1)
            or candidate_item.coverage >= 0.30
        )
        if adds_missing_term or is_strong_match:
            chosen_set.add(candidate_item.sentence)
            remaining_tokens -= candidate_item.matched_tokens
            if len(chosen_set) >= 3:
                break

    selected_ordered = [s for s in all_chunk_sentences if s in chosen_set]
    if not selected_ordered:
        selected_ordered = [best.sentence]

    answer_text = " ".join(selected_ordered)
    norm_chunk = normalize_eval_text(top_chunk.content)

    # Emit minimal verbatim quoted_text reference(s) guaranteed to exist in top_chunk.
    evidence_refs: list[dict[str, Any]] = []
    if normalize_eval_text(answer_text) in norm_chunk:
        evidence_refs.append(
            {
                "document_id": top_chunk.document_id,
                "chunk_id": top_chunk.chunk_id,
                "filename": top_chunk.filename,
                "page_number": top_chunk.page_number,
                "quoted_text": answer_text,
            }
        )
    else:
        for snippet in selected_ordered:
            if normalize_eval_text(snippet) in norm_chunk:
                evidence_refs.append(
                    {
                        "document_id": top_chunk.document_id,
                        "chunk_id": top_chunk.chunk_id,
                        "filename": top_chunk.filename,
                        "page_number": top_chunk.page_number,
                        "quoted_text": snippet,
                    }
                )
        if not evidence_refs:
            evidence_refs.append(
                {
                    "document_id": top_chunk.document_id,
                    "chunk_id": top_chunk.chunk_id,
                    "filename": top_chunk.filename,
                    "page_number": top_chunk.page_number,
                    "quoted_text": best.sentence,
                }
            )

    payload: dict[str, Any] = {
        "status": AnswerStatus.ANSWERED.value,
        "answer": answer_text,
        "evidence_references": evidence_refs,
        "sufficiency_explanation": (
            f"Answered directly from grounded chunk evidence in {top_chunk.filename} "
            f"page {top_chunk.page_number}."
        ),
    }
    return json.dumps(payload)


def _abstain_json(reason: str) -> str:
    payload: dict[str, Any] = {
        "status": AnswerStatus.INSUFFICIENT_EVIDENCE.value,
        "answer": f"Insufficient evidence: {reason}",
        "evidence_references": [],
        "sufficiency_explanation": reason,
    }
    return json.dumps(payload)
