"""Independent evidence sufficiency evaluation and abstention decision logic."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from app.core.constants import AnswerStatus
from app.llm.output_parser import StructuredLLMOutput
from app.retrieval.keyword_search import extract_exact_identifiers
from app.retrieval.models import RetrievedChunk
from app.services.citation_service import CitationVerificationReport

ABSTENTION_FALLBACK_ANSWER = (
    "Insufficient evidence: the retrieved documents do not contain enough reliable, "
    "consistent support to answer this question safely."
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "after",
        "also",
        "and",
        "any",
        "are",
        "based",
        "been",
        "before",
        "between",
        "both",
        "but",
        "can",
        "company",
        "could",
        "details",
        "did",
        "document",
        "documents",
        "does",
        "file",
        "files",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "information",
        "into",
        "may",
        "mentioned",
        "might",
        "more",
        "must",
        "not",
        "only",
        "our",
        "out",
        "over",
        "per",
        "policy",
        "please",
        "section",
        "should",
        "stated",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "under",
        "until",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "your",
    }
)

_NUMBER_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
    "hundred": "100",
}

_CONTRADICTION_EXPLANATION_MARKERS: tuple[str, ...] = (
    "contradict",
    "conflicting",
    "conflict between",
    "inconsistent",
    "disagree",
    "mutually exclusive",
)

_GAP_EXPLANATION_MARKERS: tuple[str, ...] = (
    "not mentioned",
    "does not mention",
    "do not mention",
    "does not specify",
    "do not specify",
    "not specified in",
    "no evidence",
    "cannot confirm",
    "cannot be determined",
    "beyond the retrieved",
    "beyond the provided",
    "missing from the documents",
    "insufficient evidence",
)

_POSITIVE_POLARITY_RE = re.compile(
    r"\b(?:is|are)\s+(?:allowed|permitted|eligible|enabled|mandatory|required)\b"
)
_NEGATIVE_POLARITY_RE = re.compile(
    r"\b(?:is|are)\s+(?:not\s+allowed|not\s+permitted|not\s+eligible|not\s+required|"
    r"prohibited|forbidden|ineligible|disabled|optional)\b"
    r"|\bprohibited\b|\bforbidden\b"
)

_NUMERIC_UNIT_RE = re.compile(
    r"(?:\$|usd\s*)?\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(%|percent|days?|weeks?|months?|years?|hours?|usd|dollars?|eur)\b",
    re.IGNORECASE,
)

_STANDALONE_NUMBER_RE = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b")
_PAGE_LOCATOR_RE = re.compile(r"\b(?:pages?|pp?\.)\s*(\d+)\b", re.IGNORECASE)
_WORD_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")


class AbstentionRule(StrEnum):
    """Transparent decision rules explaining why abstention was triggered."""

    NO_RETRIEVED_EVIDENCE = "NO_RETRIEVED_EVIDENCE"
    LLM_INSUFFICIENT_EVIDENCE = "LLM_INSUFFICIENT_EVIDENCE"
    ALL_CITATIONS_FAILED_VERIFICATION = "ALL_CITATIONS_FAILED_VERIFICATION"
    NO_VALID_CITATIONS = "NO_VALID_CITATIONS"
    WEAK_OR_UNRELATED_EVIDENCE = "WEAK_OR_UNRELATED_EVIDENCE"
    UNRESOLVED_CONTRADICTION = "UNRESOLVED_CONTRADICTION"
    ANSWER_BEYOND_EVIDENCE = "ANSWER_BEYOND_EVIDENCE"


@dataclass(frozen=True, slots=True)
class SufficiencyDecision:
    """Explicit outcome returned by EvidenceSufficiencyEvaluator."""

    abstained: bool
    status: AnswerStatus
    reason: str | None
    triggered_rules: tuple[AbstentionRule, ...]


def _meaningful_tokens(text: str) -> set[str]:
    tokens = {
        tok
        for tok in _WORD_TOKEN_RE.findall(text.lower())
        if tok not in _STOPWORDS and not tok.isdigit()
    }
    return tokens


def _normalize_number_str(raw: str) -> str:
    return raw.replace(",", "").rstrip("0").rstrip(".") if "." in raw else raw.replace(",", "")


def _normalize_unit(raw: str) -> str:
    lowered = raw.lower()
    if lowered in {"%", "percent"}:
        return "percent"
    if lowered in {"$", "usd", "dollar", "dollars"}:
        return "usd"
    return lowered.rstrip("s")


def _extract_numeric_unit_claims(text: str) -> dict[str, set[str]]:
    claims: dict[str, set[str]] = {}
    for num_raw, unit_raw in _NUMERIC_UNIT_RE.findall(text):
        norm_unit = _normalize_unit(unit_raw)
        norm_num = _normalize_number_str(num_raw)
        claims.setdefault(norm_unit, set()).add(norm_num)
    return claims


def _extract_groundable_numbers(text: str) -> set[str]:
    numbers: set[str] = {_normalize_number_str(raw) for raw in _STANDALONE_NUMBER_RE.findall(text)}
    lowered_words = re.findall(r"[a-z]+", text.lower())
    for word in lowered_words:
        if word in _NUMBER_WORDS:
            numbers.add(_NUMBER_WORDS[word])
    return numbers


class EvidenceSufficiencyEvaluator:
    """Evaluates retrieval strength, contradiction, and grounding beyond raw citation checks."""

    def __init__(self, *, min_vector_similarity: float = 0.58) -> None:
        self._min_vector_similarity = min_vector_similarity

    def evaluate(
        self,
        *,
        question: str,
        retrieved_chunks: Sequence[RetrievedChunk],
        llm_output: StructuredLLMOutput | None,
        verification_report: CitationVerificationReport,
    ) -> SufficiencyDecision:
        """Determine deterministically whether an answer is supported or must abstain."""
        if not retrieved_chunks:
            return SufficiencyDecision(
                abstained=True,
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                reason="No matching document passages were retrieved to answer the question.",
                triggered_rules=(AbstentionRule.NO_RETRIEVED_EVIDENCE,),
            )

        if llm_output is None or llm_output.status == AnswerStatus.INSUFFICIENT_EVIDENCE:
            reason = (
                llm_output.sufficiency_explanation
                if llm_output is not None
                else "Model did not produce a supported answer."
            )
            return SufficiencyDecision(
                abstained=True,
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                reason=reason,
                triggered_rules=(AbstentionRule.LLM_INSUFFICIENT_EVIDENCE,),
            )

        if verification_report.valid_count == 0:
            if verification_report.total_submitted > 0:
                return SufficiencyDecision(
                    abstained=True,
                    status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                    reason=(
                        "All generated citations failed deterministic provenance verification "
                        "against persisted database evidence."
                    ),
                    triggered_rules=(AbstentionRule.ALL_CITATIONS_FAILED_VERIFICATION,),
                )
            return SufficiencyDecision(
                abstained=True,
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                reason="No verified citations were provided to support the answer.",
                triggered_rules=(AbstentionRule.NO_VALID_CITATIONS,),
            )

        verified_ids = {cit.chunk_id for cit in verification_report.verified_citations}
        verified_chunks = [c for c in retrieved_chunks if c.chunk_id in verified_ids]

        triggered: list[AbstentionRule] = []
        reasons: list[str] = []

        if not self._has_relevant_evidence(
            question=question,
            retrieved_chunks=verified_chunks or retrieved_chunks,
        ):
            triggered.append(AbstentionRule.WEAK_OR_UNRELATED_EVIDENCE)
            reasons.append(
                "Retrieved passages lack sufficient lexical, identifier, or semantic "
                "alignment with the question."
            )

        if self._has_unresolved_contradiction(
            question=question,
            llm_output=llm_output,
            retrieved_chunks=retrieved_chunks,
        ):
            triggered.append(AbstentionRule.UNRESOLVED_CONTRADICTION)
            reasons.append("Retrieved sources contain conflicting or contradictory statements.")

        if self._answers_beyond_evidence(
            question=question,
            llm_output=llm_output,
            verified_chunks=verified_chunks,
        ):
            triggered.append(AbstentionRule.ANSWER_BEYOND_EVIDENCE)
            reasons.append(
                "Generated answer introduces ungrounded specifics or gaps beyond verified evidence."
            )

        if triggered:
            return SufficiencyDecision(
                abstained=True,
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                reason=" ".join(reasons),
                triggered_rules=tuple(triggered),
            )

        return SufficiencyDecision(
            abstained=False,
            status=AnswerStatus.ANSWERED,
            reason=None,
            triggered_rules=(),
        )

    def _has_relevant_evidence(
        self,
        *,
        question: str,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> bool:
        """Multi-signal relevance check requiring content or semantic alignment.

        Positive `lexical_rank` or `lexical_score` alone must never establish
        relevance because `OR`-expanded FTS matches can fire on a single weak
        or generic token in an unrelated document.
        """
        q_tokens = _meaningful_tokens(question)
        q_identifiers = {ident.lower() for ident in extract_exact_identifiers(question)}

        for chunk in retrieved_chunks:
            content_lower = chunk.content.lower()

            # Exact technical identifier present in chunk text (or explicitly matched).
            if q_identifiers and any(ident in content_lower for ident in q_identifiers):
                return True

            # Strong semantic similarity in vector space.
            if chunk.vector_score is not None and chunk.vector_score >= self._min_vector_similarity:
                return True

            # Direct multi-term content overlap (never short-circuited by lexical_rank/score).
            # When semantic similarity is explicitly known to be weak (< min_vector_similarity),
            # reject superficial partial overlap unless a high proportion of query terms match
            # and semantic score is not near-zero.
            if q_tokens:
                chunk_tokens = _meaningful_tokens(chunk.content)
                overlap_count = len(q_tokens & chunk_tokens)
                overlap_ratio = overlap_count / len(q_tokens)
                min_required = 1 if len(q_tokens) == 1 else 2
                if overlap_count >= min_required and overlap_ratio >= 0.5:
                    if chunk.vector_score is None or chunk.vector_score >= 0.45:
                        return True
                    if overlap_ratio >= 0.75:
                        return True

        return False

    @staticmethod
    def _has_unresolved_contradiction(
        *,
        question: str,
        llm_output: StructuredLLMOutput,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> bool:
        """Detect explicit model-reported conflict or conflicting claims across retrieved chunks."""
        explanation_lower = llm_output.sufficiency_explanation.lower()
        if any(marker in explanation_lower for marker in _CONTRADICTION_EXPLANATION_MARKERS):
            return True

        if len(retrieved_chunks) < 2:
            return False

        q_tokens = _meaningful_tokens(question)
        for idx_a in range(len(retrieved_chunks)):
            chunk_a = retrieved_chunks[idx_a]
            tokens_a = _meaningful_tokens(chunk_a.content)
            units_a = _extract_numeric_unit_claims(chunk_a.content)
            pos_a = bool(_POSITIVE_POLARITY_RE.search(chunk_a.content.lower()))
            neg_a = bool(_NEGATIVE_POLARITY_RE.search(chunk_a.content.lower()))

            for idx_b in range(idx_a + 1, len(retrieved_chunks)):
                chunk_b = retrieved_chunks[idx_b]
                if chunk_a.chunk_id == chunk_b.chunk_id:
                    continue

                tokens_b = _meaningful_tokens(chunk_b.content)
                shared_topic = tokens_a & tokens_b
                if q_tokens and not (shared_topic & q_tokens):
                    continue
                if len(shared_topic) < 2:
                    continue

                units_b = _extract_numeric_unit_claims(chunk_b.content)
                for unit, nums_a in units_a.items():
                    nums_b = units_b.get(unit)
                    if nums_b and nums_a.isdisjoint(nums_b):
                        return True

                pos_b = bool(_POSITIVE_POLARITY_RE.search(chunk_b.content.lower()))
                neg_b = bool(_NEGATIVE_POLARITY_RE.search(chunk_b.content.lower()))
                if (pos_a and neg_b and not neg_a) or (pos_b and neg_a and not neg_b):
                    return True

        return False

    @staticmethod
    def _answers_beyond_evidence(
        *,
        question: str,
        llm_output: StructuredLLMOutput,
        verified_chunks: Sequence[RetrievedChunk],
    ) -> bool:
        """Detect unsupported quantitative/identifier assertions or gap admissions."""
        explanation_lower = llm_output.sufficiency_explanation.lower()
        if any(marker in explanation_lower for marker in _GAP_EXPLANATION_MARKERS):
            return True

        combined_evidence = "\n".join(chunk.content for chunk in verified_chunks)
        evidence_lower = combined_evidence.lower()
        question_lower = question.lower()

        answer_identifiers = extract_exact_identifiers(llm_output.answer)
        for ident in answer_identifiers:
            ident_lower = ident.lower()
            if ident_lower not in evidence_lower and ident_lower not in question_lower:
                return True

        cited_pages = {str(chunk.page_number) for chunk in verified_chunks}
        answer_without_page_locators = _PAGE_LOCATOR_RE.sub(
            lambda m: "" if m.group(1) in cited_pages else m.group(0),
            llm_output.answer,
        )

        evidence_numbers = _extract_groundable_numbers(combined_evidence)
        question_numbers = _extract_groundable_numbers(question)
        answer_numbers = _extract_groundable_numbers(answer_without_page_locators)

        allowed_numbers = evidence_numbers | question_numbers
        return bool(answer_numbers - allowed_numbers)
