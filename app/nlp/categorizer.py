"""Document categorization interface and lexical-profile baseline classifier."""

import re
from typing import Protocol, runtime_checkable

from app.nlp.models import CategoryPrediction


@runtime_checkable
class DocumentCategorizerProtocol(Protocol):
    """Interface implemented by document classification backends."""

    @property
    def method_name(self) -> str:
        """Stable identifier describing the categorization backend."""

    def categorize(self, text: str, *, title: str | None = None) -> CategoryPrediction:
        """Predict the primary category and confidence score for a document."""


_TOKEN_RE = re.compile(r"[a-z]{3,}")

_CATEGORY_PROFILES: dict[str, frozenset[str]] = {
    "legal": frozenset(
        {
            "agreement",
            "clause",
            "contract",
            "indemnification",
            "jurisdiction",
            "liability",
            "obligations",
            "party",
            "parties",
            "termination",
            "warranty",
            "compliance",
            "governing",
            "arbitration",
            "confidentiality",
        }
    ),
    "hr_policy": frozenset(
        {
            "employee",
            "employees",
            "leave",
            "pto",
            "vacation",
            "payroll",
            "benefits",
            "onboarding",
            "handbook",
            "manager",
            "harassment",
            "remote",
            "reimbursement",
            "compensation",
            "eligibility",
        }
    ),
    "financial": frozenset(
        {
            "revenue",
            "expense",
            "expenses",
            "budget",
            "invoice",
            "balance",
            "quarter",
            "fiscal",
            "audit",
            "equity",
            "tax",
            "profit",
            "margin",
            "assets",
            "liabilities",
        }
    ),
    "technical": frozenset(
        {
            "api",
            "endpoint",
            "architecture",
            "database",
            "deployment",
            "docker",
            "authentication",
            "schema",
            "pipeline",
            "server",
            "latency",
            "configuration",
            "migration",
            "algorithm",
            "microservice",
        }
    ),
    "research": frozenset(
        {
            "abstract",
            "methodology",
            "hypothesis",
            "experiment",
            "dataset",
            "evaluation",
            "baseline",
            "citation",
            "benchmark",
            "correlation",
            "significance",
            "literature",
            "conclusion",
            "theorem",
            "empirical",
        }
    ),
    "business_report": frozenset(
        {
            "strategy",
            "roadmap",
            "milestone",
            "stakeholder",
            "executive",
            "market",
            "customer",
            "growth",
            "forecast",
            "objective",
            "kpi",
            "summary",
            "initiative",
            "deliverable",
            "performance",
        }
    ),
}


class ProfileDocumentCategorizer:
    """Offline TF-normalized lexical profile classifier across standard document types."""

    method_name: str = "lexical-profile-v1"

    def categorize(self, text: str, *, title: str | None = None) -> CategoryPrediction:
        """Score text (with title weighted 2x) against domain vocabulary profiles."""
        combined = f"{title or ''} {title or ''} {text}".lower()
        tokens = _TOKEN_RE.findall(combined)
        if not tokens:
            return CategoryPrediction(
                category="general",
                confidence=0.0,
                scores={},
                method=self.method_name,
            )

        counts: dict[str, int] = {}
        for tok in tokens:
            counts[tok] = counts.get(tok, 0) + 1

        total = float(len(tokens))
        raw_scores: dict[str, float] = {}
        for category, vocab in _CATEGORY_PROFILES.items():
            matched_hits = sum(counts.get(term, 0) for term in vocab)
            distinct_matches = sum(1 for term in vocab if term in counts)
            if matched_hits == 0:
                continue
            # Combine frequency density with vocabulary breadth for balanced scoring.
            density = matched_hits / total
            breadth = distinct_matches / len(vocab)
            raw_scores[category] = (density * 0.6) + (breadth * 0.4)

        if not raw_scores:
            return CategoryPrediction(
                category="general",
                confidence=0.0,
                scores={},
                method=self.method_name,
            )

        score_sum = sum(raw_scores.values())
        normalized = {
            cat: round(val / score_sum, 4)
            for cat, val in sorted(raw_scores.items(), key=lambda item: -item[1])
        }
        best_category, best_confidence = next(iter(normalized.items()))
        if best_confidence < 0.25:
            return CategoryPrediction(
                category="general",
                confidence=best_confidence,
                scores=normalized,
                method=self.method_name,
            )
        return CategoryPrediction(
            category=best_category,
            confidence=best_confidence,
            scores=normalized,
            method=self.method_name,
        )
