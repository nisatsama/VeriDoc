"""Optional faithfulness evaluator interface (disabled by default)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class FaithfulnessResult:
    """Result from an optional LLM-based or external faithfulness check."""

    score: float
    rationale: str | None = None


class FaithfulnessEvaluatorProtocol(Protocol):
    """Protocol for optional semantic faithfulness evaluation (never enabled silently)."""

    @property
    def evaluator_name(self) -> str:
        """Stable identifier for the faithfulness evaluator implementation."""
        ...

    async def evaluate(
        self,
        *,
        question: str,
        answer: str,
        evidence_texts: Sequence[str],
    ) -> FaithfulnessResult:
        """Score answer faithfulness strictly in [0.0, 1.0]."""
        ...


class DisabledFaithfulnessEvaluator:
    """Explicit no-op placeholder returning None at runtime when faithfulness is disabled."""

    @property
    def evaluator_name(self) -> str:
        """Return disabled identifier."""
        return "disabled"
