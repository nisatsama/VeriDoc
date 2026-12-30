"""Unit tests for lexical baseline and mocked LLM-judge faithfulness evaluators."""

import json

import pytest
from app.evaluation.evaluator import (
    DisabledFaithfulnessEvaluator,
    LexicalOverlapFaithfulnessEvaluator,
    LLMFaithfulnessEvaluator,
)
from app.llm.providers.mock import MockLLMProvider


@pytest.mark.unit
async def test_lexical_faithfulness_scores_grounded_vs_unsupported_answers() -> None:
    evaluator = LexicalOverlapFaithfulnessEvaluator()
    assert evaluator.evaluator_name == "lexical-grounding-v1"

    grounded = await evaluator.evaluate(
        question="How many PTO days?",
        answer="Full-time employees receive 24 days of paid annual vacation.",
        evidence_texts=["Full-time employees accrue 24 days of paid annual vacation each year."],
    )
    ungrounded = await evaluator.evaluate(
        question="How many PTO days?",
        answer="Executives receive 90 sabbatical weeks and 50000 USD bonus.",
        evidence_texts=["Full-time employees accrue 24 days of paid annual vacation each year."],
    )
    assert grounded.score > 0.75
    assert ungrounded.score < grounded.score
    assert ungrounded.score < 0.3

    empty = await evaluator.evaluate(question="q", answer="", evidence_texts=["ev"])
    assert empty.score == 0.0
    assert DisabledFaithfulnessEvaluator().evaluator_name == "disabled"


@pytest.mark.unit
async def test_llm_faithfulness_evaluator_parses_valid_and_rejects_invalid_json() -> None:
    ok_provider = MockLLMProvider(
        responses=[json.dumps({"score": 0.875, "rationale": "All facts supported."})]
    )
    judge = LLMFaithfulnessEvaluator(llm_provider=ok_provider)
    assert judge.evaluator_name.startswith("llm-judge:mock/")

    res = await judge.evaluate(
        question="When do backups run?",
        answer="Backups run at 02:00 UTC.",
        evidence_texts=["Automated backups execute nightly at 02:00 UTC."],
    )
    assert res.score == pytest.approx(0.875)
    assert res.rationale == "All facts supported."

    bad_range = LLMFaithfulnessEvaluator(
        llm_provider=MockLLMProvider(responses=[json.dumps({"score": 1.5})])
    )
    with pytest.raises(ValueError, match="out of bounds"):
        await bad_range.evaluate(question="q", answer="a", evidence_texts=["e"])

    bad_json = LLMFaithfulnessEvaluator(llm_provider=MockLLMProvider(responses=["not-json"]))
    with pytest.raises(ValueError, match="malformed JSON"):
        await bad_json.evaluate(question="q", answer="a", evidence_texts=["e"])
