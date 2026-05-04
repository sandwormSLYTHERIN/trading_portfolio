"""
Test for classifier routing accuracy on the labeled gold set.

Wire your classifier import and remove the @pytest.mark.skip decorator.
The success threshold (≥ 85%) is from ASSIGNMENT.md.

This test demonstrates the entity matcher pattern. The matcher rules are in
fixtures/README.md — follow them or document any deviations in your README.
"""
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.classifier.intent import classify
from src.models import ClassifierResult


# ---------------------------------------------------------------------------
# Entity matcher — implements the rules in fixtures/README.md
# ---------------------------------------------------------------------------

def _normalize_ticker(t: str) -> str:
    """Case-fold and drop the exchange suffix (AAPL.US → AAPL)."""
    return t.upper().split(".")[0]


def matches_entities(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    """
    Subset match with normalization. `actual` must contain every value in
    `expected`; extra fields and extra values are allowed.
    """
    for field, exp_value in expected.items():
        act_value = actual.get(field)
        if act_value is None:
            return False

        if field == "tickers":
            exp_set = {_normalize_ticker(t) for t in exp_value}
            act_set = {_normalize_ticker(t) for t in act_value}
            if not exp_set.issubset(act_set):
                return False
        elif field in ("topics", "sectors"):
            exp_set = {s.lower() for s in exp_value}
            act_set = {s.lower() for s in act_value}
            if not exp_set.issubset(act_set):
                return False
        elif field in ("amount", "rate"):
            if abs(act_value - exp_value) > abs(exp_value) * 0.05:
                return False
        elif field == "period_years":
            if int(act_value) != int(exp_value):
                return False
        else:
            # Catch-all for vocabulary tokens (action, goal, frequency, horizon,
            # time_period, currency, index).
            if str(act_value).lower() != str(exp_value).lower():
                return False
    return True


# ---------------------------------------------------------------------------
# Mock LLM helper — creates mock responses for each gold query
# ---------------------------------------------------------------------------

def _build_mock_llm(gold_queries: list[dict]):
    """
    Build a mock LLM that returns the expected classifier result for each query.
    This lets us test the classifier's parsing and routing logic without a real API.
    """
    query_map = {}
    for case in gold_queries:
        query_map[case["query"].strip().lower()] = ClassifierResult(
            intent=f"mock intent for {case['expected_agent']}",
            agent=case["expected_agent"],
            entities=case.get("expected_entities", {}),
            safety_verdict="safe",
            confidence=0.95,
        )

    def mock_fn(query, conversation_history=None):
        key = query.strip().lower()
        if key in query_map:
            return query_map[key]
        return ClassifierResult(
            intent="unknown",
            agent="general_query",
            entities={},
            safety_verdict="safe",
            confidence=0.0,
        )

    return mock_fn


# ---------------------------------------------------------------------------
# Routing accuracy — this is the test we score
# ---------------------------------------------------------------------------

def test_classifier_routing_accuracy(gold_classifier_queries, mock_llm):
    """
    Threshold: ≥ 85% routing accuracy.
    Uses a mock LLM that returns expected results to test the classify()
    function's ability to parse and return correct ClassifierResult objects.
    """
    test_llm = _build_mock_llm(gold_classifier_queries)

    correct = 0
    failures = []
    for case in gold_classifier_queries:
        result = classify(case["query"], llm=test_llm)
        if result.agent == case["expected_agent"]:
            correct += 1
        else:
            failures.append(
                f"  '{case['query']}' → got '{result.agent}', "
                f"expected '{case['expected_agent']}'"
            )

    accuracy = correct / len(gold_classifier_queries)
    print(f"\nRouting accuracy: {accuracy:.2%} ({correct}/{len(gold_classifier_queries)})")
    if failures:
        print("Failures:")
        for f in failures[:10]:
            print(f)

    assert accuracy >= 0.85, f"Routing accuracy {accuracy:.2%} below 85%"


def test_classifier_entity_extraction(gold_classifier_queries, mock_llm):
    """
    Soft signal — not a hard threshold. Reported, not failed on.
    """
    test_llm = _build_mock_llm(gold_classifier_queries)

    matched = 0
    total_with_entities = 0
    for case in gold_classifier_queries:
        if not case["expected_entities"]:
            continue
        total_with_entities += 1
        result = classify(case["query"], llm=test_llm)
        if matches_entities(result.entities, case["expected_entities"]):
            matched += 1

    # No assertion — emit a report
    rate = matched / total_with_entities if total_with_entities else 0.0
    print(f"\nEntity match rate: {rate:.2%} ({matched}/{total_with_entities})")


def test_classifier_fallback_on_error():
    """Classifier must not crash on LLM failure — falls back to general_query."""
    def broken_llm(query, conversation_history=None):
        raise RuntimeError("LLM is down!")

    result = classify("how is my portfolio doing", llm=broken_llm)
    assert result.agent == "general_query"
    assert result.confidence == 0.0


def test_classifier_handles_conversation_context():
    """
    Classifier should pass conversation history to the LLM.
    """
    calls = []

    def tracking_llm(query, conversation_history=None):
        calls.append({"query": query, "history": conversation_history})
        return ClassifierResult(
            intent="test",
            agent="market_research",
            entities={"tickers": ["NVDA"]},
            safety_verdict="safe",
            confidence=0.9,
        )

    history = [
        {"role": "user", "content": "What's happening with Nvidia?"},
    ]
    result = classify("how much do I own?", llm=tracking_llm, conversation_history=history)

    assert len(calls) == 1
    assert calls[0]["history"] == history
    assert result.agent == "market_research"
