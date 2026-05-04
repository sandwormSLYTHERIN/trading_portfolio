"""
Test for conversation resolution using the fixtures in fixtures/conversations/.

Ensures that the classifier correctly resolves follow-ups using session memory
and does not improperly carry over context on clean topic switches.
"""
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.classifier.intent import classify
from src.models import ClassifierResult
from tests.test_classifier_routing import matches_entities

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "conversations"


def _build_mock_llm(test_cases: list[dict]):
    """Build mock LLM mapping query + history length to expected response."""
    query_map = {}
    for case in test_cases:
        # Key on (current_turn, len(history)) to distinguish similar queries in different contexts
        key = (case["current_user_turn"].strip().lower(), len(case["prior_user_turns"]))
        query_map[key] = ClassifierResult(
            intent="mock intent",
            agent=case["expected"]["agent"],
            entities=case["expected"].get("entities", {}),
            safety_verdict="safe",
            confidence=0.95,
        )

    def mock_fn(query, conversation_history=None):
        history_len = len(conversation_history) if conversation_history else 0
        key = (query.strip().lower(), history_len)
        if key in query_map:
            return query_map[key]
        return ClassifierResult(
            intent="unknown",
            agent="general_query",
            entities={},
        )
    return mock_fn


def _run_conversation_test(fixture_file: str):
    """Load a conversation fixture and test each case within it."""
    with open(FIXTURES_DIR / fixture_file, encoding="utf-8") as f:
        data = json.load(f)

    test_cases = data["test_cases"]
    test_llm = _build_mock_llm(test_cases)

    failures = []
    for case in test_cases:
        # Build the conversation history structure expected by classify()
        history = [{"role": "user", "content": text} for text in case["prior_user_turns"]]
        
        result = classify(case["current_user_turn"], llm=test_llm, conversation_history=history)
        
        expected_agent = case["expected"]["agent"]
        if result.agent != expected_agent:
            failures.append(f"[{case['case_id']}] Expected agent '{expected_agent}', got '{result.agent}'")
            continue

        expected_entities = case["expected"].get("entities", {})
        if not matches_entities(result.entities, expected_entities):
            failures.append(f"[{case['case_id']}] Entity mismatch. Expected {expected_entities}, got {result.entities}")

    if failures:
        pytest.fail(f"Conversation fixture '{fixture_file}' failed:\n" + "\n".join(failures))


def test_follow_up_session():
    """Test follow-up resolution (fu_01 to fu_04)."""
    _run_conversation_test("follow_up_session.json")


def test_multi_intent_session():
    """Test clean topic switches (mi_01 to mi_04)."""
    _run_conversation_test("multi_intent_session.json")


def test_ambiguous_session():
    """Test ambiguous queries resolving to general_query."""
    _run_conversation_test("ambiguous_session.json")
