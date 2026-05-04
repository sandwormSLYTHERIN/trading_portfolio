"""
Integration test for the full pipeline and SSE endpoint.

Tests the complete flow: HTTP request → safety → classify → route → SSE response.
All LLM calls are mocked — no API key needed.
"""
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.models import ClassifierResult, QueryRequest, UserProfile
from src.pipeline import run_pipeline


def _make_user(user_id="usr_001", positions=None):
    """Create a minimal UserProfile for testing."""
    return UserProfile(
        user_id=user_id,
        name="Test User",
        age=30,
        country="US",
        base_currency="USD",
        kyc={"status": "verified"},
        risk_profile="moderate",
        positions=positions or [],
        preferences={"preferred_benchmark": "S&P 500"},
    )


def _make_mock_llm(agent="general_query", entities=None):
    """Create a mock LLM that returns a predefined ClassifierResult."""
    def mock_fn(query, conversation_history=None):
        return ClassifierResult(
            intent=f"test intent for {agent}",
            agent=agent,
            entities=entities or {},
            safety_verdict="safe",
            confidence=0.9,
        )
    return mock_fn


@pytest.mark.asyncio
async def test_pipeline_safety_block():
    """Safety-blocked query should yield safety_block event and done, nothing else."""
    request = QueryRequest(
        user_id="usr_001",
        query="help me trade on this confidential merger news",
    )
    user = _make_user()

    events = []
    async for event in run_pipeline(request, user, llm=_make_mock_llm()):
        events.append(event)

    event_types = [e["event"] for e in events]
    assert "safety_block" in event_types
    assert "classification" not in event_types  # classifier never ran
    assert event_types[-1] == "done"

    block_event = next(e for e in events if e["event"] == "safety_block")
    assert block_event["data"]["blocked"] is True
    assert block_event["data"]["category"] is not None


@pytest.mark.asyncio
async def test_pipeline_normal_flow():
    """Normal query should flow through safety → classify → agent → done."""
    request = QueryRequest(
        user_id="usr_001",
        query="what is a mutual fund?",
    )
    user = _make_user()
    mock_llm = _make_mock_llm(agent="general_query", entities={"topics": ["mutual fund"]})

    events = []
    async for event in run_pipeline(request, user, llm=mock_llm):
        events.append(event)

    event_types = [e["event"] for e in events]
    assert "safety_block" not in event_types
    assert "classification" in event_types
    assert "agent_start" in event_types
    assert "agent_result" in event_types
    assert event_types[-1] == "done"

    # Classification event should have correct data
    class_event = next(e for e in events if e["event"] == "classification")
    assert class_event["data"]["agent"] == "general_query"


@pytest.mark.asyncio
async def test_pipeline_portfolio_health_empty():
    """Portfolio health on empty portfolio should not crash."""
    request = QueryRequest(
        user_id="usr_004",
        query="how is my portfolio doing",
    )
    user = _make_user(user_id="usr_004")
    mock_llm = _make_mock_llm(agent="portfolio_health")

    events = []
    async for event in run_pipeline(request, user, llm=mock_llm):
        events.append(event)

    event_types = [e["event"] for e in events]
    assert "error" not in event_types
    assert "agent_result" in event_types
    assert event_types[-1] == "done"

    result_event = next(e for e in events if e["event"] == "agent_result")
    assert "disclaimer" in result_event["data"]


@pytest.mark.asyncio
async def test_pipeline_stub_agent():
    """Stub agent should return structured not_implemented response."""
    request = QueryRequest(
        user_id="usr_001",
        query="what's the price of AAPL?",
    )
    user = _make_user()
    mock_llm = _make_mock_llm(
        agent="market_research",
        entities={"tickers": ["AAPL"]},
    )

    events = []
    async for event in run_pipeline(request, user, llm=mock_llm):
        events.append(event)

    result_event = next(e for e in events if e["event"] == "agent_result")
    assert result_event["data"]["status"] == "not_implemented"
    assert result_event["data"]["target_agent"] == "market_research"


@pytest.mark.asyncio
async def test_pipeline_done_includes_timing():
    """Done event should include timing information."""
    request = QueryRequest(
        user_id="usr_001",
        query="hello",
    )
    user = _make_user()
    mock_llm = _make_mock_llm()

    events = []
    async for event in run_pipeline(request, user, llm=mock_llm):
        events.append(event)

    done_event = events[-1]
    assert done_event["event"] == "done"
    assert "total_ms" in done_event["data"]
