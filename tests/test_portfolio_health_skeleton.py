"""
Test for the Portfolio Health agent.

Tests that:
  - Empty portfolios don't crash and return a BUILD-oriented response
  - Concentrated portfolios flag concentration risk
  - Responses always include a disclaimer
"""
import pytest
from unittest.mock import MagicMock

from src.agents.portfolio_health import PortfolioHealthAgent
from src.models import ClassifierResult, UserProfile


def _make_classifier_result():
    return ClassifierResult(
        intent="portfolio health check",
        agent="portfolio_health",
        entities={},
        safety_verdict="safe",
        confidence=0.95,
    )


def _make_mock_llm(response: dict):
    """Create a mock LLM that returns a predefined portfolio health response."""
    return MagicMock(return_value=response)


@pytest.mark.asyncio
async def test_portfolio_health_does_not_crash_on_empty_portfolio(load_user):
    """
    user_004 has no positions. Agent must not crash.
    Must return a BUILD-oriented response.
    """
    user_data = load_user("usr_004")
    user = UserProfile(**user_data)
    agent = PortfolioHealthAgent()

    # No LLM needed for empty portfolio — it's handled deterministically
    response = await agent.run(user, _make_classifier_result(), llm=None)

    assert response is not None
    assert "disclaimer" in response
    assert response["disclaimer"]
    assert "not investment advice" in response["disclaimer"].lower()

    # Should have observations (BUILD guidance)
    assert len(response.get("observations", [])) > 0

    # Should mention the user's name or investing
    obs_text = " ".join(o["text"] for o in response["observations"])
    assert any(word in obs_text.lower() for word in ["invest", "portfolio", "start", "welcome"])


@pytest.mark.asyncio
async def test_portfolio_health_flags_concentration(load_user):
    """
    user_003 has ~60% in NVDA. Agent must surface this.
    """
    user_data = load_user("usr_003")
    user = UserProfile(**user_data)
    agent = PortfolioHealthAgent()

    # Use mock LLM that returns a response with concentration flagged
    mock_response = {
        "concentration_risk": {
            "top_position_pct": 60.4,
            "top_3_positions_pct": 78.2,
            "flag": "high",
        },
        "performance": {
            "total_return_pct": 18.4,
            "annualized_return_pct": 12.1,
            "total_value": 85000.0,
            "total_cost": 72000.0,
        },
        "benchmark_comparison": {
            "benchmark": "S&P 500",
            "portfolio_return_pct": 18.4,
            "benchmark_return_pct": 14.2,
            "alpha_pct": 4.2,
        },
        "holdings": [],
        "observations": [
            {"severity": "warning", "text": "60% of portfolio in NVDA — highly concentrated."},
        ],
        "disclaimer": "This is not investment advice.",
    }
    mock_llm = _make_mock_llm(mock_response)

    response = await agent.run(user, _make_classifier_result(), llm=mock_llm)

    assert response["concentration_risk"]["flag"] in {"high", "warning"}


@pytest.mark.asyncio
async def test_portfolio_health_includes_disclaimer(load_user):
    """Every response must include a regulatory disclaimer."""
    user_data = load_user("usr_001")
    user = UserProfile(**user_data)
    agent = PortfolioHealthAgent()

    mock_response = {
        "concentration_risk": {"top_position_pct": 20, "top_3_positions_pct": 50, "flag": "medium"},
        "performance": {"total_return_pct": 10, "annualized_return_pct": 8, "total_value": 50000, "total_cost": 45000},
        "benchmark_comparison": {"benchmark": "QQQ", "portfolio_return_pct": 10, "benchmark_return_pct": 12, "alpha_pct": -2},
        "holdings": [],
        "observations": [],
        "disclaimer": "This is not investment advice. Please consult a qualified advisor.",
    }
    mock_llm = _make_mock_llm(mock_response)

    response = await agent.run(user, _make_classifier_result(), llm=mock_llm)
    assert response["disclaimer"]
    assert "not investment advice" in response["disclaimer"].lower()


@pytest.mark.asyncio
async def test_portfolio_health_empty_portfolio_build_response(load_user):
    """
    user_004 empty portfolio should get BUILD-oriented response
    with actionable guidance, not an error.
    """
    user_data = load_user("usr_004")
    user = UserProfile(**user_data)
    agent = PortfolioHealthAgent()

    response = await agent.run(user, _make_classifier_result(), llm=None)

    # Should have concentration_risk with flag "low" (no positions)
    assert response["concentration_risk"]["flag"] == "low"
    assert response["concentration_risk"]["top_position_pct"] == 0.0

    # Performance should be zero
    assert response["performance"]["total_value"] == 0.0

    # Should have at least 2 helpful observations
    assert len(response["observations"]) >= 2
