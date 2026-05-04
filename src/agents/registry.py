"""
Agent registry — maps agent names to agent instances.

The router uses this to dispatch classifier output to the right agent.
Portfolio Health is the only fully-implemented agent; all others are stubs.
"""
from src.agents.base import BaseAgent
from src.agents.portfolio_health import PortfolioHealthAgent
from src.agents.stub import StubAgent


def get_agent_registry() -> dict[str, BaseAgent]:
    """
    Build and return the agent registry.

    Keys are the exact agent taxonomy strings from intent_classification.json.
    """
    portfolio_health = PortfolioHealthAgent()

    return {
        # Fully implemented
        "portfolio_health": portfolio_health,

        # Stubs — router dispatches correctly, agent returns "not implemented"
        "market_research": StubAgent("market_research"),
        "investment_strategy": StubAgent("investment_strategy"),
        "financial_planning": StubAgent("financial_planning"),
        "financial_calculator": StubAgent("financial_calculator"),
        "risk_assessment": StubAgent("risk_assessment"),
        "product_recommendation": StubAgent("product_recommendation"),
        "predictive_analysis": StubAgent("predictive_analysis"),
        "customer_support": StubAgent("customer_support"),
        "general_query": StubAgent("general_query"),

        # Alias from conversation fixtures (follow_up_session.json)
        "portfolio_query": StubAgent("portfolio_query"),
    }
