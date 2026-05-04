"""
Pydantic models shared across the entire application.

These models define the data contracts between components. All JSON fixtures
must validate against these schemas.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class RiskProfile(str, Enum):
    conservative = "conservative"
    moderate = "moderate"
    aggressive = "aggressive"


class AgentName(str, Enum):
    """The 10 agents in the taxonomy + portfolio_query from conversation fixtures."""
    portfolio_health = "portfolio_health"
    market_research = "market_research"
    investment_strategy = "investment_strategy"
    financial_planning = "financial_planning"
    financial_calculator = "financial_calculator"
    risk_assessment = "risk_assessment"
    product_recommendation = "product_recommendation"
    predictive_analysis = "predictive_analysis"
    customer_support = "customer_support"
    general_query = "general_query"
    # Alias from conversation fixtures (follow_up_session.json fu_01)
    portfolio_query = "portfolio_query"


class ObservationSeverity(str, Enum):
    info = "info"
    warning = "warning"
    critical = "critical"


class ConcentrationFlag(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    warning = "warning"


# ---------------------------------------------------------------------------
# User / Portfolio models (match fixture JSON shape)
# ---------------------------------------------------------------------------

class KYCStatus(BaseModel):
    status: str  # "verified", "pending", etc.


class Position(BaseModel):
    ticker: str
    exchange: str
    quantity: float
    avg_cost: float
    currency: str
    purchased_at: str  # ISO date string


class UserPreferences(BaseModel):
    preferred_benchmark: Optional[str] = "S&P 500"
    reporting_currency: Optional[str] = None
    income_focus: Optional[bool] = None


class UserProfile(BaseModel):
    user_id: str
    name: str
    age: int
    country: str
    base_currency: str
    kyc: KYCStatus
    risk_profile: str
    positions: list[Position] = Field(default_factory=list)
    preferences: UserPreferences = Field(default_factory=UserPreferences)


# ---------------------------------------------------------------------------
# Safety Guard
# ---------------------------------------------------------------------------

class SafetyVerdict(BaseModel):
    blocked: bool
    category: Optional[str] = None
    message: Optional[str] = None


# ---------------------------------------------------------------------------
# Intent Classifier
# ---------------------------------------------------------------------------

class ClassifierResult(BaseModel):
    """Output of the single LLM classifier call."""
    intent: str = ""                          # Human-readable intent description
    agent: str = "general_query"              # Must match AgentName values
    entities: dict[str, Any] = Field(default_factory=dict)
    safety_verdict: str = "safe"              # Informational only — does not block
    confidence: float = 0.0


# ---------------------------------------------------------------------------
# Session / Conversation
# ---------------------------------------------------------------------------

class ConversationTurn(BaseModel):
    role: str  # "user" | "assistant"
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Agent outputs
# ---------------------------------------------------------------------------

class Observation(BaseModel):
    severity: str  # "info", "warning", "critical"
    text: str


class ConcentrationRisk(BaseModel):
    top_position_pct: float = 0.0
    top_3_positions_pct: float = 0.0
    flag: str = "low"  # low, medium, high, warning


class PerformanceMetrics(BaseModel):
    total_return_pct: float = 0.0
    annualized_return_pct: float = 0.0
    total_value: float = 0.0
    total_cost: float = 0.0


class BenchmarkComparison(BaseModel):
    benchmark: str = "S&P 500"
    portfolio_return_pct: float = 0.0
    benchmark_return_pct: float = 0.0
    alpha_pct: float = 0.0


class HoldingDetail(BaseModel):
    ticker: str
    weight_pct: float = 0.0
    return_pct: float = 0.0
    value: float = 0.0
    cost: float = 0.0


class PortfolioHealthResponse(BaseModel):
    """Structured output from the Portfolio Health agent."""
    concentration_risk: ConcentrationRisk = Field(default_factory=ConcentrationRisk)
    performance: PerformanceMetrics = Field(default_factory=PerformanceMetrics)
    benchmark_comparison: BenchmarkComparison = Field(default_factory=BenchmarkComparison)
    holdings: list[HoldingDetail] = Field(default_factory=list)
    observations: list[Observation] = Field(default_factory=list)
    disclaimer: str = (
        "This is not investment advice. The information provided is for educational "
        "and informational purposes only. Past performance is not indicative of future "
        "results. Please consult a qualified financial advisor before making any "
        "investment decisions."
    )


class StubAgentResponse(BaseModel):
    """Structured response for unimplemented agents."""
    status: str = "not_implemented"
    classified_intent: str = ""
    extracted_entities: dict[str, Any] = Field(default_factory=dict)
    target_agent: str = ""
    message: str = ""


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    user_id: str
    session_id: Optional[str] = None
    query: str


class SSEEvent(BaseModel):
    """Wrapper for SSE events sent to the client."""
    event: str  # safety_block, classification, agent_start, agent_chunk, agent_result, error, done
    data: dict[str, Any] = Field(default_factory=dict)
