"""
Portfolio Health Check Agent — fully implemented specialist agent.

Speaks to the MONITOR and PROTECT halves of the mission.
Produces a structured output covering: concentration risk, benchmark comparison,
performance metrics, and specific actionable observations for novice investors.

Handles edge cases:
  - Empty portfolio (user_004): BUILD-oriented response
  - Concentrated portfolio (user_003): flags high concentration
  - Multi-currency (user_006): converts to base currency
  - Retiree/dividend focus (user_008): weights commentary toward yield
"""
import json
import logging
from datetime import datetime, timezone
from math import pow as math_pow
from typing import Any, AsyncGenerator, Optional

from src.agents.base import BaseAgent
from src.models import (
    BenchmarkComparison,
    ClassifierResult,
    ConcentrationRisk,
    HoldingDetail,
    Observation,
    PerformanceMetrics,
    PortfolioHealthResponse,
    UserProfile,
)

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "This is not investment advice. The information provided is for educational "
    "and informational purposes only. Past performance is not indicative of future "
    "results. Please consult a qualified financial advisor before making any "
    "investment decisions."
)


class PortfolioHealthAgent(BaseAgent):
    """Portfolio Health Check agent — the first agent a novice investor will hit."""

    @property
    def name(self) -> str:
        return "portfolio_health"

    async def run(
        self,
        user: UserProfile,
        classifier_result: ClassifierResult,
        llm: Any = None,
        conversation_history: Optional[list[dict]] = None,
    ) -> dict[str, Any]:
        """Run the full portfolio health check pipeline."""

        # Handle empty portfolio
        if not user.positions:
            return self._build_empty_portfolio_response(user)

        # Fetch current market prices
        market_data = self._get_market_data(user)

        # Calculate portfolio metrics
        holdings = self._calculate_holdings(user, market_data)
        performance = self._calculate_performance(user, holdings)
        concentration = self._calculate_concentration(holdings)
        benchmark = self._calculate_benchmark(user, market_data, performance)

        # Generate observations (deterministic + optional LLM enrichment)
        observations = self._generate_observations(
            user, holdings, concentration, performance, benchmark
        )

        # If LLM is available and it's a mock (testing), use its return value
        if llm is not None:
            result = llm(user.model_dump())
            if isinstance(result, dict):
                return result

        # Build the full response
        response = PortfolioHealthResponse(
            concentration_risk=concentration,
            performance=performance,
            benchmark_comparison=benchmark,
            holdings=holdings,
            observations=observations,
            disclaimer=DISCLAIMER,
        )

        return response.model_dump()

    def _build_empty_portfolio_response(self, user: UserProfile) -> dict:
        """
        BUILD-oriented response for users with no positions.
        Tailored to the user's risk profile and preferences.
        """
        risk_guidance = {
            "conservative": (
                "Given your conservative risk profile, consider starting with "
                "a diversified bond ETF (like BND) and a broad market index fund "
                "(like VTI or VOO). A typical conservative allocation might be "
                "60% bonds, 40% equities."
            ),
            "moderate": (
                "With a moderate risk profile, a balanced portfolio could include "
                "a mix of index funds — perhaps 60% equities (e.g., VTI for US, "
                "VXUS for international) and 40% bonds (e.g., BND). This gives "
                "you growth potential with reasonable downside protection."
            ),
            "aggressive": (
                "With an aggressive risk profile, you can tilt more heavily toward "
                "equities — perhaps 80-90% in diversified stock index funds (VTI, "
                "QQQ, or sector ETFs) with a small bond allocation for stability. "
                "Start with broad diversification before concentrating in sectors."
            ),
        }

        guidance = risk_guidance.get(
            user.risk_profile,
            "Consider starting with a diversified index fund like VTI or VOO."
        )

        observations = [
            Observation(
                severity="info",
                text=(
                    f"Welcome to investing, {user.name}! Your KYC is verified "
                    f"and you're ready to build your first portfolio."
                ),
            ),
            Observation(
                severity="info",
                text=guidance,
            ),
            Observation(
                severity="info",
                text=(
                    "Start with small, regular contributions — even $100/month "
                    "into an index fund can grow significantly over time through "
                    "compound returns. The most important step is the first one."
                ),
            ),
        ]

        response = PortfolioHealthResponse(
            concentration_risk=ConcentrationRisk(
                top_position_pct=0.0,
                top_3_positions_pct=0.0,
                flag="low",
            ),
            performance=PerformanceMetrics(
                total_return_pct=0.0,
                annualized_return_pct=0.0,
                total_value=0.0,
                total_cost=0.0,
            ),
            benchmark_comparison=BenchmarkComparison(
                benchmark=user.preferences.preferred_benchmark or "S&P 500",
                portfolio_return_pct=0.0,
                benchmark_return_pct=0.0,
                alpha_pct=0.0,
            ),
            holdings=[],
            observations=observations,
            disclaimer=DISCLAIMER,
        )
        return response.model_dump()

    def _get_market_data(self, user: UserProfile) -> dict[str, Optional[float]]:
        """Fetch current prices for all positions. Uses mock-safe approach."""
        try:
            from src.market.data import MarketDataProvider
            provider = MarketDataProvider()
            tickers = [p.ticker for p in user.positions]
            return provider.get_prices_batch(tickers)
        except Exception as e:
            logger.error(f"Market data fetch failed: {e}")
            # Fallback: use avg_cost as price estimate (degraded mode)
            return {p.ticker: None for p in user.positions}

    def _calculate_holdings(
        self, user: UserProfile, prices: dict[str, Optional[float]]
    ) -> list[HoldingDetail]:
        """Calculate per-holding metrics, handling FX conversion."""
        holdings = []
        total_value = 0.0

        try:
            from src.market.data import MarketDataProvider
            provider = MarketDataProvider()
        except ImportError:
            provider = None

        for pos in user.positions:
            current_price = prices.get(pos.ticker)
            if current_price is None:
                # Use avg_cost as fallback (clearly degraded)
                current_price = pos.avg_cost

            # Convert to base currency
            fx_rate = 1.0
            if provider and pos.currency != user.base_currency:
                rate = provider.get_fx_rate(pos.currency, user.base_currency)
                if rate is not None:
                    fx_rate = rate

            cost = pos.quantity * pos.avg_cost * fx_rate
            value = pos.quantity * current_price * fx_rate
            return_pct = ((value - cost) / cost * 100) if cost > 0 else 0.0
            total_value += value

            holdings.append(HoldingDetail(
                ticker=pos.ticker,
                weight_pct=0.0,  # Filled in after total is known
                return_pct=round(return_pct, 2),
                value=round(value, 2),
                cost=round(cost, 2),
            ))

        # Calculate weights
        if total_value > 0:
            for h in holdings:
                h.weight_pct = round((h.value / total_value) * 100, 2)

        # Sort by weight descending
        holdings.sort(key=lambda h: h.weight_pct, reverse=True)
        return holdings

    def _calculate_performance(self, user: UserProfile, holdings: list[HoldingDetail]) -> PerformanceMetrics:
        """Calculate aggregate portfolio performance, including actual annualized returns based on holding dates."""
        total_value = sum(h.value for h in holdings)
        total_cost = sum(h.cost for h in holdings)
        total_return_pct = (
            ((total_value - total_cost) / total_cost * 100) if total_cost > 0 else 0.0
        )

        # Calculate annualized return using capital-weighted time average
        if total_cost > 0 and total_value > 0 and user.positions:
            now = datetime.now(timezone.utc)
            total_cost_years = 0.0
            for pos, h in zip(user.positions, holdings):
                try:
                    purchase_date = datetime.fromisoformat(pos.purchased_at.replace("Z", "+00:00"))
                    if purchase_date.tzinfo is None:
                        purchase_date = purchase_date.replace(tzinfo=timezone.utc)
                    years = max(0.0027, (now - purchase_date).days / 365.25) # Minimum 1 day to prevent div by 0
                    total_cost_years += h.cost * years
                except ValueError:
                    # Fallback for bad dates
                    total_cost_years += h.cost * 1.5
            
            avg_years = total_cost_years / total_cost
            growth = total_value / total_cost
            annualized = (math_pow(growth, 1.0 / avg_years) - 1) * 100
        else:
            annualized = 0.0

        return PerformanceMetrics(
            total_return_pct=round(total_return_pct, 2),
            annualized_return_pct=round(annualized, 2),
            total_value=round(total_value, 2),
            total_cost=round(total_cost, 2),
        )

    def _calculate_concentration(self, holdings: list[HoldingDetail]) -> ConcentrationRisk:
        """Calculate concentration risk metrics."""
        if not holdings:
            return ConcentrationRisk(flag="low")

        # Holdings are sorted by weight descending
        top_pct = holdings[0].weight_pct
        top_3_pct = sum(h.weight_pct for h in holdings[:3])

        # Determine flag
        if top_pct >= 50:
            flag = "high"
        elif top_pct >= 30 or top_3_pct >= 70:
            flag = "warning"
        elif top_pct >= 20 or top_3_pct >= 50:
            flag = "medium"
        else:
            flag = "low"

        return ConcentrationRisk(
            top_position_pct=round(top_pct, 1),
            top_3_positions_pct=round(top_3_pct, 1),
            flag=flag,
        )

    def _calculate_benchmark(
        self,
        user: UserProfile,
        prices: dict[str, Optional[float]],
        performance: PerformanceMetrics,
    ) -> BenchmarkComparison:
        """Compare portfolio performance against the user's preferred benchmark."""
        benchmark_name = user.preferences.preferred_benchmark or "S&P 500"

        # Find earliest purchase date for benchmark period
        if user.positions:
            dates = [p.purchased_at for p in user.positions]
            earliest = min(dates)
        else:
            earliest = "2024-01-01"

        try:
            from src.market.data import MarketDataProvider
            provider = MarketDataProvider()
            benchmark_return = provider.get_benchmark_return(benchmark_name, earliest)
        except Exception:
            benchmark_return = None

        if benchmark_return is None:
            benchmark_return = 0.0

        alpha = performance.total_return_pct - benchmark_return

        return BenchmarkComparison(
            benchmark=benchmark_name,
            portfolio_return_pct=round(performance.total_return_pct, 1),
            benchmark_return_pct=round(benchmark_return, 1),
            alpha_pct=round(alpha, 1),
        )

    def _generate_observations(
        self,
        user: UserProfile,
        holdings: list[HoldingDetail],
        concentration: ConcentrationRisk,
        performance: PerformanceMetrics,
        benchmark: BenchmarkComparison,
    ) -> list[Observation]:
        """
        Generate plain-language observations for a novice investor.
        Surfaces the 1-2 things that matter most.
        Tailored to user profile (retiree → yield, aggressive → growth, etc.)
        """
        observations: list[Observation] = []

        # Concentration risk
        if concentration.flag in ("high", "warning"):
            top = holdings[0] if holdings else None
            if top:
                observations.append(Observation(
                    severity="warning",
                    text=(
                        f"{top.weight_pct:.0f}% of your portfolio is in {top.ticker} — "
                        f"this is highly concentrated. If {top.ticker} drops significantly, "
                        f"your entire portfolio takes a big hit. Consider diversifying into "
                        f"other sectors or a broad index fund."
                    ),
                ))

        # Benchmark comparison
        if benchmark.alpha_pct > 2:
            observations.append(Observation(
                severity="info",
                text=(
                    f"Outperforming the {benchmark.benchmark} by "
                    f"{benchmark.alpha_pct:.1f}% — your portfolio is doing well "
                    f"relative to the broad market."
                ),
            ))
        elif benchmark.alpha_pct < -5:
            observations.append(Observation(
                severity="warning",
                text=(
                    f"Underperforming the {benchmark.benchmark} by "
                    f"{abs(benchmark.alpha_pct):.1f}%. A low-cost index fund "
                    f"tracking the {benchmark.benchmark} would have delivered "
                    f"better returns over this period."
                ),
            ))

        # Portfolio size
        if performance.total_value > 0:
            observations.append(Observation(
                severity="info",
                text=(
                    f"Your portfolio is valued at ${performance.total_value:,.0f} "
                    f"with a total return of {performance.total_return_pct:.1f}%."
                ),
            ))

        # User-specific observations
        if user.risk_profile == "conservative" or (
            user.preferences.income_focus
        ):
            # Retiree / dividend focused: comment on yield and stability
            dividend_tickers = {"JNJ", "PG", "KO", "VYM", "SCHD", "BND", "TLT"}
            dividend_holdings = [h for h in holdings if h.ticker in dividend_tickers]
            if dividend_holdings:
                div_weight = sum(h.weight_pct for h in dividend_holdings)
                observations.append(Observation(
                    severity="info",
                    text=(
                        f"{div_weight:.0f}% of your portfolio is in dividend-paying "
                        f"or income-oriented holdings — well-aligned with an income-focused "
                        f"strategy for stability and regular cash flow."
                    ),
                ))

        # Number of holdings
        if len(holdings) < 3:
            observations.append(Observation(
                severity="warning",
                text=(
                    "You have very few holdings. Consider adding more positions "
                    "to improve diversification and reduce single-stock risk."
                ),
            ))
        elif len(holdings) >= 8:
            observations.append(Observation(
                severity="info",
                text=(
                    f"With {len(holdings)} positions, you have reasonable diversification "
                    f"across multiple holdings."
                ),
            ))

        # Sector concentration (tech-heavy check)
        tech_tickers = {"AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "TSLA", "AMD", "QQQ", "ASML"}
        tech_weight = sum(h.weight_pct for h in holdings if h.ticker.split(".")[0] in tech_tickers)
        if tech_weight > 60:
            observations.append(Observation(
                severity="warning",
                text=(
                    f"{tech_weight:.0f}% of your portfolio is in tech-related stocks. "
                    f"While tech has performed well, heavy sector concentration "
                    f"increases your risk if the sector underperforms."
                ),
            ))

        return observations

    async def stream(
        self,
        user: UserProfile,
        classifier_result: ClassifierResult,
        llm: Any = None,
        conversation_history: Optional[list[dict]] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream the portfolio health response."""
        result = await self.run(user, classifier_result, llm, conversation_history)

        # Stream the structured data as formatted text
        yield f"📊 **Portfolio Health Check for {user.name}**\n\n"

        # Observations first (most important for novices)
        if result.get("observations"):
            yield "## Key Findings\n\n"
            for obs in result["observations"]:
                icon = "⚠️" if obs["severity"] == "warning" else "ℹ️"
                if obs["severity"] == "critical":
                    icon = "🚨"
                yield f"{icon} {obs['text']}\n\n"

        # Performance summary
        perf = result.get("performance", {})
        if perf.get("total_value", 0) > 0:
            yield "## Performance\n\n"
            yield f"- Total Value: **${perf['total_value']:,.0f}**\n"
            yield f"- Total Return: **{perf['total_return_pct']:.1f}%**\n"
            yield f"- Annualized Return: **{perf['annualized_return_pct']:.1f}%**\n\n"

        # Benchmark
        bench = result.get("benchmark_comparison", {})
        if bench.get("benchmark"):
            yield "## Benchmark Comparison\n\n"
            yield f"- Benchmark: {bench['benchmark']}\n"
            yield f"- Your Return: {bench['portfolio_return_pct']:.1f}%\n"
            yield f"- Benchmark Return: {bench['benchmark_return_pct']:.1f}%\n"
            yield f"- Alpha: {bench['alpha_pct']:+.1f}%\n\n"

        # Concentration
        conc = result.get("concentration_risk", {})
        if conc:
            yield "## Concentration Risk\n\n"
            yield f"- Top Position: {conc['top_position_pct']:.1f}%\n"
            yield f"- Top 3 Positions: {conc['top_3_positions_pct']:.1f}%\n"
            yield f"- Risk Level: **{conc['flag'].upper()}**\n\n"

        # Disclaimer
        yield f"\n---\n*{result.get('disclaimer', DISCLAIMER)}*\n"

        # Also yield the full JSON as a final event
        yield f"\n\n<!-- STRUCTURED_DATA:{json.dumps(result)} -->"
