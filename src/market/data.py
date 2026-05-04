"""
Market data provider using yfinance.

Fetches live prices, benchmark data, and FX rates.
Does NOT hardcode any market data — all values come from yfinance at runtime.

For tests, this module can be mocked entirely to avoid network calls.
"""
import logging
from datetime import datetime, timedelta
from typing import Optional

logger = logging.getLogger(__name__)

# Benchmark ticker mapping
BENCHMARK_TICKERS: dict[str, str] = {
    "S&P 500": "^GSPC",
    "QQQ": "QQQ",
    "FTSE 100": "^FTSE",
    "NIKKEI 225": "^N225",
    "MSCI World": "URTH",  # iShares MSCI World ETF as proxy
}


class MarketDataProvider:
    """Wraps yfinance to provide market data for the portfolio health agent."""

    def __init__(self):
        self._price_cache: dict[str, float] = {}

    def get_current_price(self, ticker: str) -> Optional[float]:
        """Get the current/last-close price for a ticker."""
        if ticker in self._price_cache:
            return self._price_cache[ticker]

        try:
            import yfinance as yf
            stock = yf.Ticker(ticker)
            hist = stock.history(period="5d")
            if hist.empty:
                logger.warning(f"No price data for {ticker}")
                return None
            price = float(hist["Close"].iloc[-1])
            self._price_cache[ticker] = price
            return price
        except Exception as e:
            logger.error(f"Failed to fetch price for {ticker}: {e}")
            return None

    def get_prices_batch(self, tickers: list[str]) -> dict[str, Optional[float]]:
        """Fetch current prices for multiple tickers efficiently."""
        results: dict[str, Optional[float]] = {}
        uncached = [t for t in tickers if t not in self._price_cache]

        if uncached:
            try:
                import yfinance as yf
                data = yf.download(
                    uncached,
                    period="5d",
                    progress=False,
                    group_by="ticker",
                    threads=True,
                )
                if len(uncached) == 1:
                    # Single ticker: different DataFrame shape
                    if not data.empty:
                        price = float(data["Close"].iloc[-1])
                        self._price_cache[uncached[0]] = price
                else:
                    for ticker in uncached:
                        try:
                            if ticker in data.columns.get_level_values(0):
                                close_data = data[ticker]["Close"].dropna()
                                if not close_data.empty:
                                    price = float(close_data.iloc[-1])
                                    self._price_cache[ticker] = price
                        except Exception as e:
                            logger.warning(f"Failed to parse price for {ticker}: {e}")
            except Exception as e:
                logger.error(f"Batch price fetch failed: {e}")

        for t in tickers:
            results[t] = self._price_cache.get(t)
        return results

    def get_benchmark_return(
        self,
        benchmark_name: str,
        start_date: str,
        end_date: Optional[str] = None,
    ) -> Optional[float]:
        """
        Get the total return of a benchmark over a period.

        Args:
            benchmark_name: Human-readable name (e.g., "S&P 500")
            start_date: ISO date string for period start
            end_date: ISO date string for period end (default: today)

        Returns:
            Total return as a percentage, or None on error.
        """
        ticker = BENCHMARK_TICKERS.get(benchmark_name)
        if not ticker:
            # Try using the benchmark_name as a ticker directly
            ticker = benchmark_name

        try:
            import yfinance as yf
            stock = yf.Ticker(ticker)
            hist = stock.history(start=start_date, end=end_date or datetime.now().strftime("%Y-%m-%d"))
            if hist.empty or len(hist) < 2:
                logger.warning(f"Insufficient benchmark data for {benchmark_name}")
                return None
            start_price = float(hist["Close"].iloc[0])
            end_price = float(hist["Close"].iloc[-1])
            return ((end_price - start_price) / start_price) * 100
        except Exception as e:
            logger.error(f"Failed to fetch benchmark {benchmark_name}: {e}")
            return None

    def get_fx_rate(self, from_currency: str, to_currency: str) -> Optional[float]:
        """Get exchange rate from one currency to another."""
        if from_currency == to_currency:
            return 1.0

        pair = f"{from_currency}{to_currency}=X"
        try:
            import yfinance as yf
            fx = yf.Ticker(pair)
            hist = fx.history(period="5d")
            if hist.empty:
                return None
            return float(hist["Close"].iloc[-1])
        except Exception as e:
            logger.error(f"Failed to fetch FX rate {pair}: {e}")
            return None
