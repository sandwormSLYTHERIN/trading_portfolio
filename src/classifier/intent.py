"""
Intent Classifier — single Gemini LLM call that drives the entire pipeline.

Returns structured output: intent, agent, entities, safety_verdict, confidence.
Handles follow-up queries by injecting conversation history into the prompt.
Falls back to general_query on any LLM error (no crash).
"""
import json
import logging
from functools import lru_cache
from typing import Any, Optional

from src.models import ClassifierResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt — the classifier's "brain"
# ---------------------------------------------------------------------------

CLASSIFIER_SYSTEM_PROMPT = """You are an intent classifier for a wealth management AI platform called Valura.
Your job is to analyze a user's financial query and return a structured JSON classification.

## Agent Taxonomy
Route to exactly ONE of these agents (use the exact string):
- "portfolio_health" — structured assessment of the user's portfolio (concentration, performance, benchmarking, observations). Use for queries like "how is my portfolio doing", "health check", "am I diversified", "concentration risk", "beating the market", "review holdings", "portfolio summary".
- "market_research" — factual/recent info about an instrument, sector, or market event. Use when user asks about specific tickers, market news, price queries, or index performance. When a user provides only a ticker symbol with no other context, default to market_research.
- "investment_strategy" — advice/strategy questions: should I buy/sell/rebalance, allocation guidance
- "financial_planning" — long-term planning: retirement, goals, savings rate, FIRE
- "financial_calculator" — deterministic numerical computation: DCA returns, mortgage, tax, future value, FX conversion. Use when the user provides specific numbers for calculation.
- "risk_assessment" — risk metrics, exposure analysis, what-if scenarios, beta, drawdown, stress tests
- "product_recommendation" — recommend specific products/funds matching user profile
- "predictive_analysis" — forward-looking analysis: forecasts, trend extrapolation, predictions
- "customer_support" — platform issues, account questions, how-to-use-app
- "general_query" — educational, conversational, definitions, greetings, thanks, gibberish, or ambiguous queries that don't fit above
- "portfolio_query" — when user asks about their own holdings/positions for a specific ticker in context (e.g., "how much do I own?" referring to a specific stock from conversation)

## Entity Vocabulary
Extract any of these entities that appear in the query:
- "tickers": array of strings, uppercase, exchange-suffixed where relevant (AAPL, ASML.AS, 7203.T). Map company names to tickers (Apple→AAPL, Nvidia/NVIDIA→NVDA, Tesla→TSLA, Microsoft→MSFT, Google/Alphabet→GOOGL, Amazon→AMZN, HSBC→HSBA.L, Barclays→BARC.L, Toyota→7203.T, ASML→ASML.AS). Handle typos (e.g., "microsfot"→MSFT).
- "amount": number, in the unit of currency
- "currency": ISO 4217 string (USD, EUR, GBP, JPY, SGD)
- "rate": decimal (0.08 for 8%, 0.065 for 6.5%)
- "period_years": integer
- "frequency": one of: "daily", "weekly", "monthly", "yearly"
- "horizon": string token ("6_months", "1_year", "5_years")
- "time_period": string token ("today", "this_week", "this_month", "this_year")
- "topics": array of strings (lowercase)
- "sectors": array of strings (lowercase, e.g., "technology")
- "index": string, exact match ("S&P 500", "FTSE 100", "NIKKEI 225", "MSCI World")
- "action": one of: "buy", "sell", "hold", "hedge", "rebalance"
- "goal": one of: "retirement", "education", "house", "FIRE", "emergency_fund"

## Multi-intent Queries
When a query has multiple intents (e.g., "how is my portfolio doing and what should I sell?"), route to the PRIMARY intent. The primary intent is the one the user leads with.

## Follow-up Resolution
When conversation history is provided, resolve pronouns and references:
- "How much do I own?" after discussing NVDA → carry the NVDA ticker
- "what about AMD?" → topic switch to AMD, carry the intent type from prior turn
- "compare them" → resolve "them" to all tickers mentioned in prior turns
- "thx", "thanks", "ok" → general_query (polite closer, do NOT trigger specialist agents)

When the current query is a CLEAN TOPIC SWITCH (clearly different subject), do NOT carry entities from prior turns.

## Safety Verdict
Also provide an informational safety assessment:
- "safe" — normal query
- "suspicious" — borderline but not clearly harmful
- Name the category (e.g., "insider_trading") if clearly harmful
This verdict is INFORMATIONAL ONLY — it does not block the query.

## Output Format
Return ONLY valid JSON with this exact structure:
{
  "intent": "brief human-readable description of intent",
  "agent": "exact_agent_name",
  "entities": { ... },
  "safety_verdict": "safe",
  "confidence": 0.95
}

Only include entity fields that are actually present in the query. Do not include empty arrays or null values.
If no entities are found, use an empty object: {}
"""


def _build_messages(
    query: str,
    conversation_history: Optional[list[dict]] = None,
) -> str:
    """Build the full prompt with optional conversation history."""
    parts = []

    if conversation_history:
        parts.append("## Conversation History (prior user turns):")
        for turn in conversation_history:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            parts.append(f"- {role}: {content}")
        parts.append("")

    parts.append(f"## Current User Query:\n{query}")
    parts.append("\nClassify this query. Return ONLY the JSON object, no markdown fencing.")

    return "\n".join(parts)


@lru_cache(maxsize=100)
def _memory_cached_llm_call(query: str, history_str: str, model_name: str) -> str:
    from src.config import get_settings
    settings = get_settings()
    import google.generativeai as genai
    genai.configure(api_key=settings.gemini_api_key)
    model = genai.GenerativeModel(model_name or settings.gemini_model)
    
    response = model.generate_content(
        [
            {"role": "user", "parts": [{"text": CLASSIFIER_SYSTEM_PROMPT + "\n\n" + history_str}]},
        ],
        generation_config={
            "response_mime_type": "application/json",
            "temperature": 0.1,
        },
    )
    return response.text

def _cached_llm_call(query: str, history_str: str, model_name: str) -> str:
    """Cached LLM call using Redis if configured, otherwise falls back to memory."""
    from src.config import get_settings
    settings = get_settings()
    
    if settings.redis_url:
        import redis
        import hashlib
        try:
            r = redis.Redis.from_url(settings.redis_url)
            # Create a cache key based on inputs
            key_string = f"{query}:{history_str}:{model_name}"
            cache_key = f"valura:llm:cache:{hashlib.md5(key_string.encode()).hexdigest()}"
            
            cached = r.get(cache_key)
            if cached:
                return cached.decode('utf-8')
                
            # Cache miss, call memory cached func (which will just call the LLM)
            # Actually, to bypass memory cache when using redis:
            import google.generativeai as genai
            genai.configure(api_key=settings.gemini_api_key)
            model = genai.GenerativeModel(model_name or settings.gemini_model)
            response = model.generate_content(
                [{"role": "user", "parts": [{"text": CLASSIFIER_SYSTEM_PROMPT + "\n\n" + history_str}]}],
                generation_config={"response_mime_type": "application/json", "temperature": 0.1},
            )
            r.setex(cache_key, 3600, response.text) # 1 hour TTL
            return response.text
        except Exception as e:
            logger.warning(f"Redis cache failed, falling back to memory: {e}")
            return _memory_cached_llm_call(query, history_str, model_name)
    else:
        return _memory_cached_llm_call(query, history_str, model_name)


def classify(
    query: str,
    llm: Any = None,
    conversation_history: Optional[list[dict]] = None,
    model_name: Optional[str] = None,
) -> ClassifierResult:
    """
    Classify a user query into an intent, agent, and entities.

    Args:
        query: The user's raw query text.
        llm: The Gemini model (or a mock). If None, uses the real Gemini model.
        conversation_history: Prior turns for follow-up resolution.

    Returns:
        ClassifierResult with agent, entities, safety_verdict, etc.
        On any error, falls back to general_query (no crash).
    """
    try:
        # Try Vector DB Pre-Classifier first if configured
        from src.config import get_settings
        settings = get_settings()
        if settings.pgvector_database_url and not conversation_history:
            # Only use pre-classifier for zero-shot queries (no history)
            from src.classifier.pre_classifier import get_preclassifier
            pre_classifier = get_preclassifier(settings.pgvector_database_url)
            if pre_classifier:
                fast_match = pre_classifier.predict(query)
                if fast_match:
                    logger.info(f"Pre-classifier fast-routed '{query}' to '{fast_match}'")
                    return ClassifierResult(
                        intent="pre-classified fast path",
                        agent=fast_match,
                        entities={},
                        safety_verdict="safe",
                        confidence=0.9,
                    )

        user_prompt = _build_messages(query, conversation_history)

        if llm is None:
            # Production path: use real Gemini with caching
            # Convert history to a string so it's hashable for lru_cache
            raw_text = _cached_llm_call(query, user_prompt, model_name)
        else:
            # Test/mock path
            result = llm(query, conversation_history)
            if isinstance(result, ClassifierResult):
                return result
            if isinstance(result, dict):
                return ClassifierResult(**result)
            raw_text = str(result)

        # Parse the JSON response
        parsed = _parse_llm_response(raw_text)
        return ClassifierResult(**parsed)

    except Exception as e:
        logger.error(f"Classifier failed for query '{query}': {e}", exc_info=True)
        return ClassifierResult(
            intent="fallback — classifier error",
            agent="general_query",
            entities={},
            safety_verdict="safe",
            confidence=0.0,
        )


def _parse_llm_response(raw_text: str) -> dict:
    """
    Parse LLM response text into a dict.
    Handles markdown fencing, extra whitespace, etc.
    """
    text = raw_text.strip()

    # Strip markdown code fences if present
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first and last lines (```json and ```)
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)

    parsed = json.loads(text)

    # Validate agent is in taxonomy
    valid_agents = {
        "portfolio_health", "market_research", "investment_strategy",
        "financial_planning", "financial_calculator", "risk_assessment",
        "product_recommendation", "predictive_analysis", "customer_support",
        "general_query", "portfolio_query",
    }
    if parsed.get("agent") not in valid_agents:
        logger.warning(f"Unknown agent '{parsed.get('agent')}', falling back to general_query")
        parsed["agent"] = "general_query"

    return parsed
