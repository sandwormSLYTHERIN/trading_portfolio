"""
Pipeline — orchestrates the full request flow:
  Safety Guard → Intent Classifier → Router → Agent → SSE events

This is the core of the system. It enforces:
  - Safety guard runs FIRST (blocks before classifier)
  - Classifier safety verdict is informational only
  - Pipeline timeout (configurable, default 30s)
  - Structured SSE error events on failure
"""
import asyncio
import json
import logging
import time
from typing import Any, AsyncGenerator, Optional

from src.classifier.intent import classify
from src.config import get_settings
from src.models import (
    ClassifierResult,
    QueryRequest,
    SafetyVerdict,
    UserProfile,
)
from src.router import route
from src.safety.guard import check as safety_check
from src.session.memory import SessionStore

logger = logging.getLogger(__name__)

# Global session store (singleton)
_session_store: Optional[SessionStore] = None


def get_session_store() -> SessionStore:
    global _session_store
    if _session_store is None:
        settings = get_settings()
        _session_store = SessionStore(
            max_turns=settings.max_session_turns,
            ttl_minutes=settings.session_ttl_minutes,
        )
    return _session_store


async def run_pipeline(
    request: QueryRequest,
    user: UserProfile,
    llm: Any = None,
) -> AsyncGenerator[dict, None]:
    """
    Run the full query pipeline and yield SSE event dicts.

    Each yielded dict has:
      - "event": event type string
      - "data": JSON-serializable payload

    Args:
        request: The incoming query request.
        user: The user's profile (loaded by the HTTP layer).
        llm: Optional LLM override (for testing).

    Yields:
        SSE event dicts in sequence.
    """
    settings = get_settings()
    start_time = time.perf_counter()

    try:
        # --- Step 1: Safety Guard (synchronous, no LLM, <10ms) ---
        guard_start = time.perf_counter()
        verdict: SafetyVerdict = safety_check(request.query)
        guard_ms = (time.perf_counter() - guard_start) * 1000
        logger.info(f"Safety guard completed in {guard_ms:.2f}ms")

        if verdict.blocked:
            yield {
                "event": "safety_block",
                "data": {
                    "blocked": True,
                    "category": verdict.category,
                    "message": verdict.message,
                },
            }
            yield {"event": "done", "data": {}}
            return

        # --- Step 2: Session Management ---
        session_store = get_session_store()
        session_id = session_store.get_or_create(request.session_id)
        conversation_history = session_store.get_history(session_id)

        # --- Step 3: Intent Classifier (1 LLM call) ---
        classify_start = time.perf_counter()
        classifier_result: ClassifierResult = classify(
            query=request.query,
            llm=llm,
            conversation_history=conversation_history if conversation_history else None,
        )
        classify_ms = (time.perf_counter() - classify_start) * 1000
        logger.info(
            f"Classifier completed in {classify_ms:.2f}ms → "
            f"agent={classifier_result.agent}, entities={classifier_result.entities}"
        )

        yield {
            "event": "classification",
            "data": {
                "agent": classifier_result.agent,
                "intent": classifier_result.intent,
                "entities": classifier_result.entities,
                "safety_verdict": classifier_result.safety_verdict,
                "confidence": classifier_result.confidence,
                "session_id": session_id,
            },
        }

        # --- Step 4: Route to Agent ---
        yield {
            "event": "agent_start",
            "data": {"agent_name": classifier_result.agent},
        }

        agent_start = time.perf_counter()
        agent_result = await asyncio.wait_for(
            route(
                user=user,
                classifier_result=classifier_result,
                llm=llm,
                conversation_history=conversation_history,
            ),
            timeout=settings.pipeline_timeout_seconds,
        )
        agent_ms = (time.perf_counter() - agent_start) * 1000
        logger.info(f"Agent completed in {agent_ms:.2f}ms")

        yield {
            "event": "agent_result",
            "data": agent_result,
        }

        # --- Step 5: Update Session ---
        session_store.add_turn(session_id, "user", request.query, {
            "classifier": classifier_result.model_dump(),
        })
        session_store.add_turn(session_id, "assistant", json.dumps(agent_result), {
            "agent": classifier_result.agent,
        })

        # --- Step 6: Done ---
        total_ms = (time.perf_counter() - start_time) * 1000
        yield {
            "event": "done",
            "data": {
                "total_ms": round(total_ms, 2),
                "guard_ms": round(guard_ms, 2),
                "classify_ms": round(classify_ms, 2),
                "agent_ms": round(agent_ms, 2),
            },
        }

    except asyncio.TimeoutError:
        total_ms = (time.perf_counter() - start_time) * 1000
        logger.error(f"Pipeline timed out after {total_ms:.0f}ms")
        yield {
            "event": "error",
            "data": {
                "type": "timeout",
                "message": (
                    f"Request timed out after {settings.pipeline_timeout_seconds}s. "
                    f"Please try again."
                ),
            },
        }
        yield {"event": "done", "data": {}}

    except Exception as e:
        total_ms = (time.perf_counter() - start_time) * 1000
        logger.error(f"Pipeline error after {total_ms:.0f}ms: {e}", exc_info=True)
        yield {
            "event": "error",
            "data": {
                "type": "internal_error",
                "message": "An internal error occurred. Please try again.",
            },
        }
        yield {"event": "done", "data": {}}
