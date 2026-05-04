"""
Router — dispatches classifier output to the correct agent.

Simple lookup into the agent registry. If the agent is unknown, falls back
to the general_query stub (no crash, no error).
"""
import logging
from typing import Any, Optional

from src.agents.base import BaseAgent
from src.agents.registry import get_agent_registry
from src.models import ClassifierResult, UserProfile

logger = logging.getLogger(__name__)

# Singleton registry
_registry: Optional[dict[str, BaseAgent]] = None


def _get_registry() -> dict[str, BaseAgent]:
    global _registry
    if _registry is None:
        _registry = get_agent_registry()
    return _registry


async def route(
    user: UserProfile,
    classifier_result: ClassifierResult,
    llm: Any = None,
    conversation_history: Optional[list[dict]] = None,
) -> dict[str, Any]:
    """
    Route a classified query to the appropriate agent and return the result.

    Args:
        user: The user's profile.
        classifier_result: Output from the intent classifier.
        llm: LLM instance (or mock) passed through to the agent.
        conversation_history: Prior conversation turns.

    Returns:
        The agent's structured response dict.
    """
    registry = _get_registry()
    agent_name = classifier_result.agent

    agent = registry.get(agent_name)
    if agent is None:
        logger.warning(f"Unknown agent '{agent_name}', falling back to general_query")
        agent = registry["general_query"]

    logger.info(f"Routing to agent: {agent.name}")
    return await agent.run(user, classifier_result, llm, conversation_history)


async def route_stream(
    user: UserProfile,
    classifier_result: ClassifierResult,
    llm: Any = None,
    conversation_history: Optional[list[dict]] = None,
):
    """
    Route to an agent and return its streaming response generator.
    """
    registry = _get_registry()
    agent_name = classifier_result.agent

    agent = registry.get(agent_name)
    if agent is None:
        logger.warning(f"Unknown agent '{agent_name}', falling back to general_query")
        agent = registry["general_query"]

    logger.info(f"Streaming from agent: {agent.name}")
    async for chunk in agent.stream(user, classifier_result, llm, conversation_history):
        yield chunk
