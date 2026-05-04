"""
Base agent interface.

All agents (implemented or stub) conform to this protocol so the router
can dispatch uniformly.
"""
from abc import ABC, abstractmethod
from typing import Any, AsyncGenerator, Optional

from src.models import ClassifierResult, UserProfile


class BaseAgent(ABC):
    """
    Abstract base class for all specialist agents.

    Agents receive the user profile, classifier result, and an LLM instance,
    and produce a response. The response can be:
      - A structured dict (for the agent_result SSE event)
      - An async generator of strings (for streaming agent_chunk events)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Agent identifier — must match agent taxonomy."""
        ...

    @abstractmethod
    async def run(
        self,
        user: UserProfile,
        classifier_result: ClassifierResult,
        llm: Any = None,
        conversation_history: Optional[list[dict]] = None,
    ) -> dict[str, Any]:
        """
        Execute the agent and return a structured result dict.

        Args:
            user: The user's profile with portfolio positions.
            classifier_result: Output from the intent classifier.
            llm: LLM model instance (or mock).
            conversation_history: Prior conversation turns.

        Returns:
            Structured response dict suitable for JSON serialization.
        """
        ...

    async def stream(
        self,
        user: UserProfile,
        classifier_result: ClassifierResult,
        llm: Any = None,
        conversation_history: Optional[list[dict]] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Stream the agent response as text chunks.

        Default implementation: run() and yield the full result as one chunk.
        Override for true token-by-token streaming.
        """
        result = await self.run(user, classifier_result, llm, conversation_history)
        import json
        yield json.dumps(result)
