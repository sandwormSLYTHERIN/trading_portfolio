"""
Stub Agent — returns a structured "not implemented" response for
agents that are in the taxonomy but not yet built.

Does not crash. Does not return errors. Returns the classified intent,
extracted entities, and a helpful message.
"""
from typing import Any, Optional

from src.agents.base import BaseAgent
from src.models import ClassifierResult, StubAgentResponse, UserProfile


class StubAgent(BaseAgent):
    """Stub agent for unimplemented specialist agents."""

    def __init__(self, agent_name: str):
        self._name = agent_name

    @property
    def name(self) -> str:
        return self._name

    async def run(
        self,
        user: UserProfile,
        classifier_result: ClassifierResult,
        llm: Any = None,
        conversation_history: Optional[list[dict]] = None,
    ) -> dict[str, Any]:
        response = StubAgentResponse(
            status="not_implemented",
            classified_intent=classifier_result.intent,
            extracted_entities=classifier_result.entities,
            target_agent=classifier_result.agent,
            message=(
                f"The {classifier_result.agent} agent is not implemented in this build. "
                f"Your query has been classified and the entities have been extracted — "
                f"a production deployment would route this to the appropriate specialist."
            ),
        )
        return response.model_dump()
