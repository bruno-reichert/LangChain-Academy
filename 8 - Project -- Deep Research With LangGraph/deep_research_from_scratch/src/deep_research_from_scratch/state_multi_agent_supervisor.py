"""State Definitions for Multi-Agent Research Supervisor."""

import operator
from typing_extensions import Annotated, Sequence, TypedDict

from langchain_core.messages import BaseMessage
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class SupervisorState(TypedDict):
    """State for the multi-agent research supervisor."""

    supervisor_messages: Annotated[Sequence[BaseMessage], add_messages]
    research_brief: str
    notes: Annotated[list[str], operator.add]
    research_iterations: int
    raw_notes: Annotated[list[str], operator.add]


@tool
class ConductResearch(BaseModel):
    """Tool for delegating a research task to a specialized sub-agent."""

    research_topic: str = Field(
        description="The topic to research. Should be a single topic, and should be described in high detail (at least a paragraph).",
    )


@tool
class ResearchComplete(BaseModel):
    """Tool for indicating that the research process is complete."""

    status: str = Field(
        default="complete",
        description="Confirmation that research is complete.",
    )
