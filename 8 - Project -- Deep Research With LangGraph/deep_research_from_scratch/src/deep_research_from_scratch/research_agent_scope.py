"""User Clarification and Research Brief Generation (4-Cylinder Failover)."""

import os
import time
from datetime import datetime
from typing_extensions import Literal

from langchain_core.messages import AIMessage, HumanMessage, get_buffer_string
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from deep_research_from_scratch.prompts import (
    clarify_with_user_instructions,
    transform_messages_into_research_topic_prompt,
)
from deep_research_from_scratch.state_scope import (
    AgentInputState,
    AgentState,
    ClarifyWithUser,
    ResearchQuestion,
)


def get_today_str() -> str:
    """Get current date in a human-readable format (Windows-safe)."""
    return datetime.now().strftime("%a %b %d, %Y")


_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
_or_key = os.getenv("OPENROUTER_API_KEY")

_scope_fleet = [
    ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", api_key=_api_key, max_retries=0, timeout=25),
    ChatGoogleGenerativeAI(model="gemini-3.5-flash", api_key=_api_key, max_retries=0, timeout=25),
    ChatGoogleGenerativeAI(model="gemini-3.6-flash", api_key=_api_key, max_retries=0, timeout=25),
    ChatOpenAI(
        model="google/gemma-4-31b:free",
        base_url="https://openrouter.ai/api/v1",
        api_key=_or_key,
        max_retries=0,
        timeout=30,
    ),
]


def _structured_with_fallback(schema):
    return _scope_fleet[0].with_structured_output(schema).with_fallbacks(
        [m.with_structured_output(schema) for m in _scope_fleet[1:]]
    )


def clarify_with_user(state: AgentState) -> Command[Literal["write_research_brief", "__end__"]]:
    """Determine if the user's request contains sufficient information to proceed."""
    print("[scope] Checking if clarification is needed...")
    time.sleep(1.5)
    structured_output_model = _structured_with_fallback(ClarifyWithUser)
    response = structured_output_model.invoke([
        HumanMessage(
            content=clarify_with_user_instructions.format(
                messages=get_buffer_string(messages=state["messages"]),
                date=get_today_str(),
            )
        )
    ])

    if response.need_clarification:
        return Command(
            goto=END,
            update={"messages": [AIMessage(content=response.question)]},
        )
    return Command(
        goto="write_research_brief",
        update={"messages": [AIMessage(content=response.verification)]},
    )


def write_research_brief(state: AgentState):
    """Transform the conversation history into a comprehensive research brief."""
    print("[scope] Writing research brief...")
    time.sleep(1.5)
    structured_output_model = _structured_with_fallback(ResearchQuestion)
    response = structured_output_model.invoke([
        HumanMessage(
            content=transform_messages_into_research_topic_prompt.format(
                messages=get_buffer_string(state.get("messages", [])),
                date=get_today_str(),
            )
        )
    ])

    return {
        "research_brief": response.research_brief,
        "supervisor_messages": [HumanMessage(content=f"{response.research_brief}.")],
    }


deep_researcher_builder = StateGraph(AgentState, input_schema=AgentInputState)
deep_researcher_builder.add_node("clarify_with_user", clarify_with_user)
deep_researcher_builder.add_node("write_research_brief", write_research_brief)
deep_researcher_builder.add_edge(START, "clarify_with_user")
deep_researcher_builder.add_edge("write_research_brief", END)

scope_research = deep_researcher_builder.compile()
