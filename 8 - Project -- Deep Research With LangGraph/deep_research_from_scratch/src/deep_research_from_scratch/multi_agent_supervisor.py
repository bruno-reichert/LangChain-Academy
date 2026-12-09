"""Multi-agent supervisor for coordinating research across specialized agents."""

import asyncio
import os
import time
from typing_extensions import Literal

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    filter_messages,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from deep_research_from_scratch.prompts import lead_researcher_prompt
from deep_research_from_scratch.research_agent import researcher_agent
from deep_research_from_scratch.state_multi_agent_supervisor import (
    ConductResearch,
    ResearchComplete,
    SupervisorState,
)
from deep_research_from_scratch.utils import get_today_str, think_tool


def get_notes_from_tool_calls(messages: list[BaseMessage]) -> list[str]:
    """Extract research notes from ToolMessage objects in supervisor message history."""
    return [str(tool_msg.content) for tool_msg in filter_messages(messages, include_types="tool")]


# ===== CONFIGURATION =====
supervisor_tools = [ConductResearch, ResearchComplete, think_tool]

_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
_or_key = os.getenv("OPENROUTER_API_KEY")

_supervisor_fleet = [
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

supervisor_model_with_tools = _supervisor_fleet[0].bind_tools(supervisor_tools).with_fallbacks(
    [m.bind_tools(supervisor_tools) for m in _supervisor_fleet[1:]]
)

max_researcher_iterations = 4
max_concurrent_researchers = 2


# ===== SUPERVISOR NODES =====
async def supervisor(state: SupervisorState) -> Command[Literal["supervisor_tools"]]:
    """Coordinate research activities and delegate tasks."""
    supervisor_messages = list(state.get("supervisor_messages", []))
    iteration = state.get("research_iterations", 0) + 1
    print(f"[supervisor] Planning iteration {iteration}/{max_researcher_iterations}...")

    system_message = lead_researcher_prompt.format(
        date=get_today_str(),
        max_concurrent_research_units=max_concurrent_researchers,
        max_researcher_iterations=max_researcher_iterations,
    )
    messages = [SystemMessage(content=system_message)] + supervisor_messages

    time.sleep(2.0)
    response = supervisor_model_with_tools.invoke(messages)

    return Command(
        goto="supervisor_tools",
        update={
            "supervisor_messages": [response],
            "research_iterations": iteration,
        },
    )


async def supervisor_tools(state: SupervisorState) -> Command[Literal["supervisor", "__end__"]]:
    """Execute supervisor decisions - either conduct research or end the process."""
    supervisor_messages = list(state.get("supervisor_messages", []))
    research_iterations = state.get("research_iterations", 0)
    most_recent_message = supervisor_messages[-1]

    tool_messages = []
    all_raw_notes = []
    next_step = "supervisor"
    should_end = False

    tool_calls = getattr(most_recent_message, "tool_calls", None) or []
    exceeded_iterations = research_iterations >= max_researcher_iterations
    no_tool_calls = not tool_calls
    research_complete = any(tc["name"] == "ResearchComplete" for tc in tool_calls)

    if exceeded_iterations or no_tool_calls or research_complete:
        print("[supervisor_tools] Exit criteria met -> ending supervisor loop.")
        should_end = True
        next_step = END
    else:
        try:
            think_tool_calls = [tc for tc in tool_calls if tc["name"] == "think_tool"]
            conduct_research_calls = [tc for tc in tool_calls if tc["name"] == "ConductResearch"]

            for tc in think_tool_calls:
                print("[supervisor_tools] Running think_tool...")
                observation = think_tool.invoke(tc["args"])
                tool_messages.append(
                    ToolMessage(
                        content=str(observation),
                        name=tc["name"],
                        tool_call_id=tc["id"],
                    )
                )

            if conduct_research_calls:
                # Rule #21: Run delegated subagents sequentially so free-tier RPM/TPM limits stay safe
                tool_results = []
                for idx, tc in enumerate(conduct_research_calls, 1):
                    topic = tc["args"]["research_topic"]
                    print(f"[supervisor_tools] Delegating sub-agent {idx}/{len(conduct_research_calls)}: {topic[:90]}...")
                    res = await researcher_agent.ainvoke(
                        {
                            "researcher_messages": [HumanMessage(content=topic)],
                            "research_topic": topic,
                        }
                    )
                    tool_results.append(res)
                    if idx < len(conduct_research_calls):
                        await asyncio.sleep(2.5)

                research_tool_messages = [
                    ToolMessage(
                        content=res.get("compressed_research", "Error synthesizing research report"),
                        name=tc["name"],
                        tool_call_id=tc["id"],
                    )
                    for res, tc in zip(tool_results, conduct_research_calls)
                ]
                tool_messages.extend(research_tool_messages)

                all_raw_notes = [
                    "\n".join(res.get("raw_notes", []))
                    for res in tool_results
                ]

        except Exception as e:
            print(f"Error in supervisor tools: {e}")
            should_end = True
            next_step = END

    if should_end:
        return Command(
            goto=next_step,
            update={
                "notes": get_notes_from_tool_calls(supervisor_messages),
                "research_brief": state.get("research_brief", ""),
            },
        )
    return Command(
        goto=next_step,
        update={
            "supervisor_messages": tool_messages,
            "raw_notes": all_raw_notes,
        },
    )


# ===== GRAPH CONSTRUCTION =====
supervisor_builder = StateGraph(SupervisorState)
supervisor_builder.add_node("supervisor", supervisor)
supervisor_builder.add_node("supervisor_tools", supervisor_tools)
supervisor_builder.add_edge(START, "supervisor")
supervisor_agent = supervisor_builder.compile()
