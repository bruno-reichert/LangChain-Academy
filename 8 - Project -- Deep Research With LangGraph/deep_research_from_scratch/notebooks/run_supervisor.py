"""Standalone Clean Runner for Module 5: Multi-Agent Research Supervisor."""

import asyncio
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langsmith import Client
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

# ===== 1. ENVIRONMENT & PATH RESOLUTION =====
load_dotenv()
console = Console()

for var in ("OPENROUTER_API_KEY", "TAVILY_API_KEY", "LANGSMITH_API_KEY"):
    if not os.getenv(var):
        raise RuntimeError(f"Missing {var} in .env!")

if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
    raise RuntimeError("Missing GEMINI_API_KEY or GOOGLE_API_KEY in .env!")

HERE = Path(__file__).resolve().parent
if (HERE / "src" / "deep_research_from_scratch").exists():
    REPO_ROOT = HERE
elif (HERE.parent / "src" / "deep_research_from_scratch").exists():
    REPO_ROOT = HERE.parent
else:
    raise FileNotFoundError("Place this script in the repo root or notebooks/ folder.")

SRC_PKG_DIR = REPO_ROOT / "src" / "deep_research_from_scratch"
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


# ===== 2. SYNC CLEAN SRC MODULES (REPLACES %%writefile) =====
STATE_SUPERVISOR_CODE = '''"""State Definitions for Multi-Agent Research Supervisor."""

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
'''

MULTI_AGENT_SUPERVISOR_CODE = '''"""Multi-agent supervisor for coordinating research across specialized agents."""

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
                    "\\n".join(res.get("raw_notes", []))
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
'''

(SRC_PKG_DIR / "state_multi_agent_supervisor.py").write_text(STATE_SUPERVISOR_CODE, encoding="utf-8")
(SRC_PKG_DIR / "multi_agent_supervisor.py").write_text(MULTI_AGENT_SUPERVISOR_CODE, encoding="utf-8")
console.print("[green]✓ Synced state_multi_agent_supervisor.py and multi_agent_supervisor.py[/green]")

from deep_research_from_scratch.multi_agent_supervisor import supervisor_agent


# ===== 3. PHASE 1: LIVE MULTI-AGENT SUPERVISOR SMOKE TEST =====
async def run_supervisor_demo():
    console.rule("[bold cyan]Phase 1: Multi-Agent Supervisor Smoke Test[/bold cyan]")

    research_brief = (
        "I want to identify and evaluate the coffee shops in San Francisco that are considered the best "
        "based specifically on coffee quality. My research should focus on analyzing and comparing coffee "
        "shops within the San Francisco area, using coffee quality as the primary criterion. Please prioritize "
        "primary sources such as official websites, reputable third-party coffee review organizations "
        "(like Coffee Review or Specialty Coffee Association), and prominent review aggregators. "
        "The study should result in a well-supported list or ranking of the top coffee shops in San Francisco."
    )

    result = await supervisor_agent.ainvoke(
        {"supervisor_messages": [HumanMessage(content=research_brief)]}
    )

    console.print("\n[bold yellow]Supervisor Trajectory:[/bold yellow]")
    for msg in result["supervisor_messages"]:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                console.print(f"  → [cyan]{tc['name']}[/cyan]({str(tc['args'])[:110]}...)")
        elif isinstance(msg, ToolMessage):
            preview = str(msg.content)[:120].replace("\n", " ")
            console.print(f"  ← [green]{msg.name}[/green]: {preview}...")

    notes = result.get("notes", [])
    console.print(f"\n[bold green]✓ Collected {len(notes)} note blocks from supervisor.[/bold green]")
    if notes:
        console.print(Panel(Markdown(notes[-1]), title="Latest Delegated Research Note"))


# ===== 4. PHASE 2: LANGSMITH PARALLELISM EVALUATION =====
async def run_parallelism_eval():
    console.rule("[bold cyan]Phase 2: LangSmith Supervisor Parallelism Evaluation[/bold cyan]")

    should_parallelize = [
        HumanMessage(content="Compare OpenAI vs Gemini deep research."),
        AIMessage(
            content="I need to analyze this request to determine if it should be parallelized.",
            tool_calls=[
                {
                    "name": "think_tool",
                    "args": {"reflection": "This is a comparison task involving two distinct AI products: OpenAI vs Gemini Deep Research."},
                    "id": "call_think_1",
                }
            ],
        ),
        ToolMessage(
            content="Analysis complete: This is a comparison task involving two distinct AI products: OpenAI vs Gemini Deep Research.",
            tool_call_id="call_think_1",
            name="think_tool",
        ),
    ]

    should_not_parallelize = [
        HumanMessage(content="What are the top three Chinese restaurants in Chelsea, Manhattan"),
        AIMessage(
            content="Let me think about whether this task requires parallelization.",
            tool_calls=[
                {
                    "name": "think_tool",
                    "args": {"reflection": "This is a ranking/listing task for restaurants in a specific geographic area (Chelsea, Manhattan)."},
                    "id": "call_think_2",
                }
            ],
        ),
        ToolMessage(
            content="Analysis complete: This is a ranking/listing task for restaurants in a specific geographic area (Chelsea, Manhattan).",
            tool_call_id="call_think_2",
            name="think_tool",
        ),
    ]

    langsmith_client = Client(api_key=os.getenv("LANGSMITH_API_KEY"))
    dataset_name = "deep_research_supervisor_parallelism"

    if not langsmith_client.has_dataset(dataset_name=dataset_name):
        dataset = langsmith_client.create_dataset(
            dataset_name=dataset_name,
            description="Evaluates whether a supervisor accurately decides when to parallelize research.",
        )
        langsmith_client.create_examples(
            dataset_id=dataset.id,
            examples=[
                {"inputs": {"supervisor_messages": should_parallelize}, "outputs": {"num_expected_threads": 2}},
                {"inputs": {"supervisor_messages": should_not_parallelize}, "outputs": {"num_expected_threads": 1}},
            ],
        )

    def evaluate_parallelism(outputs: dict, reference_outputs: dict):
        cmd = outputs.get("output", outputs)
        update_dict = cmd.update if hasattr(cmd, "update") else cmd
        msgs = update_dict.get("supervisor_messages", [])
        tool_calls = getattr(msgs[-1], "tool_calls", []) if msgs else []
        expected = reference_outputs["num_expected_threads"]
        return {
            "key": "correct_next_step",
            "score": len(tool_calls) == expected,
            "comment": f"got {len(tool_calls)} tool calls ({[tc['name'] for tc in tool_calls]}), expected {expected}",
        }

    async def target_func(inputs: dict):
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        return await supervisor_agent.nodes["supervisor"].ainvoke(inputs, config=config)

    results = await langsmith_client.aevaluate(
        target_func,
        data=dataset_name,
        evaluators=[evaluate_parallelism],
        experiment_prefix="Supervisor Parallelism (GeoMetro)",
        max_concurrency=1,
    )
    console.print(f"[bold green]✓ Evaluation Complete![/bold green] {results}")


async def main():
    RUN_DEMO = True
    if RUN_DEMO:
        await run_supervisor_demo()
    await run_parallelism_eval()


if __name__ == "__main__":
    # Single asyncio.run() per Rule #7
    asyncio.run(main())