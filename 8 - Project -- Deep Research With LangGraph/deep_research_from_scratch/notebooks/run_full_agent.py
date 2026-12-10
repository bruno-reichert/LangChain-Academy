"""Standalone Clean Runner for Module 6: Full Multi-Agent Deep Research System."""

import asyncio
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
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


# ===== 2. UPGRADE SCOPE MODULE WITH 4-CYLINDER FAILOVER & SYNC FULL AGENT =====
RESEARCH_AGENT_SCOPE_CODE = '''"""User Clarification and Research Brief Generation (4-Cylinder Failover)."""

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
'''

RESEARCH_AGENT_FULL_CODE = '''"""Full Multi-Agent Research System (4-Cylinder Geo Metro Edition)."""

import os
import time

from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from deep_research_from_scratch.multi_agent_supervisor import supervisor_agent
from deep_research_from_scratch.prompts import final_report_generation_prompt
from deep_research_from_scratch.research_agent_scope import (
    clarify_with_user,
    write_research_brief,
)
from deep_research_from_scratch.state_scope import AgentInputState, AgentState
from deep_research_from_scratch.utils import get_today_str

# ===== CONFIGURATION =====
_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
_or_key = os.getenv("OPENROUTER_API_KEY")

_writer_fleet = [
    ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite", api_key=_api_key, max_output_tokens=8192, max_retries=0, timeout=45
    ),
    ChatGoogleGenerativeAI(
        model="gemini-3.5-flash", api_key=_api_key, max_output_tokens=8192, max_retries=0, timeout=45
    ),
    ChatGoogleGenerativeAI(
        model="gemini-3.6-flash", api_key=_api_key, max_output_tokens=8192, max_retries=0, timeout=45
    ),
    ChatOpenAI(
        model="google/gemma-4-31b:free",
        base_url="https://openrouter.ai/api/v1",
        api_key=_or_key,
        max_tokens=8192,
        max_retries=0,
        timeout=45,
    ),
]
writer_model = _writer_fleet[0].with_fallbacks(_writer_fleet[1:])


def _extract_text(content) -> str:
    """Safely extract text even if provider returns list-formatted content blocks (Rule #2)."""
    if isinstance(content, list):
        return "".join(
            block.get("text", str(block)) if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


# ===== FINAL REPORT GENERATION =====
async def final_report_generation(state: AgentState):
    """Synthesize all research findings into a comprehensive final report."""
    print("[writer] Synthesizing final report...")
    time.sleep(2.0)

    notes = state.get("notes", [])
    findings = "\\n".join(notes)

    final_report_prompt = final_report_generation_prompt.format(
        research_brief=state.get("research_brief", ""),
        findings=findings,
        date=get_today_str(),
    )

    final_report = writer_model.invoke([HumanMessage(content=final_report_prompt)])
    report_text = _extract_text(final_report.content)

    return {
        "final_report": report_text,
        "messages": [AIMessage(content="Here is the final report: " + report_text)],
    }


# ===== GRAPH CONSTRUCTION =====
deep_researcher_builder = StateGraph(AgentState, input_schema=AgentInputState)

deep_researcher_builder.add_node("clarify_with_user", clarify_with_user)
deep_researcher_builder.add_node("write_research_brief", write_research_brief)
deep_researcher_builder.add_node("supervisor_subgraph", supervisor_agent)
deep_researcher_builder.add_node("final_report_generation", final_report_generation)

deep_researcher_builder.add_edge(START, "clarify_with_user")
deep_researcher_builder.add_edge("write_research_brief", "supervisor_subgraph")
deep_researcher_builder.add_edge("supervisor_subgraph", "final_report_generation")
deep_researcher_builder.add_edge("final_report_generation", END)

# Server/Studio compilation (no checkpointer per Rule #9)
agent = deep_researcher_builder.compile()
'''

(SRC_PKG_DIR / "research_agent_scope.py").write_text(RESEARCH_AGENT_SCOPE_CODE, encoding="utf-8")
(SRC_PKG_DIR / "research_agent_full.py").write_text(RESEARCH_AGENT_FULL_CODE, encoding="utf-8")
console.print("[green]✓ Synced research_agent_scope.py and research_agent_full.py[/green]")

from deep_research_from_scratch.research_agent_full import deep_researcher_builder


# ===== 3. RUN FULL END-TO-END SYSTEM =====
async def main():
    console.rule("[bold cyan]Grand Finale: Full Multi-Agent Deep Research System[/bold cyan]")

    checkpointer = InMemorySaver()
    full_agent = deep_researcher_builder.compile(checkpointer=checkpointer)

    # IMPORTANT: recursion_limit must be top-level (NOT inside configurable!)
    config = {
        "configurable": {"thread_id": str(uuid.uuid4())},
        "recursion_limit": 50,
    }

    prompt_1 = "Compare Gemini to OpenAI Deep Research agents."
    console.print(f"\n[bold blue]Human (Turn 1):[/bold blue] {prompt_1}")
    result = await full_agent.ainvoke({"messages": [HumanMessage(content=prompt_1)]}, config=config)
    console.print(f"[bold green]AI:[/bold green] {result['messages'][-1].content[:500]}")

    # If scoping paused to ask a clarification question, answer it on Turn 2
    if not result.get("final_report"):
        prompt_2 = (
            "Yes, specifically compare Google Gemini Deep Research vs OpenAI Deep Research products "
            "(focusing on capabilities, search depth, workflow, output quality, and availability)."
        )
        console.print(f"\n[bold blue]Human (Turn 2):[/bold blue] {prompt_2}")
        result = await full_agent.ainvoke({"messages": [HumanMessage(content=prompt_2)]}, config=config)

    if result.get("research_brief"):
        console.print(Panel(result["research_brief"], title="Generated Research Brief", border_style="cyan"))

    final_report = result.get("final_report", "")
    if final_report:
        out_path = HERE / "final_report.md"
        out_path.write_text(final_report, encoding="utf-8")
        console.print(Panel(Markdown(final_report), title="Final Deep Research Report", border_style="green"))
        console.print(f"[bold green]✓ Saved full report to {out_path}[/bold green]")
    else:
        console.print("[red]✗ No final_report generated — check messages above.[/red]")


if __name__ == "__main__":
    # Single asyncio.run() per Rule #7
    asyncio.run(main())