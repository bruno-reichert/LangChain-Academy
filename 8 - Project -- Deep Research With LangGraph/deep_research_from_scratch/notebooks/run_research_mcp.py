"""Standalone Clean Runner for Module 4: Research Agent with MCP."""

import asyncio
import os
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

# ===== 1. ENVIRONMENT & PATH RESOLUTION =====
load_dotenv()
console = Console()

if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
    raise RuntimeError("Missing GEMINI_API_KEY or GOOGLE_API_KEY in .env!")
if not os.getenv("OPENROUTER_API_KEY"):
    raise RuntimeError("Missing OPENROUTER_API_KEY in .env!")

NPX_PATH = shutil.which("npx")
if not NPX_PATH:
    raise RuntimeError(
        "Could not find 'npx' on PATH! Install Node.js (https://nodejs.org/) so the MCP filesystem server can run."
    )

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


# ===== 2. SYNC CLEAN research_agent_mcp.py (REPLACES %%writefile) =====
RESEARCH_AGENT_MCP_CODE = '''"""Research Agent with MCP Integration (Geo Metro 4-Cylinder Failover)."""

import os
import shutil
import time
from typing_extensions import Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, filter_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from deep_research_from_scratch.prompts import (
    compress_research_human_message,
    compress_research_system_prompt,
    research_agent_prompt_with_mcp,
)
from deep_research_from_scratch.state_research import ResearcherOutputState, ResearcherState
from deep_research_from_scratch.utils import get_current_dir, get_today_str, think_tool

# ===== CONFIGURATION =====
MAX_TOOL_ITERATIONS = 5

NPX_CMD = shutil.which("npx") or "npx"
FILES_DIR = str(get_current_dir() / "files")

mcp_config = {
    "filesystem": {
        "command": NPX_CMD,
        "args": [
            "-y",
            "@modelcontextprotocol/server-filesystem",
            FILES_DIR,
        ],
        "transport": "stdio",
    }
}

_client = None


def get_mcp_client() -> MultiServerMCPClient:
    """Get or initialize MCP client lazily."""
    global _client
    if _client is None:
        _client = MultiServerMCPClient(mcp_config)
    return _client


_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
_or_key = os.getenv("OPENROUTER_API_KEY")


def _make_fleet(max_out: int | None = None):
    kw = {"max_output_tokens": max_out} if max_out else {}
    or_kw = {"max_tokens": max_out} if max_out else {}
    return [
        ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", api_key=_api_key, max_retries=0, timeout=45, **kw),
        ChatGoogleGenerativeAI(model="gemini-3.5-flash", api_key=_api_key, max_retries=0, timeout=45, **kw),
        ChatGoogleGenerativeAI(model="gemini-3.6-flash", api_key=_api_key, max_retries=0, timeout=45, **kw),
        ChatOpenAI(
            model="google/gemma-4-31b:free",
            base_url="https://openrouter.ai/api/v1",
            api_key=_or_key,
            max_retries=0,
            timeout=45,
            **or_kw,
        ),
    ]


_agent_fleet = _make_fleet()
_compress_fleet = _make_fleet(max_out=8192)
compress_model = _compress_fleet[0].with_fallbacks(_compress_fleet[1:])


def _extract_text(content) -> str:
    """Safely extract plain text from string or list-formatted MCP/LLM content blocks."""
    if isinstance(content, list):
        return "\\n".join(
            block.get("text", str(block)) if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


# ===== AGENT NODES =====
async def llm_call(state: ResearcherState):
    """Analyze current state and decide on tool usage with MCP integration."""
    await asyncio_sleep(2.5)
    client = get_mcp_client()
    mcp_tools = await client.get_tools()
    tools = mcp_tools + [think_tool]

    model_with_tools = _agent_fleet[0].bind_tools(tools).with_fallbacks(
        [m.bind_tools(tools) for m in _agent_fleet[1:]]
    )

    response = await model_with_tools.ainvoke(
        [SystemMessage(content=research_agent_prompt_with_mcp.format(date=get_today_str()))]
        + list(state["researcher_messages"])
    )
    return {"researcher_messages": [response]}


async def asyncio_sleep(seconds: float):
    import asyncio
    await asyncio.sleep(seconds)


async def tool_node(state: ResearcherState):
    """Execute tool calls using MCP tools asynchronously."""
    tool_calls = state["researcher_messages"][-1].tool_calls

    client = get_mcp_client()
    mcp_tools = await client.get_tools()
    tools = mcp_tools + [think_tool]
    tools_by_name = {t.name: t for t in tools}

    tool_outputs = []
    for tool_call in tool_calls:
        tool_fn = tools_by_name[tool_call["name"]]
        try:
            if tool_call["name"] == "think_tool":
                observation = tool_fn.invoke(tool_call["args"])
            else:
                observation = await tool_fn.ainvoke(tool_call["args"])
        except Exception as e:
            observation = f"Tool error ({tool_call['name']}): {str(e)}"

        tool_outputs.append(
            ToolMessage(
                content=_extract_text(observation),
                name=tool_call["name"],
                tool_call_id=tool_call["id"],
            )
        )

    current_iters = state.get("tool_call_iterations", 0)
    return {
        "researcher_messages": tool_outputs,
        "tool_call_iterations": current_iters + 1,
    }


async def compress_research(state: ResearcherState) -> dict:
    """Compress research findings into a concise summary."""
    await asyncio_sleep(2.5)
    system_message = compress_research_system_prompt.format(date=get_today_str())
    messages = (
        [SystemMessage(content=system_message)]
        + list(state.get("researcher_messages", []))
        + [HumanMessage(content=compress_research_human_message)]
    )

    response = await compress_model.ainvoke(messages)

    raw_notes = [
        _extract_text(m.content)
        for m in filter_messages(state["researcher_messages"], include_types=["tool", "ai"])
    ]

    return {
        "compressed_research": _extract_text(response.content),
        "raw_notes": ["\\n".join(raw_notes)],
    }


# ===== ROUTING LOGIC =====
def should_continue(state: ResearcherState) -> Literal["tool_node", "compress_research"]:
    """Determine whether to continue with tool execution or compress research."""
    last_message = state["researcher_messages"][-1]
    iterations = state.get("tool_call_iterations", 0)

    if getattr(last_message, "tool_calls", None) and iterations < MAX_TOOL_ITERATIONS:
        return "tool_node"
    return "compress_research"


# ===== GRAPH CONSTRUCTION =====
agent_builder_mcp = StateGraph(ResearcherState, output_schema=ResearcherOutputState)
agent_builder_mcp.add_node("llm_call", llm_call)
agent_builder_mcp.add_node("tool_node", tool_node)
agent_builder_mcp.add_node("compress_research", compress_research)

agent_builder_mcp.add_edge(START, "llm_call")
agent_builder_mcp.add_conditional_edges(
    "llm_call",
    should_continue,
    {
        "tool_node": "tool_node",
        "compress_research": "compress_research",
    },
)
agent_builder_mcp.add_edge("tool_node", "llm_call")
agent_builder_mcp.add_edge("compress_research", END)

agent_mcp = agent_builder_mcp.compile()
'''

(SRC_PKG_DIR / "research_agent_mcp.py").write_text(RESEARCH_AGENT_MCP_CODE, encoding="utf-8")
console.print(f"[green]✓ Synced research_agent_mcp.py (using npx at {NPX_PATH})[/green]")

from deep_research_from_scratch.research_agent_mcp import agent_mcp


# ===== 3. PHASE 1: MCP TOOL DISCOVERY SMOKE TEST =====
async def test_mcp_tool_discovery():
    console.rule("[bold cyan]Phase 1: MCP Filesystem Server Tool Discovery[/bold cyan]")
    sample_docs_path = str(SRC_PKG_DIR / "files")
    console.print(f"[bold blue]Sample docs path:[/bold blue] {sample_docs_path}")
    console.print(f"[green]✓ Files present:[/green] {os.listdir(sample_docs_path)}")

    client = MultiServerMCPClient(
        {
            "filesystem": {
                "command": NPX_PATH,
                "args": ["-y", "@modelcontextprotocol/server-filesystem", sample_docs_path],
                "transport": "stdio",
            }
        }
    )

    tools = await client.get_tools()

    table = Table(title="Available MCP Tools", show_header=True, header_style="bold magenta")
    table.add_column("Tool Name", style="cyan", width=26)
    table.add_column("Description", style="white", width=74)
    for t in tools:
        desc = t.description[:71] + "..." if len(t.description) > 74 else t.description
        table.add_row(t.name, desc)

    console.print(table)
    console.print(f"[bold green]✓ Retrieved {len(tools)} tools from MCP server[/bold green]")


# ===== 4. PHASE 2: RUN MCP RESEARCH AGENT =====
async def run_mcp_research_demo():
    console.rule("[bold cyan]Phase 2: Running MCP Research Agent (Local Docs)[/bold cyan]")

    research_brief = (
        "I want to identify and evaluate the coffee shops in San Francisco that are considered the best "
        "based specifically on coffee quality. My research should focus on analyzing and comparing coffee "
        "shops within the San Francisco area, using coffee quality as the primary criterion. Please prioritize "
        "available local primary research files, and produce a well-supported list or ranking of the top coffee "
        "shops in San Francisco emphasizing coffee quality."
    )

    result = await agent_mcp.ainvoke(
        {"researcher_messages": [HumanMessage(content=research_brief)]}
    )

    console.print("\n[bold yellow]Tool Trajectory Summary:[/bold yellow]")
    for msg in result["researcher_messages"]:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                console.print(f"  → [cyan]{tc['name']}[/cyan]({tc['args']})")
        elif isinstance(msg, ToolMessage):
            preview = str(msg.content)[:120].replace("\n", " ")
            console.print(f"  ← [green]{msg.name}[/green]: {preview}...")

    console.print(
        Panel(Markdown(result["compressed_research"]), title="Compressed MCP Research Findings")
    )


async def main():
    await test_mcp_tool_discovery()
    await run_mcp_research_demo()


if __name__ == "__main__":
    # Single asyncio.run() per Rule #7 (Windows Async Teardown)
    asyncio.run(main())