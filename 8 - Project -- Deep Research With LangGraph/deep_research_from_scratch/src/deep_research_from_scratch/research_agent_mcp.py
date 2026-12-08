"""Research Agent with MCP Integration (Geo Metro 4-Cylinder Failover)."""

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
        return "\n".join(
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
        "raw_notes": ["\n".join(raw_notes)],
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
