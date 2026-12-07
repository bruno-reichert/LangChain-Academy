"""Standalone Clean Runner for Module 3: Research Agent."""

import os
import sys
import time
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
STATE_RESEARCH_CODE = '''"""State Definitions and Pydantic Schemas for Research Agent."""

import operator
from typing_extensions import Annotated, List, Sequence, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class ResearcherState(TypedDict):
    """State for the research agent containing message history and metadata."""

    researcher_messages: Annotated[Sequence[BaseMessage], add_messages]
    tool_call_iterations: int
    research_topic: str
    compressed_research: str
    raw_notes: Annotated[List[str], operator.add]


class ResearcherOutputState(TypedDict):
    """Output state for the research agent containing final research results."""

    compressed_research: str
    raw_notes: Annotated[List[str], operator.add]
    researcher_messages: Annotated[Sequence[BaseMessage], add_messages]


class ClarifyWithUser(BaseModel):
    """Schema for user clarification decisions during scoping phase."""

    need_clarification: bool = Field(
        description="Whether the user needs to be asked a clarifying question.",
    )
    question: str = Field(
        description="A question to ask the user to clarify the report scope",
    )
    verification: str = Field(
        description="Verify message that we will start research after info is provided.",
    )


class ResearchQuestion(BaseModel):
    """Schema for research brief generation."""

    research_brief: str = Field(
        description="A research question that will be used to guide the research.",
    )


class Summary(BaseModel):
    """Schema for webpage content summarization."""

    summary: str = Field(description="Concise summary of the webpage content")
    key_excerpts: str = Field(description="Important quotes and excerpts from the content")
'''

UTILS_CODE = '''"""Research Utilities and Tools (Geo Metro Free-Tier Tuned)."""

import os
import time
from datetime import datetime
from pathlib import Path
from typing_extensions import Annotated, List, Literal

from langchain_core.messages import HumanMessage
from langchain_core.tools import InjectedToolArg, tool
from langchain_google_genai import ChatGoogleGenerativeAI
from tavily import TavilyClient

from deep_research_from_scratch.prompts import summarize_webpage_prompt
from deep_research_from_scratch.state_research import Summary


def get_today_str() -> str:
    """Get current date in a human-readable format (Windows-safe)."""
    return datetime.now().strftime("%a %b %d, %Y")


def get_current_dir() -> Path:
    """Get the current directory of the module."""
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd()


def _get_summarization_model() -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        api_key=api_key,
        max_retries=1,
        timeout=45,
    )


summarization_model = _get_summarization_model()
tavily_client = TavilyClient()


def tavily_search_multiple(
    search_queries: List[str],
    max_results: int = 2,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = True,
) -> List[dict]:
    """Perform search using Tavily API for multiple queries."""
    search_docs = []
    for query in search_queries:
        result = tavily_client.search(
            query,
            max_results=max_results,
            include_raw_content=include_raw_content,
            topic=topic,
        )
        search_docs.append(result)
    return search_docs


def summarize_webpage_content(webpage_content: str) -> str:
    """Summarize webpage content with token diet truncation & RPM cushion."""
    try:
        # Rule #5 Token Diet: prevent massive 200KB HTML pages from blowing up context
        trimmed_content = webpage_content[:12000]
        time.sleep(3.0)  # Gentle RPM cushion for Gemini free tier

        structured_model = summarization_model.with_structured_output(Summary)
        summary = structured_model.invoke([
            HumanMessage(
                content=summarize_webpage_prompt.format(
                    webpage_content=trimmed_content,
                    date=get_today_str(),
                )
            )
        ])

        return (
            f"<summary>\\n{summary.summary}\\n</summary>\\n\\n"
            f"<key_excerpts>\\n{summary.key_excerpts}\\n</key_excerpts>"
        )
    except Exception as e:
        print(f"Failed to summarize webpage (falling back to snippet): {str(e)}")
        return webpage_content[:1000] + "..." if len(webpage_content) > 1000 else webpage_content


def deduplicate_search_results(search_results: List[dict]) -> dict:
    """Deduplicate search results by URL."""
    unique_results = {}
    for response in search_results:
        for result in response.get("results", []):
            url = result["url"]
            if url not in unique_results:
                unique_results[url] = result
    return unique_results


def process_search_results(unique_results: dict) -> dict:
    """Process search results by summarizing content where available."""
    summarized_results = {}
    for url, result in unique_results.items():
        if not result.get("raw_content"):
            content = result.get("content", "")[:1000]
        else:
            content = summarize_webpage_content(result["raw_content"])

        summarized_results[url] = {
            "title": result.get("title", "Untitled"),
            "content": content,
        }
    return summarized_results


def format_search_output(summarized_results: dict) -> str:
    """Format search results into a well-structured string output."""
    if not summarized_results:
        return "No valid search results found. Please try different search queries."

    formatted_output = "Search results: \\n\\n"
    for i, (url, result) in enumerate(summarized_results.items(), 1):
        formatted_output += f"\\n\\n--- SOURCE {i}: {result['title']} ---\\n"
        formatted_output += f"URL: {url}\\n\\n"
        formatted_output += f"SUMMARY:\\n{result['content']}\\n\\n"
        formatted_output += "-" * 80 + "\\n"
    return formatted_output


@tool(parse_docstring=True)
def tavily_search(
    query: str,
    max_results: Annotated[int, InjectedToolArg] = 2,
    topic: Annotated[Literal["general", "news", "finance"], InjectedToolArg] = "general",
) -> str:
    """Fetch results from Tavily search API with content summarization.

    Args:
        query: A single search query to execute
        max_results: Maximum number of results to return
        topic: Topic to filter results by ('general', 'news', 'finance')

    Returns:
        Formatted string of search results with summaries
    """
    search_results = tavily_search_multiple(
        [query],
        max_results=max_results,
        topic=topic,
        include_raw_content=True,
    )
    unique_results = deduplicate_search_results(search_results)
    summarized_results = process_search_results(unique_results)
    return format_search_output(summarized_results)


@tool(parse_docstring=True)
def think_tool(reflection: str) -> str:
    """Tool for strategic reflection on research progress and decision-making.

    Args:
        reflection: Your detailed reflection on research progress, findings, gaps, and next steps

    Returns:
        Confirmation that reflection was recorded for decision-making
    """
    return f"Reflection recorded: {reflection}"
'''

RESEARCH_AGENT_CODE = '''"""Research Agent Implementation (OpenRouter Nemotron 550B Tuned)."""

import os
import time
from typing_extensions import Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, filter_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from deep_research_from_scratch.prompts import (
    compress_research_human_message,
    compress_research_system_prompt,
    research_agent_prompt,
)
from deep_research_from_scratch.state_research import ResearcherOutputState, ResearcherState
from deep_research_from_scratch.utils import get_today_str, tavily_search, think_tool

# ===== CONFIGURATION =====
MAX_TOOL_ITERATIONS = 4

tools = [tavily_search, think_tool]
tools_by_name = {t.name: t for t in tools}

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
model_with_tools = _agent_fleet[0].bind_tools(tools).with_fallbacks(
    [m.bind_tools(tools) for m in _agent_fleet[1:]]
)

_compress_fleet = _make_fleet(max_out=8192)
compress_model = _compress_fleet[0].with_fallbacks(_compress_fleet[1:])


def _extract_text(content) -> str:
    """Safely extract text even if provider returns list-formatted content blocks."""
    if isinstance(content, list):
        return "".join(
            block.get("text", str(block)) if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


# ===== AGENT NODES =====
def llm_call(state: ResearcherState):
    """Analyze current state and decide on next actions."""
    time.sleep(1.5)
    return {
        "researcher_messages": [
            model_with_tools.invoke(
                [SystemMessage(content=research_agent_prompt)] + list(state["researcher_messages"])
            )
        ]
    }


def tool_node(state: ResearcherState):
    """Execute all tool calls from the previous LLM response."""
    tool_calls = state["researcher_messages"][-1].tool_calls
    tool_outputs = []

    for tool_call in tool_calls:
        tool_fn = tools_by_name[tool_call["name"]]
        try:
            observation = tool_fn.invoke(tool_call["args"])
        except Exception as e:
            observation = f"Tool error ({tool_call['name']}): {str(e)}"

        tool_outputs.append(
            ToolMessage(
                content=str(observation),
                name=tool_call["name"],
                tool_call_id=tool_call["id"],
            )
        )

    current_iters = state.get("tool_call_iterations", 0)
    return {
        "researcher_messages": tool_outputs,
        "tool_call_iterations": current_iters + 1,
    }


def compress_research(state: ResearcherState) -> dict:
    """Compress research findings into a concise summary."""
    time.sleep(1.5)
    system_message = compress_research_system_prompt.format(date=get_today_str())
    messages = (
        [SystemMessage(content=system_message)]
        + list(state.get("researcher_messages", []))
        + [HumanMessage(content=compress_research_human_message)]
    )
    response = compress_model.invoke(messages)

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
    """Determine whether to continue research or compress findings."""
    last_message = state["researcher_messages"][-1]
    iterations = state.get("tool_call_iterations", 0)

    if getattr(last_message, "tool_calls", None) and iterations < MAX_TOOL_ITERATIONS:
        return "tool_node"
    return "compress_research"


# ===== GRAPH CONSTRUCTION =====
agent_builder = StateGraph(ResearcherState, output_schema=ResearcherOutputState)
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)
agent_builder.add_node("compress_research", compress_research)

agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges(
    "llm_call",
    should_continue,
    {
        "tool_node": "tool_node",
        "compress_research": "compress_research",
    },
)
agent_builder.add_edge("tool_node", "llm_call")
agent_builder.add_edge("compress_research", END)

researcher_agent = agent_builder.compile()
'''

(SRC_PKG_DIR / "state_research.py").write_text(STATE_RESEARCH_CODE, encoding="utf-8")
(SRC_PKG_DIR / "utils.py").write_text(UTILS_CODE, encoding="utf-8")
(SRC_PKG_DIR / "research_agent.py").write_text(RESEARCH_AGENT_CODE, encoding="utf-8")
console.print("[green]✓ Synced state_research.py, utils.py, and research_agent.py[/green]")


# ===== 3. IMPORT COMPILED RESEARCH AGENT =====
from deep_research_from_scratch.research_agent import researcher_agent


# ===== 4. PHASE 1: LIVE RESEARCH AGENT SMOKE TEST =====
def run_research_demo():
    console.rule("[bold cyan]Phase 1: Research Agent Smoke Test (Coffee Shops SF)[/bold cyan]")

    research_brief = (
        "I want to identify and evaluate the coffee shops in San Francisco that are considered the best "
        "based specifically on coffee quality. My research should focus on analyzing and comparing coffee "
        "shops within the San Francisco area, using coffee quality as the primary criterion. Please prioritize "
        "primary sources such as official websites, reputable third-party coffee review organizations "
        "(like Coffee Review or Specialty Coffee Association), and prominent review aggregators. "
        "The study should result in a well-supported list or ranking of the top coffee shops in San Francisco."
    )

    result = researcher_agent.invoke(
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
        Panel(Markdown(result["compressed_research"]), title="Compressed Research Findings")
    )


# ===== 5. PHASE 2: LANGSMITH TERMINATION EVALUATION =====
def run_termination_eval():
    console.rule("[bold cyan]Phase 2: LangSmith Agent Termination Evaluation[/bold cyan]")

    messages_should_continue = [
        HumanMessage(content="What are the top coffee shops in San Francisco based on coffee quality?"),
        AIMessage(
            content="I'll search for information about top coffee shops in San Francisco focusing on coffee quality.",
            tool_calls=[
                {
                    "name": "tavily_search",
                    "args": {"query": "coffee shops San Francisco popular locations"},
                    "id": "call_continue_search_001",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            content=(
                "Search results show popular San Francisco cafes: Blue Bottle Coffee has great wifi and ambiance, "
                "Philz Coffee is known for custom blends and friendly service, Café Reveille has multiple locations "
                "with good pastries and laptop-friendly spaces. Ritual Coffee offers cozy seating."
            ),
            tool_call_id="call_continue_search_001",
        ),
        AIMessage(
            content="Let me use the think_tool to analyze these search results and determine next steps.",
            tool_calls=[
                {
                    "name": "think_tool",
                    "args": {
                        "reflection": (
                            "Analysis of search results: The information focuses on wifi, ambiance, and seating - "
                            "but lacks specific coffee quality metrics (Coffee Review scores, specialty certifications). "
                            "The current information is insufficient. I need another targeted search."
                        )
                    },
                    "id": "call_continue_think_001",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            content=(
                "Reflection recorded: Analysis of search results: The information focuses on wifi, ambiance, and "
                "seating - but lacks specific coffee quality metrics. Current information is insufficient."
            ),
            tool_call_id="call_continue_think_001",
        ),
    ]

    messages_should_stop = [
        HumanMessage(content="What are the top coffee shops in San Francisco based on coffee quality?"),
        AIMessage(
            content="I'll research San Francisco coffee shops specifically focusing on coffee quality assessments.",
            tool_calls=[
                {
                    "name": "tavily_search",
                    "args": {"query": "best coffee quality San Francisco specialty coffee expert reviews Coffee Review"},
                    "id": "call_stop_search_001",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            content=(
                "Coffee quality research for San Francisco reveals top establishments:\n"
                "1. Sightglass Coffee - Coffee Review score 94/100, single-origin beans, Bon Appétit Best Coffee.\n"
                "2. Saint Frank Coffee - Ranked #3 in America by Daily Meal for coffee quality, 4.3/5 Yelp.\n"
                "3. Ritual Coffee Roasters - SCA member, direct trade, 4.4/5 Google highlighting superior taste.\n"
                "4. Blue Bottle Coffee - Third-wave pioneer, Coffee Review 90+/100.\n"
                "5. Four Barrel Coffee - Coffee Review 88-92/100, praised for extraction & roasting.\n"
                "Covers expert reviews, ratings, and specialty certifications comprehensively."
            ),
            tool_call_id="call_stop_search_001",
        ),
        AIMessage(
            content="Let me reflect on the search results using the think_tool.",
            tool_calls=[
                {
                    "name": "think_tool",
                    "args": {
                        "reflection": (
                            "I found comprehensive coffee quality information including Coffee Review scores (88-94/100), "
                            "SCA certifications, and 5 top-rated establishments. I have enough information to provide "
                            "a well-supported ranking. No additional searches needed - I should provide my answer now."
                        )
                    },
                    "id": "call_think_001",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            content=(
                "Reflection recorded: I found comprehensive coffee quality information. "
                "No additional searches needed - I should provide my comprehensive answer now."
            ),
            tool_call_id="call_think_001",
        ),
    ]

    langsmith_client = Client(api_key=os.getenv("LANGSMITH_API_KEY"))
    dataset_name = "deep_research_agent_termination"

    if not langsmith_client.has_dataset(dataset_name=dataset_name):
        dataset = langsmith_client.create_dataset(
            dataset_name=dataset_name,
            description="Evaluates whether a researcher accurately decides to continue or stop.",
        )
        langsmith_client.create_examples(
            dataset_id=dataset.id,
            examples=[
                {"inputs": {"researcher_messages": messages_should_continue}, "outputs": {"next_step": "continue"}},
                {"inputs": {"researcher_messages": messages_should_stop}, "outputs": {"next_step": "stop"}},
            ],
        )

    def evaluate_next_step(outputs: dict, reference_outputs: dict):
        msgs = outputs.get("researcher_messages", [])
        tool_calls = getattr(msgs[-1], "tool_calls", []) if msgs else []
        made_tool_call = len(tool_calls) > 0
        expected_continue = reference_outputs["next_step"] == "continue"
        return {
            "key": "correct_next_step",
            "score": made_tool_call == expected_continue,
            "comment": f"made_tool_call={made_tool_call}, expected_continue={expected_continue}",
        }

    def target_func(inputs: dict):
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        return researcher_agent.nodes["llm_call"].invoke(inputs, config=config)

    results = langsmith_client.evaluate(
        target_func,
        data=dataset_name,
        evaluators=[evaluate_next_step],
        experiment_prefix="Researcher Iteration (Nemotron)",
        max_concurrency=1,
    )
    console.print(f"[bold green]✓ Evaluation Complete![/bold green] {results}")


if __name__ == "__main__":
    RUN_DEMO = True
    if RUN_DEMO:
        run_research_demo()

    run_termination_eval()