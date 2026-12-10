"""Full Multi-Agent Research System (4-Cylinder Geo Metro Edition)."""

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
    findings = "\n".join(notes)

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
