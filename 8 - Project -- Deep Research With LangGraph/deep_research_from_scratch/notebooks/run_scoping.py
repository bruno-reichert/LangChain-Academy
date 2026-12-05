"""Standalone Clean Runner for Module 2: Research Scoping (Gemini Edition)."""

import os
import sys
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langsmith import Client
from pydantic import BaseModel, Field
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

# ===== 1. ENVIRONMENT & PATH RESOLUTION =====
load_dotenv()
console = Console()

MODEL_NAME = "gemini-3.5-flash-lite"  # Swap to "gemini-3.5-flash" if needed
GEMINI_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not GEMINI_KEY:
    raise RuntimeError("Missing GEMINI_API_KEY or GOOGLE_API_KEY in .env!")

# Rate-limit cushion for Gemini Free Tier (adjust down if paid/higher RPM)
RPM_SLEEP_SECONDS = 4.0

# Resolve src/deep_research_from_scratch cleanly from root or notebooks/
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


# ===== 2. WRITE CLEAN SRC MODULES (REPLACES %%writefile) =====
STATE_SCOPE_CODE = '''"""State Definitions and Pydantic Schemas for Research Scoping."""

import operator
from typing_extensions import Annotated, Optional, Sequence

from langchain_core.messages import BaseMessage
from langgraph.graph import MessagesState
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class AgentInputState(MessagesState):
    """Input state for the full agent - only contains messages from user input."""
    pass


class AgentState(MessagesState):
    """Main state for the full multi-agent research system."""

    research_brief: Optional[str] = None
    supervisor_messages: Annotated[Sequence[BaseMessage], add_messages] = []
    raw_notes: Annotated[list[str], operator.add] = []
    notes: Annotated[list[str], operator.add] = []
    final_report: str = ""


class ClarifyWithUser(BaseModel):
    """Schema for user clarification decision and questions."""

    need_clarification: bool = Field(
        description="Whether the user needs to be asked a clarifying question.",
    )
    question: str = Field(
        description="A question to ask the user to clarify the report scope",
    )
    verification: str = Field(
        description="Verify message that we will start research after the user has provided the necessary information.",
    )


class ResearchQuestion(BaseModel):
    """Schema for structured research brief generation."""

    research_brief: str = Field(
        description="A research question that will be used to guide the research.",
    )
'''

RESEARCH_AGENT_SCOPE_CODE = f'''"""User Clarification and Research Brief Generation."""

import os
from datetime import datetime
from typing_extensions import Literal

from langchain_core.messages import AIMessage, HumanMessage, get_buffer_string
from langchain_google_genai import ChatGoogleGenerativeAI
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


def get_model() -> ChatGoogleGenerativeAI:
    """Initialize Gemini model with fast-fail retries."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    return ChatGoogleGenerativeAI(
        model="{MODEL_NAME}",
        api_key=api_key,
        temperature=0.0,
        max_retries=1,
        timeout=45,
    )


model = get_model()


def clarify_with_user(state: AgentState) -> Command[Literal["write_research_brief", "__end__"]]:
    """Determine if the user's request contains sufficient information to proceed."""
    structured_output_model = model.with_structured_output(ClarifyWithUser)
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
            update={{"messages": [AIMessage(content=response.question)]}},
        )
    return Command(
        goto="write_research_brief",
        update={{"messages": [AIMessage(content=response.verification)]}},
    )


def write_research_brief(state: AgentState):
    """Transform the conversation history into a comprehensive research brief."""
    structured_output_model = model.with_structured_output(ResearchQuestion)
    response = structured_output_model.invoke([
        HumanMessage(
            content=transform_messages_into_research_topic_prompt.format(
                messages=get_buffer_string(state.get("messages", [])),
                date=get_today_str(),
            )
        )
    ])

    return {{
        "research_brief": response.research_brief,
        "supervisor_messages": [HumanMessage(content=f"{{response.research_brief}}.")],
    }}


deep_researcher_builder = StateGraph(AgentState, input_schema=AgentInputState)
deep_researcher_builder.add_node("clarify_with_user", clarify_with_user)
deep_researcher_builder.add_node("write_research_brief", write_research_brief)
deep_researcher_builder.add_edge(START, "clarify_with_user")
deep_researcher_builder.add_edge("write_research_brief", END)

scope_research = deep_researcher_builder.compile()
'''

(SRC_PKG_DIR / "state_scope.py").write_text(STATE_SCOPE_CODE, encoding="utf-8")
(SRC_PKG_DIR / "research_agent_scope.py").write_text(RESEARCH_AGENT_SCOPE_CODE, encoding="utf-8")
console.print(f"[green]✓ Synced src/ modules using {MODEL_NAME}[/green]")


# ===== 3. IMPORT GENERATED GRAPH & PROMPTS =====
from deep_research_from_scratch.prompts import (
    BRIEF_CRITERIA_PROMPT,
    BRIEF_HALLUCINATION_PROMPT,
)
from deep_research_from_scratch.research_agent_scope import deep_researcher_builder

checkpointer = InMemorySaver()
scope = deep_researcher_builder.compile(checkpointer=checkpointer)


# ===== 4. QUICK SMOKE TEST (COFFEE SHOPS) =====
def run_coffee_demo():
    console.rule("[bold cyan]Phase 1: Interactive Scoping Smoke Test[/bold cyan]")
    thread = {"configurable": {"thread_id": str(uuid.uuid4())}}

    turns = [
        "I want to research the best coffee shops in San Francisco.",
        "Let's examine coffee quality, specifically top 5 specialty third-wave shops city-wide, any budget, no dietary preferences.",
    ]

    result = {}
    for msg in turns:
        console.print(f"\n[bold blue]Human:[/bold blue] {msg}")
        result = scope.invoke({"messages": [HumanMessage(content=msg)]}, config=thread)
        console.print(f"[bold green]AI:[/bold green] {result['messages'][-1].content}")
        if result.get("research_brief"):
            break
        time.sleep(RPM_SLEEP_SECONDS)

    if result.get("research_brief"):
        console.print(Panel(Markdown(result["research_brief"]), title="Generated Research Brief"))
    else:
        console.print("[yellow]Agent asked another clarification question (brief not yet generated).[/yellow]")


# ===== 5. LANGSMITH EVALUATION =====
class Criteria(BaseModel):
    """Individual success criteria evaluation result."""

    criteria_text: str = Field(
        description="The specific success criteria being evaluated"
    )
    reasoning: str = Field(
        description="Detailed explanation of why this criteria is or isn't captured in the research brief"
    )
    is_captured: bool = Field(
        description="Whether this specific criteria is adequately captured (True) or missing (False)"
    )


class NoAssumptions(BaseModel):
    """Evaluation model for checking if research brief makes unwarranted assumptions."""

    no_assumptions: bool = Field(
        description="True if brief only includes explicitly stated info, False if it makes assumptions."
    )
    reasoning: str = Field(
        description="Detailed explanation of the evaluation decision."
    )


def get_eval_model() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        api_key=GEMINI_KEY,
        temperature=0.0,
        max_retries=1,
        timeout=45,
    )


def evaluate_success_criteria(outputs: dict, reference_outputs: dict):
    research_brief = outputs.get("research_brief")
    if not research_brief:
        return {
            "key": "success_criteria_score",
            "score": 0.0,
            "comment": "No research brief was generated (agent asked for clarification).",
        }

    success_criteria = reference_outputs["criteria"]
    structured_output_model = get_eval_model().with_structured_output(Criteria)

    individual_evaluations = []
    for criterion in success_criteria:
        time.sleep(RPM_SLEEP_SECONDS)
        res = structured_output_model.invoke([
            HumanMessage(
                content=BRIEF_CRITERIA_PROMPT.format(
                    research_brief=research_brief,
                    criterion=criterion,
                )
            )
        ])
        individual_evaluations.append(
            Criteria(
                reasoning=res.reasoning,
                criteria_text=criterion,
                is_captured=res.is_captured,
            )
        )

    captured_count = sum(1 for e in individual_evaluations if e.is_captured)
    total_count = len(individual_evaluations)

    return {
        "key": "success_criteria_score",
        "score": captured_count / total_count if total_count > 0 else 0.0,
        "comment": f"Captured {captured_count}/{total_count} criteria",
        "extra": {
            "individual_evaluations": [
                {
                    "criteria": e.criteria_text,
                    "captured": e.is_captured,
                    "reasoning": e.reasoning,
                }
                for e in individual_evaluations
            ]
        },
    }


def evaluate_no_assumptions(outputs: dict, reference_outputs: dict):
    research_brief = outputs.get("research_brief")
    if not research_brief:
        return {
            "key": "no_assumptions_score",
            "score": False,
            "comment": "No research brief was generated to evaluate.",
        }

    success_criteria = reference_outputs["criteria"]
    structured_output_model = get_eval_model().with_structured_output(NoAssumptions)

    time.sleep(RPM_SLEEP_SECONDS)
    response = structured_output_model.invoke([
        HumanMessage(
            content=BRIEF_HALLUCINATION_PROMPT.format(
                research_brief=research_brief,
                success_criteria=str(success_criteria),
            )
        )
    ])

    return {
        "key": "no_assumptions_score",
        "score": response.no_assumptions,
        "comment": response.reasoning,
    }


def run_langsmith_evals():
    console.rule("[bold cyan]Phase 2: LangSmith Evaluation[/bold cyan]")

    conversation_1 = [
        HumanMessage(content="What's the best way to invest $50,000 for retirement?"),
        AIMessage(
            content=(
                "Could you please provide some additional information to tailor the investment advice for your $50,000 retirement goal? Specifically:\n"
                " Your current age or desired retirement age\n"
                " Your risk tolerance (low, medium, high)\n"
                " Any preferences for investment types (e.g., stocks, bonds, mutual funds, real estate)\n"
                " Whether you are investing through a tax-advantaged account (e.g., IRA, 401(k)) or a regular brokerage account\n"
                " This will help me provide more personalized and relevant suggestions."
            )
        ),
        HumanMessage(
            content="I'm 25 and I want to retire by 45. My risk tolerance is high right now but I think will decrease over time. I have heard that stocks and ETFs are a good choice, but I'm open to anything. And I already have a 401k, but this would just be through a regular brokerage account."
        ),
    ]

    conversation_2 = [
        HumanMessage(content="I am looking for an apartment in NYC, can you help me?"),
        AIMessage(
            content=(
                "Could you please specify your apartment preferences? For example:\n"
                " Desired neighborhoods or boroughs\n"
                " Number of bedrooms/bathrooms\n"
                " Budget range (monthly rent)\n"
                " Any amenities or must-have features\n"
                " Preferred move-in date\n"
                " This information will help me provide the most relevant apartment options in NYC."
            )
        ),
        HumanMessage(
            content="I'd prefer to live in Chelsea, Flatiron, or West Village. I'm looking for a 2 bed 2 bath, and I am looking for monthly rent below 7k. I'd like this to be a doorman building and have an in unit washer and dryer, but it's okay if there's no washer dryer. It's a plus if the building has a gym. And I'd like to move in in September 2027."
        ),
    ]

    criteria_1 = [
        "Current age is 25",
        "Desired retirement age is 45",
        "Current risk tolerance is high",
        "Interested in investing in stocks and ETFs",
        "Open to forms of investment beyond stocks and ETFs",
        "Investment account is a regular brokerage account",
    ]

    criteria_2 = [
        "Looking for a 2 bed 2 bath apartment in Chelsea, Flatiron, or West Village",
        "Monthly rent below 7k",
        "Should be in a doorman building",
        "Ideally have an in unit washer and dryer but not strict",
        "Ideally have a gym but not strict",
        "Move in date is September 2027",
    ]

    langsmith_client = Client(api_key=os.getenv("LANGSMITH_API_KEY"))
    dataset_name = "deep_research_scoping_v2"

    if not langsmith_client.has_dataset(dataset_name=dataset_name):
        dataset = langsmith_client.create_dataset(
            dataset_name=dataset_name,
            description="Measures the quality of research briefs generated from an input conversation",
        )
        langsmith_client.create_examples(
            dataset_id=dataset.id,
            examples=[
                {"inputs": {"messages": conversation_1}, "outputs": {"criteria": criteria_1}},
                {"inputs": {"messages": conversation_2}, "outputs": {"criteria": criteria_2}},
            ],
        )

    def target_func(inputs: dict):
        time.sleep(RPM_SLEEP_SECONDS)
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        return scope.invoke(inputs, config=config)

    results = langsmith_client.evaluate(
        target_func,
        data=dataset_name,
        evaluators=[evaluate_success_criteria, evaluate_no_assumptions],
        experiment_prefix="Deep Research Scoping (Gemini)",
        max_concurrency=1,
    )
    console.print(f"[bold green]✓ Evaluation Complete![/bold green] {results}")


if __name__ == "__main__":
    # Set to False if you want to skip the coffee test and save ~3 Gemini requests
    RUN_COFFEE_DEMO = True

    if RUN_COFFEE_DEMO:
        run_coffee_demo()

    run_langsmith_evals()