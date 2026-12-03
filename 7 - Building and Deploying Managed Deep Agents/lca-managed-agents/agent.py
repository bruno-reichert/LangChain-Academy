from langchain_openai import ChatOpenAI
from managed_deepagents import define_deep_agent
import os

from middleware.brand_lint import brand_lint
from tools.brand import get_brand
from tools.data import get_weekly_metrics
from tools.layout import wrap_text
from tools.slack_tools import choose_concept, publish_design

model = ChatOpenAI(
    model="nvidia/nemotron-3-ultra-550b-a55b:free",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY", "missing-key"),
    max_retries=1,
    timeout=45,
)

critic = {
    "name": "critic",
    "description": "Reviews a finished design SVG against brand guidelines and returns at most five concrete fixes.",
    "system_prompt": (
        "You are a strict brand critic for Metro Motors. Read the design SVG using read_file, "
        "call get_brand to verify colors and fonts, and check it against the brand guidelines "
        "(Primary: #0D1B63, Accent: #40F27E, Background: #F4F1EA, Surface: #FFFFFF, Text: #1B1B1B, Muted: #5C6767. "
        "Headings: Archivo, Body: Inter). "
        "Return at most 5 concrete, actionable fixes if anything is off-brand or poorly laid out. "
        "If it looks great, say so."
    ),
    "tools": [get_brand],
    "mcp": [],
}

agent = define_deep_agent(
    name="design-studio",
    model=model,
    tools=[get_brand, publish_design, get_weekly_metrics, wrap_text, choose_concept],
    interrupt_on={"publish_design": True},
    middleware=[brand_lint],
    subagents=[critic],
)