# agent.py
#
# Your design studio's agent. Each lab adds to this file: look for the TODOs.
from managed_deepagents import define_deep_agent

from middleware.brand_lint import brand_lint
from tools.brand import get_brand
from tools.slack_tools import publish_design
from tools.layout import wrap_text

from langchain.agents.middleware import ModelFallbackMiddleware

fallback = ModelFallbackMiddleware(
    "google_genai:gemini-3.5-flash",
    "google_genai:gemini-3.6-flash",
    "google_genai:gemini-3.7-flash",
    "google_genai:gemini-3.8-flash",
)

# TODO (Lab 2): import get_weekly_metrics from tools/data.py.
# TODO (Lab 3): import choose_concept from tools/slack_tools.py.

agent = define_deep_agent(
    name="design-studio",
    model="google_genai:gemini-3.5-flash",
    tools=[get_brand, publish_design, wrap_text],
    interrupt_on={"publish_design": True},
    middleware=[brand_lint, fallback],
    subagents=[
        {
        "name": "critic",
        "description": "Reviews a finished design SVG against brand guidelines and returns at most five concrete fixes.",
        "system_prompt": (
            "You are a strict brand critic for Metro Motors. Read the design SVG using read_file, "
            "call get_brand to verify colors and fonts, and check it against the brand-guidelines skill. "
            "Return at most 5 concrete, actionable fixes if anything is off-brand or poorly laid out. "
            "If it looks great, say so."
        ),
        "tools": [get_brand],
        "skills": ["skills/brand-guidelines/"],
    },
     ],
)