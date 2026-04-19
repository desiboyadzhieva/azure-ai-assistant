"""
LangGraph ReAct agent: Reasoning + Acting in a loop.

How it works:
  1. LLM sees the user message and decides: answer directly OR call a tool
  2. If tool call → execute tool → feed result back to LLM
  3. Repeat until LLM produces a final answer (no tool call)

This pattern is called ReAct (Reason + Act) and is the foundation
of most production AI agents.
"""

import os
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage

from agents.tools import search_documentation, predict_equipment_failure, list_error_codes

load_dotenv()

TOOLS = [search_documentation, predict_equipment_failure, list_error_codes]

SYSTEM_PROMPT = """You are an expert AI assistant for cmpy CVD semiconductor equipment.
You help engineers with:
- Troubleshooting equipment errors
- Maintenance guidance
- Safety procedures
- Predicting equipment failure risk from sensor data

Always ground your answers in the documentation. When sensor values are provided,
use the predict_equipment_failure tool. For technical questions, use search_documentation."""


def build_agent():
    llm = AzureChatOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
        api_version="2024-12-01-preview",
        temperature=0,
    )
    return create_react_agent(llm, tools=TOOLS, state_modifier=SYSTEM_PROMPT)


agent = build_agent()


def run_agent(user_message: str) -> str:
    """Run a single turn and return the final text response."""
    result = agent.invoke({"messages": [HumanMessage(content=user_message)]})
    return result["messages"][-1].content


if __name__ == "__main__":
    # Quick smoke test
    response = run_agent(
        "The reactor is showing temperature 1250°C, pressure 45 mTorr, "
        "gas flow 800 sccm, and it's been 2200 hours since last maintenance. "
        "Should I be worried?"
    )
    print(response)
