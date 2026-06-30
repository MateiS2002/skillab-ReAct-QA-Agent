import sys
from typing import Any

from dotenv import load_dotenv
from fastmcp import FastMCP
from pydantic import ValidationError

load_dotenv()

from mcp_agents import run_data_analyst_agent, run_orchestrator_agent
from mcp_guardrails import (
    AgentQueryInput,
    AgentToolOutput,
    GuardrailError,
    validate_safe_query,
)


mcp = FastMCP("skilllab-agent-server")


def _blocked_output(error: Exception) -> dict[str, Any]:
    return AgentToolOutput(
        status="blocked",
        answer=None,
        error=str(error),
        metadata={"guardrail": "input_validation"},
    ).model_dump()


def _failed_output(error: Exception) -> dict[str, Any]:
    return AgentToolOutput(
        status="failed",
        answer=None,
        error=str(error),
        metadata={"exception_type": type(error).__name__},
    ).model_dump()


def _validate_input(query: str, session_id: str = "mcp-default") -> AgentQueryInput:
    input_data = AgentQueryInput(query=query, session_id=session_id)
    validate_safe_query(input_data)
    return input_data


@mcp.tool
def data_analyst_agent(query: str) -> dict[str, Any]:
    """
    Run the SkillLab Data Reader agent for document, CSV, or SQL-style questions.

    Use this tool when the user asks a direct data question and does not need
    conversation memory or full supervisor orchestration.
    """
    try:
        input_data = _validate_input(query)
    except (ValidationError, GuardrailError) as error:
        return _blocked_output(error)

    try:
        result = run_data_analyst_agent(input_data.query)
        return AgentToolOutput(**result).model_dump()
    except Exception as error:
        return _failed_output(error)


@mcp.tool
def orchestrator_agent(query: str, session_id: str = "mcp-default") -> dict[str, Any]:
    """
    Run the full SkillLab LangGraph Supervisor agent.

    Use this tool when the user may need intent routing, conversation memory,
    RAG/CSV worker delegation, or final answer synthesis.
    """
    try:
        input_data = _validate_input(query, session_id)
    except (ValidationError, GuardrailError) as error:
        return _blocked_output(error)

    try:
        result = run_orchestrator_agent(
            input_data.query,
            session_id=input_data.session_id,
        )
        return AgentToolOutput(**result).model_dump()
    except Exception as error:
        return _failed_output(error)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "http":
        print("Starting SkillLab MCP server on http://127.0.0.1:8000")
        mcp.run(transport="http", host="127.0.0.1", port=8000)
    else:
        mcp.run()
