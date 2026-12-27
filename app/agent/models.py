from __future__ import annotations

from typing import Any

from pydantic import BaseModel
from typing_extensions import TypedDict


class ToolCall(BaseModel):
    tool: str
    args: dict[str, Any]
    result: str


class AgentState(TypedDict):
    """LangGraph state for the agent."""
    repo_id: str
    question: str
    messages: list[dict[str, str]]
    tool_calls: list[dict]
    final_answer: str
    iteration: int
    on_tool_call: Any


class AgentResponse(BaseModel):
    answer: str
    tool_calls: list[ToolCall]
    repo_id: str
    question: str
    iterations: int
