from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class ToolCall(BaseModel):
    tool: str
    args: dict[str, Any]
    result: str
    cached: bool = False
    latency_ms: float = 0.0


class AgentState(TypedDict, total=False):
    """LangGraph state for the agent."""
    repo_id: str
    repo_revision: str
    question: str
    messages: list[dict[str, Any]]
    tool_calls: list[dict]
    tool_cache: dict[str, str]
    duplicate_tool_calls: int
    token_usage: dict[str, int]
    final_answer: str
    iteration: int
    on_tool_call: Any


class AgentResponse(BaseModel):
    answer: str
    tool_calls: list[ToolCall]
    repo_id: str
    question: str
    iterations: int
    trace_id: str = ""
    repo_revision: str = ""
    duplicate_tool_calls: int = 0
    latency_ms: float = 0.0
    token_usage: dict[str, int] = Field(default_factory=dict)
    cited_files: list[str] = Field(default_factory=list)
