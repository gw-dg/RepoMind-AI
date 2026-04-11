"""
Agent — LangGraph-based agentic RAG with function calling.
Single agent with tools for exploring indexed repositories.
"""

from __future__ import annotations

import json
import logging
import os

import litellm
from langgraph.graph import END, StateGraph

from ..config.settings import get_settings
from .models import AgentResponse, AgentState, ToolCall
from .prompts import AGENT_SYSTEM_PROMPT
from .tools import TOOL_DEFINITIONS, execute_tool

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 7


def _ensure_api_keys() -> None:
    settings = get_settings()
    if settings.gemini_api_key:
        os.environ["GEMINI_API_KEY"] = settings.gemini_api_key
    if settings.groq_api_key:
        os.environ["GROQ_API_KEY"] = settings.groq_api_key


# -------------------------------------------------------
# LangGraph Nodes
# -------------------------------------------------------

def think_node(state: AgentState) -> AgentState:
    """Agent thinks: calls LLM with tools to decide next action."""
    _ensure_api_keys()
    settings = get_settings()

    try:
        response = litellm.completion(
            model=settings.llm_model,
            messages=state["messages"],
            tools=TOOL_DEFINITIONS,
            tool_choice="auto",
        )
    except Exception as e:
        error_str = str(e)

        # Groq sometimes rejects valid responses with "tool_use_failed"
        # but includes the actual generation in "failed_generation"
        if "failed_generation" in error_str:
            import re
            match = re.search(r'"failed_generation"\s*:\s*"(.*?)(?:"\s*[,}])', error_str, re.DOTALL)
            if match:
                generated = match.group(1)
                # Unescape
                generated = generated.replace("\\n", "\n").replace('\\"', '"').replace("\\\\", "\\")
                # Remove the tool list dump if present
                if "Available tools:" in generated:
                    generated = generated[:generated.index("Available tools:")].strip()
                if generated:
                    state["final_answer"] = generated
                    state["iteration"] += 1
                    return state

        # Fallback: check previous assistant messages
        for msg in reversed(state["messages"]):
            if msg["role"] == "assistant" and msg.get("content"):
                state["final_answer"] = msg["content"]
                state["iteration"] += 1
                return state

        state["final_answer"] = f"Sorry, I encountered an error. Please try rephrasing your question."
        state["iteration"] += 1
        return state

    message = response.choices[0].message

    # Add the assistant message to history
    assistant_msg: dict = {"role": "assistant", "content": message.content or ""}

    # Check if the LLM wants to call tools
    if hasattr(message, "tool_calls") and message.tool_calls:
        assistant_msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in message.tool_calls
        ]
        state["messages"].append(assistant_msg)

        # Queue tool calls for execution
        for tc in message.tool_calls:
            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                args = {}

            state["tool_calls"].append({
                "id": tc.id,
                "tool": tc.function.name,
                "args": args,
                "pending": True,
            })
    else:
        # No tool calls — this is the final answer
        state["messages"].append(assistant_msg)
        state["final_answer"] = message.content or ""

    state["iteration"] += 1
    return state


def act_node(state: AgentState) -> AgentState:
    """Execute all pending tool calls and add results to context."""
    pending = [tc for tc in state["tool_calls"] if tc.get("pending")]
    if not pending:
        return state

    for tool_call in pending:
        tool_name = tool_call["tool"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]

        logger.info(f"Agent calling tool: {tool_name}({tool_args})")

        result = execute_tool(state["repo_id"], tool_name, tool_args)

        tool_call["pending"] = False
        tool_call["result"] = result

        # Add tool result in the format LLMs expect
        state["messages"].append({
            "role": "tool",
            "tool_call_id": tool_id,
            "content": result,
        })

    return state


def should_continue(state: AgentState) -> str:
    """Decide whether to continue thinking or end."""
    if state["final_answer"]:
        return "end"

    if state["iteration"] >= MAX_ITERATIONS:
        return "end"

    pending = [tc for tc in state["tool_calls"] if tc.get("pending")]
    if pending:
        return "act"

    return "think"


# -------------------------------------------------------
# Build the graph
# -------------------------------------------------------

def _build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("think", think_node)
    graph.add_node("act", act_node)

    graph.set_entry_point("think")

    graph.add_conditional_edges(
        "think",
        should_continue,
        {"act": "act", "think": "think", "end": END},
    )

    graph.add_conditional_edges(
        "act",
        should_continue,
        {"think": "think", "act": "act", "end": END},
    )

    return graph


_compiled_graph = _build_graph().compile()


# -------------------------------------------------------
# Public API
# -------------------------------------------------------

def run_agent(repo_id: str, question: str) -> AgentResponse:
    """
    Run the agent to answer a question about a repo.
    Uses function calling for reliable tool invocation.
    """
    initial_state: AgentState = {
        "repo_id": repo_id,
        "question": question,
        "messages": [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "tool_calls": [],
        "final_answer": "",
        "iteration": 0,
    }

    final_state = _compiled_graph.invoke(initial_state)

    # Get the answer
    answer = final_state["final_answer"]
    if not answer:
        for msg in reversed(final_state["messages"]):
            if msg["role"] == "assistant" and msg.get("content"):
                answer = msg["content"]
                break
        answer = answer or "I was unable to find an answer."

    # Build tool call history
    tool_history = [
        ToolCall(
            tool=tc["tool"],
            args=tc["args"],
            result=tc.get("result", ""),
        )
        for tc in final_state["tool_calls"]
        if not tc.get("pending")
    ]

    return AgentResponse(
        answer=answer,
        tool_calls=tool_history,
        repo_id=repo_id,
        question=question,
        iterations=final_state["iteration"],
    )
