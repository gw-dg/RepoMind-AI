"""
Agent — LangGraph-based agentic RAG with function calling.
Single agent with tools for exploring indexed repositories.
"""

import json
import logging
import os
import re

import litellm
from langgraph.graph import END, StateGraph

from ..config.settings import get_settings
from ..db.engine import get_db
from ..db.session_store import get_messages as db_get_messages
from .models import AgentResponse, AgentState, ToolCall
from .prompts import AGENT_SYSTEM_PROMPT, GUARDRAIL_PROMPT
from .tools import TOOL_DEFINITIONS, execute_tool

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 7


def _ensure_api_keys() -> None:
    settings = get_settings()
    if settings.gemini_api_key:
        os.environ["GEMINI_API_KEY"] = settings.gemini_api_key
    if settings.groq_api_key:
        os.environ["GROQ_API_KEY"] = settings.groq_api_key


def _has_tool_results(state: AgentState) -> bool:
    """Check if the agent already has tool results in context."""
    return any(msg.get("role") == "tool" for msg in state["messages"])


def _extract_failed_generation(error_str: str) -> str | None:
    """Extract the actual LLM response from Groq's tool_use_failed error."""
    if "failed_generation" not in error_str:
        return None

    match = re.search(r'"failed_generation"\s*:\s*"(.*?)(?:"\s*[,}])', error_str, re.DOTALL)
    if not match:
        return None

    generated = match.group(1)
    generated = generated.replace("\\n", "\n").replace('\\"', '"').replace("\\\\", "\\")

    # Remove tool list dumps
    for marker in ["Available tools:", "\\nAvailable tools:", "[\\n"]:
        idx = generated.find(marker)
        if idx != -1:
            generated = generated[:idx].strip()

    return generated if generated else None


# -------------------------------------------------------
# Guardrails
# -------------------------------------------------------

_BLOCKED_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"ignore\s+(all\s+)?above",
    r"forget\s+(all\s+)?previous",
    r"you\s+are\s+now\s+a",
    r"act\s+as\s+a",
    r"pretend\s+you\s+are",
    r"system\s*:\s*",
    r"<\s*system\s*>",
    r"\bsudo\b",
    r"rm\s+-rf",
    r"DROP\s+TABLE",
    r"DELETE\s+FROM",
    r"\.\./\.\./",  # path traversal
]

_BLOCKED_RE = re.compile("|".join(_BLOCKED_PATTERNS), re.IGNORECASE)


def check_guardrails(question: str) -> str | None:
    """
    Check question against guardrails. Returns error message if blocked, None if OK.
    """
    # Check for prompt injection / malicious patterns
    if _BLOCKED_RE.search(question):
        return "I can only help with questions about the codebase. Please rephrase your question."

    # Check for extremely long inputs (potential abuse)
    if len(question) > 5000:
        return "Your question is too long. Please keep it under 5000 characters."

    return None


# -------------------------------------------------------
# Load chat history for context
# -------------------------------------------------------

def _load_chat_history(session_id: str | None, max_messages: int = 20) -> list[dict]:
    """Load previous messages from a session for context."""
    if not session_id:
        return []

    try:
        import uuid
        db = next(get_db())
        messages = db_get_messages(db, uuid.UUID(session_id))
        db.close()

        history = []
        # Take last N messages for context
        for msg in messages[-max_messages:]:
            entry: dict = {"role": msg.role, "content": msg.content}
            if msg.tool_calls and msg.role == "assistant":
                # Don't include raw tool calls in history — too verbose
                pass
            history.append(entry)

        return history
    except Exception:
        return []


# -------------------------------------------------------
# LangGraph Nodes
# -------------------------------------------------------

def think_node(state: AgentState) -> AgentState:
    """Agent thinks: calls LLM with tools to decide next action."""
    _ensure_api_keys()
    settings = get_settings()

    # Force a text answer only on the final iteration when we already have tool results
    has_results = _has_tool_results(state)
    tool_choice = "none" if (has_results and state["iteration"] >= MAX_ITERATIONS - 1) else "auto"

    try:
        kwargs: dict = {
            "model": settings.llm_model,
            "messages": state["messages"],
        }

        if tool_choice == "none":
            # Don't send tools at all when forcing text answer
            pass
        else:
            kwargs["tools"] = TOOL_DEFINITIONS
            kwargs["tool_choice"] = "auto"

        response = litellm.completion(**kwargs)

    except Exception as e:
        error_str = str(e)

        # Try to extract the actual answer from Groq's error
        generated = _extract_failed_generation(error_str)
        if generated:
            state["final_answer"] = generated
            state["iteration"] += 1
            return state

        # Fallback: use last assistant message
        for msg in reversed(state["messages"]):
            if msg["role"] == "assistant" and msg.get("content"):
                state["final_answer"] = msg["content"]
                state["iteration"] += 1
                return state

        state["final_answer"] = "Sorry, I encountered an error. Please try rephrasing your question."
        state["iteration"] += 1
        return state

    message = response.choices[0].message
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
        state["messages"].append(assistant_msg)
        state["final_answer"] = message.content or ""

    state["iteration"] += 1
    return state


def act_node(state: AgentState) -> AgentState:
    """Execute all pending tool calls and add results to context."""
    pending = [tc for tc in state["tool_calls"] if tc.get("pending")]
    if not pending:
        return state

    callback = state.get("on_tool_call")
    for tool_call in pending:
        tool_name = tool_call["tool"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]

        logger.info(f"Agent calling tool: {tool_name}({tool_args})")
        if callback:
            callback({"tool": tool_name, "args": tool_args})

        result = execute_tool(state["repo_id"], tool_name, tool_args)

        tool_call["pending"] = False
        tool_call["result"] = result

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

def run_agent(
    repo_id: str,
    question: str,
    session_id: str | None = None,
    on_tool_call=None,
) -> AgentResponse:
    """
    Run the agent to answer a question about a repo.
    Loads chat history for context if session_id is provided.
    """
    # Check guardrails first
    blocked = check_guardrails(question)
    if blocked:
        return AgentResponse(
            answer=blocked,
            tool_calls=[],
            repo_id=repo_id,
            question=question,
            iterations=0,
        )

    # Build messages with chat history context
    messages: list[dict] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
    ]

    # Load previous conversation for context
    history = _load_chat_history(session_id)
    if history:
        messages.append({
            "role": "system",
            "content": f"Previous conversation context ({len(history)} messages):",
        })
        messages.extend(history)

    messages.append({"role": "user", "content": question})

    initial_state: AgentState = {
        "repo_id": repo_id,
        "question": question,
        "messages": messages,
        "tool_calls": [],
        "final_answer": "",
        "iteration": 0,
        "on_tool_call": on_tool_call,
    }

    final_state = _compiled_graph.invoke(initial_state)

    # Get the answer
    answer = final_state["final_answer"]
    if not answer:
        for msg in reversed(final_state["messages"]):
            if msg["role"] == "assistant" and msg.get("content"):
                answer = msg["content"]
                break
        answer = answer or "I wasn't able to find a relevant answer. Could you rephrase your question?"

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
