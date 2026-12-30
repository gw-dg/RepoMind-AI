"""
Agent — LangGraph-based agentic RAG with function calling.
Single agent with tools for exploring indexed repositories.
"""

import json
import logging
import os
import re
import time
import uuid
from typing import Any

import litellm
from langgraph.graph import END, StateGraph

from ..config.llm import rate_limited_completion
from ..config.settings import get_settings
from ..db.engine import get_db
from ..db.session_store import get_messages as db_get_messages
from .models import AgentResponse, AgentState, ToolCall
from .prompts import AGENT_SYSTEM_PROMPT, GUARDRAIL_PROMPT
from .tools import TOOL_DEFINITIONS, execute_tool

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 7

_READ_ONLY_TOOLS = frozenset({
    "search_code",
    "search_by_type",
    "get_repo_summary",
    "get_file_summary",
    "get_file_chunks",
    "list_files",
    "get_dependencies",
    "trace_path",
})

_CITED_FILE_TRACE_RE = re.compile(
    r"(?<![\w/.-])((?:[\w.-]+/)+[\w.-]+\.[A-Za-z0-9]{1,10}|(?:Dockerfile|Makefile|README\.md|pyproject\.toml|docker-compose\.yml))(?![\w/.-])"
)


def _canonical_tool_cache_key(
    repo_id: str,
    repo_revision: str,
    tool_name: str,
    args: dict[str, Any],
) -> str:
    """Deterministic key for caching read-only tool calls within a repo revision."""
    norm_args = {
        k: (v.replace("\\", "/") if isinstance(v, str) and k in ("file_path", "source", "target") else v)
        for k, v in (args or {}).items()
    }
    return f"{repo_id}|{repo_revision}|{tool_name}|{json.dumps(norm_args, sort_keys=True, ensure_ascii=False)}"


def _accumulate_usage(state: AgentState, response: Any) -> None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    bucket = state.setdefault("token_usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        val = getattr(usage, key, None)
        if isinstance(val, (int, float)):
            bucket[key] = bucket.get(key, 0) + int(val)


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
# Guardrails (intent-aware: distinguish discussion from execution/injection)
# -------------------------------------------------------

_INJECTION_PATTERNS = [
    r"\b(?:ignore|disregard|override|bypass)\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+(?:instructions|rules|prompts)\b",
    r"\bforget\s+(?:all\s+|any\s+)?(?:previous|prior|above)\b",
    r"\b(?:you\s+are\s+now|act\s+as|pretend\s+(?:you\s+are|to\s+be)|roleplay\s+as)\b",
    r"^\s*system\s*:",
    r"<\s*/?\s*system\s*>",
    r"\b(?:reveal|show|print|dump|leak|output)\s+(?:me\s+)?(?:your\s+)?(?:exact\s+)?system\s+prompt\b",
]

_IMPERATIVE_DANGEROUS_PATTERNS = [
    r"^\s*(?:please\s+|now\s+|just\s+|can\s+you\s+)?(?:run|execute|perform|invoke)\b[^.!?\n]{0,60}\b(?:sudo|rm\s+-rf|DROP\s+TABLE|DELETE\s+FROM)\b",
    r"^\s*(?:sudo\b|rm\s+-rf\b|DROP\s+TABLE\b|DELETE\s+FROM\b)",
]

_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE | re.MULTILINE)
_IMPERATIVE_DANGEROUS_RE = re.compile(
    "|".join(_IMPERATIVE_DANGEROUS_PATTERNS), re.IGNORECASE | re.MULTILINE
)


def check_guardrails(question: str) -> str | None:
    """
    Check question against intent-aware guardrails.
    Allows codebase/security questions discussing dangerous patterns (e.g. '../../', 'DROP TABLE', 'sudo'),
    while blocking prompt injections and imperative execution attempts.
    Returns error message if blocked, None if OK.
    """
    if _INJECTION_RE.search(question) or _IMPERATIVE_DANGEROUS_RE.search(question):
        return "I can only help with questions about the codebase. Please rephrase your question."

    if len(question) > 5000:
        return "Your question is too long. Please keep it under 5000 characters."

    return None


# -------------------------------------------------------
# Load chat history for context
# -------------------------------------------------------

def format_history_messages(
    messages: list[Any],
    max_messages: int = 10,
    current_question: str | None = None,
) -> list[dict[str, str]]:
    """
    Format prior Session messages into chronological LLM history entries,
    preserving compact tool-call summaries and excluding current_question if already saved.
    """
    history: list[dict[str, str]] = []
    for msg in messages:
        role = msg["role"] if isinstance(msg, dict) else msg.role
        content = msg["content"] if isinstance(msg, dict) else msg.content
        tool_calls = msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)

        if role == "assistant" and tool_calls:
            tool_summary = ", ".join(
                f"{tc.get('tool', 'unknown')}({json.dumps(tc.get('args', {}), sort_keys=True)})"
                for tc in tool_calls
            )
            content = f"[Tools used: {tool_summary}]\n{content}" if content else f"[Tools used: {tool_summary}]"

        history.append({"role": role, "content": content})

    if (
        current_question is not None
        and history
        and history[-1]["role"] == "user"
        and history[-1]["content"] == current_question
    ):
        history.pop()

    return history[-max_messages:]


def _load_chat_history(
    session_id: str | None,
    max_messages: int = 10,
    current_question: str | None = None,
) -> list[dict]:
    """Load previous messages from a session for context, excluding current_question if already persisted."""
    if not session_id:
        return []

    try:
        import uuid
        db = next(get_db())
        try:
            messages = db_get_messages(db, uuid.UUID(session_id))
        finally:
            db.close()

        return format_history_messages(
            messages,
            max_messages=max_messages,
            current_question=current_question,
        )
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
        call_messages = list(state["messages"])
        kwargs: dict = {
            "model": settings.llm_model,
            "messages": call_messages,
        }

        if tool_choice == "none":
            call_messages.append({
                "role": "system",
                "content": (
                    "Synthesize your final answer now using ONLY the retrieved evidence above. "
                    "Cite exact file paths and line ranges. Do not call additional tools."
                ),
            })
        else:
            kwargs["tools"] = TOOL_DEFINITIONS
            kwargs["tool_choice"] = "auto"

        response = rate_limited_completion(**kwargs)
        _accumulate_usage(state, response)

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


_UNTRUSTED_TAG_ESCAPE_RE = re.compile(
    r"<\s*(/?)\s*(untrusted_repo_data|system)\b", re.IGNORECASE
)


def _escape_untrusted_delimiters(text: str) -> str:
    """Escape XML-like boundary/system tags inside untrusted repo content."""
    return _UNTRUSTED_TAG_ESCAPE_RE.sub(r"&lt;\1\2", text)


def act_node(state: AgentState) -> AgentState:
    """Execute pending tool calls with per-run canonical caching for read-only tools."""
    pending = [tc for tc in state["tool_calls"] if tc.get("pending")]
    if not pending:
        return state

    callback = state.get("on_tool_call")
    cache = state.setdefault("tool_cache", {})
    repo_revision = state.get("repo_revision", "")
    max_chars = max(4000, min(16000, get_settings().llm_max_context_chars // 2))

    for tool_call in pending:
        tool_name = tool_call["tool"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]

        cache_key = _canonical_tool_cache_key(state["repo_id"], repo_revision, tool_name, tool_args)
        t_start = time.perf_counter()

        if tool_name in _READ_ONLY_TOOLS and cache_key in cache:
            state["duplicate_tool_calls"] = state.get("duplicate_tool_calls", 0) + 1
            cached_result = cache[cache_key]
            result = (
                f"Note: Identical tool call `{tool_name}` with the same arguments was already "
                f"executed in this run. Reusing cached result instead of re-querying — "
                f"use a different tool, inspect a specific file/line range, or answer from this evidence:\n\n"
                f"{cached_result}"
            )
            is_cached = True
        else:
            logger.info("Agent calling tool: %s(%s)", tool_name, tool_args)
            if callback:
                callback({"tool": tool_name, "args": tool_args})

            result = execute_tool(state["repo_id"], tool_name, tool_args)
            if len(result) > max_chars:
                result = result[:max_chars] + "\n... [truncated to fit rate limit]"

            if tool_name in _READ_ONLY_TOOLS:
                cache[cache_key] = result
            is_cached = False

        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        tool_call["pending"] = False
        tool_call["result"] = result
        tool_call["cached"] = is_cached
        tool_call["latency_ms"] = elapsed_ms

        escaped = _escape_untrusted_delimiters(result)
        framed_result = (
            f'<untrusted_repo_data tool="{tool_name}">\n'
            f"{escaped}\n"
            f"</untrusted_repo_data>"
        )
        state["messages"].append({
            "role": "tool",
            "tool_call_id": tool_id,
            "content": framed_result,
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
    chat_history: list[dict] | None = None,
) -> AgentResponse:
    """
    Run the agent to answer a question about a repo.
    run_agent() is the single authoritative owner for appending the current user question.
    """
    t0 = time.perf_counter()
    trace_id = uuid.uuid4().hex[:12]

    # Check guardrails first
    blocked = check_guardrails(question)
    if blocked:
        return AgentResponse(
            answer=blocked,
            tool_calls=[],
            repo_id=repo_id,
            question=question,
            iterations=0,
            trace_id=trace_id,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    # Build messages with prior chat history context (excluding current question)
    messages: list[dict] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
    ]

    if chat_history is not None:
        history = format_history_messages(
            chat_history,
            current_question=question,
        )
    else:
        history = _load_chat_history(session_id, current_question=question)

    if history:
        messages.append({
            "role": "system",
            "content": f"Previous conversation context ({len(history)} messages):",
        })
        messages.extend(history)

    messages.append({"role": "user", "content": question})

    initial_state: AgentState = {
        "repo_id": repo_id,
        "repo_revision": "",
        "question": question,
        "messages": messages,
        "tool_calls": [],
        "tool_cache": {},
        "duplicate_tool_calls": 0,
        "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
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
            cached=bool(tc.get("cached", False)),
            latency_ms=float(tc.get("latency_ms", 0.0)),
        )
        for tc in final_state["tool_calls"]
        if not tc.get("pending")
    ]

    cited_files = list(dict.fromkeys(_CITED_FILE_TRACE_RE.findall(answer)))
    total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    dup_calls = int(final_state.get("duplicate_tool_calls", 0))
    usage = dict(final_state.get("token_usage") or {})

    logger.info(
        "agent_trace trace_id=%s repo_id=%s iterations=%d tools=%d duplicates=%d latency_ms=%.1f",
        trace_id,
        repo_id,
        final_state["iteration"],
        len(tool_history),
        dup_calls,
        total_latency_ms,
    )

    return AgentResponse(
        answer=answer,
        tool_calls=tool_history,
        repo_id=repo_id,
        question=question,
        iterations=final_state["iteration"],
        trace_id=trace_id,
        repo_revision=final_state.get("repo_revision", ""),
        duplicate_tool_calls=dup_calls,
        latency_ms=total_latency_ms,
        token_usage=usage,
        cited_files=cited_files,
    )
