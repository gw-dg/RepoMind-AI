"""
Agent Tools — functions the agent can call to explore a repo.
Each tool takes repo_id + its own args, returns a string result.
"""

from __future__ import annotations

import json

from ..graph.models import DependencyGraph
from ..indexer.store import get_chunks_by_file, get_special_chunk
from ..retriever.retriever import retrieve


# -------------------------------------------------------
# Tool implementations
# -------------------------------------------------------

def search_code(repo_id: str, query: str) -> str:
    """Semantic search across all code chunks. Returns top 5 most relevant."""
    results = retrieve(query=query, repo_id=repo_id, top_k=5)
    if not results:
        return "No results found."

    output = []
    for i, r in enumerate(results, 1):
        output.append(
            f"[{i}] {r.file_path} — {r.element_type}: {r.name} "
            f"(L{r.start_line}-{r.end_line}, score: {r.score:.2f})\n{r.text}"
        )
    return "\n\n---\n\n".join(output)


def search_by_type(repo_id: str, element_type: str, query: str = "") -> str:
    """Search for specific element types: function, class, import, variable, file_overview."""
    search_query = query or element_type
    results = retrieve(
        query=search_query, repo_id=repo_id, top_k=10, element_type=element_type,
    )
    if not results:
        return f"No {element_type} elements found."

    output = []
    for i, r in enumerate(results, 1):
        parent_str = f" inside {r.parent}" if r.parent else ""
        output.append(
            f"[{i}] {r.file_path}: {r.name} (L{r.start_line}-{r.end_line}){parent_str}"
        )
    return "\n".join(output)


def get_repo_summary(repo_id: str) -> str:
    """Get the full architecture overview of the repository."""
    stored = get_special_chunk(repo_id, "repo_summary")
    if stored and stored.get("text"):
        data = json.loads(stored["text"])
        summary = data.get("summary", "")
        file_summaries = data.get("file_summaries", [])

        output = summary + "\n\n## File Summaries\n"
        for fs in file_summaries:
            output += f"\n**{fs['file_path']}**: {fs['summary']}"
        return output

    return "No repo summary available. The repo may not have been fully indexed."


def get_file_summary(repo_id: str, file_path: str) -> str:
    """Get a summary for a specific file."""
    file_path = file_path.replace("\\", "/")
    cache_name = f"file_summary:{file_path}"
    stored = get_special_chunk(repo_id, "file_summary", name=cache_name)
    if stored and stored.get("text"):
        data = json.loads(stored["text"])
        return (
            f"**{data['file_path']}** ({data['language']})\n{data['summary']}\n"
            f"Dependencies: {data['dependencies']}\nDependents: {data['dependents']}"
        )

    results = retrieve(query=f"file overview {file_path}", repo_id=repo_id, top_k=3)
    for r in results:
        if r.file_path.replace("\\", "/") == file_path and r.element_type == "file_overview":
            return r.text

    return f"No summary found for {file_path}."


def get_file_chunks(
    repo_id: str,
    file_path: str,
    start_line: int | None = None,
    end_line: int | None = None,
) -> str:
    """Get chunks for a specific file (optionally filtered to a line range)."""
    file_path = file_path.replace("\\", "/")
    file_results = get_chunks_by_file(
        repo_id,
        file_path,
        start_line=start_line,
        end_line=end_line,
    )

    if not file_results:
        return f"No chunks found for {file_path}."

    output = []
    for r in file_results:
        parent = r.get("parent")
        parent_str = f" inside {parent}" if parent else ""
        output.append(
            f"[{r.get('element_type', '')}] {r.get('name', '')} "
            f"(L{r.get('start_line', 0)}-{r.get('end_line', 0)}){parent_str}\n{r.get('text', '')}"
        )
    return "\n\n---\n\n".join(output)


def list_files(repo_id: str) -> str:
    """List all files in the repository."""
    stored = get_special_chunk(repo_id, "dependency_graph")
    if stored and stored.get("text"):
        data = json.loads(stored["text"])
        nodes = data.get("nodes", [])
        files = sorted({n.replace("\\", "/") for n in nodes if n and n.strip()})
        return f"Files ({len(files)}):\n" + "\n".join(f"  {f}" for f in files)

    return "No file list available."


def get_dependencies(repo_id: str, file_path: str) -> str:
    """Get what a file imports and who imports it."""
    file_path = file_path.replace("\\", "/")
    stored = get_special_chunk(repo_id, "dependency_graph")
    if not stored or not stored.get("text"):
        return "No dependency graph available."

    graph_data = json.loads(stored["text"])
    graph = DependencyGraph(**graph_data)

    deps = graph.adjacency.get(file_path, [])
    dependents = graph.reverse.get(file_path, [])

    output = f"**{file_path}**\n"
    output += f"Imports from: {', '.join(deps) if deps else 'nothing'}\n"
    output += f"Imported by: {', '.join(dependents) if dependents else 'nothing'}"
    return output


def trace_path(repo_id: str, source: str, target: str) -> str:
    """Find the import chain between two files."""
    source = source.replace("\\", "/")
    target = target.replace("\\", "/")
    stored = get_special_chunk(repo_id, "dependency_graph")
    if not stored or not stored.get("text"):
        return "No dependency graph available."

    graph_data = json.loads(stored["text"])
    graph = DependencyGraph(**graph_data)

    from ..graph.traversal import trace_path as _trace

    path = _trace(graph, source, target)
    if path is None:
        return f"No import path found from {source} to {target}."

    return f"Import chain ({len(path)-1} hops): {' → '.join(path)}"


# -------------------------------------------------------
# Tool definitions for LLM function calling
# -------------------------------------------------------

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Semantic search across all code chunks in the repo. Use for finding functions, classes, patterns, or any code-related query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to search for (e.g., 'authentication', 'database connection', 'login function')"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_by_type",
            "description": "Search for specific element types: function, class, import, variable, or file_overview. Use to list all functions, all classes, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_type": {"type": "string", "enum": ["function", "class", "import", "variable", "file_overview"], "description": "Type of code element to search for"},
                    "query": {"type": "string", "description": "Optional search query to filter results", "default": ""},
                },
                "required": ["element_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_repo_summary",
            "description": "Get the full architecture overview and file summaries of the repository. Use this FIRST for broad questions about the repo.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_file_summary",
            "description": "Get a detailed summary of a specific file including its purpose and dependencies.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Relative path to the file (e.g., 'app/main.py')"}
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_file_chunks",
            "description": "Get code chunks for a specific file — shows file structure and code, optionally sliced to a line range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Relative path to the file (e.g., 'app/main.py')"},
                    "start_line": {"type": "integer", "description": "Optional inclusive 1-based start line filter"},
                    "end_line": {"type": "integer", "description": "Optional inclusive 1-based end line filter"},
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all files in the repository. Use to understand the project structure.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_dependencies",
            "description": "Get what a file imports and which other files import it. Use to understand how files connect.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Relative path to the file (e.g., 'app/pipeline.py')"}
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "trace_path",
            "description": "Find the shortest import chain between two files. Use for flow-tracing questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "Starting file path"},
                    "target": {"type": "string", "description": "Target file path"},
                },
                "required": ["source", "target"],
            },
        },
    },
]

# Map tool names to their implementation functions
TOOL_FUNCTIONS: dict[str, callable] = {
    "search_code": search_code,
    "search_by_type": search_by_type,
    "get_repo_summary": get_repo_summary,
    "get_file_summary": get_file_summary,
    "get_file_chunks": get_file_chunks,
    "list_files": list_files,
    "get_dependencies": get_dependencies,
    "trace_path": trace_path,
}


def execute_tool(repo_id: str, tool_name: str, args: dict) -> str:
    """Execute a tool by name with given arguments."""
    fn = TOOL_FUNCTIONS.get(tool_name)
    if not fn:
        return f"Unknown tool: {tool_name}. Available: {list(TOOL_FUNCTIONS.keys())}"

    try:
        return fn(repo_id=repo_id, **args)
    except Exception as e:
        return f"Tool error: {e}"
