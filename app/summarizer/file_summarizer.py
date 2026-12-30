"""
File Summarizer — generates a one-paragraph summary per file
using its chunks + dependency context from the graph.
"""

from __future__ import annotations

import os

import litellm

from ..chunker.chunk_builder import Chunk
from ..config.llm import rate_limited_completion
from ..config.settings import get_settings
from ..graph.models import DependencyGraph
from ..graph.traversal import get_dependencies, get_dependents
from .models import FileSummary

_FILE_SUMMARY_PROMPT = """You are RepoMind. Summarize this source code file in one concise paragraph (3-5 sentences).

Include:
- What the file does (its purpose)
- Key functions/classes and what they do
- How it fits into the project (using the dependency info provided)

Do NOT list every function. Focus on the file's role and responsibility."""


def _build_file_context(
    file_path: str,
    chunks: list[Chunk],
    graph: DependencyGraph,
) -> str:
    """Build context for summarizing a file: its chunks + dependency info."""
    sections = []

    # Dependency context
    deps = get_dependencies(graph, file_path)
    dependents = get_dependents(graph, file_path)

    if deps:
        sections.append(f"This file imports from: {', '.join(deps)}")
    if dependents:
        sections.append(f"This file is imported by: {', '.join(dependents)}")

    sections.append("")

    # File chunks (skip file_overview to avoid redundancy, include actual code chunks)
    for chunk in chunks:
        if chunk.element_type == "file_overview":
            sections.append(chunk.text)
        else:
            # Include a compact version: type + name + first few lines
            code_preview = "\n".join(chunk.raw_code.split("\n")[:15])
            sections.append(f"[{chunk.element_type}] {chunk.name} (L{chunk.start_line}-{chunk.end_line}):\n{code_preview}")

    return "\n\n".join(sections)


def summarize_file(
    file_path: str,
    chunks: list[Chunk],
    graph: DependencyGraph,
) -> FileSummary:
    """
    Generate a summary for a single file.

    Args:
        file_path: Relative path of the file.
        chunks: All chunks belonging to this file.
        graph: Dependency graph for context.

    Returns:
        FileSummary with the generated summary.
    """
    settings = get_settings()
    if settings.gemini_api_key:
        os.environ["GEMINI_API_KEY"] = settings.gemini_api_key
    if settings.groq_api_key:
        os.environ["GROQ_API_KEY"] = settings.groq_api_key

    file_path = file_path.replace("\\", "/")
    context = _build_file_context(file_path, chunks, graph)
    language = chunks[0].language if chunks else "unknown"

    response = rate_limited_completion(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": _FILE_SUMMARY_PROMPT},
            {"role": "user", "content": f"File: {file_path}\n\n{context[:settings.llm_max_context_chars]}"},
        ],
    )

    summary = response.choices[0].message.content or ""

    return FileSummary(
        file_path=file_path,
        language=language,
        summary=summary.strip(),
        dependencies=get_dependencies(graph, file_path),
        dependents=get_dependents(graph, file_path),
    )
