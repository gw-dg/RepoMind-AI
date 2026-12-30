"""
Repo Summarizer — generates an architecture overview
from file summaries + the dependency graph structure.
"""

from __future__ import annotations

import os

import litellm

from ..chunker.chunk_builder import Chunk
from ..config.llm import rate_limited_completion
from ..config.settings import get_settings
from ..graph.models import DependencyGraph
from ..graph.traversal import get_dependencies, get_dependents
from .models import FileSummary, RepoSummary

# --- Multi-call approach (commented out) ---

# _REPO_SUMMARY_PROMPT = """You are RepoMind. Generate a concise architecture overview of this repository.
#
# Structure your response as:
# 1. **Purpose** — What the repo does (1-2 sentences)
# 2. **Architecture** — The main modules/layers and how they connect
# 3. **Key flows** — How data moves through the system (e.g., "request → handler → service → database")
#
# Use the file summaries and dependency graph below. Be specific — reference actual file names and modules.
# Keep it under 300 words."""
#
#
# def _build_repo_context(
#     file_summaries: list[FileSummary],
#     graph: DependencyGraph,
# ) -> str:
#     """Build context for repo summary: file summaries + graph structure."""
#     sections = []
#     sections.append("## File Summaries\n")
#     for fs in file_summaries:
#         sections.append(f"**{fs.file_path}** ({fs.language})")
#         sections.append(fs.summary)
#         sections.append("")
#     sections.append("## Dependency Graph\n")
#     for edge in graph.edges:
#         sections.append(f"  {edge.source} → {edge.target}")
#     return "\n".join(sections)
#
#
# def summarize_repo_multi_call(
#     repo_id: str,
#     chunks: list[Chunk],
#     graph: DependencyGraph,
#     languages: list[str],
# ) -> RepoSummary:
#     """Multi-call approach: one LLM call per file + one for repo overview."""
#     from .file_summarizer import summarize_file
#     settings = get_settings()
#     if settings.gemini_api_key:
#         os.environ["GEMINI_API_KEY"] = settings.gemini_api_key
#
#     chunks_by_file: dict[str, list[Chunk]] = {}
#     for chunk in chunks:
#         if chunk.file_path not in chunks_by_file:
#             chunks_by_file[chunk.file_path] = []
#         chunks_by_file[chunk.file_path].append(chunk)
#
#     file_summaries: list[FileSummary] = []
#     for file_path, file_chunks in chunks_by_file.items():
#         summary = summarize_file(file_path, file_chunks, graph)
#         file_summaries.append(summary)
#
#     context = _build_repo_context(file_summaries, graph)
#     response = litellm.completion(
#         model=settings.llm_model,
#         messages=[
#             {"role": "system", "content": _REPO_SUMMARY_PROMPT},
#             {"role": "user", "content": f"Repository: {repo_id}\nLanguages: {', '.join(languages)}\n\n{context}"},
#         ],
#     )
#     repo_summary = response.choices[0].message.content or ""
#
#     return RepoSummary(
#         repo_id=repo_id,
#         summary=repo_summary.strip(),
#         file_count=len(chunks_by_file),
#         languages=languages,
#         file_summaries=file_summaries,
#     )


# --- Single-call approach (active) ---

_SINGLE_CALL_PROMPT = """You are RepoMind. Analyze this entire repository in a single response.

You will receive:
- File overview chunks (showing what each file contains)
- Code chunks (key functions/classes)
- A dependency graph (which file imports which)

Respond with TWO sections:

## File Summaries
For each file, write one line:
**<file_path>**: <1 sentence summary of what the file does>

## Repository Architecture
1. **Purpose** — What the repo does (1-2 sentences)
2. **Modules** — The main modules/layers and their responsibilities
3. **Key flows** — How data moves through the system

Be specific — reference actual file names. Keep the architecture section under 300 words."""


def _build_single_call_context(
    chunks_by_file: dict[str, list[Chunk]],
    graph: DependencyGraph,
) -> str:
    """Build full context: file overviews + key code + graph."""
    sections = []

    # File overviews and key chunks
    sections.append("## Files\n")
    for file_path, file_chunks in chunks_by_file.items():
        deps = get_dependencies(graph, file_path)
        dependents = get_dependents(graph, file_path)

        sections.append(f"### {file_path}")
        if deps:
            sections.append(f"Imports from: {', '.join(deps)}")
        if dependents:
            sections.append(f"Imported by: {', '.join(dependents)}")

        for chunk in file_chunks:
            if chunk.element_type == "file_overview":
                sections.append(chunk.text)
            elif chunk.element_type in ("function", "class"):
                # Include compact preview
                preview = "\n".join(chunk.raw_code.split("\n")[:10])
                sections.append(f"[{chunk.element_type}] {chunk.name}:\n{preview}")
        sections.append("")

    # Graph
    sections.append("## Dependency Graph\n")
    for edge in graph.edges:
        sections.append(f"  {edge.source} → {edge.target}")

    return "\n".join(sections)


def _parse_file_summaries(
    llm_output: str,
    chunks_by_file: dict[str, list[Chunk]],
    graph: DependencyGraph,
) -> list[FileSummary]:
    """Parse per-file summaries from the LLM's single-call response."""
    file_summaries: list[FileSummary] = []

    for file_path, file_chunks in chunks_by_file.items():
        language = file_chunks[0].language if file_chunks else "unknown"

        # Try to find this file's summary in the LLM output
        summary = ""
        for line in llm_output.split("\n"):
            if file_path in line and "**" in line:
                # Extract text after the colon
                parts = line.split(":", 1)
                if len(parts) > 1:
                    summary = parts[1].strip()
                break

        if not summary:
            summary = f"Source file: {file_path}"

        file_summaries.append(FileSummary(
            file_path=file_path,
            language=language,
            summary=summary,
            dependencies=get_dependencies(graph, file_path),
            dependents=get_dependents(graph, file_path),
        ))

    return file_summaries


def _extract_repo_summary(llm_output: str) -> str:
    """Extract the repo architecture section from the LLM response."""
    # Look for the architecture section
    markers = ["## Repository Architecture", "## Architecture", "**Purpose**", "1. **Purpose**"]
    for marker in markers:
        idx = llm_output.find(marker)
        if idx != -1:
            return llm_output[idx:].strip()

    # Fallback: return everything after file summaries
    idx = llm_output.find("## Repository")
    if idx != -1:
        return llm_output[idx:].strip()

    return llm_output.strip()


def summarize_repo(
    repo_id: str,
    chunks: list[Chunk],
    graph: DependencyGraph,
    languages: list[str],
) -> RepoSummary:
    """
    Generate a full repo summary in a single LLM call.

    Args:
        repo_id: Repo identifier.
        chunks: All chunks from the repo.
        graph: Dependency graph.
        languages: Languages detected in the repo.

    Returns:
        RepoSummary with file summaries and architecture overview.
    """
    settings = get_settings()
    if settings.gemini_api_key:
        os.environ["GEMINI_API_KEY"] = settings.gemini_api_key
    if settings.groq_api_key:
        os.environ["GROQ_API_KEY"] = settings.groq_api_key

    # Group chunks by file
    chunks_by_file: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        if chunk.file_path not in chunks_by_file:
            chunks_by_file[chunk.file_path] = []
        chunks_by_file[chunk.file_path].append(chunk)

    # Build context (capped to comply with free-tier TPM limits) and call LLM once
    context = _build_single_call_context(chunks_by_file, graph)
    if len(context) > settings.llm_max_context_chars:
        context = context[:settings.llm_max_context_chars] + "\n... [truncated for TPM budget]"

    response = rate_limited_completion(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": _SINGLE_CALL_PROMPT},
            {"role": "user", "content": f"Repository: {repo_id}\nLanguages: {', '.join(languages)}\n\n{context}"},
        ],
    )

    llm_output = response.choices[0].message.content or ""

    # Parse both file summaries and repo summary from the single response
    file_summaries = _parse_file_summaries(llm_output, chunks_by_file, graph)
    repo_summary = _extract_repo_summary(llm_output)

    return RepoSummary(
        repo_id=repo_id,
        summary=repo_summary,
        file_count=len(chunks_by_file),
        languages=languages,
        file_summaries=file_summaries,
    )
