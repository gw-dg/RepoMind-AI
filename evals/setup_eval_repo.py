#!/usr/bin/env python3
"""
Index a target repository into Qdrant for reproducible RAG evaluations.

Examples:
    python -m evals.setup_eval_repo --local-path . --repo-id RepoMind-AI
    python -m evals.setup_eval_repo --repo-url https://github.com/gw-dg/RepoMind-AI --repo-id RepoMind-AI
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.chunker.chunk_builder import Chunk, chunk_file
from app.chunker.language_loader import LanguageLoader
from app.graph.builder import build_graph
from app.indexer.embedder import embed_single
from app.indexer.indexer import index_repo
from app.indexer.store import store_special_chunk
from app.pipeline import process_repo
from app.repo_extractor.file_filter import filter_files
from app.repo_extractor.file_scanner import scan_files
from app.summarizer.repo_summarizer import summarize_repo


def _chunk_local_repo(local_path: Path) -> tuple[list[Chunk], list[str], list[str]]:
    """Scan, filter, and chunk a local directory without cloning."""
    all_files = scan_files(str(local_path))
    filtered = filter_files(all_files)
    chunks: list[Chunk] = []
    languages: set[str] = set()

    for fp in filtered:
        lang = LanguageLoader.detect_language(fp)
        if lang is None:
            continue
        languages.add(lang)
        rel_posix = Path(fp).resolve().relative_to(local_path).as_posix()
        raw = Path(fp).read_bytes()
        chunks.extend(chunk_file(rel_posix, raw))

    return chunks, filtered, sorted(languages)


def setup_eval_repo(
    repo_id: str,
    repo_url: str | None = None,
    local_path: str | None = None,
    skip_summary: bool = False,
) -> dict:
    """Chunk, embed, build dependency graph, and optionally summarize a repo into Qdrant."""
    if local_path:
        root = Path(local_path).resolve()
        chunks, file_paths, languages = _chunk_local_repo(root)
        repo_root_str = str(root)
    elif repo_url:
        result = process_repo(repo_url)
        chunks = result.chunks
        repo_root_str = result.repo_path
        file_paths = filter_files(scan_files(repo_root_str))
        languages = sorted({
            LanguageLoader.detect_language(fp) or ""
            for fp in file_paths
        } - {""})
    else:
        raise ValueError("Provide either --local-path or --repo-url")

    index_result = index_repo(repo_id, chunks)
    if index_result.errors:
        raise RuntimeError(f"Indexing failed: {index_result.errors}")

    graph = build_graph(file_paths, repo_root_str)
    graph_vector = embed_single("dependency graph file imports architecture")
    store_special_chunk(
        repo_id,
        "dependency_graph",
        "dependency_graph",
        json.dumps(graph.model_dump()),
        graph_vector,
    )

    summary_stored = False
    if not skip_summary:
        summary_result = summarize_repo(repo_id, chunks, graph, languages)
        summary_vector = embed_single("repository architecture overview summary")
        store_special_chunk(
            repo_id,
            "repo_summary",
            "repo_summary",
            json.dumps(summary_result.model_dump()),
            summary_vector,
        )
        summary_stored = True

    return {
        "repo_id": repo_id,
        "total_chunks": len(chunks),
        "indexed_chunks": index_result.indexed_chunks,
        "graph_nodes": len(graph.nodes),
        "graph_edges": len(graph.edges),
        "summary_stored": summary_stored,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Index a repository for RepoMind evaluation")
    parser.add_argument("--repo-id", default="RepoMind-AI", help="Qdrant collection name")
    parser.add_argument("--repo-url", default=None, help="GitHub URL to clone and index")
    parser.add_argument("--local-path", default=".", help="Local directory to index (default: '.')")
    parser.add_argument("--skip-summary", action="store_true", help="Skip Groq LLM repo summary generation")
    args = parser.parse_args()

    use_local = args.local_path if not args.repo_url else None
    stats = setup_eval_repo(
        repo_id=args.repo_id,
        repo_url=args.repo_url,
        local_path=use_local,
        skip_summary=args.skip_summary,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
