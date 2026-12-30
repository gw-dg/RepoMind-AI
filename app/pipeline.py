#!/usr/bin/env python3
"""
Pipeline — connects repo extraction to chunking and metadata tagging.

    GitHub URL -> clone -> filter files & scan secrets -> chunk -> list[Chunk]
"""

from __future__ import annotations

import hashlib
import logging
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from .chunker.chunk_builder import Chunk, chunk_file
from .chunker.language_loader import LanguageLoader
from .graph.builder import build_graph
from .repo_extractor.extractor import extract_github
from .repo_extractor.file_filter import classify_path_role
from .repo_extractor.models import RepoData

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Result of processing a full repo."""

    repo_name: str
    repo_path: str
    languages: list[str]
    total_files: int
    chunked_files: int
    skipped_files: int
    total_chunks: int
    chunks: list[Chunk]
    repo_revision: str = ""
    errors: list[dict[str, str]] = field(default_factory=list)
    processing_time: float = 0.0


def get_repo_revision(repo_path: str | Path, fallback_files: list[str] | None = None) -> str:
    """Return the Git HEAD SHA if available, otherwise a deterministic manifest hash."""
    root = Path(repo_path)
    if (root / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
            sha = proc.stdout.strip()
            if sha:
                return sha
        except Exception:
            pass

    digest = hashlib.sha256()
    for p in sorted(fallback_files or []):
        digest.update(p.encode("utf-8", errors="ignore"))
    return digest.hexdigest()[:16]


def classify_repo_code_status(
    file_paths: list[str],
    repo_root: str | Path,
) -> dict[str, str]:
    """
    Classify each POSIX repo-relative file as 'active', 'legacy', 'test', 'eval',
    'docs', 'config', or 'unreferenced' based on entrypoint reachability.
    """
    root = Path(repo_root).resolve()
    rel_paths: list[str] = []
    for fp in file_paths:
        try:
            rel = Path(fp).resolve().relative_to(root).as_posix()
        except ValueError:
            rel = fp.replace("\\", "/")
        rel_paths.append(rel)

    graph = build_graph(file_paths, str(root))
    rel_set = set(rel_paths)

    entrypoints = [
        p for p in ("app/main.py", "main.py", "src/main.tsx", "frontend/src/main.tsx", "evals/run_eval.py")
        if p in rel_set
    ]

    # BFS from app/frontend entrypoints (excluding eval runner so active app code stays clean)
    app_entrypoints = [p for p in entrypoints if not p.startswith("evals/")]
    reachable: set[str] = set()
    queue = list(app_entrypoints)
    while queue:
        cur = queue.pop(0)
        if cur in reachable:
            continue
        reachable.add(cur)
        for dep in graph.adjacency.get(cur, []):
            if dep not in reachable:
                queue.append(dep)

    statuses: dict[str, str] = {}
    for rel in rel_paths:
        is_test, is_eval = classify_path_role(rel)
        ext = Path(rel).suffix.lower()
        if is_test:
            statuses[rel] = "test"
        elif is_eval:
            statuses[rel] = "eval"
        elif ext in {".md", ".markdown"} or rel.lower().endswith("readme"):
            statuses[rel] = "docs"
        elif ext in {".yaml", ".yml", ".json", ".toml"} or Path(rel).name.lower() in {"dockerfile", "makefile"}:
            statuses[rel] = "config"
        elif app_entrypoints:
            if rel in reachable:
                statuses[rel] = "active"
            elif rel.startswith("app/rag/") or Path(rel).name.startswith("routes_"):
                statuses[rel] = "legacy"
            else:
                statuses[rel] = "unknown"
        else:
            statuses[rel] = "active"

    return statuses


def process_repo(github_url: str) -> PipelineResult:
    """Full pipeline: clone repo -> filter -> classify -> chunk all files."""
    start = time.time()
    repo: RepoData = extract_github(github_url)

    all_chunks: list[Chunk] = []
    errors: list[dict[str, str]] = []
    chunked_count = 0
    skipped_count = 0

    file_paths = [fd.path for fd in repo.files]
    repo_revision = get_repo_revision(repo.path, file_paths)
    code_statuses = classify_repo_code_status(file_paths, repo.path)

    for file_data in repo.files:
        file_path = file_data.path
        language = LanguageLoader.detect_language(file_path)
        if language is None:
            skipped_count += 1
            continue

        try:
            source_bytes = file_data.content.encode("utf-8")
            try:
                relative_path = Path(file_path).resolve().relative_to(Path(repo.path).resolve()).as_posix()
            except ValueError:
                relative_path = file_path.replace("\\", "/")

            chunks = chunk_file(relative_path, source_bytes)
            if chunks:
                status = code_statuses.get(relative_path, "unknown")
                for ch in chunks:
                    ch.metadata["code_status"] = status
                    ch.metadata["repo_revision"] = repo_revision
                all_chunks.extend(chunks)
                chunked_count += 1
            else:
                skipped_count += 1
        except Exception as e:
            skipped_count += 1
            errors.append({"file": file_path, "error": str(e)})
            logger.warning("Failed to chunk %s: %s", file_path, e)

    elapsed = time.time() - start
    return PipelineResult(
        repo_name=repo.name,
        repo_path=repo.path,
        languages=repo.languages,
        total_files=len(repo.files),
        chunked_files=chunked_count,
        skipped_files=skipped_count,
        total_chunks=len(all_chunks),
        chunks=all_chunks,
        repo_revision=repo_revision,
        errors=errors,
        processing_time=elapsed,
    )
