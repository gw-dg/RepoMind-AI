#!/usr/bin/env python3
"""
Pipeline — connects repo extraction to chunking.

    GitHub URL → clone → filter files → chunk each file → list[Chunk]
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .chunker.chunk_builder import Chunk, chunk_file
from .chunker.language_loader import LanguageLoader
from .repo_extractor.extractor import extract_github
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
    errors: list[dict[str, str]] = field(default_factory=list)
    processing_time: float = 0.0


def process_repo(github_url: str) -> PipelineResult:
    """
    Full pipeline: clone repo → filter → chunk all files.

    Args:
        github_url: GitHub repository URL.

    Returns:
        PipelineResult with all chunks and metadata.
    """
    start = time.time()

    # Step 1+2: Clone + filter
    repo: RepoData = extract_github(github_url)

    all_chunks: list[Chunk] = []
    errors: list[dict[str, str]] = []
    chunked_count = 0
    skipped_count = 0

    # Step 3: Chunk each file
    for file_data in repo.files:
        file_path = file_data.path

        # Check if the chunker supports this language
        language = LanguageLoader.detect_language(file_path)
        if language is None:
            skipped_count += 1
            continue

        try:
            source_bytes = file_data.content.encode("utf-8")

            # Use POSIX relative path from repo root for consistent cross-OS chunk metadata
            try:
                relative_path = Path(file_path).relative_to(repo.path).as_posix()
            except ValueError:
                relative_path = file_path.replace("\\", "/")

            chunks = chunk_file(relative_path, source_bytes)

            if chunks:
                all_chunks.extend(chunks)
                chunked_count += 1
            else:
                skipped_count += 1

        except Exception as e:
            skipped_count += 1
            errors.append({"file": file_path, "error": str(e)})
            logger.warning(f"Failed to chunk {file_path}: {e}")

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
        errors=errors,
        processing_time=elapsed,
    )
