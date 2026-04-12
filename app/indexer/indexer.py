"""
Indexer — orchestrates: chunks → embed → store in Qdrant.
"""

from __future__ import annotations

import logging
import time
import uuid

from ..chunker.chunk_builder import Chunk
from .embedder import embed_texts
from .models import IndexResult
from .store import create_collection, upsert_points

logger = logging.getLogger(__name__)


def _chunk_to_payload(chunk: Chunk, repo_id: str) -> dict:
    """Convert a Chunk to a Qdrant payload dict."""
    return {
        "repo_id": repo_id,
        "file_path": chunk.file_path,
        "language": chunk.language,
        "element_type": chunk.element_type,
        "name": chunk.name,
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "parent": chunk.parent,
        "text": chunk.text,
    }


def index_chunks(
    chunks: list[Chunk],
    repo_id: str,
    collection_name: str | None = None,
    job_id: float | None = None,
) -> IndexResult:
    """
    Embed and store chunks in Qdrant.

    Args:
        chunks: List of Chunk objects from chunk_builder.
        repo_id: Unique repo identifier.
        collection_name: Qdrant collection name. Defaults to repo_id.

    Returns:
        IndexResult with stats.
    """
    start = time.time()
    collection = collection_name or repo_id
    errors: list[str] = []
    indexed = 0

    # Create/recreate collection
    try:
        create_collection(collection)
    except Exception as e:
        return IndexResult(
            repo_id=repo_id,
            total_chunks=len(chunks),
            indexed_chunks=0,
            failed_chunks=len(chunks),
            errors=[f"Failed to create collection: {e}"],
            processing_time=time.time() - start,
        )

    # Embed all chunk texts
    texts = [chunk.text for chunk in chunks]
    try:
        vectors = embed_texts(texts, repo_id=repo_id, job_id=job_id)
    except Exception as e:
        return IndexResult(
            repo_id=repo_id,
            total_chunks=len(chunks),
            indexed_chunks=0,
            failed_chunks=len(chunks),
            errors=[f"Embedding failed: {e}"],
            processing_time=time.time() - start,
        )

    # Prepare payloads and IDs
    ids = [str(uuid.uuid4()) for _ in chunks]
    payloads = [_chunk_to_payload(c, repo_id) for c in chunks]

    # Upsert into Qdrant
    try:
        upsert_points(collection, ids, vectors, payloads)
        indexed = len(chunks)
    except Exception as e:
        errors.append(f"Upsert failed: {e}")

    return IndexResult(
        repo_id=repo_id,
        total_chunks=len(chunks),
        indexed_chunks=indexed,
        failed_chunks=len(chunks) - indexed,
        errors=errors,
        processing_time=time.time() - start,
    )


def index_repo(
    repo_id: str,
    chunks: list[Chunk],
    job_id: float | None = None,
) -> IndexResult:
    """
    High-level: index a repo's chunks.

    Args:
        repo_id: Repo name/identifier.
        chunks: Chunks from pipeline.process_repo().

    Returns:
        IndexResult.
    """
    return index_chunks(chunks, repo_id, job_id=job_id)
