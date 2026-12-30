"""
Indexer — orchestrates: chunks -> dense & sparse vectors -> store in Qdrant.
"""

from __future__ import annotations

import logging
import time
import uuid

from ..chunker.chunk_builder import Chunk
from .embedder import embed_texts
from .models import IndexResult
from .sparse import text_to_sparse_vector
from .store import create_collection, upsert_points

logger = logging.getLogger(__name__)


def deterministic_chunk_id(repo_id: str, chunk: Chunk, occurrence: int = 0) -> str:
    """Stable UUIDv5 for a chunk so re-indexing unchanged chunks is idempotent."""
    start_byte = chunk.metadata.get("start_byte", 0)
    end_byte = chunk.metadata.get("end_byte", 0)
    key = (
        f"{repo_id}:{chunk.file_path}:{chunk.element_type}:{chunk.name}:"
        f"{chunk.start_line}:{chunk.end_line}:{start_byte}:{end_byte}:{occurrence}"
    )
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def _chunk_to_payload(chunk: Chunk, repo_id: str) -> dict:
    """Convert a Chunk to a Qdrant payload dict preserving stable metadata."""
    meta = chunk.metadata or {}
    return {
        "repo_id": repo_id,
        "file_path": chunk.file_path,
        "language": chunk.language,
        "element_type": chunk.element_type,
        "name": chunk.name,
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "start_byte": meta.get("start_byte", 0),
        "end_byte": meta.get("end_byte", 0),
        "parent": chunk.parent,
        "content_kind": meta.get("content_kind", "code"),
        "code_status": meta.get("code_status", "active"),
        "chunk_strategy": meta.get("chunk_strategy", "ast"),
        "content_hash": meta.get("content_hash", ""),
        "repo_revision": meta.get("repo_revision", ""),
        "text": chunk.text,
    }


def index_chunks(
    chunks: list[Chunk],
    repo_id: str,
    collection_name: str | None = None,
    job_id: float | None = None,
) -> IndexResult:
    """Embed and store chunks (dense + sparse BM25 vectors) in Qdrant."""
    start = time.time()
    collection = collection_name or repo_id
    errors: list[str] = []
    indexed = 0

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

    from ..config.settings import get_settings
    from .progress import progress_store

    batch_size = max(1, get_settings().embedding_batch_size)
    total_batches = (len(chunks) + batch_size - 1) // batch_size
    batch_times: list[float] = []
    seen_ids: dict[str, int] = {}

    if job_id is not None:
        progress_store.update(repo_id, job_id, total_batches=total_batches, current_batch=0)

    for batch_idx, start_idx in enumerate(range(0, len(chunks), batch_size)):
        if job_id is not None and progress_store.is_cancelled(repo_id, job_id):
            raise InterruptedError(f"Indexing cancelled for {repo_id}")

        batch_chunks = chunks[start_idx : start_idx + batch_size]
        batch_texts = [c.text for c in batch_chunks]
        batch_start = time.time()
        try:
            vectors = embed_texts(batch_texts)
        except Exception as e:
            errors.append(f"Embedding failed at batch {batch_idx + 1}: {e}")
            break

        sparse_vectors = [text_to_sparse_vector(t) for t in batch_texts]
        ids: list[str] = []
        for c in batch_chunks:
            base_id = deterministic_chunk_id(repo_id, c)
            occ = seen_ids.get(base_id, 0)
            seen_ids[base_id] = occ + 1
            ids.append(base_id if occ == 0 else deterministic_chunk_id(repo_id, c, occurrence=occ))

        payloads = [_chunk_to_payload(c, repo_id) for c in batch_chunks]
        try:
            upsert_points(collection, ids, vectors, payloads, sparse_vectors=sparse_vectors)
            indexed += len(batch_chunks)
        except Exception as e:
            errors.append(f"Upsert failed at batch {batch_idx + 1}: {e}")
            break

        batch_times.append(time.time() - batch_start)
        if job_id is not None:
            avg_time = sum(batch_times) / len(batch_times)
            remaining = total_batches - (batch_idx + 1)
            eta = remaining * avg_time
            eta_str = f"{int(eta // 60)}m {int(eta % 60)}s" if eta >= 60 else f"{int(eta)}s"
            progress_store.update(
                repo_id,
                job_id,
                indexed_chunks=indexed,
                current_batch=batch_idx + 1,
                batch_time_avg=avg_time,
                message=f"Embedding batch {batch_idx + 1}/{total_batches} — ETA: {eta_str}",
            )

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
    """High-level helper to index a repo's chunks."""
    return index_chunks(chunks, repo_id, job_id=job_id)
