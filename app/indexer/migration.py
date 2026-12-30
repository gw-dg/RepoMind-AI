"""Safe versioned Qdrant reindexing, validation, and rollback helpers (Phase 8)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ..chunker.chunk_builder import Chunk, chunk_file
from ..chunker.language_loader import LanguageLoader
from ..graph.builder import build_graph
from ..pipeline import classify_repo_code_status, get_repo_revision
from ..repo_extractor.file_filter import (
    get_eligible_repo_files,
    is_sensitive_filename,
    scan_and_sanitize_secrets,
)
from ..retriever.retriever import retrieve
from ..summarizer.repo_summarizer import summarize_repo
from .embedder import embed_single
from .indexer import index_chunks
from .store import (
    collection_exists,
    get_collection_info,
    get_qdrant_client,
    store_special_chunk,
    switch_collection_alias,
)

logger = logging.getLogger(__name__)


def build_local_repo_chunks(
    repo_path: str | Path,
    *,
    include_tests: bool = True,
    include_evals: bool = True,
    extra_ignored_dirs: set[str] | None = None,
) -> tuple[list[Chunk], list[str], list[str]]:
    """
    Re-extract, filter, secret-scan, classify, and chunk a local repository checkout
    using the authoritative Phase 2 + Phase 3 pipeline.
    """
    root = Path(repo_path).resolve()
    eligible = get_eligible_repo_files(
        root,
        include_tests=include_tests,
        include_evals=include_evals,
        extra_ignored_dirs=extra_ignored_dirs,
    )
    revision = get_repo_revision(root, eligible)
    statuses = classify_repo_code_status(eligible, root)

    safe_files: list[str] = []
    secret_findings: list[str] = []
    all_chunks: list[Chunk] = []

    for fp in eligible:
        rel = Path(fp).resolve().relative_to(root).as_posix()
        try:
            raw_text = Path(fp).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        should_exclude, sanitized, matched = scan_and_sanitize_secrets(raw_text, rel)
        if matched:
            secret_findings.append(f"{rel}: {','.join(matched)}")
        if should_exclude:
            continue

        safe_files.append(fp)
        if LanguageLoader.detect_language(rel) is None:
            continue

        chunks = chunk_file(rel, sanitized.encode("utf-8"))
        status = statuses.get(rel, "unknown")
        for ch in chunks:
            ch.metadata["code_status"] = status
            ch.metadata["repo_revision"] = revision
        all_chunks.extend(chunks)

    return all_chunks, safe_files, secret_findings


def verify_collection_has_no_sensitive_files(collection_name: str, batch_size: int = 200) -> list[str]:
    """Scan payloads in Qdrant to verify zero sensitive filenames were indexed."""
    client = get_qdrant_client()
    violations: list[str] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for pt in points:
            fp = str((pt.payload or {}).get("file_path", ""))
            if fp and is_sensitive_filename(fp):
                violations.append(fp)
        if offset is None:
            break
    return sorted(set(violations))


def _load_cached_dense_vectors(collection_names: tuple[str, ...]) -> dict[str, list[float]]:
    """Load exact chunk-text -> dense vector mappings from existing Qdrant collections."""
    client = get_qdrant_client()
    cache: dict[str, list[float]] = {}
    for col in collection_names:
        try:
            if not client.collection_exists(col):
                continue
            offset = None
            while True:
                points, offset = client.scroll(
                    collection_name=col,
                    limit=500,
                    offset=offset,
                    with_payload=True,
                    with_vectors=True,
                )
                for pt in points:
                    text = (pt.payload or {}).get("text")
                    vec = pt.vector
                    if isinstance(vec, dict):
                        vec = vec.get("dense")
                    if text and isinstance(vec, list) and text not in cache:
                        cache[text] = vec
                if offset is None:
                    break
        except Exception as exc:
            logger.debug("Vector cache warm from %s skipped: %s", col, exc)
    return cache


def safe_reindex_to_version(
    *,
    repo_path: str | Path,
    logical_repo_id: str,
    target_collection: str,
    alias_name: str | None = None,
    smoke_query: str = "def ",
    include_eval_summary: bool = True,
    include_tests: bool = True,
    include_evals: bool = True,
    reuse_from_collections: tuple[str, ...] = (),
) -> dict[str, Any]:
    """
    Reindex a local repo checkout into a separate versioned hybrid Qdrant collection,
    preserving the original collection intact, validating counts/sensitivity/retrieval,
    and optionally switching an alias once verified.
    """
    chunks, safe_files, secret_findings = build_local_repo_chunks(
        repo_path,
        include_tests=include_tests,
        include_evals=include_evals,
    )

    if reuse_from_collections:
        from ..config.settings import get_settings
        from .embedder import embed_texts
        from .indexer import _chunk_to_payload, deterministic_chunk_id
        from .sparse import text_to_sparse_vector
        from .store import create_collection, upsert_points

        cached_vecs = _load_cached_dense_vectors(reuse_from_collections)
        create_collection(target_collection)

        missing_indices = [i for i, c in enumerate(chunks) if c.text not in cached_vecs]
        missing_texts = [chunks[i].text for i in missing_indices]
        batch_size = max(1, get_settings().embedding_batch_size)
        for s in range(0, len(missing_texts), batch_size):
            vecs = embed_texts(missing_texts[s : s + batch_size])
            for local_idx, vec in zip(missing_indices[s : s + batch_size], vecs):
                cached_vecs[chunks[local_idx].text] = vec

        ids: list[str] = []
        seen_ids: dict[str, int] = {}
        vectors: list[list[float]] = []
        sparse_vectors = []
        payloads: list[dict] = []
        for c in chunks:
            base_id = deterministic_chunk_id(logical_repo_id, c)
            occ = seen_ids.get(base_id, 0)
            seen_ids[base_id] = occ + 1
            ids.append(base_id if occ == 0 else deterministic_chunk_id(logical_repo_id, c, occurrence=occ))
            vectors.append(cached_vecs[c.text])
            sparse_vectors.append(text_to_sparse_vector(c.text))
            payloads.append(_chunk_to_payload(c, logical_repo_id))

        upsert_points(target_collection, ids, vectors, payloads, sparse_vectors=sparse_vectors)
        indexed_count = len(chunks)
    else:
        idx_res = index_chunks(chunks, logical_repo_id, collection_name=target_collection)
        if idx_res.errors:
            return {
                "status": "failed",
                "target_collection": target_collection,
                "errors": idx_res.errors,
                "rolled_back": True,
            }
        indexed_count = idx_res.indexed_chunks

    # Store dependency graph + optional repo summary in target_collection
    graph = build_graph(safe_files, str(Path(repo_path).resolve()))
    graph_vec = embed_single("dependency graph file imports architecture")
    store_special_chunk(
        target_collection,
        "dependency_graph",
        "dependency_graph",
        json.dumps(graph.model_dump()),
        graph_vec,
    )

    if include_eval_summary:
        try:
            languages = sorted(
                {LanguageLoader.detect_language(f) or "" for f in safe_files} - {""}
            )
            summary = summarize_repo(logical_repo_id, chunks, graph, languages)
            sum_vec = embed_single("repository architecture overview summary")
            store_special_chunk(
                target_collection,
                "repo_summary",
                "repo_summary",
                json.dumps(summary.model_dump()),
                sum_vec,
            )
        except Exception as exc:
            logger.warning("Repo summary skipped during safe reindex: %s", exc)

    info = get_collection_info(target_collection)
    sensitive = verify_collection_has_no_sensitive_files(target_collection)
    if sensitive:
        raise RuntimeError(f"Sensitive files detected in {target_collection}: {sensitive}")

    smoke_hits = retrieve(smoke_query, target_collection, top_k=3)
    validated = info["points_count"] >= indexed_count and len(smoke_hits) > 0

    switched_alias = False
    if validated and alias_name and not collection_exists(alias_name):
        # Only bind alias automatically if alias_name isn't blocked by a physical collection of same name
        switch_collection_alias(alias_name, target_collection)
        switched_alias = True

    return {
        "status": "validated" if validated else "failed_validation",
        "logical_repo_id": logical_repo_id,
        "target_collection": target_collection,
        "indexed_chunks": indexed_count,
        "collection_points": info["points_count"],
        "graph_nodes": len(graph.nodes),
        "graph_edges": len(graph.edges),
        "secret_findings": secret_findings,
        "sensitive_payload_violations": sensitive,
        "smoke_hits": len(smoke_hits),
        "switched_alias": switched_alias,
    }


def rollback_collection_alias(alias_name: str, fallback_collection: str) -> None:
    """Switch an alias back to the preserved original collection."""
    switch_collection_alias(alias_name, fallback_collection)
