"""Hybrid dense + lexical (RRF) code retriever with repository-aware ranking."""

from __future__ import annotations

import os
import re

from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    Prefetch,
    Rrf,
    RrfQuery,
)

from ..indexer.embedder import embed_single
from ..indexer.sparse import lexical_overlap_score, text_to_sparse_vector, tokenize_code_and_text
from ..indexer.store import collection_uses_hybrid_vectors, get_qdrant_client
from .models import RetrievalResultData

_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_./-]{2,}")
_ARCH_CUES = ("architecture", "overview", "structure", "layout", "summary", "readme", "how does this repo", "layers")
_LEGACY_CUES = ("legacy", "old ", "deprecated", "app/rag", "routes_repo", "routes_chat", "routes_graph", "routes_summary", "routes_agent")
_DOC_CUES = ("readme", "markdown", ".md", "documentation", "docs ", "docker-compose", "yml", "yaml", "config file")
_TEST_CUES = ("test_", "tests/", "unittest", "regression test", "pytest")
_SYMBOL_OR_PATH_RE = re.compile(r"(?:[A-Za-z0-9_]+/[A-Za-z0-9_./-]+|[a-z0-9]+_[a-z0-9_]+|[a-z]+[A-Z][A-Za-z0-9]*|\.[a-zA-Z]{1,6}\b)")


_EVAL_CUES = ("eval", "benchmark", "dataset.json", "metrics")


def _has_exact_code_cues(query: str) -> bool:
    """Detect snake_case, camelCase, file paths, or file extensions in query."""
    return bool(_SYMBOL_OR_PATH_RE.search(query))


def _get_client() -> QdrantClient:
    return get_qdrant_client()


def _build_filter(language: str | None, element_type: str | None) -> Filter:
    conditions = []
    must_not = []
    if language:
        conditions.append(FieldCondition(key="language", match=MatchValue(value=language)))
    if element_type:
        conditions.append(FieldCondition(key="element_type", match=MatchValue(value=element_type)))
    else:
        must_not.append(
            FieldCondition(
                key="element_type",
                match=MatchAny(any=["dependency_graph", "repo_summary", "file_summary"]),
            )
        )
    return Filter(must=conditions or None, must_not=must_not or None)


def _apply_metadata_ranking(
    query: str,
    candidates: list[tuple[RetrievalResultData, dict]],
    *,
    apply_lexical_fallback: bool = False,
) -> list[RetrievalResultData]:
    """
    Adjust candidate scores using deterministic repository metadata:
    - exact symbol matches
    - exact file path / basename matches
    - documentation vs code intent cues (without hiding docs globally)
    - active vs legacy status (downranking legacy unless explicitly requested)
    """
    q_low = query.lower()
    raw_terms = _IDENTIFIER_RE.findall(query)
    terms_low = {t.lower() for t in raw_terms}
    q_tokens = set(tokenize_code_and_text(query))
    wants_arch = any(cue in q_low for cue in _ARCH_CUES)
    wants_docs = any(cue in q_low for cue in _DOC_CUES)
    wants_legacy = any(cue in q_low for cue in _LEGACY_CUES)
    wants_tests = any(cue in q_low for cue in _TEST_CUES)
    wants_evals = any(cue in q_low for cue in _EVAL_CUES)

    rescored: list[RetrievalResultData] = []
    seen_spans: set[tuple[str, int, int, str]] = set()

    for item, payload in candidates:
        span_key = (
            item.file_path.replace("\\", "/"),
            item.start_line,
            item.end_line,
            item.element_type,
        )
        if span_key in seen_spans:
            continue
        seen_spans.add(span_key)

        score = float(item.score)
        if apply_lexical_fallback:
            score += 0.25 * lexical_overlap_score(query, f"{item.file_path} {item.name}\n{item.text}")

        sym_base = item.name.split(" (part ")[0].strip()
        sym_low = sym_base.lower()
        fpath_norm = item.file_path.replace("\\", "/")
        fpath_low = fpath_norm.lower()
        fname_low = os.path.basename(fpath_low)

        # Exact symbol match boost
        if sym_low and (sym_low in terms_low or f" {sym_low} " in f" {q_low} "):
            score += 0.35

        # Exact file path or filename match boost
        if fpath_low and (fpath_low in q_low or fname_low in q_low):
            score += 0.30
        elif q_tokens and fpath_low:
            path_tokens = set(tokenize_code_and_text(fpath_low.replace(".py", "").replace(".ts", "").replace(".tsx", "")))
            if path_tokens:
                overlap = len(q_tokens & path_tokens) / max(1, len(path_tokens))
                score += 0.12 * overlap

        content_kind = payload.get("content_kind", "")
        code_status = payload.get("code_status", "active")

        # Soft intent alignment without hardcoding any repository-specific files
        if wants_arch or wants_docs:
            if content_kind in ("documentation", "overview", "config") or item.element_type == "file_overview":
                score += 0.08
        else:
            if content_kind == "code" and item.element_type != "file_overview":
                score += 0.08
            elif content_kind == "documentation":
                score -= 0.04
            elif item.element_type == "file_overview" and content_kind == "overview":
                score -= 0.02

        if code_status == "legacy" and not wants_legacy:
            score -= 0.12
        elif code_status == "test" and not wants_tests:
            score -= 0.08
        elif code_status == "eval" and not wants_evals:
            score -= 0.08

        item.score = round(score, 6)
        rescored.append(item)

    rescored.sort(key=lambda r: r.score, reverse=True)
    return rescored


def retrieve(
    query: str,
    repo_id: str,
    top_k: int = 5,
    language: str | None = None,
    element_type: str | None = None,
    mode: str = "hybrid",
) -> list[RetrievalResultData]:
    """
    Search Qdrant for relevant code/documentation chunks.

    When the collection has named dense + sparse vectors and `mode == "hybrid"`,
    runs native Qdrant dense + BM25-IDF sparse Prefetch fused with RRF, then
    applies repository-aware metadata ranking. Otherwise falls back cleanly to
    dense search (+ lightweight lexical overlap boost).
    """
    query_vector = embed_single(query)
    search_filter = _build_filter(language, element_type)
    client = _get_client()

    is_hybrid = mode == "hybrid" and collection_uses_hybrid_vectors(repo_id)
    candidate_limit = max(top_k * 8, 40)

    if is_hybrid:
        sparse_query = text_to_sparse_vector(query)
        w_sparse = 0.75 if _has_exact_code_cues(query) else 0.20
        response = client.query_points(
            collection_name=repo_id,
            prefetch=[
                Prefetch(
                    query=query_vector,
                    using="dense",
                    filter=search_filter,
                    limit=candidate_limit,
                ),
                Prefetch(
                    query=sparse_query,
                    using="sparse",
                    filter=search_filter,
                    limit=candidate_limit,
                ),
            ],
            query=RrfQuery(rrf=Rrf(k=60, weights=[1.0, w_sparse])),
            limit=candidate_limit,
            with_payload=True,
        )
    else:
        named_dense = collection_uses_hybrid_vectors(repo_id)
        dense_kwargs = {"using": "dense"} if named_dense else {}
        response = client.query_points(
            collection_name=repo_id,
            query=query_vector,
            query_filter=search_filter,
            limit=candidate_limit if len(query.split()) > 1 else top_k,
            **dense_kwargs,
        )

    candidates: list[tuple[RetrievalResultData, dict]] = []
    for point in response.points:
        payload = point.payload or {}
        item = RetrievalResultData(
            text=payload.get("text", ""),
            score=float(point.score or 0.0),
            file_path=str(payload.get("file_path", "")).replace("\\", "/"),
            element_type=payload.get("element_type", ""),
            name=payload.get("name", ""),
            language=payload.get("language", ""),
            start_line=payload.get("start_line", 0),
            end_line=payload.get("end_line", 0),
            parent=payload.get("parent"),
        )
        candidates.append((item, payload))

    if len(candidates) <= 1:
        return [c[0] for c in candidates[:top_k]]

    ranked = _apply_metadata_ranking(
        query,
        candidates,
        apply_lexical_fallback=not is_hybrid,
    )
    return ranked[:top_k]
