import json
import os

from fastapi import APIRouter, HTTPException

from ..chunker.chunk_builder import chunk_file
from ..chunker.language_loader import LanguageLoader
from ..graph.models import DependencyGraph
from ..indexer.embedder import embed_single
from ..indexer.store import get_special_chunk, store_special_chunk
from ..summarizer.file_summarizer import summarize_file
from .schemas import FileSummaryResponse, RepoSummaryResponse

router = APIRouter(prefix="/summary", tags=["summary"])


def _get_graph(repo_id: str) -> DependencyGraph:
    """Get graph from Qdrant."""
    stored = get_special_chunk(repo_id, "dependency_graph")
    if stored and stored.get("text"):
        data = json.loads(stored["text"])
        return DependencyGraph(**data)
    # Empty graph fallback
    return DependencyGraph(nodes=[], edges=[], adjacency={}, reverse={})


@router.get("/{repo_id}/file", response_model=FileSummaryResponse)
def get_file_summary(repo_id: str, file_path: str):
    """Get a summary for a specific file. Lazy-cached in Qdrant."""
    # 1. Check Qdrant cache
    cache_name = f"file_summary:{file_path}"
    stored = get_special_chunk(repo_id, "file_summary", name=cache_name)
    if stored and stored.get("text"):
        data = json.loads(stored["text"])
        return FileSummaryResponse(**data)

    # 2. Not cached — generate it
    repo_root = os.path.join("data/repos", repo_id)
    full_path = os.path.join(repo_root, file_path)

    if not os.path.exists(full_path):
        raise HTTPException(status_code=404, detail=f"File '{file_path}' not found")

    try:
        chunks = chunk_file(file_path, open(full_path, "rb").read())
    except Exception:
        raise HTTPException(status_code=400, detail=f"Could not chunk '{file_path}'")

    if not chunks:
        raise HTTPException(status_code=400, detail=f"No chunks generated for '{file_path}'")

    graph = _get_graph(repo_id)
    summary = summarize_file(file_path, chunks, graph)

    response = FileSummaryResponse(
        file_path=summary.file_path,
        language=summary.language,
        summary=summary.summary,
        dependencies=summary.dependencies,
        dependents=summary.dependents,
    )

    # 3. Store in Qdrant for future requests
    try:
        vector = embed_single(f"file summary {file_path}")
        store_special_chunk(
            collection_name=repo_id,
            element_type="file_summary",
            name=cache_name,
            data=json.dumps(response.model_dump()),
            vector=vector,
            extra_payload={"file_path": file_path},
        )
    except Exception:
        pass  # Cache failure shouldn't break the response

    return response


@router.get("/{repo_id}", response_model=RepoSummaryResponse)
def get_repo_summary(repo_id: str):
    """Get the repo architecture summary (stored at index time)."""
    stored = get_special_chunk(repo_id, "repo_summary")
    if stored and stored.get("text"):
        data = json.loads(stored["text"])
        return RepoSummaryResponse(
            repo_id=data.get("repo_id", repo_id),
            summary=data.get("summary", ""),
            file_count=data.get("file_count", 0),
            languages=data.get("languages", []),
            file_summaries=[
                FileSummaryResponse(**fs)
                for fs in data.get("file_summaries", [])
            ],
        )

    raise HTTPException(
        status_code=404,
        detail=f"No summary found for '{repo_id}'. Re-index the repo via POST /repo to generate it.",
    )
