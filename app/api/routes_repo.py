import json
import logging
import os

from fastapi import APIRouter, HTTPException

from ..chunker.language_loader import LanguageLoader
from ..graph.builder import build_graph
from ..indexer.embedder import embed_single
from ..indexer.indexer import index_repo
from ..indexer.store import collection_exists, get_collection_info, store_special_chunk
from ..pipeline import process_repo
from ..summarizer.repo_summarizer import summarize_repo
from .schemas import RepoRequest, RepoResponse, RepoStatusResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/repo", tags=["repo"])


@router.post("/", response_model=RepoResponse)
def ingest_repo(request: RepoRequest):
    """Clone a repo, chunk it, embed, store, build graph, generate summary."""
    try:
        # 1. Clone + chunk
        pipeline_result = process_repo(request.github_url)

        # 2. Embed + store chunks
        index_result = index_repo(pipeline_result.repo_name, pipeline_result.chunks)

        # 3. Build dependency graph and store it
        try:
            repo_root = pipeline_result.repo_path
            file_paths = []
            for root, dirs, files in os.walk(repo_root):
                dirs[:] = [d for d in dirs if d not in {"__pycache__", ".git", "node_modules", "venv", ".venv"}]
                for f in files:
                    file_paths.append(os.path.join(root, f))

            graph = build_graph(file_paths, repo_root)
            graph_data = json.dumps(graph.model_dump())
            graph_vector = embed_single("dependency graph file imports architecture")

            store_special_chunk(
                collection_name=pipeline_result.repo_name,
                element_type="dependency_graph",
                name="dependency_graph",
                data=graph_data,
                vector=graph_vector,
            )
        except Exception as e:
            logger.warning(f"Failed to store dependency graph: {e}")

        # 4. Generate repo summary and store it
        try:
            languages = list({
                LanguageLoader.detect_language(fp) or ""
                for fp in file_paths
            } - {""})

            summary_result = summarize_repo(
                pipeline_result.repo_name,
                pipeline_result.chunks,
                graph,
                languages,
            )
            summary_vector = embed_single("repository architecture overview summary purpose modules")

            store_special_chunk(
                collection_name=pipeline_result.repo_name,
                element_type="repo_summary",
                name="repo_summary",
                data=json.dumps(summary_result.model_dump()),
                vector=summary_vector,
            )
        except Exception as e:
            logger.warning(f"Failed to store repo summary: {e}")

        return RepoResponse(
            repo_id=pipeline_result.repo_name,
            total_files=pipeline_result.total_files,
            chunked_files=pipeline_result.chunked_files,
            total_chunks=pipeline_result.total_chunks,
            indexed_chunks=index_result.indexed_chunks,
            processing_time=round(
                pipeline_result.processing_time + index_result.processing_time, 2
            ),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/", tags=["repo"])
def list_repos():
    """List all indexed repos in RepoMind."""
    from qdrant_client import QdrantClient
    from ..config.settings import get_settings

    settings = get_settings()
    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
    collections = client.get_collections().collections

    repos = []
    for col in collections:
        info = client.get_collection(col.name)
        repos.append({
            "repo_id": col.name,
            "chunks": info.points_count,
        })

    return {"repos": repos}


@router.get("/{repo_id}/status", response_model=RepoStatusResponse)
def repo_status(repo_id: str):
    """Check if a repo is indexed."""
    if not collection_exists(repo_id):
        return RepoStatusResponse(repo_id=repo_id, indexed=False, chunks=0)

    info = get_collection_info(repo_id)
    return RepoStatusResponse(
        repo_id=repo_id,
        indexed=True,
        chunks=info["points_count"],
    )
