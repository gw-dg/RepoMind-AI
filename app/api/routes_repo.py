from fastapi import APIRouter, HTTPException

from ..indexer.indexer import index_repo
from ..indexer.store import collection_exists, get_collection_info
from ..pipeline import process_repo
from .schemas import RepoRequest, RepoResponse, RepoStatusResponse

router = APIRouter(prefix="/repo", tags=["repo"])


@router.post("/", response_model=RepoResponse)
def ingest_repo(request: RepoRequest):
    """Clone a repo, chunk it, embed and store in Qdrant."""
    try:
        # 1. Clone + chunk
        pipeline_result = process_repo(request.github_url)

        # 2. Embed + store
        index_result = index_repo(pipeline_result.repo_name, pipeline_result.chunks)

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
