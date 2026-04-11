from fastapi import APIRouter, HTTPException

from ..indexer.store import collection_exists
from ..rag.rag import ask
from .schemas import ChatRequest, ChatResponse

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("/", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Ask a question about an indexed repo."""
    if not collection_exists(request.repo_id):
        raise HTTPException(
            status_code=404,
            detail=f"Repo '{request.repo_id}' not found. Index it first via POST /repo",
        )

    try:
        response = ask(
            query=request.question,
            repo_id=request.repo_id,
            top_k=request.top_k,
            language=request.language,
            element_type=request.element_type,
        )

        return ChatResponse(
            answer=response.answer,
            sources=[s.model_dump() for s in response.sources],
            repo_id=response.repo_id,
            question=request.question,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
