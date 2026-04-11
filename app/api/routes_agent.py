from fastapi import APIRouter, HTTPException

from ..agent.agent import run_agent
from ..indexer.store import collection_exists
from .schemas import ChatRequest

router = APIRouter(prefix="/agent", tags=["agent"])


@router.post("/")
def agent_chat(request: ChatRequest):
    """Ask the agent a question — multi-step reasoning with tools."""
    if not collection_exists(request.repo_id):
        raise HTTPException(
            status_code=404,
            detail=f"Repo '{request.repo_id}' not found. Index it first via POST /repo",
        )

    try:
        response = run_agent(request.repo_id, request.question)
        return {
            "answer": response.answer,
            "tool_calls": [tc.model_dump() for tc in response.tool_calls],
            "iterations": response.iterations,
            "repo_id": response.repo_id,
            "question": response.question,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
