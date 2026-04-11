import json
import os

from fastapi import APIRouter, HTTPException

from ..graph.builder import build_graph
from ..graph.models import DependencyGraph
from ..graph.traversal import get_dependencies, get_dependents, trace_path
from ..indexer.store import get_special_chunk
from .schemas import DependenciesResponse, GraphEdgeResponse, GraphResponse

router = APIRouter(prefix="/graph", tags=["graph"])


def _get_graph(repo_id: str) -> DependencyGraph:
    """Get graph from Qdrant cache, or rebuild from disk as fallback."""
    # Try Qdrant first
    stored = get_special_chunk(repo_id, "dependency_graph")
    if stored and stored.get("text"):
        data = json.loads(stored["text"])
        return DependencyGraph(**data)

    # Fallback: rebuild from disk
    repo_root = os.path.join("data/repos", repo_id)
    if not os.path.exists(repo_root):
        raise HTTPException(status_code=404, detail=f"Repo '{repo_id}' not found")

    file_paths = []
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in {"__pycache__", ".git", "node_modules", "venv", ".venv"}]
        for f in files:
            file_paths.append(os.path.join(root, f))

    return build_graph(file_paths, repo_root)


@router.get("/{repo_id}", response_model=GraphResponse)
def get_graph_endpoint(repo_id: str):
    """Get the full dependency graph for a repo."""
    graph = _get_graph(repo_id)
    return GraphResponse(
        repo_id=repo_id,
        nodes=len(graph.nodes),
        edges=len(graph.edges),
        graph=[
            GraphEdgeResponse(source=e.source, target=e.target, import_name=e.import_name)
            for e in graph.edges
        ],
    )


@router.get("/{repo_id}/file", response_model=DependenciesResponse)
def get_file_dependencies(repo_id: str, file_path: str):
    """Get dependencies and dependents for a specific file."""
    graph = _get_graph(repo_id)

    if file_path not in graph.adjacency:
        raise HTTPException(status_code=404, detail=f"File '{file_path}' not found in graph")

    return DependenciesResponse(
        file_path=file_path,
        dependencies=get_dependencies(graph, file_path),
        dependents=get_dependents(graph, file_path),
    )


@router.get("/{repo_id}/path")
def get_path(repo_id: str, source: str, target: str):
    """Find the import chain between two files."""
    graph = _get_graph(repo_id)
    path = trace_path(graph, source, target)

    if path is None:
        return {"path": None, "message": f"No import path from {source} to {target}"}

    return {"path": path, "hops": len(path) - 1}
