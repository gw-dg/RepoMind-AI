"""
API v1 routes — all endpoints for the frontend.
"""

import json
import os
import queue
import shutil
import threading
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent

from ..agent.agent import run_agent
from ..chunker.chunk_builder import chunk_file
from ..chunker.language_loader import LanguageLoader
from ..config.settings import get_settings
from ..db.engine import get_db
from ..db.session_store import (
    add_message,
    create_session,
    delete_session,
    get_messages,
    get_session,
    list_sessions,
)
from ..graph.builder import build_graph
from ..graph.models import DependencyGraph
from ..indexer.embedder import embed_single
from ..indexer.indexer import index_repo
from ..indexer.progress import progress_store
from ..indexer.store import (
    collection_exists,
    delete_collection,
    get_special_chunk,
    store_special_chunk,
)
from ..pipeline import process_repo
from ..summarizer.repo_summarizer import summarize_repo
from .schemas import (
    CancelResponse,
    ChatRequest,
    FileResponse,
    GraphEdgeResponse,
    GraphResponse,
    MessageResponse,
    RepoRequest,
    RepoResponse,
    RepoStatusResponse,
    SessionDetailResponse,
    SessionResponse,
    TreeNode,
    TreeResponse,
)

router = APIRouter(prefix="/api/v1", tags=["v1"])


def _get_repo_root(repo_id: str) -> Path:
    """Resolve and validate the repository directory under settings.clone_path."""
    if not repo_id or repo_id in {".", ".."} or "/" in repo_id or "\\" in repo_id:
        raise HTTPException(status_code=400, detail="Invalid repo_id")
    base = Path(get_settings().clone_path).resolve()
    repo_root = (base / repo_id).resolve()
    if not repo_root.is_relative_to(base):
        raise HTTPException(status_code=400, detail="Invalid repo_id")
    return repo_root


def _resolve_repo_file(repo_id: str, file_path: str) -> tuple[Path, str]:
    """Resolve a repo-relative file_path safely, blocking traversal and absolute paths."""
    if not file_path or Path(file_path).is_absolute() or "\x00" in file_path:
        raise HTTPException(status_code=400, detail="Invalid file path")

    repo_root = _get_repo_root(repo_id)
    candidate = (repo_root / file_path).resolve()
    if not candidate.is_relative_to(repo_root) or candidate == repo_root:
        raise HTTPException(status_code=400, detail="Invalid file path")

    rel_posix = candidate.relative_to(repo_root).as_posix()
    return candidate, rel_posix


def _parse_repo_id(github_url: str) -> str:
    """Extract and normalize repo_id from a Git URL (stripping .git suffix)."""
    name = github_url.strip().rstrip("/").split("/")[-1].removesuffix(".git")
    if not name or name in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid GitHub repository URL")
    return name


def _parse_uuid(value: str, field_name: str = "session_id") -> uuid.UUID:
    """Parse a UUID string or raise HTTP 400."""
    try:
        return uuid.UUID(value)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid {field_name}")


# -------------------------------------------------------
# Background pipeline worker
# -------------------------------------------------------

def _run_pipeline_background(repo_id: str, github_url: str, job_id: float) -> None:
    """Full pipeline in a background thread: clone → chunk → embed → graph → summary."""
    try:
        # Step 1: Clone + chunk
        progress_store.update(repo_id, job_id, status="cloning", message="Cloning repository...")
        pipeline_result = process_repo(github_url)

        if progress_store.is_cancelled(repo_id, job_id):
            _cleanup_repo(repo_id, pipeline_result.repo_path, job_id)
            return

        progress_store.update(
            repo_id, job_id,
            status="embedding",
            total_chunks=pipeline_result.total_chunks,
            message=f"Embedding {pipeline_result.total_chunks} chunks...",
        )

        # Step 2: Embed + store
        index_result = index_repo(pipeline_result.repo_name, pipeline_result.chunks, job_id=job_id)

        if progress_store.is_cancelled(repo_id, job_id):
            _cleanup_repo(repo_id, pipeline_result.repo_path, job_id)
            return

        if index_result.errors:
            progress_store.update(
                repo_id, job_id,
                status="failed",
                message=f"Embedding failed: {index_result.errors[0][:200]}",
            )
            return

        # Step 3: Build + store dependency graph
        progress_store.update(repo_id, job_id, status="storing", message="Building dependency graph...")
        try:
            file_paths = []
            for root, dirs, files in os.walk(pipeline_result.repo_path):
                dirs[:] = [d for d in dirs if d not in {"__pycache__", ".git", "node_modules", "venv", ".venv"}]
                for f in files:
                    file_paths.append(os.path.join(root, f))

            graph = build_graph(file_paths, pipeline_result.repo_path)
            graph_data = json.dumps(graph.model_dump())
            graph_vector = embed_single("dependency graph file imports architecture")
            store_special_chunk(repo_id, "dependency_graph", "dependency_graph", graph_data, graph_vector)
        except Exception:
            pass  # Graph failure shouldn't block

        if progress_store.is_cancelled(repo_id, job_id):
            _cleanup_repo(repo_id, pipeline_result.repo_path, job_id)
            return

        # Step 4: Generate + store repo summary
        progress_store.update(repo_id, job_id, status="storing", message="Generating repo summary...")
        try:
            languages = list({
                LanguageLoader.detect_language(fp) or ""
                for fp in file_paths
            } - {""})
            summary_result = summarize_repo(repo_id, pipeline_result.chunks, graph, languages)
            summary_vector = embed_single("repository architecture overview summary")
            store_special_chunk(repo_id, "repo_summary", "repo_summary", json.dumps(summary_result.model_dump()), summary_vector)
        except Exception:
            pass  # Summary failure shouldn't block

        progress_store.update(
            repo_id, job_id,
            status="done",
            indexed_chunks=index_result.indexed_chunks,
            message="Indexing complete",
        )

    except InterruptedError:
        _cleanup_repo(repo_id, str(Path(get_settings().clone_path) / repo_id), job_id)
    except Exception as e:
        progress_store.update(repo_id, job_id, status="failed", message=str(e)[:300])


def _cleanup_repo(repo_id: str, repo_path: str, job_id: float | None = None) -> None:
    """Clean up a cancelled/failed repo."""
    if job_id is None:
        job = progress_store.get(repo_id)
        job_id = job.job_id if job else None
    if job_id is not None:
        progress_store.update(repo_id, job_id, status="cancelled", message="Cancelled by user")
    if collection_exists(repo_id):
        delete_collection(repo_id)
    if os.path.exists(repo_path):
        shutil.rmtree(repo_path, ignore_errors=True)


# -------------------------------------------------------
# 1) POST /api/v1/repo — start full pipeline (background)
# -------------------------------------------------------

@router.post("/repo", response_model=RepoResponse)
def ingest_repo(request: RepoRequest):
    """Start the full pipeline: clone → chunk → embed → graph → summary. Runs in background."""
    repo_id = _parse_repo_id(request.github_url)

    # Check if already processing
    existing = progress_store.get(repo_id)
    if existing and existing.status in ("cloning", "embedding", "storing"):
        return RepoResponse(
            repo_id=repo_id,
            status="already_processing",
            message=f"Repo is already being processed: {existing.status}",
        )

    # Create progress entry and start background thread
    job_id = progress_store.create(repo_id)

    thread = threading.Thread(
        target=_run_pipeline_background,
        args=(repo_id, request.github_url, job_id),
        daemon=True,
    )
    thread.start()

    return RepoResponse(
        repo_id=repo_id,
        status="processing",
        message="Pipeline started. Poll GET /api/v1/status/{repo_id} for progress.",
    )


# -------------------------------------------------------
# 2) GET /api/v1/status/{repo_id} — poll progress
# -------------------------------------------------------

@router.get("/status/{repo_id}", response_model=RepoStatusResponse)
def get_status(repo_id: str):
    """Get indexing progress for a repo."""
    job = progress_store.get(repo_id)

    if job:
        return RepoStatusResponse(
            repo_id=repo_id,
            status=job.status,
            progress=job.progress,
            total_chunks=job.total_chunks,
            indexed_chunks=job.indexed_chunks,
            total_batches=job.total_batches,
            current_batch=job.current_batch,
            eta_seconds=job.eta_seconds,
            message=job.message,
        )

    # No active job — check if already indexed
    if collection_exists(repo_id):
        from ..indexer.store import get_collection_info
        info = get_collection_info(repo_id)
        return RepoStatusResponse(
            repo_id=repo_id,
            status="done",
            progress=100,
            total_chunks=info["points_count"],
            indexed_chunks=info["points_count"],
            message="Indexed",
        )

    return RepoStatusResponse(
        repo_id=repo_id,
        status="not_found",
        progress=0,
        total_chunks=0,
        indexed_chunks=0,
        message="Repo not indexed",
    )


# -------------------------------------------------------
# 3) POST /api/v1/cancel/{repo_id} — cancel pipeline
# -------------------------------------------------------

@router.post("/cancel/{repo_id}", response_model=CancelResponse)
def cancel_repo(repo_id: str):
    """Cancel an in-progress pipeline and clean up."""
    job = progress_store.get(repo_id)

    if not job:
        # Not processing — check if indexed, delete if so
        if collection_exists(repo_id):
            delete_collection(repo_id)
            repo_path = str(Path(get_settings().clone_path) / repo_id)
            if os.path.exists(repo_path):
                shutil.rmtree(repo_path, ignore_errors=True)
            return CancelResponse(repo_id=repo_id, status="deleted", message="Repo deleted")
        raise HTTPException(status_code=404, detail=f"Repo '{repo_id}' not found")

    if job.status in ("done", "failed", "cancelled"):
        return CancelResponse(repo_id=repo_id, status=job.status, message="Already finished")

    # Signal cancellation
    progress_store.update(repo_id, job.job_id, cancel_requested=True)
    return CancelResponse(repo_id=repo_id, status="cancelling", message="Cancel requested")


# -------------------------------------------------------
# 4) POST /api/v1/chat — SSE streaming agent
# -------------------------------------------------------

@router.post("/chat", response_class=EventSourceResponse)
def chat_stream(chat_input: ChatRequest):
    """Chat with the agent. Returns SSE stream with tool calls and final answer.
    Creates a session on first message if session_id is None."""
    if not collection_exists(chat_input.repo_id):
        raise HTTPException(status_code=404, detail=f"Repo '{chat_input.repo_id}' not found")

    parsed_session_id = (
        _parse_uuid(chat_input.session_id, "session_id")
        if chat_input.session_id
        else None
    )

    def event_stream():
        db = next(get_db())
        session_id = parsed_session_id

        try:
            # Create or get session
            if session_id is None:
                # Create new session named after first message
                session = create_session(db, chat_input.repo_id, chat_input.question)
                session_id = session.id

                # Send session_id to frontend
                yield ServerSentEvent(
                    data=json.dumps({
                        "type": "session_created",
                        "session_id": str(session_id),
                        "name": session.name,
                    }),
                    event="session_created",
                )

            # Save user message
            add_message(db, session_id, "user", chat_input.question)

            # Run agent in worker thread and stream tool_call events as they happen
            event_q: queue.Queue[tuple[str, object]] = queue.Queue()

            def _on_tool_call(tc_info: dict) -> None:
                event_q.put(("tool_call", tc_info))

            def _worker() -> None:
                try:
                    resp = run_agent(
                        chat_input.repo_id,
                        chat_input.question,
                        session_id=str(session_id) if session_id else None,
                        on_tool_call=_on_tool_call,
                    )
                    event_q.put(("done", resp))
                except Exception as exc:
                    event_q.put(("error", exc))

            threading.Thread(target=_worker, daemon=True).start()

            response = None
            while True:
                kind, payload = event_q.get()
                if kind == "tool_call":
                    tc_info = payload  # type: ignore[assignment]
                    yield ServerSentEvent(
                        data=json.dumps({
                            "type": "tool_call",
                            "tool": tc_info["tool"],  # type: ignore[index]
                            "args": tc_info["args"],  # type: ignore[index]
                        }),
                        event="tool_call",
                    )
                elif kind == "done":
                    response = payload  # type: ignore[assignment]
                    break
                elif kind == "error":
                    raise payload  # type: ignore[misc]

            yield ServerSentEvent(
                data=json.dumps({
                    "type": "answer",
                    "content": response.answer,
                    "iterations": response.iterations,
                    "session_id": str(session_id),
                }),
                event="answer",
            )

            # Save assistant message
            tool_calls_data = [
                {"tool": tc.tool, "args": tc.args, "result": tc.result}
                for tc in response.tool_calls
            ] if response.tool_calls else None

            add_message(db, session_id, "assistant", response.answer, tool_calls_data)

        except Exception as e:
            yield ServerSentEvent(
                data=json.dumps({"type": "error", "content": str(e)}),
                event="error",
            )
        finally:
            db.close()

    return event_stream()


# -------------------------------------------------------
# 5) GET /api/v1/treelist/{repo_id} — file tree
# -------------------------------------------------------

def _build_tree(root_path: str) -> list[TreeNode]:
    """Build a tree structure from a directory."""
    skip = {"__pycache__", ".git", "node_modules", "venv", ".venv", ".pytest_cache"}
    nodes = []

    try:
        entries = sorted(os.listdir(root_path))
    except OSError:
        return nodes

    # Directories first, then files
    dirs = []
    files = []
    for entry in entries:
        full_path = os.path.join(root_path, entry)
        if os.path.isdir(full_path):
            if entry not in skip:
                dirs.append(entry)
        else:
            files.append(entry)

    for d in dirs:
        full_path = os.path.join(root_path, d)
        rel_path = d
        children = _build_tree(full_path)
        nodes.append(TreeNode(name=d, path=rel_path, type="directory", children=children))

    for f in files:
        nodes.append(TreeNode(name=f, path=f, type="file"))

    return nodes


def _set_paths(nodes: list[TreeNode], prefix: str = "") -> None:
    """Set full relative paths on tree nodes."""
    for node in nodes:
        node.path = f"{prefix}/{node.name}" if prefix else node.name
        if node.type == "directory":
            _set_paths(node.children, node.path)


@router.get("/treelist/{repo_id}", response_model=TreeResponse)
def get_treelist(repo_id: str):
    """Get the file tree for a repo."""
    repo_path = _get_repo_root(repo_id)
    if not repo_path.exists():
        raise HTTPException(status_code=404, detail=f"Repo '{repo_id}' not found on disk")

    tree = _build_tree(str(repo_path))
    _set_paths(tree)

    return TreeResponse(repo_id=repo_id, tree=tree)


# -------------------------------------------------------
# 6) GET /api/v1/graph/{repo_id} — dependency graph
# -------------------------------------------------------

@router.get("/graph/{repo_id}", response_model=GraphResponse)
def get_graph(repo_id: str):
    """Get the dependency graph for a repo."""
    stored = get_special_chunk(repo_id, "dependency_graph")
    if stored and stored.get("text"):
        data = json.loads(stored["text"])
        graph = DependencyGraph(**data)
        return GraphResponse(
            repo_id=repo_id,
            nodes=len(graph.nodes),
            edges=len(graph.edges),
            graph=[
                GraphEdgeResponse(source=e.source, target=e.target)
                for e in graph.edges
            ],
        )

    raise HTTPException(status_code=404, detail=f"No graph found for '{repo_id}'")


# -------------------------------------------------------
# 7) GET /api/v1/file/{repo_id} — file content + deps
# -------------------------------------------------------

@router.get("/file/{repo_id}/{file_path:path}", response_model=FileResponse)
def get_file(repo_id: str, file_path: str):
    """Get file content + dependencies for the context panel."""
    full_path, rel_posix = _resolve_repo_file(repo_id, file_path)

    if not full_path.is_file():
        raise HTTPException(status_code=404, detail=f"File '{rel_posix}' not found")

    # Read file content
    try:
        with open(full_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read file: {e}")

    # Detect language
    language = LanguageLoader.detect_language(rel_posix) or "text"
    lines = content.count("\n") + 1

    # Get dependencies from stored graph
    dependencies: list[str] = []
    dependents: list[str] = []

    stored = get_special_chunk(repo_id, "dependency_graph")
    if stored and stored.get("text"):
        graph_data = json.loads(stored["text"])
        graph = DependencyGraph(**graph_data)
        dependencies = graph.adjacency.get(rel_posix, [])
        dependents = graph.reverse.get(rel_posix, [])

    return FileResponse(
        file_path=rel_posix,
        language=language,
        content=content,
        lines=lines,
        dependencies=dependencies,
        dependents=dependents,
    )


# -------------------------------------------------------
# 8) GET /api/v1/repos — list all indexed repos
# -------------------------------------------------------

@router.get("/repos")
def list_repos():
    """List all indexed repos."""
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


# -------------------------------------------------------
# 9) GET /api/v1/sessions/{repo_id} — list sessions
# -------------------------------------------------------

@router.get("/sessions/{repo_id}")
def get_sessions(repo_id: str):
    """List all chat sessions for a repo."""
    db = next(get_db())
    try:
        sessions = list_sessions(db, repo_id)
        return {
            "sessions": [
                SessionResponse(
                    id=str(s.id),
                    repo_id=s.repo_id,
                    name=s.name,
                    created_at=s.created_at.isoformat(),
                    updated_at=s.updated_at.isoformat(),
                )
                for s in sessions
            ]
        }
    finally:
        db.close()


# -------------------------------------------------------
# 10) GET /api/v1/sessions/{repo_id}/{session_id} — get messages
# -------------------------------------------------------

@router.get("/sessions/{repo_id}/{session_id}", response_model=SessionDetailResponse)
def get_session_detail(repo_id: str, session_id: str):
    """Get a session with all its messages."""
    parsed_id = _parse_uuid(session_id, "session_id")
    db = next(get_db())
    try:
        session = get_session(db, parsed_id)
        if not session or session.repo_id != repo_id:
            raise HTTPException(status_code=404, detail="Session not found")

        messages = get_messages(db, session.id)

        return SessionDetailResponse(
            session=SessionResponse(
                id=str(session.id),
                repo_id=session.repo_id,
                name=session.name,
                created_at=session.created_at.isoformat(),
                updated_at=session.updated_at.isoformat(),
            ),
            messages=[
                MessageResponse(
                    id=str(m.id),
                    role=m.role,
                    content=m.content,
                    tool_calls=m.tool_calls,
                    created_at=m.created_at.isoformat(),
                )
                for m in messages
            ],
        )
    finally:
        db.close()


# -------------------------------------------------------
# 11) DELETE /api/v1/sessions/{repo_id}/{session_id} — delete session
# -------------------------------------------------------

@router.delete("/sessions/{repo_id}/{session_id}")
def delete_session_endpoint(repo_id: str, session_id: str):
    """Delete a chat session and its messages."""
    parsed_id = _parse_uuid(session_id, "session_id")
    db = next(get_db())
    try:
        success = delete_session(db, parsed_id)
        if not success:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"status": "deleted"}
    finally:
        db.close()


# -------------------------------------------------------
# 12) GET /api/v1/summary/{repo_id}/file — file summary (lazy cached)
# -------------------------------------------------------

@router.get("/summary/{repo_id}/file")
def get_file_summary_endpoint(repo_id: str, file_path: str):
    """Get AI summary for a specific file. Lazy-cached in Qdrant."""
    from ..summarizer.file_summarizer import summarize_file

    full_path, rel_posix = _resolve_repo_file(repo_id, file_path)

    # 1. Check Qdrant cache
    cache_name = f"file_summary:{rel_posix}"
    stored = get_special_chunk(repo_id, "file_summary", name=cache_name)
    if stored and stored.get("text"):
        return json.loads(stored["text"])

    # 2. Not cached — generate it
    if not full_path.is_file():
        raise HTTPException(status_code=404, detail=f"File '{rel_posix}' not found")

    try:
        with open(full_path, "rb") as f:
            chunks = chunk_file(rel_posix, f.read())
    except Exception:
        raise HTTPException(status_code=400, detail=f"Could not chunk '{rel_posix}'")

    if not chunks:
        raise HTTPException(status_code=400, detail=f"No chunks for '{rel_posix}'")

    # Get graph for context
    graph_stored = get_special_chunk(repo_id, "dependency_graph")
    if graph_stored and graph_stored.get("text"):
        graph = DependencyGraph(**json.loads(graph_stored["text"]))
    else:
        graph = DependencyGraph(nodes=[], edges=[], adjacency={}, reverse={})

    summary = summarize_file(rel_posix, chunks, graph)

    response_data = {
        "file_path": summary.file_path,
        "language": summary.language,
        "summary": summary.summary,
        "dependencies": summary.dependencies,
        "dependents": summary.dependents,
    }

    # 3. Store in Qdrant for future
    try:
        vector = embed_single(f"file summary {rel_posix}")
        store_special_chunk(
            collection_name=repo_id,
            element_type="file_summary",
            name=cache_name,
            data=json.dumps(response_data),
            vector=vector,
            extra_payload={"file_path": rel_posix},
        )
    except Exception:
        pass

    return response_data
