"""
Store — Qdrant shared client wrapper for hybrid (dense + sparse) collections and safe migration.
"""

from __future__ import annotations

import threading
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    CreateAlias,
    CreateAliasOperation,
    DeleteAlias,
    DeleteAliasOperation,
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    Modifier,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from ..config.settings import get_settings

_client_lock = threading.Lock()
_qdrant_client: QdrantClient | None = None


def get_qdrant_client() -> QdrantClient:
    """Return a shared, thread-safe QdrantClient instance."""
    global _qdrant_client
    with _client_lock:
        if _qdrant_client is None:
            settings = get_settings()
            _qdrant_client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key or None,
            )
        return _qdrant_client


def set_qdrant_client(client: QdrantClient | None) -> None:
    """Override or reset the shared QdrantClient (for DI/tests)."""
    global _qdrant_client
    with _client_lock:
        _qdrant_client = client


def close_qdrant_client() -> None:
    """Close and clear the shared QdrantClient during app shutdown."""
    global _qdrant_client
    with _client_lock:
        if _qdrant_client is not None:
            try:
                _qdrant_client.close()
            except Exception:
                pass
            _qdrant_client = None


def _get_client() -> QdrantClient:
    return get_qdrant_client()


def collection_uses_hybrid_vectors(collection_name: str) -> bool:
    """Inspect collection schema to check whether named 'dense' + 'sparse' vectors exist."""
    client = _get_client()
    try:
        info = client.get_collection(collection_name)
        params = info.config.params
        vectors = getattr(params, "vectors", None)
        sparse = getattr(params, "sparse_vectors", None)
        return isinstance(vectors, dict) and "dense" in vectors and isinstance(sparse, dict) and "sparse" in sparse
    except Exception:
        return False


def _collection_uses_named_dense(client: QdrantClient, collection_name: str) -> bool:
    try:
        info = client.get_collection(collection_name)
        vectors = getattr(info.config.params, "vectors", None)
        return isinstance(vectors, dict) and "dense" in vectors
    except Exception:
        return False


def create_collection(collection_name: str, hybrid: bool = True) -> None:
    """Create a Qdrant collection (hybrid dense+sparse by default). Recreates if exists."""
    settings = get_settings()
    client = _get_client()

    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    if hybrid:
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": VectorParams(
                    size=settings.embedding_dimensions,
                    distance=Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(modifier=Modifier.IDF),
            },
        )
    else:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=settings.embedding_dimensions,
                distance=Distance.COSINE,
            ),
        )


def upsert_points(
    collection_name: str,
    ids: list[str],
    vectors: list[list[float]],
    payloads: list[dict],
    sparse_vectors: list[SparseVector] | None = None,
) -> None:
    """Upsert dense (and optional sparse) vectors with payloads into a collection."""
    client = _get_client()
    named_dense = sparse_vectors is not None or _collection_uses_named_dense(client, collection_name)

    points: list[PointStruct] = []
    for idx, (uid, vec, pay) in enumerate(zip(ids, vectors, payloads)):
        if named_dense:
            vec_payload: dict[str, Any] = {"dense": vec}
            if sparse_vectors is not None and idx < len(sparse_vectors):
                vec_payload["sparse"] = sparse_vectors[idx]
            points.append(PointStruct(id=uid, vector=vec_payload, payload=pay))
        else:
            points.append(PointStruct(id=uid, vector=vec, payload=pay))

    batch_size = 500
    for i in range(0, len(points), batch_size):
        client.upsert(
            collection_name=collection_name,
            points=points[i : i + batch_size],
        )


def delete_collection(collection_name: str) -> None:
    """Delete a collection if it exists."""
    client = _get_client()
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)


def collection_exists(collection_name: str) -> bool:
    """Check if a collection (or alias) exists."""
    client = _get_client()
    return client.collection_exists(collection_name)


def get_collection_info(collection_name: str) -> dict:
    """Get collection info (point count, etc.)."""
    client = _get_client()
    info = client.get_collection(collection_name)
    return {
        "name": collection_name,
        "points_count": info.points_count,
    }


def list_collection_aliases() -> list[dict[str, str]]:
    """List Qdrant collection aliases."""
    client = _get_client()
    resp = client.get_aliases()
    return [
        {"alias_name": a.alias_name, "collection_name": a.collection_name}
        for a in getattr(resp, "aliases", [])
    ]


def switch_collection_alias(alias_name: str, target_collection: str) -> None:
    """Atomically create/reassign an alias to target_collection."""
    client = _get_client()
    operations: list[Any] = []
    for item in list_collection_aliases():
        if item["alias_name"] == alias_name:
            operations.append(
                DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias_name))
            )
            break
    operations.append(
        CreateAliasOperation(
            create_alias=CreateAlias(
                collection_name=target_collection,
                alias_name=alias_name,
            )
        )
    )
    client.update_collection_aliases(change_aliases_operations=operations)


def store_special_chunk(
    collection_name: str,
    element_type: str,
    name: str,
    data: str,
    vector: list[float],
    extra_payload: dict | None = None,
) -> None:
    """Store a special chunk (graph, summary) in Qdrant."""
    client = _get_client()

    payload: dict = {
        "element_type": element_type,
        "name": name,
        "text": data,
        "repo_id": collection_name,
        "file_path": "",
        "language": "",
        "start_line": 0,
        "end_line": 0,
        "parent": None,
    }
    if extra_payload:
        payload.update(extra_payload)

    named_dense = _collection_uses_named_dense(client, collection_name)
    vec_arg: Any = {"dense": vector} if named_dense else vector

    point = PointStruct(
        id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"special:{collection_name}:{element_type}:{name}")),
        vector=vec_arg,
        payload=payload,
    )
    client.upsert(collection_name=collection_name, points=[point])


def get_special_chunk(
    collection_name: str,
    element_type: str,
    name: str | None = None,
) -> dict | None:
    """Retrieve a special chunk by element_type (and optionally name)."""
    client = _get_client()

    conditions: list[FieldCondition] = [
        FieldCondition(key="element_type", match=MatchValue(value=element_type))
    ]
    if name:
        conditions.append(
            FieldCondition(key="name", match=MatchValue(value=name))
        )

    results = client.scroll(
        collection_name=collection_name,
        scroll_filter=Filter(must=conditions),  # type: ignore[arg-type]
        limit=1,
    )

    points = results[0]
    if points:
        return points[0].payload
    return None


def get_chunks_by_file(
    collection_name: str,
    file_path: str,
    start_line: int | None = None,
    end_line: int | None = None,
    batch_size: int = 100,
) -> list[dict]:
    """Retrieve all chunks for a specific file_path via Qdrant scroll pagination."""
    client = _get_client()
    normalized = file_path.replace("\\", "/")
    scroll_filter = Filter(
        must=[FieldCondition(key="file_path", match=MatchValue(value=normalized))]
    )

    chunks: list[dict] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=scroll_filter,  # type: ignore[arg-type]
            limit=batch_size,
            offset=offset,
        )
        for point in points:
            if point.payload:
                chunks.append(point.payload)
        if offset is None:
            break

    chunks.sort(key=lambda c: (c.get("start_line", 0), c.get("end_line", 0)))
    if start_line is not None or end_line is not None:
        lo = start_line if start_line is not None else 1
        hi = end_line if end_line is not None else 10**9
        chunks = [
            c
            for c in chunks
            if c.get("end_line", 0) >= lo and c.get("start_line", 0) <= hi
        ]
    return chunks
