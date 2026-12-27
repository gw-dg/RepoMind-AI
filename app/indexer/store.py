"""
Store — Qdrant client wrapper for upserting and searching chunks.
"""

from __future__ import annotations

import json
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from ..config.settings import get_settings


def _get_client() -> QdrantClient:
    settings = get_settings()
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
    )


def create_collection(collection_name: str) -> None:
    """Create a Qdrant collection. Recreates if it already exists."""
    settings = get_settings()
    client = _get_client()

    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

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
) -> None:
    """Upsert vectors with payloads into a collection."""
    client = _get_client()

    points = [
        PointStruct(id=uid, vector=vec, payload=pay)
        for uid, vec, pay in zip(ids, vectors, payloads)
    ]

    # Qdrant accepts batches up to ~1000 points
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
    """Check if a collection exists."""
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

    point = PointStruct(
        id=str(uuid.uuid4()),
        vector=vector,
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
    return chunks
