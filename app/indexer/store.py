"""
Store — Qdrant client wrapper for upserting and searching chunks.
"""

from __future__ import annotations

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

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
