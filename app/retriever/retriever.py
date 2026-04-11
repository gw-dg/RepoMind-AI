from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from ..config.settings import get_settings
from ..indexer.embedder import embed_single
from .models import RetrievalResultData


def _get_client() -> QdrantClient:
    settings = get_settings()
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
    )


def retrieve(
    query: str,
    repo_id: str,
    top_k: int = 5,
    language: str | None = None,
    element_type: str | None = None,
) -> list[RetrievalResultData]:
    """
    Embed a query and search Qdrant for similar chunks.

    Args:
        query: User's question.
        repo_id: Collection name in Qdrant.
        top_k: Number of results to return.
        language: Optional filter by language.
        element_type: Optional filter by element type.

    Returns:
        List of retrieval results ranked by similarity.
    """
    # 1. Embed the query
    query_vector = embed_single(query)

    # 2. Build filters
    conditions = []
    if language:
        conditions.append(
            FieldCondition(key="language", match=MatchValue(value=language))
        )
    if element_type:
        conditions.append(
            FieldCondition(key="element_type", match=MatchValue(value=element_type))
        )

    search_filter = Filter(must=conditions) if conditions else None

    # 3. Search Qdrant
    client = _get_client()
    response = client.query_points(
        collection_name=repo_id,
        query=query_vector,
        query_filter=search_filter,
        limit=top_k,
    )

    # 4. Map to RetrievalResultData
    retrieval_results = []
    for point in response.points:
        payload = point.payload or {}
        retrieval_results.append(
            RetrievalResultData(
                text=payload.get("text", ""),
                score=point.score or 0.0,
                file_path=payload.get("file_path", ""),
                element_type=payload.get("element_type", ""),
                name=payload.get("name", ""),
                language=payload.get("language", ""),
                start_line=payload.get("start_line", 0),
                end_line=payload.get("end_line", 0),
                parent=payload.get("parent"),
            )
        )

    return retrieval_results