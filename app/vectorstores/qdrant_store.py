from qdrant_client import QdrantClient
from app.core.config import settings
from qdrant_client.http.models import Filter, FieldCondition, MatchValue


def get_qdrant_client() -> QdrantClient:
    """
    Returns a Qdrant client connected to Cloud using the env settings.
    """
    client = QdrantClient(
        url=settings.QDRANT_URL,      
        api_key=settings.QDRANT_API_KEY,
        timeout=60
    )
    print(f"Qdrant connected: {client}")
    return client

from qdrant_client import QdrantClient
from app.core.config import settings
from qdrant_client.http.models import Filter, FieldCondition, MatchValue


def get_qdrant_client() -> QdrantClient:
    """
    Returns a Qdrant client connected to Cloud using the env settings.
    """
    client = QdrantClient(
        url=settings.QDRANT_URL,      
        api_key=settings.QDRANT_API_KEY,
        timeout=60
    )
    print(f"Qdrant connected: {client}")
    return client


def search(
    client: QdrantClient,
    collection_name: str,
    query_vector: list[float],
    limit: int = 8,
    metadata_filter: dict | None = None,
):
    qfilter = None

    if metadata_filter:
        qfilter = Filter(
            must=[
                FieldCondition(
                    key=k,
                    match=MatchValue(value=v)
                )
                for k, v in metadata_filter.items()
            ]
        )

    hits = client.search(
        collection_name=collection_name,
        query_vector=query_vector,
        limit=limit,
        query_filter=qfilter
    )

    results = []
    for h in hits:
        payload = h.payload or {}

        # 🔑 Universal content extraction
        content = (
            payload.get("page_content")
            or payload.get("text")
            or payload.get("content")
            or ""
        )

        results.append({
            "id": str(h.id),
            "content": content,
            "metadata": payload.get("metadata", {}),
            "score": h.score,
        })

    return results