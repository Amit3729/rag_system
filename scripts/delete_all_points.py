"""Delete ALL points from the Qdrant collection. Run: python scripts/delete_all_points.py"""

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchAny, PayloadSchemaType
from typing import Optional
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))) 

from app.core.config import settings


def delete_all_points_in_collection(
    client: QdrantClient,
    collection_name: str = settings.QDRANT_COLLECTION,
    wait: bool = True,
    batch_size: int = 1000,
    verbose: bool = True
) -> None:
    """
    Deletes ALL points from the specified Qdrant collection.
    
    Two main strategies are supported:
    1. Using scroll + delete in batches (recommended for large collections)
    2. Using a broad Filter with match any value (works only if collection is small)
    
    Args:
        client: Initialized QdrantClient
        collection_name: Name of the collection to clear
        wait: Whether to wait for each delete operation to complete
        batch_size: Number of points to fetch/delete per batch (scroll method)
        verbose: Print progress messages
    """
    print(f"Starting deletion of ALL points in collection: {collection_name}")

    # Option 1: Scroll + batch delete (most reliable for large collections)
    offset = None
    total_deleted = 0

    while True:
        points, next_offset = client.scroll(
            collection_name=collection_name,
            limit=batch_size,
            with_payload=False,          # we don't need payload for deletion
            with_vectors=False,
            offset=offset
        )

        if not points:
            break

        point_ids = [point.id for point in points]

        client.delete(
            collection_name=collection_name,
            points_selector=point_ids,
            wait=wait
        )

        total_deleted += len(point_ids)
        if verbose:
            print(f"Deleted {len(point_ids)} points (total: {total_deleted})")

        offset = next_offset

    if total_deleted == 0:
        print("Collection was already empty.")
    else:
        print(f"✅ Successfully deleted {total_deleted} points from '{collection_name}'")

    # Optional: verify count
    count = client.get_collection(collection_name).points_count
    print(f"Current points in collection: {count}")


# ──────────────────────────────────────────────────────────────────────────────
# Example usage (like your test script)
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from app.core.config import settings

    client = QdrantClient(
        url=settings.QDRANT_URL,
        api_key=settings.QDRANT_API_KEY,
    )

    delete_all_points_in_collection(
        client=client,
        collection_name=settings.QDRANT_COLLECTION,
        wait=True,
        batch_size=500,         # adjust based on memory / performance
        verbose=True
    )