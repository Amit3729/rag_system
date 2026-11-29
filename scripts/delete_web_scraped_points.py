"""Delete all web-scraped points from the Qdrant collection. Run: python scripts/delete_web_scraped_points.py"""
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, PayloadSchemaType
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from app.core.config import settings

client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
)

# Qdrant requires an index to filter on payload fields like metadata.doc_type.
collection_info = client.get_collection(settings.QDRANT_COLLECTION)
payload_schema = (collection_info.payload_schema or {})
if payload_schema.get("metadata.doc_type") is None:
    client.create_payload_index(
        collection_name=settings.QDRANT_COLLECTION,
        field_name="metadata.doc_type",
        field_schema=PayloadSchemaType.KEYWORD,
    )

client.delete(
    collection_name=settings.QDRANT_COLLECTION,
    points_selector=Filter(
        must=[
            FieldCondition(
                key="metadata.doc_type",
                match=MatchValue(value="web_scraped")
            )
        ]
    ),
    wait=True
)

print("✅ All web_scraped data deleted")
