from qdrant_client.models import VectorParams, Distance, PayloadSchemaType
from app.vectorstores.qdrant_store import get_qdrant_client
from app.core.config import settings

def create_collection_if_not_exists(vector_size: int, force_recreate: bool = False):
    client = get_qdrant_client()

    if force_recreate and client.collection_exists(settings.QDRANT_COLLECTION):
        client.delete_collection(settings.QDRANT_COLLECTION)

    if not client.collection_exists(settings.QDRANT_COLLECTION):
        client.create_collection(
            collection_name=settings.QDRANT_COLLECTION,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE
            )
        )

        for field in ["metadata.crop", "metadata.region", "metadata.issue"]:
            client.create_payload_index(
                collection_name=settings.QDRANT_COLLECTION,
                field_name=field,
                field_schema=PayloadSchemaType.KEYWORD,
            )