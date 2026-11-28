from app.vectorstores.qdrant_store import get_qdrant_client
from app.core.config import settings
from qdrant_client import models

client = get_qdrant_client()
col = settings.QDRANT_COLLECTION

# Qdrant demands these indexes for filtering to work
for field in ["metadata.crop", "metadata.region", "metadata.issue"]:
    print(f"Adding index to {field}...")
    client.create_payload_index(
        collection_name=col,
        field_name=field,
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
print("✅ Done! Qdrant is now ready for filters.")