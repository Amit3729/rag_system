import logging
from typing import List

from langchain_core.documents import Document

from app.ingestion.loader import load_documents
from app.ingestion.splitter import split_documents
from app.ingestion.indexer import create_qdrant_index
from app.core.config import settings
from app.core.constants import DATA_PATH

logger = logging.getLogger(__name__)


class IngestionService:
    def __init__(self, force_recreate: bool = False):
        self.data_path = DATA_PATH
        self.collection_name = settings.QDRANT_COLLECTION
        self.force_recreate = force_recreate

        if not self.data_path.exists():
            raise FileNotFoundError(f"Data path not found: {self.data_path}")

    def run_ingestion(self):
        try:
            logger.info("Starting ingestion from: %s", self.data_path)

            # Load — pass as str; Path objects also work but str is explicit
            logger.info("Loading documents...")
            documents: List[Document] = load_documents(str(self.data_path))
            if not documents:
                logger.warning("No documents found to ingest")
                return None

            logger.info("Loaded %d document(s)", len(documents))

            # Chunk
            logger.info("Chunking documents...")
            chunks: List[Document] = split_documents(documents)
            logger.info("Produced %d chunk(s)", len(chunks))

            if not chunks:
                logger.warning("No chunks produced — nothing to index")
                return None

            # Index
            logger.info("Indexing into Qdrant collection: %s", self.collection_name)
            vector_store = create_qdrant_index(
                chunks=chunks,
                force_recreate=self.force_recreate,
            )

            # vector_store is None when all chunks were filtered by should_ingest_doc
            if vector_store is None:
                logger.warning("Indexing returned None — all chunks were filtered out")
                return None

            # Safe count — guard against None before accessing .client
            try:
                total = vector_store.client.count(self.collection_name).count
                logger.info("Total vectors in collection: %d", total)
            except Exception as count_err:
                logger.warning("Could not fetch vector count: %s", count_err)

            logger.info("Ingestion completed successfully")
            return vector_store

        except Exception as e:
            logger.error("Ingestion failed: %s", e, exc_info=True)
            raise


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    ingestion = IngestionService(force_recreate=False)
    vector_store = ingestion.run_ingestion()

    if vector_store:
        logger.info("Ingestion pipeline completed successfully!")
    else:
        logger.warning("Ingestion pipeline finished but nothing was indexed.")