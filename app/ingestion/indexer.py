import re
import logging
from typing import List, Optional

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document

from app.core.config import settings
from app.embeddings.embedding_model import get_embedding_model
from app.vectorstores.qdrant_store import get_qdrant_client
from app.vectorstores.create_collection import create_collection_if_not_exists
from app.ingestion.metadata import should_ingest_doc

logger = logging.getLogger(__name__)

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

INTENT_RULES = [
    ("fertilizer", re.compile(r"\b(fertilizer|urea|dap|npk|manure|compost|मल|खाद|युरिया|डीएपी)\b", re.I)),
    ("pest",       re.compile(r"\b(pest|insect|aphid|mite|borer|किरा|कीरा)\b", re.I)),
    ("disease",    re.compile(r"\b(disease|fungus|blight|rot|mildew|रोग|ढुसी|फफूँदी)\b", re.I)),
    ("irrigation", re.compile(r"\b(irrigation|water|पानी|सिंचाइ)\b", re.I)),
]


def infer_intent(text: str) -> str:
    for name, rx in INTENT_RULES:
        if rx.search(text or ""):
            return name
    return "general"


def enrich_chunk_metadata(chunks: List[Document]) -> List[Document]:
    """
    Fill in metadata fields NOT already set by the loader or chunker.
    Uses setdefault() throughout so richer upstream values are never overwritten.

    Fields set upstream that we must NOT touch:
      - language      (chunker sets per-chunk, loader sets per-doc)
      - chunk_kind    (chunker: "text" | "table" | "row")
      - chunk_index   (chunker)
      - section_title (chunker, when a heading preceded the block)
      - doc_type      (loader: "disease_schema", "generic_csv", "pdf_chunk" …)
      - ocr_engine    (loader: "tesseract_nep" when OCR path was used)
    """
    for d in chunks:
        d.metadata = d.metadata or {}
        txt = d.page_content or ""

        d.metadata.setdefault("domain", "agri")

        # Language: chunker sets this per-chunk; only fill if genuinely missing
        d.metadata.setdefault(
            "language",
            "ne" if DEVANAGARI_RE.search(txt) else "en",
        )

        # Intent is not set upstream — always infer from chunk content
        d.metadata.setdefault("intent", infer_intent(txt))

        d.metadata.setdefault("file_type", "")

        # doc_type: only fill when completely absent
        # DO NOT use d.metadata["doc_type"] = ... here — that overwrites values
        # like "disease_schema" that the CSV loader set.
        if not d.metadata.get("doc_type"):
            ft = (d.metadata.get("file_type") or "").lower()
            if ft == ".pdf":
                d.metadata["doc_type"] = "pdf_chunk"
            elif ft == ".csv":
                d.metadata["doc_type"] = "csv_row"
            else:
                d.metadata["doc_type"] = "chunk"

        # ocr_engine flows through untouched — no action needed

    return chunks


def create_qdrant_index(
    chunks: List[Document],
    force_recreate: bool = False,
) -> Optional[QdrantVectorStore]:
    """
    Enrich metadata, filter, then upsert chunks into Qdrant.
    Returns the QdrantVectorStore, or None if nothing was indexed.
    """
    if not chunks:
        logger.warning("create_qdrant_index called with empty chunk list")
        return None

    # Filter once, up-front — removed the duplicate call that was here before
    chunks = [c for c in chunks if should_ingest_doc(c)]
    if not chunks:
        logger.warning("No chunks remain after should_ingest_doc filtering")
        return None

    chunks = enrich_chunk_metadata(chunks)

    embeddings = get_embedding_model()
    client = get_qdrant_client()

    create_collection_if_not_exists(vector_size=1024, force_recreate=force_recreate)

    logger.info(f"Indexing {len(chunks)} chunks into '{settings.QDRANT_COLLECTION}'")

    # Breakdown log — useful for spotting OCR vs fast-path and language split
    ocr_count = sum(1 for c in chunks if c.metadata.get("ocr_engine"))
    ne_count  = sum(1 for c in chunks if c.metadata.get("language") == "ne")
    logger.info(
        f"  OCR chunks: {ocr_count} | Nepali: {ne_count} "
        f"| English: {len(chunks) - ne_count}"
    )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=settings.QDRANT_COLLECTION,
        embedding=embeddings,
    )
    vector_store.add_documents(documents=chunks, batch_size=32)
    return vector_store


def load_qdrant_vector() -> QdrantVectorStore:
    embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
    return QdrantVectorStore(
        client=get_qdrant_client(),
        collection_name=settings.QDRANT_COLLECTION,
        embedding=embeddings,
    )