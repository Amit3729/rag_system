import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from app.api._utils import sanitize_filename
from app.ingestion.indexer import create_qdrant_index
from app.ingestion.loader import load_csv_as_documents
from app.ingestion.metadata import detect_lang, infer_doc_type, infer_intent_simple

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ingestion"])

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}
MAX_FILES_PER_REQUEST = 10
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024


class IngestResponse(BaseModel):
    status: str
    chunks_indexed: int
    files_processed: int
    warnings: list[str] = Field(default_factory=list)


@router.post(
    "/documents",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
)
async def ingest_documents(
    files: list[UploadFile] = File(...),
    source: str = Form(default="user_upload"),
    chunk_size: int = Form(default=800),
    chunk_overlap: int = Form(default=100),
):
    """
    Upload PDF/csv or text files, split into chunks, and index them in Qdrant.
    """
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files provided",
        )

    if len(files) > MAX_FILES_PER_REQUEST:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Upload at most {MAX_FILES_PER_REQUEST} files per request",
        )

    if chunk_size < 100 or chunk_size > 5000:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="chunk_size must be between 100 and 5000",
        )

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="chunk_overlap must be non-negative and smaller than chunk_size",
        )

    temp_dir = Path(tempfile.mkdtemp())
    all_chunks: list[Document] = []
    files_processed = 0
    warnings: list[str] = []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )

    try:
        for file in files:
            try:
                file_name = sanitize_filename(file.filename)
                file_path = temp_dir / file_name
                file_bytes = await file.read()

                if len(file_bytes) > MAX_FILE_SIZE_BYTES:
                    warnings.append(
                        f"{file_name}: skipped because it exceeds "
                        f"{MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB"
                    )
                    continue

                with file_path.open("wb") as buffer:
                    buffer.write(file_bytes)

                suffix = file_path.suffix.lower()
                if suffix not in SUPPORTED_EXTENSIONS:
                    warnings.append(f"{file_name}: unsupported file type")
                    continue

                docs: list[Document] = []
                chunks: list[Document] = []

                if suffix == ".pdf":
                    docs = PyPDFLoader(str(file_path)).load()
                    chunks = text_splitter.split_documents(docs)
                elif suffix in {".txt", ".md"}:
                    docs = TextLoader(str(file_path), encoding="utf-8").load()
                    chunks = text_splitter.split_documents(docs)
                elif suffix == ".csv":
                    docs = load_csv_as_documents(str(file_path))
                    if not docs:
                        warnings.append(f"{file_name}: CSV produced no documents")
                        continue
                    for document in docs:
                        if len(document.page_content) > chunk_size:
                            chunks.extend(text_splitter.split_documents([document]))
                        else:
                            chunks.append(document)

                for index, chunk in enumerate(chunks):
                    chunk.metadata = chunk.metadata or {}
                    chunk.metadata.update(
                        {
                            "source": source,
                            "file_name": file_name,
                            "file_type": suffix,
                            "language": detect_lang(chunk.page_content),
                            "doc_type": chunk.metadata.get("doc_type")
                            or infer_doc_type(suffix),
                            "intent": chunk.metadata.get("intent")
                            or infer_intent_simple(chunk.page_content),
                        }
                    )
                    if suffix == ".csv":
                        chunk.metadata.setdefault(
                            "row_index", chunk.metadata.get("row_index", index)
                        )

                if not chunks:
                    warnings.append(f"{file_name}: no chunks were created")
                    continue

                all_chunks.extend(chunks)
                files_processed += 1
            except HTTPException:
                raise
            except Exception:
                logger.exception("Error processing upload %s", file.filename)
                warnings.append(f"{file.filename or 'unknown file'}: failed to process")
            finally:
                await file.close()

        if not all_chunks:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No valid chunks could be created from uploaded files",
            )

        create_qdrant_index(
            chunks=all_chunks,
            force_recreate=False,
        )

        return {
            "status": "success",
            "chunks_indexed": len(all_chunks),
            "files_processed": files_processed,
            "warnings": warnings,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Document ingestion failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Ingestion failed",
        ) from exc
    finally:
        for item in temp_dir.iterdir():
            try:
                item.unlink()
            except OSError:
                pass
        try:
            temp_dir.rmdir()
        except OSError:
            pass
