from pathlib import Path
import logging
import re
from typing import List

import pandas as pd
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Legacy ASCII-mapped Nepali fonts that break text extraction.
# These fonts visually render ASCII bytes as Devanagari glyphs,
# but their ToUnicode CMap maps the bytes back to ASCII — not Unicode.
LEGACY_NEPALI_FONTS = {
    "preeti", "preetibold", "ganesh", "ganess",
    "himalb", "himalbbold", "aakriti", "aakritibold",
    "nagarik", "nagarikbold", "fontasyhimali",
    "kantipur", "kantipurbold",
}


# ──────────────────────────────────────────────
# Font detection
# ──────────────────────────────────────────────
def _has_legacy_nepali_fonts(pdf_path: str, sample_pages: int = 15) -> bool:
    """
    Scan the first `sample_pages` pages of a PDF.
    Returns True if any legacy ASCII-encoded Nepali font is found.
    These fonts cause garbled/ASCII text extraction for Devanagari content.
    """
    try:
        reader = PdfReader(pdf_path)
        pages_to_check = min(sample_pages, len(reader.pages))
        for i in range(pages_to_check):
            page = reader.pages[i]
            if "/Resources" not in page:
                continue
            resources = page["/Resources"]
            if "/Font" not in resources:
                continue
            for _, font_ref in resources["/Font"].items():
                try:
                    font = font_ref.get_object()
                    raw_name = str(font.get("/BaseFont", ""))
                    # Strip subset prefix e.g. "KBYFOT+Preeti" → "Preeti"
                    clean = raw_name.lstrip("/").split("+")[-1].lower()
                    if any(lf in clean for lf in LEGACY_NEPALI_FONTS):
                        logger.info(
                            f"Legacy Nepali font detected: {raw_name} in {pdf_path}"
                        )
                        return True
                except Exception:
                    continue
    except Exception as e:
        logger.warning(f"Font detection failed for {pdf_path}: {e}")
    return False



# PDF loaders (two paths)

def _docling_fast(file_path: str) -> List[Document]:
    """
    Standard Docling path (no OCR).
    Used for PDFs with proper Unicode fonts (English or Unicode Nepali).
    Handles: tables, landscape pages, figures, multi-column layouts.
    """
    from langchain_docling import DoclingLoader


    logger.info(f"[Docling-fast] Loading: {file_path}")
    loader = DoclingLoader(file_path=file_path, export_type="markdown")
    return loader.load()


def _docling_ocr(file_path: str) -> List[Document]:
    """
    Docling with Tesseract OCR (nep+eng).
    Used when legacy Nepali fonts are detected.
    Renders pages as images → OCR → structured Markdown.
    Preserves tables, landscape, multi-column just like the fast path.

    Requires:
        pip install docling
        apt install tesseract-ocr tesseract-ocr-nep poppler-utils
    """
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        TesseractCliOcrOptions,
    )

    logger.info(f"[Docling-OCR] Loading with Tesseract nep+eng: {file_path}")

    ocr_options = TesseractCliOcrOptions(lang=["nep", "eng"])
    pipeline_options = PdfPipelineOptions(
        do_ocr=True,
        ocr_options=ocr_options,
        do_table_structure=True,      # keep table detection
        generate_page_images=True,    # needed for OCR rendering
    )

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )

    result = converter.convert(file_path)
    markdown = result.document.export_to_markdown()

    # Preeti post-processing logic safely added here:
    if "preeti" in file_path.lower() or _has_legacy_nepali_fonts(file_path, 3):
        try:
            from npttf2utf import font2utf
            markdown = font2utf("preeti", markdown)
        except ImportError:
            pass

    if not markdown.strip():
        logger.warning(f"[Docling-OCR] Empty markdown for {file_path}")
        return []

    return [Document(page_content=markdown, metadata={"ocr_engine": "tesseract_nep"})]


def _load_pdf(file_path: str) -> List[Document]:
    """
    Route a PDF through the right Docling pipeline.
    Falls back to PyPDF if both paths fail.``
    """
    use_ocr = _has_legacy_nepali_fonts(file_path)
    primary = _docling_ocr if use_ocr else _docling_fast
    path_name = "OCR" if use_ocr else "fast"

    try:
        docs = primary(file_path)
        if docs:
            logger.info(f"[{path_name}] Loaded {len(docs)} doc(s) from {file_path}")
            return docs
        logger.warning(f"[{path_name}] Returned empty — falling back")
    except Exception as e:
        logger.error(f"[{path_name}] Failed for {file_path}: {e}")

    # Fallback: try the other path
    fallback = _docling_fast if use_ocr else _docling_ocr
    fallback_name = "fast-fallback" if use_ocr else "OCR-fallback"
    try:
        docs = fallback(file_path)
        if docs:
            logger.info(f"[{fallback_name}] Loaded {len(docs)} doc(s)")
            return docs
    except Exception as e:
        logger.error(f"[{fallback_name}] Failed: {e}")

    # Last resort: PyPDF (no layout, but better than nothing)
    logger.warning(f"Both Docling paths failed — using PyPDF for {file_path}")
    from langchain_community.document_loaders import PyPDFLoader
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    for d in docs:
        d.metadata["source"] = "pdf_pypdf_fallback"
    return docs


# ──────────────────────────────────────────────
# CSV loader
# ──────────────────────────────────────────────
def _normalize_cols(cols):
    return {c.strip(): c for c in cols}


def _get(row, cols_map, key, default=""):
    col = cols_map.get(key)
    if not col:
        return default
    val = row.get(col, default)
    if pd.isna(val):
        return default
    return str(val).strip()


def load_csv_as_documents(file_path: str) -> List[Document]:
    df = pd.read_csv(file_path, encoding="utf-8", encoding_errors="replace")
    df = df.fillna("")
    cols_map = _normalize_cols(df.columns)

    has_disease_schema = all(
        k in cols_map
        for k in [
            "diseases.diseasesEn",
            "diseases.diseasesNp",
            "organicpest.medicine_organic_en",
            "IPMpest.medicine_ipm_en",
        ]
    )
    text_cols = [c for c in df.columns if df[c].dtype == object]

    docs = []
    for idx, row in df.iterrows():
        if has_disease_schema:
            content = f"""
TYPE: Disease

Disease (EN): {_get(row, cols_map, "diseases.diseasesEn")}
Disease (NP): {_get(row, cols_map, "diseases.diseasesNp")}
Search tags: {_get(row, cols_map, "diseases.searchtag")}
Tags: {_get(row, cols_map, "diseases.diseasesTag")}

Organic medicine (EN): {_get(row, cols_map, "organicpest.medicine_organic_en")}
Organic medicine (NP): {_get(row, cols_map, "organicpest.medicine_organic_np")}
Organic steps (EN): {_get(row, cols_map, "organicpest.organicPaste_steps_en")}
Organic steps (NP): {_get(row, cols_map, "organicpest.organicPaste_steps_np")}
Organic tags: {_get(row, cols_map, "organicpest.tag_organic")}

IPM medicine (EN): {_get(row, cols_map, "IPMpest.medicine_ipm_en")}
IPM medicine (NP): {_get(row, cols_map, "IPMpest.medicine_ipm_np")}
IPM steps (EN): {_get(row, cols_map, "IPMpest.ipmPest_steps_en")}
IPM steps (NP): {_get(row, cols_map, "IPMpest.ipmPaste_steps_np")}
IPM tags: {_get(row, cols_map, "IPMpest.tag_ipm")}
""".strip()
            doc_type = "disease_schema"
        else:
            parts = [
                f"{c}: {str(row.get(c, '')).strip()}"
                for c in text_cols
                if str(row.get(c, "")).strip()
            ]
            content = "\n".join(parts).strip()
            doc_type = "generic_csv"

        if len(content) < 50:
            continue

        docs.append(
            Document(
                page_content=content,
                metadata={
                    "source": "user_upload",
                    "file_name": file_path.split("/")[-1],
                    "row_index": int(idx),
                    "doc_type": doc_type,
                    "domain": "agri",
                    "intent": "disease" if doc_type == "disease_schema" else "general",
                    "language": "ne" if DEVANAGARI_RE.search(content) else "en",
                    "file_type": ".csv",
                },
            )
        )
    return docs


# ──────────────────────────────────────────────
# Main loader
# ──────────────────────────────────────────────
def load_documents(data_dir: str) -> List[Document]:
    documents = []

    for file in Path(data_dir).iterdir():
        suffix = file.suffix.lower()

        if suffix == ".pdf":
            docs = _load_pdf(str(file))
            for d in docs:
                d.metadata.update({
                    # Only set if not already set by OCR path
                    "source":    d.metadata.get("source", "pdf"),
                    "file_name": file.name,
                    "file_type": ".pdf",
                    "domain":    "agri",
                    "language":  (
                        "ne"
                        if DEVANAGARI_RE.search(d.page_content or "")
                        else "en"
                    ),
                    "has_tables": bool(d.metadata.get("tables", False)),
                })
            documents.extend(docs)

        elif suffix == ".txt":
            loader = TextLoader(str(file), encoding="utf-8")
            docs = loader.load()
            for d in docs:
                d.metadata.setdefault("source", "txt")
                d.metadata.setdefault("file_name", file.name)
                d.metadata.setdefault("file_type", ".txt")
            documents.extend(docs)

        elif suffix == ".csv":
            documents.extend(load_csv_as_documents(str(file)))

    logger.info(f"Total documents loaded: {len(documents)}")
    return documents

