import re
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.core.config import settings


# ──────────────────────────────────────────────
# Heading pattern
# Matches: numbered sections, ALL-CAPS English headings,
# Devanagari chapter/section markers (अध्याय, परिच्छेद, शीर्षक)
# ──────────────────────────────────────────────
_HEADING = re.compile(
    r"""^\s*(?:
        chapter\s+\d+           |  # Chapter 3
        section\s+\d+           |  # Section 1
        \d+(\.\d+){0,3}\s+      |  # 1.2.3 or 1.
        [A-Z][A-Z \-]{3,}       |  # ALL CAPS HEADING
        #{1,4}\s+                |  # Markdown ## heading
        परिच्छेद                |  # Nepali chapter
        अध्याय                  |  # Nepali chapter
        शीर्षक                  |  # Nepali heading
        विषय                       # Nepali topic
    )\b.*$""",
    re.IGNORECASE | re.VERBOSE,
)

# ──────────────────────────────────────────────
# Table detection
# Pipe tables from Docling markdown, or whitespace-aligned columns
# ──────────────────────────────────────────────
_PIPE_TABLE = re.compile(r"\|.*\|")
_MULTI_SPACES = re.compile(r"\s{3,}")
_NUMERIC_TOKEN = re.compile(r"\b\d[\d,\.]*\b")


def _is_table_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    # Pipe-separated table (Docling markdown format)
    if _PIPE_TABLE.search(s) and len(s.split("|")) >= 3:
        return True
    # Whitespace-aligned columns with numbers (common in Nepali agri reports)
    if _MULTI_SPACES.search(s) and len(_NUMERIC_TOKEN.findall(s)) >= 3:
        return True
    # Markdown table separator  --- | --- | ---
    if re.match(r"^[\|\s\-:]+$", s) and "|" in s:
        return True
    return False


# ──────────────────────────────────────────────
# Block splitter
# ──────────────────────────────────────────────
def _split_into_blocks(text: str) -> List[dict]:
    """
    Split raw markdown text into typed blocks:
      {"kind": "heading" | "table" | "text", "text": "..."}
    """
    lines = (text or "").splitlines()
    blocks: List[dict] = []
    cur_kind = None
    cur: List[str] = []

    def flush():
        nonlocal cur, cur_kind
        joined = "\n".join(cur).strip()
        if joined:
            blocks.append({"kind": cur_kind or "text", "text": joined})
        cur = []
        cur_kind = None

    for raw in lines:
        line = raw.rstrip("\n")
        s = line.strip()

        if not s:
            # Paragraph break: end text blocks but keep table context
            if cur and cur_kind != "table":
                flush()
            continue

        if _HEADING.match(s) and len(s) <= 140:
            flush()
            blocks.append({"kind": "heading", "text": s})
            continue

        is_table = _is_table_line(s)
        k = "table" if is_table else "text"

        if cur_kind and k != cur_kind:
            flush()

        cur_kind = k
        cur.append(line)

    flush()
    return [b for b in blocks if b["text"]]


# ──────────────────────────────────────────────
# Text splitters
# ──────────────────────────────────────────────
def _make_text_splitter() -> RecursiveCharacterTextSplitter:
    """
    Separators include:
    - Devanagari danda (।) — sentence end in Nepali
    - Devanagari double danda (॥) — section end
    - Standard English separators
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=[
            "\n\n",     # paragraph break
            "\n",       # line break
            "। ",       # Devanagari danda (sentence end)
            "॥ ",       # Devanagari double danda
            ". ",       # English sentence end
            ", ",       # clause break
            " ",        # word boundary
            "",         # last resort: character
        ],
    )


def _make_table_splitter() -> RecursiveCharacterTextSplitter:
    """
    Tables from Docling are already structured markdown.
    Keep them large so rows don't get split across chunks.
    Some overlap ensures table headers appear in every chunk.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=max(4000, int(settings.CHUNK_SIZE * 2)),
        chunk_overlap=300,
        separators=["\n\n", "\n"],
    )


# ──────────────────────────────────────────────
# Main split function
# ──────────────────────────────────────────────
def split_documents(documents: List[Document]) -> List[Document]:
    """
    Structure-aware chunking:

    - CSV rows  → atomic, never split
    - Small docs → pass through as-is
    - Heading blocks → prepended to the following text block
    - Table blocks  → large chunks with header overlap
    - Text blocks   → normal overlap-chunking with Devanagari-aware separators
    """
    text_splitter = _make_text_splitter()
    table_splitter = _make_table_splitter()

    out: List[Document] = []

    for doc in documents:
        base_meta = dict(doc.metadata or {})
        raw = doc.page_content or ""
        if not raw.strip():
            continue

        doc_type = (base_meta.get("doc_type") or "").lower()
        file_type = (base_meta.get("file_type") or "").lower()

        # ── Atomic: CSV rows — never re-chunk ──────────────────────
        if doc_type in {"csv_row", "generic_csv", "disease_schema"} or file_type == ".csv":
            base_meta.setdefault("chunk_kind", "row")
            base_meta.setdefault("chunk_index", 0)
            out.append(Document(page_content=raw.strip(), metadata=base_meta))
            continue

        # ── Small doc — no value in splitting ─────────────────────
        if len(raw) <= settings.CHUNK_SIZE:
            base_meta.setdefault("chunk_kind", "text")
            base_meta.setdefault("chunk_index", 0)
            out.append(Document(page_content=raw.strip(), metadata=base_meta))
            continue

        # ── Structure-aware split ──────────────────────────────────
        blocks = _split_into_blocks(raw)
        current_heading = ""
        pending_heading = ""

        for b in blocks:
            kind = b["kind"]
            txt = b["text"]

            if kind == "heading":
                pending_heading = txt
                current_heading = txt
                continue

            # Prepend heading so every chunk knows its section context
            if pending_heading:
                txt = f"{pending_heading}\n{txt}"
                pending_heading = ""

            splitter = table_splitter if kind == "table" else text_splitter
            chunks = splitter.split_text(txt)

            for i, chunk in enumerate(chunks):
                if not chunk.strip():
                    continue
                meta = dict(base_meta)
                meta["chunk_kind"] = "table" if kind == "table" else "text"
                meta["chunk_index"] = i
                if current_heading:
                    meta["section_title"] = current_heading
                # Update language tag per-chunk (a doc may have mixed lang pages)
                if "language" not in meta or meta.get("language") == "en":
                    import re as _re
                    if _re.search(r"[\u0900-\u097F]", chunk):
                        meta["language"] = "ne"
                out.append(Document(page_content=chunk, metadata=meta))

    return out