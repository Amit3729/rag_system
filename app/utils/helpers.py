from typing import List
from langchain_core.documents import Document

def format_docs(docs: List[Document], per_doc_chars: int = 900, max_doc: int = 8):
    formatted = []
    for i , doc in enumerate(docs[:max_doc],1):
        meta = doc.metadata or {}
        source = meta.get("source", "unknown")
        title = meta.get("title", "")
        doc_type = meta.get("doc_type", "")
        lang = meta.get("language", "")
        text = (doc.page_content or "").strip().replace("\x00","")
        text = text[:per_doc_chars]
        
        
        header = f"[Doc {i} | source={source} | type={doc_type} | lang={lang} | title={title}]"
        formatted.append(f"{header}\n{text}")
    
    return "\n\n".join(formatted)

