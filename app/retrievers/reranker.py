
from typing import List
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
import torch
import logging

logger = logging.getLogger(__name__)

def _clip_text(text:str, max_chars:int = 4000):
    '''
    It cuts the documents text to a safe maximum size before giving it to the reranker.
    ->hard clip by characters to avoid  pathological PDF extraction
    '''
    if not text:
        return ""
    text = text.strip()
    return text[:max_chars]
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

class CrossEncoderReranker:
    # def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3",
                 max_length:int = 256, #prevent hug token length
                 batch_size: int = 8, #lower memory spiker
                 max_doc_chars: int = 4000): #extra saftey for bad chunks
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.max_doc_chars = max_doc_chars
        self.model = CrossEncoder(model_name,max_length=max_length,device=device)

    def rerank(self, query: str, docs: List[Document], top_k: int = 8) -> List[Document]:
        if not docs:
            return docs

        pairs = [(query,_clip_text (d.page_content,self.max_doc_chars)) for d in docs]
        try:
            with torch.inference_mode():
                scores = self.model.predict(
                    pairs,
                    batch_size=self.batch_size,
                    show_progress_bar= False
                )
        except RuntimeError as e:
            logger.exception(
                "[Rerank] runtime (fallback to vector  order). model=%s max_length=%s batch=%s err=%s ",
                self.model_name, self.max_length, self.batch_size, str(e),
            )
            return docs[:top_k]
        for d, s in zip(docs, scores):
            d.metadata=dict(d.metadata or {})
            d.metadata["rerank_score"]= float(s)

        ranked = sorted(docs, key=lambda d: d.metadata.get("rerank_score", -1e9), reverse=True)
        return ranked[:top_k]
