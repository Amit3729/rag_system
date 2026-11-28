from typing import Optional, Dict, List, Tuple
from langchain_core.documents import Document
import logging

from app.retrievers.retriever import QdrantRetriever
from app.retrievers.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)
class AdvancedRetriver:
    """
    Unified Dual-Query Retrieval Pipeline:
    1. Parallel dense retrieval for english and nepali quries
    2. Merge and deduplicate candidates.
    3. Cross-Encoder Reranking for the Final global top-k. 

    """
    # Note: We keep `llm` in the __init__ signature so dependency injection 
    # (get_advanced_retriever) doesn't break, even though we moved the expander out!
    def __init__(self,llm = None,base_retriever: Optional[QdrantRetriever]= None):
        self.base = base_retriever or QdrantRetriever()
       
        self.reranker = CrossEncoderReranker()

        #Cosine similarity with normilize_embeddings = True(higher is better)
        #tune these based on logs
        self.CANDIDATE_K = 10 # Fetch 10 per language (20 total) before reranking
        self.VEC_HARD_FLOOR = 0.35 #Lowers slightly coz reranked is smart
       

     
    def _merge_scored_docs(self, best_by_key: Dict[Tuple[str,str],Document], docs_with_scores):
        '''
        Merge docs by a stable key and keep best vec_score for duplicates.
       
        '''
        for d, score in docs_with_scores:
            if not isinstance(d, Document):
                continue
            score = float(score)
            d.metadata= dict(d.metadata or {})
            d.metadata["vec_score"] = score
            
            key = (d.page_content[:200], d.metadata.get("source", ""))
            prev = best_by_key.get(key)
            if prev is None or score > float(prev.metadata.get("vec_score", -1e9)):
                best_by_key[key] = d
    
    def retrieve_dual(self,eng_query: str,nep_query:str, orginal_query:str,filters:Optional[Dict],top_k: int = 8):
        '''
        Executes parallel dual -language search and globally reranks the results.
        '''
        best_by_key: Dict[tuple[str,str],Document] = {}
        #Parallel Fetch (Qdrant similarity_search_with_score returns tuples.)
        docs_eng = self.base.similarity_search_with_score(eng_query, filters=filters, k=self.CANDIDATE_K)
        if docs_eng:
            self._merge_scored_docs(best_by_key, docs_eng)
        
        docs_nep = self.base.similarity_search_with_score(nep_query,filters=filters,k=self.CANDIDATE_K)
        if docs_nep:
            self._merge_scored_docs(best_by_key, docs_nep)

        #sort and fiters candidtaes
        candidates = list(best_by_key.values())
        candidates.sort(key=lambda d: float(d.metadata.get('vec_score', 0.0)), reverse=True)

        best_vec = float(candidates[0].metadata.get("vec_score",0.0)) if candidates else 0.0

        if not candidates or best_vec < self.VEC_HARD_FLOOR:
            return []
        
        logger.info(f"[RETRIEVE] Merged {len(candidates)} candidates from Dual-Query. Best Vec: {best_vec:.3f}")

        
        #global Reranking aganist the ORGINAL query
        reranked = self.reranker.rerank(orginal_query,candidates,top_k=top_k)
        return reranked or candidates[:top_k]