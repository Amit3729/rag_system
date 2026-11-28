from typing import List , Dict, Optional
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import models

from app.core.config import settings
from app.vectorstores.qdrant_store import get_qdrant_client
from app.embeddings.embedding_model import get_embedding_model

class QdrantRetriever:
    def __init__(self):
        self.client = get_qdrant_client()
        self.embedding = get_embedding_model()


        self.vectorstore = QdrantVectorStore(
            client= self.client,
            collection_name= settings.QDRANT_COLLECTION,
            embedding= self.embedding
        )


    def similarity_search(
            self, 
            query: str, 
            filters: Optional[Dict] = None,
            k: int = 4,
    ) -> List[Document]:
        # Embed the query
        query_vector = self.embedding.embed_query(query)

        # Use new qdrant-client API: query_points()
        response = self.client.query_points(
            collection_name=settings.QDRANT_COLLECTION,
            # query_vector=query_vector,
            query=query_vector,
            query_filter=filters,
            limit=k or settings.SIMILARITY_TOP_K,
            # filter=filters
            with_payload=True
        )

        points= response.points or []
        if not points:
            return []
        
        payload0 = points[0].payload or {}
        print("===== QDRANT DEBUG =====")
        print("POINTS:", len(points))
        print("PAYLOAD KEYS:", payload0.keys())
        print("========================")

        # Convert Qdrant points to Documents
        docs = []
        for point in points:
            payload = point.payload or {}
            content = (payload.get("page_content") or payload.get("text") or payload.get("content") or "")
            # meta = payload.get("metadata") if isinstance(payload.get("metadata"),dict) else payload
            #Skip the empty chunk and grabage chunk
            if not str(content).strip():
                continue
            meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else payload

            
      
            docs.append(Document(page_content=str(content), metadata=meta))

        return docs
    
    def similarity_search_with_score(self,query: str, filters:Optional[Dict]= None, k: int = 4):
        query_vector = self.embedding.embed_query(query)
       

        response = self.client.query_points(
            collection_name=settings.QDRANT_COLLECTION,
            query=query_vector,
            query_filter= filters,
            limit= k or settings.SIMILARITY_TOP_K,
            with_payload=True
        )
        points = response.points or []
        if not points:
            return []
        out =[]
        for point in points:
            payload = point.payload or {}
            content = payload.get('page_content') or payload.get("text") or payload.get("content") or ""
            if not (str(content)).strip():
                continue
            meta = payload.get("metadata") if isinstance(payload.get("metadata"),dict) else dict(payload)
            score =float(getattr(point,"score",0.0))

            #store score in metadata
            meta = dict(meta)
            meta["vec_score"] = score
            out.append((Document(page_content=str(content),metadata=meta),score))
        return out
        
    def mmr_search(
            self, 
            query : str,
            filters : Optional[Dict] = None,
            fetch_k : int = 20,
            lambda_mult: float = 0.7,
    ) -> List[Document]:
        return self.vectorstore.max_marginal_relevance_search(
            query=query,
            k = settings.SIMILARITY_TOP_K,
            fetch_k= fetch_k,
            lambda_mult=lambda_mult,
            filter= filters
        )
    