from functools import lru_cache
import os

from app.core.config import settings 

from app.llms.groq_llm import get_fast_llm, get_reasoning_llm
from app.retrievers.retriever import QdrantRetriever
from app.retrievers.advanced_retriever import AdvancedRetriver

@lru_cache
def get_advanced_retriever():
    llm = get_fast_llm()
    base = QdrantRetriever()
    return AdvancedRetriver(llm=llm,base_retriever=base)

@lru_cache
def get_reasoning_retriever():
    llm = get_reasoning_llm()
    base = QdrantRetriever()
    return AdvancedRetriver(llm= llm, base_retriever= base)

@lru_cache
def get_collection_name():
    return settings().QDRANT_COLLECTION


