import os
import re
import json
import asyncio
import warnings
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader

from app.llms.groq_llm import get_fast_llm
from app.embeddings.embedding_model import get_embedding_model
from app.ingestion.splitter import split_documents

from ragas.testset import TestsetGenerator
from ragas.testset.persona import Persona
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig
from ragas.testset.synthesizers.single_hop.specific import (
    SingleHopSpecificQuerySynthesizer,
)

warnings.filterwarnings("ignore", category=DeprecationWarning)
load_dotenv()

# Put the source PDF in data/raw/ (git-ignored) or set EVAL_PDF_PATH.
PDF_PATH = os.getenv("EVAL_PDF_PATH", "data/raw/Krishi_Livestock_Diary_2082-1756191012.pdf")
OUTPUT_PATH = "app/evaluation/datasets/synthetic_queries.json"
TARGET_QUESTIONS = 3
MAX_CHUNKS = 8

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
BROKEN_TEXT_RE = re.compile(r"[�]|[;\/\\]{2,}|[@#$%^*_]{2,}")

def is_clean_nepali_chunk(text: str) -> bool:
    text = (text or "").strip()
    if len(text) < 120:
        return False

    broken_hits = len(BROKEN_TEXT_RE.findall(text))
    devanagari_hits = len(DEVANAGARI_RE.findall(text))

    if broken_hits >= 2:
        return False

    # Keep mostly-Nepali chunks
    if devanagari_hits < 20:
        return False

    return True


async def main():
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()

    for d in docs:
        d.metadata = d.metadata or {}
        d.metadata.setdefault("source", "pdf")
        d.metadata.setdefault("file_type", ".pdf")
        d.metadata.setdefault("file_name", os.path.basename(PDF_PATH))
        d.metadata.setdefault(
            "language",
            "ne" if DEVANAGARI_RE.search(d.page_content or "") else "en"
        )

    docs = split_documents(docs)

    # keep only clean Nepali text chunks, skip noisy giant tables
    filtered = []
    for d in docs:
        text = d.page_content or ""
        meta = d.metadata or {}

        if meta.get("chunk_kind") == "table":
            continue

        if is_clean_nepali_chunk(text):
            filtered.append(d)

    docs = filtered[:MAX_CHUNKS]
    print(f"Using {len(docs)} clean chunks")

    if len(docs) < TARGET_QUESTIONS:
        raise ValueError(
            f"Not enough clean chunks: found {len(docs)}, need at least {TARGET_QUESTIONS}"
        )

    generator_llm = get_fast_llm()
    generator_embeddings = get_embedding_model()

    ragas_llm = LangchainLLMWrapper(generator_llm)
    ragas_emb = LangchainEmbeddingsWrapper(generator_embeddings)

    # one persona only
    personas = [
        Persona(
            name="Nepali Farmer",
            role_description="A farmer in Nepal asking practical agriculture questions in Nepali."
        )
    ]

    generator = TestsetGenerator(
        llm=ragas_llm,
        embedding_model=ragas_emb,
        persona_list=personas,
    )

    query = SingleHopSpecificQuerySynthesizer(llm=ragas_llm)
    prompts = await query.adapt_prompts("nepali", llm=ragas_llm)
    query.set_prompts(**prompts)

    distribution = [(query, 1.0)]

    run_config = RunConfig(
        max_workers=1,
        timeout=180,
        max_retries=3,
    )

    print(f"Generating {TARGET_QUESTIONS} questions...")
    testset = generator.generate_with_langchain_docs(
        documents=docs,
        testset_size=TARGET_QUESTIONS,
        query_distribution=distribution,
        run_config=run_config,
    )

    df = testset.to_pandas()
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_json(OUTPUT_PATH, orient="records", indent=2, force_ascii=False)

    print(f"Saved to {OUTPUT_PATH}")
    print(json.dumps(json.loads(df.to_json(orient='records', force_ascii=False)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())