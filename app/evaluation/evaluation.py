import asyncio
import json
from pathlib import Path

import nest_asyncio
from datasets import Dataset

# Apply nest_asyncio globally
nest_asyncio.apply()

from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig

from app.chains.rag_chain import RAGChain
from app.embeddings.embedding_model import get_embedding_model

# Import ChatOllama for local evaluation
from langchain_ollama import ChatOllama 

async def run_evaluation():
    print("Loading test queries...")
    with open(Path(__file__).resolve().parent / "datasets" / "synthetic_queries.json", encoding="utf-8") as f:
        test_data = json.load(f)

    print("Initializing Krishi Sahayogi RAG...")
    rag_chain = RAGChain(min_docs_threshold=1, auto_ingest=False)
    
    # Using Qwen2.5-Coder as the local judge
    judge_llm = ChatOllama(
        # model="qwen2.5-coder:7b",
        # model="gpt-oss:20b",
        model="gemma3:4b",
        temperature=0.0,
        format="json", 
        num_ctx=8192
    )
    
    judge_embeddings = get_embedding_model()
    ragas_llm = LangchainLLMWrapper(judge_llm)
    ragas_emb = LangchainEmbeddingsWrapper(judge_embeddings)

    # --- RESTORED QUERY LOOP AND DATASET CREATION ---
    questions = []
    answers = []
    contexts = []      
    ground_truths = []

    print("Running queries through Krishi Sahayogi RAG...")
    for item in test_data:
        q = item["user_input"]    
        print(f" -> Asking: {q}")
        
        result = await rag_chain.run(query=q)
        
        questions.append(q)
        answers.append(result["answer"]) 
        
        retrieved_ctx = result.get("contexts", ["No context retrieved"])
        if isinstance(retrieved_ctx, str):
            retrieved_ctx = [retrieved_ctx]
        contexts.append(retrieved_ctx)
        
        ground_truths.append(item["reference"])

    eval_dataset = Dataset.from_dict({
        "user_input": questions,           
        "response": answers,               
        "retrieved_contexts": contexts,    
        "reference": ground_truths         
    })
    # ------------------------------------------------

    metrics = [
        Faithfulness(llm=ragas_llm),
        AnswerRelevancy(llm=ragas_llm),
        ContextPrecision()
    ]

    print("\nEvaluating with RAGAS...")
    
    # Execute evaluation with constraints for local Mac M1 execution
    evaluation_result = evaluate(
        dataset=eval_dataset, 
        metrics=metrics,
        llm=ragas_llm,
        embeddings=ragas_emb,
        run_config=RunConfig(max_workers=1, max_retries=3, timeout=120) 
    )
    
    print("\n====== FINAL REPORT CARD ======")
    print(evaluation_result)

    df = evaluation_result.to_pandas()
    df.to_json("app/evaluation/results.json", orient="records", indent=2)
    print("Results saved to app/evaluation/results.json")

if __name__ == "__main__":
    import sys
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(run_evaluation())