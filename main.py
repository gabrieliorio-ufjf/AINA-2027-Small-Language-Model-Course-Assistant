import asyncio
import json
import os
import time
from pathlib import Path

import certifi
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph

from graph import rag
from graph.embeddings import Embedder
from graph.extraction import PROVIDERS, get_graph, load_chunks, make_run_id
from graph.qa import (
    NO_CONTEXT_PROMPT,
    SLM_MODEL,
    answer_with_context,
    build_slm,
    build_system_prompt,
    load_into_neo4j,
)
from graph.retrieval import GraphRetriever, load_facts
from questions import QUESTIONS

# ---- Experiment configuration ------------------------------------------------
PDF_PATH = "documents/Aula_NoSQL_CAP_Consistencia.pdf"
EXTRACTOR_PROVIDER = "ollama"         # "bedrock" (cloud LLM, BEDROCK_MODEL_ID in .env) | "ollama" (the QA SLM itself, graph.qa.SLM_MODEL)
# bedrock: BEDROCK_MODEL_ID (e.g. "us.anthropic.claude-haiku-4-5-20251001-v1:0"), called through
# Amazon Bedrock with the AWS_PROFILE / AWS_REGION credentials; all chunks at once.
# ollama: the local Ollama server, one chunk at a time (graph.extraction.OLLAMA_CONCURRENCY).
# A graph is extracted once per extractor and cached in outputs/graphs/; delete the file to re-extract.
QA_MODE = "hybrid"                    # "none" (SLM only, no context) | "rag" (passages) | "graph" (graph facts) | "hybrid" (graph facts + passages)
CONTEXT_TOKEN_BUDGET = 2000           # context tokens per question in rag/graph/hybrid; hybrid gives each source half
# Embeddings (graph retrieval, and Chroma): Qwen3 Embedding 8B on local Ollama (graph.embeddings).
# ------------------------------------------------------------------------------

ANSWERS_DIR = Path("outputs/answers")
QA_MODES = ("none", "rag", "graph", "hybrid")
GRAPH_MODES = ("graph", "hybrid")
RAG_MODES = ("rag", "hybrid")


def resolve_extractor_model() -> str:
    return SLM_MODEL if EXTRACTOR_PROVIDER == "ollama" else os.environ["BEDROCK_MODEL_ID"]


async def prepare_graph(extractor_model: str) -> tuple[str, Neo4jGraph]:
    """Extract (or load the cached) graph and load it into Neo4j."""
    run_id = make_run_id(extractor_model, EXTRACTOR_PROVIDER)
    chunks = load_chunks(PDF_PATH)
    print(f"Run: {run_id}")
    print(f"Chunks: {len(chunks)} (sizes {[len(c.page_content) for c in chunks]})")

    graph_docs = await get_graph(run_id, chunks, extractor_model, EXTRACTOR_PROVIDER)
    graph = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD"),
        refresh_schema=False,
    )
    load_into_neo4j(graph, graph_docs)
    return run_id, graph


def build_answerer(slm, graph: Neo4jGraph | None, embedder: Embedder | None):
    """Returns question -> result dict for the configured QA_MODE."""
    if QA_MODE == "none":
        return lambda q: answer_with_context(slm, NO_CONTEXT_PROMPT, q)

    retriever = GraphRetriever(load_facts(graph), embedder) if QA_MODE in GRAPH_MODES else None
    store = None
    if QA_MODE in RAG_MODES:
        store = rag.ChromaStore(embedder)
        store.sync_folder()
    budget = CONTEXT_TOKEN_BUDGET // 2 if QA_MODE == "hybrid" else CONTEXT_TOKEN_BUDGET

    def answer(question: str) -> dict:
        facts = retriever.retrieve(question, budget) if retriever else None
        passages = store.retrieve(question, budget) if store else None
        prompt = build_system_prompt(
            facts=[fact for fact, _ in facts] if facts is not None else None,
            passages=passages,
        )
        result = answer_with_context(slm, prompt, question)
        if facts is not None:
            result["retrieved_facts"] = [{"text": f.text, "score": round(s, 4)} for f, s in facts]
        if passages is not None:
            result["retrieved_passages"] = passages
        return result

    return answer


async def main():
    load_dotenv()
    # The system CA file (/etc/ssl/cert.pem) can lack newer roots, e.g. the one behind
    # Neo4j Aura's certificate; use certifi's bundle unless SSL_CERT_FILE is already set.
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    if QA_MODE not in QA_MODES:
        raise ValueError(f"QA_MODE must be one of {QA_MODES}, got {QA_MODE!r}")
    if EXTRACTOR_PROVIDER not in PROVIDERS:
        raise ValueError(f"EXTRACTOR_PROVIDER must be one of {PROVIDERS}, got {EXTRACTOR_PROVIDER!r}")
    uses_graph = QA_MODE in GRAPH_MODES
    uses_rag = QA_MODE in RAG_MODES
    budgeted = QA_MODE != "none"

    run_id, graph = await prepare_graph(resolve_extractor_model()) if uses_graph else (None, None)
    embedder = Embedder() if budgeted else None
    answer = build_answerer(build_slm(), graph, embedder)
    results = []
    for i, question in enumerate(QUESTIONS, 1):
        start = time.perf_counter()
        result = answer(question)
        result = {"question": question, **result, "seconds": round(time.perf_counter() - start, 2)}
        results.append(result)
        print(f"\n[{i}/{len(QUESTIONS)}] {question}\n{result['answer']}")

    # e.g. "claude-haiku-4-5__hybrid__budget-2000", "rag__budget-2000", "none"
    name = [run_id] if uses_graph else []
    name.append(QA_MODE)
    if budgeted:
        name.append(f"budget-{CONTEXT_TOKEN_BUDGET}")
    ANSWERS_DIR.mkdir(parents=True, exist_ok=True)
    out = ANSWERS_DIR / ("__".join(name) + ".json")
    out.write_text(json.dumps(
        {
            "run_id": run_id,
            "qa_mode": QA_MODE,
            "slm": SLM_MODEL,
            "context_token_budget": CONTEXT_TOKEN_BUDGET if budgeted else None,
            "embedding_model": embedder.model_id if embedder else None,
            "rag": {"chunking": rag.chunking_config(), "retrieve_k": rag.RETRIEVE_K} if uses_rag else None,
            "results": results,
        },
        ensure_ascii=False, indent=2,
    ))
    print(f"\nSaved answers to {out}")


if __name__ == "__main__":
    asyncio.run(main())
