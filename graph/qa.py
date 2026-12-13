"""Question answering with a local Ollama SLM over retrieved context.

Context modes (the SLM, prompt rules and questions stay the same; only the context changes):
- "none":   no context, only the SLM's own knowledge (baseline)
- "rag":    passages retrieved from the local Chroma store (token budget)
- "graph":  facts retrieved from the knowledge graph (token budget)
- "hybrid": graph facts + passages, each with half of the budget
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_neo4j import Neo4jGraph
from langchain_ollama import ChatOllama

from graph.rag import format_passage
from graph.retrieval import Fact, count_tokens

SLM_MODEL = "gemma3:27b"
NUM_CTX = 32768

# Same rules as SYSTEM_PROMPT (don't-know, language), so only the context differs.
NO_CONTEXT_PROMPT = (
    "Answer the question using your own knowledge. "
    "If you don't know the answer, say that you don't know. "
    "Answer in the same language as the question."
)

SYSTEM_PROMPT = (
    "You answer questions using only the context below, which contains:\n"
    "{descriptions}"
    "If the context does not support an answer, say that you don't know. "
    "Answer in the same language as the question.\n\n"
    "{sections}"
)
GRAPH_DESCRIPTION = (
    "- Knowledge graph: one fact per line, either a relationship "
    "'(source:Label) -[TYPE]-> (target:Label)' or an entity with its properties.\n"
)
PASSAGES_DESCRIPTION = (
    "- Document excerpts: passages from the source documents, each headed by its file and pages.\n"
)


def build_slm() -> ChatOllama:
    return ChatOllama(model=SLM_MODEL, temperature=0, num_ctx=NUM_CTX)


def load_into_neo4j(graph: Neo4jGraph, graph_docs) -> None:
    """Replace the database content with this run's graph so experiments never mix."""
    graph.query("MATCH (n) DETACH DELETE n")
    graph.add_graph_documents(graph_docs, baseEntityLabel=True, include_source=False)


def build_system_prompt(facts: list[Fact] | None = None, passages: list[dict] | None = None) -> str:
    """Only the sections given are described and included."""
    descriptions, sections = "", []
    if facts is not None:
        descriptions += GRAPH_DESCRIPTION
        sections.append("## Knowledge graph\n" + "\n".join(f.text for f in facts))
    if passages is not None:
        descriptions += PASSAGES_DESCRIPTION
        sections.append("## Document excerpts\n" + "\n\n".join(format_passage(p) for p in passages))
    prompt = SYSTEM_PROMPT.format(descriptions=descriptions, sections="\n\n".join(sections))
    if count_tokens(prompt) > NUM_CTX * 0.8:
        print(f"WARNING: prompt is close to num_ctx={NUM_CTX}; Ollama will truncate it")
    return prompt


def answer_with_context(slm: ChatOllama, system_prompt: str, question: str) -> dict:
    # Rules and context in the system message, the question in the user message.
    response = slm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=question)])
    return {"answer": response.content, "context_tokens": count_tokens(system_prompt)}

