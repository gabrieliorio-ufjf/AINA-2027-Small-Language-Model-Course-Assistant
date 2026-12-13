"""Vector RAG over the PDFs in DOCUMENTS_DIR, stored in a local Chroma collection
(persisted in outputs/chroma/).

Chunks are made by graph.chunking from the same text the graph pipeline reads, and
embedded by the shared Embedder, so RAG and graph retrieval use the same embedding model.
The store is synced from the documents folder at the start of every run: new or changed
chunks are upserted, chunks no longer produced are deleted. Embeddings are cached by the
Embedder, so an unchanged folder needs no embedding calls.
"""

import re
from pathlib import Path

import chromadb
from langchain_core.documents import Document

from graph import chunking
from graph.embeddings import Embedder
from graph.retrieval import take_within_budget

DOCUMENTS_DIR = Path("documents")
CHROMA_DIR = Path("outputs/chroma")

# Roughly one page per chunk on slide decks; prose pages are split into ~1500-char pieces.
RAG_CHUNK_MAX_CHARS = 1500
RAG_CHUNK_MIN_CHARS = 500
RAG_CHUNK_OVERLAP = 200
RETRIEVE_K = 20  # candidates fetched per question, then cut to the token budget


def chunking_config() -> dict:
    return {"max_chars": RAG_CHUNK_MAX_CHARS, "min_chars": RAG_CHUNK_MIN_CHARS, "overlap": RAG_CHUNK_OVERLAP}


def load_rag_chunks(pdf_path: Path) -> list[Document]:
    return chunking.load_chunks(pdf_path, RAG_CHUNK_MAX_CHARS, RAG_CHUNK_MIN_CHARS, RAG_CHUNK_OVERLAP)


def load_folder_chunks(documents_dir: Path = DOCUMENTS_DIR) -> list[Document]:
    pdfs = sorted(documents_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs in {documents_dir}")
    chunks = [chunk for pdf in pdfs for chunk in load_rag_chunks(pdf)]
    print(f"RAG: {len(pdfs)} PDFs -> {len(chunks)} chunks")
    return chunks


def doc_id(chunk: Document) -> str:
    """Stable across runs, so re-indexing replaces a chunk instead of duplicating it."""
    return f"{Path(chunk.metadata['source']).stem}--{chunk.metadata['chunk']:04d}"


def chunk_metadata(chunk: Document) -> dict:
    meta = chunk.metadata
    return {"source": Path(meta["source"]).name, "chunk": meta["chunk"],
            "page_start": meta["page_start"], "page_end": meta["page_end"]}


def format_passage(passage: dict) -> str:
    """How a passage appears in the SLM prompt: a [file, pages] header, then its text."""
    start, end = passage["page_start"], passage["page_end"]
    pages = "" if start is None else f", p. {start}" if start == end else f", p. {start}-{end}"
    return f"[{passage['source'] or 'document'}{pages}]\n{passage['text']}"


def _collection_name(model_id: str) -> str:
    # One collection per embedding model, so vectors from different models never mix.
    return "rag-" + re.sub(r"[^a-zA-Z0-9._-]", "-", model_id)


class ChromaStore:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = client.get_or_create_collection(
            _collection_name(embedder.model_id),
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,  # vectors always come from self.embedder
        )

    def sync_folder(self, documents_dir: Path = DOCUMENTS_DIR) -> None:
        chunks = load_folder_chunks(documents_dir)
        ids = [doc_id(c) for c in chunks]
        stale = sorted(set(self.collection.get(include=[])["ids"]) - set(ids))
        if stale:
            self.collection.delete(ids=stale)
        texts = [c.page_content for c in chunks]
        self.collection.upsert(
            ids=ids,
            embeddings=self.embedder.embed(texts),
            documents=texts,
            metadatas=[chunk_metadata(c) for c in chunks],
        )
        print(f"Chroma: {len(ids)} chunks indexed in {self.collection.name}, {len(stale)} stale removed")

    def retrieve(self, question: str, budget_tokens: int) -> list[dict]:
        """Top passages for the question, in relevance order, cut to the token budget."""
        result = self.collection.query(
            query_embeddings=self.embedder.embed([question]),
            n_results=min(RETRIEVE_K, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        passages = [
            {
                "text": text,
                "score": round(1 - distance, 4),  # cosine similarity
                "source": meta.get("source"),
                "page_start": meta.get("page_start"),
                "page_end": meta.get("page_end"),
            }
            for text, meta, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0])
        ]
        return take_within_budget(passages, format_passage, budget_tokens)
