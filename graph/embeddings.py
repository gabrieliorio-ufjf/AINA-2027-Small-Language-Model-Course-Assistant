"""Qwen3 Embedding 8B on the local Ollama server, cached on disk so each text is embedded once.

Graph retrieval and the local Chroma RAG store share this Embedder, so both measure
similarity the same way.
"""

import hashlib
from pathlib import Path

import numpy as np
import ollama

EMBEDDING_MODEL_ID = "qwen3-embedding:8b"
CACHE_DIR = Path("outputs/embeddings")
BATCH_SIZE = 32


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class Embedder:
    def __init__(self):
        self.model_id = EMBEDDING_MODEL_ID
        self.client = ollama.Client()
        self.path = CACHE_DIR / f"{self.model_id.replace(':', '-').replace('/', '-')}.npz"
        self.cache: dict[str, np.ndarray] = {}
        if self.path.exists():
            data = np.load(self.path)
            self.cache = dict(zip(data["keys"].tolist(), data["vectors"]))

    def _embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        response = self.client.embed(model=self.model_id, input=texts)
        return [np.asarray(v, dtype=np.float32) for v in response["embeddings"]]

    def embed(self, texts: list[str]) -> np.ndarray:
        """Unit-length vectors, one row per text."""
        keys = [_key(t) for t in texts]
        missing = {k: t for k, t in zip(keys, texts) if k not in self.cache}
        if missing:
            print(f"Embedding {len(missing)} texts with {self.model_id}...")
            pending = list(missing.items())
            for i in range(0, len(pending), BATCH_SIZE):
                batch = pending[i:i + BATCH_SIZE]
                vectors = self._embed_batch([t for _, t in batch])
                self.cache.update(zip((k for k, _ in batch), vectors))
            self._save()
        matrix = np.stack([self.cache[k] for k in keys])
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def _save(self) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        keys = list(self.cache)
        np.savez(self.path, keys=np.array(keys), vectors=np.stack([self.cache[k] for k in keys]))
