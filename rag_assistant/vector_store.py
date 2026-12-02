"""Vector store backed by ChromaDB.

Embeddings come from ChromaDB's default embedding function, which runs the
Hugging Face sentence-transformer ``all-MiniLM-L6-v2`` (384-dim) through
ONNX Runtime — a ~90 MB model download on first use, no API key, no PyTorch.

The store is persisted to disk (``.chroma/`` by default) so an indexed
collection survives restarts. ``reset()`` wipes it for a clean re-ingest.
"""

from __future__ import annotations

import os
import uuid

import chromadb
from chromadb.config import Settings


def _sanitize_no_proxy() -> None:
    """Drop bracketed IPv6 entries (e.g. ``[::1]``) from NO_PROXY.

    ChromaDB's default embedding function downloads its model through
    httpx, and httpx raises ``InvalidURL: Invalid port`` when it tries to
    parse a bracketed IPv6 address in the NO_PROXY list. Some sandboxes
    and corporate proxies export such entries. ``localhost`` and
    ``127.0.0.1`` already cover local traffic, so dropping the bracketed
    forms changes nothing semantically.
    """
    for key in ("NO_PROXY", "no_proxy"):
        value = os.environ.get(key)
        if value:
            kept = [e for e in value.split(",") if not (e.startswith("[") and e.endswith("]"))]
            os.environ[key] = ",".join(kept)


_sanitize_no_proxy()


class VectorStore:
    """Thin wrapper around a single ChromaDB collection."""

    def __init__(self, persist_dir: str = ".chroma", collection_name: str = "documents") -> None:
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_chunks(self, chunks: list[dict]) -> int:
        """Add chunk dicts (``{"source", "text"}``) to the collection.

        Returns the number of chunks added. Empty chunks are skipped.
        """
        chunks = [c for c in chunks if c["text"].strip()]
        if not chunks:
            return 0
        self.collection.add(
            ids=[str(uuid.uuid4()) for _ in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[{"source": c["source"]} for c in chunks],
        )
        return len(chunks)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Return the ``top_k`` most similar chunks for ``query``.

        Each result is ``{"text", "source", "distance"}`` — ChromaDB returns
        cosine *distance* (0 = identical), so results are ordered most
        similar first. An empty query returns an empty list.
        """
        if not query.strip() or top_k <= 0:
            return []
        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]
        return [
            {"text": doc, "source": meta["source"], "distance": float(dist)}
            for doc, meta, dist in zip(documents, metadatas, distances)
        ]

    def count(self) -> int:
        """Number of chunks currently stored."""
        return self.collection.count()

    def reset(self) -> None:
        """Delete every chunk in the collection."""
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(name=self.collection.name)
