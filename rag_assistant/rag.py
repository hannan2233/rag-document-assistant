"""The RAG pipeline: ingest documents, answer questions from retrieved context."""

from __future__ import annotations

from pathlib import Path

from .chunking import chunk_document, load_documents
from .llm import ExtractiveAnswerer, LLMProvider
from .vector_store import VectorStore


class RagPipeline:
    """Coordinates chunking, the vector store and the answer generator."""

    def __init__(
        self,
        persist_dir: str = ".chroma",
        answerer: LLMProvider | None = None,
        top_k: int = 5,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
    ) -> None:
        self.store = VectorStore(persist_dir=persist_dir)
        self.answerer = answerer or ExtractiveAnswerer()
        self.top_k = top_k
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def ingest_directory(self, directory: str | Path) -> dict:
        """Load, chunk and index every document in ``directory``.

        Returns ``{"documents": n, "chunks": m}`` for the run summary.
        """
        documents = load_documents(directory)
        chunks: list[dict] = []
        for document in documents:
            chunks.extend(chunk_document(document, self.chunk_size, self.chunk_overlap))
        added = self.store.add_chunks(chunks)
        return {"documents": len(documents), "chunks": added}

    def ingest_text(self, source: str, text: str) -> int:
        """Index one document supplied as text. Returns chunks added."""
        chunks = chunk_document({"source": source, "text": text}, self.chunk_size, self.chunk_overlap)
        return self.store.add_chunks(chunks)

    def retrieve(self, question: str, top_k: int | None = None) -> list[dict]:
        """Return the most relevant chunks for ``question``."""
        return self.store.search(question, top_k=top_k or self.top_k)

    def query(self, question: str, top_k: int | None = None) -> dict:
        """Retrieve context and generate an answer.

        Returns ``{"answer", "sources", "chunks"}`` where ``sources`` is the
        deduplicated list of source documents behind the answer.
        """
        chunks = self.retrieve(question, top_k=top_k)
        answer = self.answerer.generate(question, chunks)
        sources = sorted({chunk["source"] for chunk in chunks})
        return {"answer": answer, "sources": sources, "chunks": chunks}

    @property
    def chunk_count(self) -> int:
        return self.store.count()

    def reset(self) -> None:
        self.store.reset()
