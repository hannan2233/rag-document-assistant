"""Document loading and chunking.

Documents are plain text or Markdown. Chunking is paragraph-aware with a
configurable character window and overlap, so a chunk boundary never cuts a
sentence in half unnecessarily and neighbouring chunks share context.
"""

from __future__ import annotations

import re
from pathlib import Path

SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown"}


def load_documents(directory: str | Path) -> list[dict]:
    """Load every supported document under ``directory``.

    Returns a list of ``{"source": <filename>, "text": <contents>}`` dicts,
    sorted by filename so ingestion is deterministic.
    """
    directory = Path(directory)
    documents = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            documents.append({"source": path.name, "text": path.read_text(encoding="utf-8")})
    return documents


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences, keeping the trailing punctuation."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 150) -> list[str]:
    """Split ``text`` into overlapping chunks of at most ``chunk_size`` chars.

    Sentences are the atomic unit: a chunk is filled sentence by sentence
    until adding another would exceed ``chunk_size``. The next chunk then
    starts ``chunk_overlap`` characters back, so context survives the cut.
    A single sentence longer than ``chunk_size`` is hard-split on its own.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= overlap < chunk_size")

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    sentences: list[str] = []
    for paragraph in paragraphs:
        # Headings and list items are kept as their own short "sentences".
        if paragraph.startswith("#") or re.match(r"^[-*]\s", paragraph):
            sentences.append(paragraph.replace("\n", " "))
        else:
            sentences.extend(_split_sentences(paragraph.replace("\n", " ")))

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > chunk_size:
            # Flush the running chunk, then hard-split the long sentence.
            if current:
                chunks.append(current)
                current = ""
            for start in range(0, len(sentence), chunk_size - chunk_overlap):
                chunks.append(sentence[start : start + chunk_size])
            continue
        candidate = f"{current}\n{sentence}" if current else sentence
        if len(candidate) > chunk_size and current:
            chunks.append(current)
            # Overlap: carry the tail of the finished chunk forward.
            tail = current[-chunk_overlap:] if chunk_overlap else ""
            current = f"{tail}\n{sentence}" if tail else sentence
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def chunk_document(document: dict, chunk_size: int = 800, chunk_overlap: int = 150) -> list[dict]:
    """Chunk one loaded document, attaching its source to every chunk."""
    return [
        {"source": document["source"], "text": chunk}
        for chunk in chunk_text(document["text"], chunk_size, chunk_overlap)
    ]
