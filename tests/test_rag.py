"""Tests for the RAG Document Assistant.

Vector-store tests use a temporary ChromaDB directory per test (via the
``pipeline`` fixture) so they never touch the real ``.chroma`` index.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from rag_assistant.chunking import chunk_document, chunk_text, load_documents
from rag_assistant.llm import ExtractiveAnswerer
from rag_assistant.rag import RagPipeline

SAMPLE_DOC = {
    "source": "sample.md",
    "text": (
        "Retrieval-augmented generation grounds large language models in "
        "external documents. The retriever finds the most relevant chunks "
        "before the model writes an answer.\n\n"
        "Chunking splits documents into overlapping pieces so that context "
        "survives the split. Each chunk is embedded and stored in a vector "
        "database such as ChromaDB."
    ),
}


@pytest.fixture()
def pipeline(tmp_path):
    """A fresh pipeline backed by a throwaway ChromaDB directory."""
    return RagPipeline(persist_dir=str(tmp_path / "chroma"))


# --- Chunking ------------------------------------------------------------


def test_chunk_text_respects_size_limit():
    chunks = chunk_text(SAMPLE_DOC["text"], chunk_size=120, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)


def test_chunk_text_short_text_is_one_chunk():
    assert chunk_text("A short sentence.", chunk_size=800) == ["A short sentence."]


def test_chunk_text_invalid_args_raise():
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=100, chunk_overlap=100)


def test_chunk_document_attaches_source():
    chunks = chunk_document(SAMPLE_DOC, chunk_size=120, chunk_overlap=20)
    assert chunks and all(c["source"] == "sample.md" for c in chunks)


def test_load_documents_reads_markdown_and_text(tmp_path):
    (tmp_path / "a.md").write_text("# Hello")
    (tmp_path / "b.txt").write_text("plain text")
    (tmp_path / "c.pdf").write_text("not a supported format")
    docs = load_documents(tmp_path)
    assert [d["source"] for d in docs] == ["a.md", "b.txt"]


# --- Vector store / pipeline ---------------------------------------------


def test_ingest_and_retrieve(pipeline):
    added = pipeline.ingest_text(SAMPLE_DOC["source"], SAMPLE_DOC["text"])
    assert added >= 1
    assert pipeline.chunk_count == added
    results = pipeline.retrieve("What is retrieval-augmented generation?")
    assert results
    assert results[0]["source"] == "sample.md"
    assert "retrieval-augmented" in results[0]["text"].lower()


def test_retrieve_empty_query_returns_nothing(pipeline):
    pipeline.ingest_text(SAMPLE_DOC["source"], SAMPLE_DOC["text"])
    assert pipeline.retrieve("   ") == []


def test_ingest_directory_counts_documents_and_chunks(pipeline, tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "one.md").write_text("Cats are small domestic animals.")
    (docs_dir / "two.md").write_text("Dogs are loyal domestic animals.")
    summary = pipeline.ingest_directory(docs_dir)
    assert summary == {"documents": 2, "chunks": 2}
    assert pipeline.chunk_count == 2


# --- Answer generation ----------------------------------------------------


def test_extractive_answerer_uses_retrieved_context():
    answerer = ExtractiveAnswerer()
    answer = answerer.generate(
        "What does retrieval-augmented generation do?",
        [{"source": "sample.md", "text": SAMPLE_DOC["text"], "distance": 0.1}],
    )
    assert "retrieval-augmented generation" in answer.lower()
    assert "sample.md" in answer


def test_extractive_answerer_empty_context():
    assert "couldn't find" in ExtractiveAnswerer().generate("anything?", [])


def test_query_returns_answer_and_sources(pipeline):
    pipeline.ingest_text(SAMPLE_DOC["source"], SAMPLE_DOC["text"])
    result = pipeline.query("How does chunking work?")
    assert "chunking" in result["answer"].lower()
    assert result["sources"] == ["sample.md"]
    assert result["chunks"]


# --- API ------------------------------------------------------------------


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Test client whose pipeline uses a throwaway store and no bundled docs."""
    import rag_assistant.app as app_module

    monkeypatch.setattr(app_module, "DATA_DIR", tmp_path / "no-such-dir")
    app_module.pipeline = RagPipeline(persist_dir=str(tmp_path / "chroma"))
    app_module.pipeline.ingest_text(SAMPLE_DOC["source"], SAMPLE_DOC["text"])
    with TestClient(app_module.app) as test_client:
        yield test_client


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["chunks_indexed"] >= 1


def test_query_endpoint(client):
    response = client.post(
        "/query", json={"question": "What is retrieval-augmented generation?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert "retrieval-augmented" in body["answer"].lower()
    assert body["sources"] == ["sample.md"]
    assert body["chunks"]


def test_query_endpoint_rejects_empty_question(client):
    response = client.post("/query", json={"question": ""})
    assert response.status_code == 422


def test_ingest_endpoint(client):
    response = client.post(
        "/ingest",
        files={"file": ("notes.md", "Penguins are flightless birds.", "text/markdown")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "notes.md"
    assert body["chunks_added"] == 1

    # The newly ingested document is immediately searchable.
    answer = client.post("/query", json={"question": "What are penguins?"})
    assert "penguins" in answer.json()["answer"].lower()


def test_ingest_endpoint_rejects_unsupported_file(client):
    response = client.post(
        "/ingest",
        files={"file": ("notes.pdf", "%PDF-fake", "application/pdf")},
    )
    assert response.status_code == 400
