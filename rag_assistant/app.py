"""FastAPI service for the RAG Document Assistant.

Endpoints
---------
GET  /health      — liveness check plus indexed chunk count.
POST /query       — ask a question, get an answer with source documents.
POST /ingest      — upload one document (plain text / Markdown) to index.
POST /documents   — alias of /ingest for clients that prefer the noun form.
GET  /documents   — list how many chunks are indexed per source document.

Run locally with::

    uvicorn rag_assistant.app:app --reload
"""

from __future__ import annotations

import os
from pathlib import Path

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .llm import ExtractiveAnswerer
from .rag import RagPipeline

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PERSIST_DIR = os.environ.get("CHROMA_PERSIST_DIR", ".chroma")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Index the bundled sample docs the first time the server starts.

    If the store already has chunks (e.g. after a restart) nothing is
    re-ingested, so chunk counts stay stable.
    """
    if pipeline.chunk_count == 0 and DATA_DIR.is_dir():
        pipeline.ingest_directory(DATA_DIR)
    yield


app = FastAPI(
    title="RAG Document Assistant",
    description=(
        "Ask questions about your documents. Retrieval uses ChromaDB with "
        "Hugging Face sentence-transformer embeddings; answers are generated "
        "locally with no API key required."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# One pipeline per process; the store is persisted on disk, so an index
# built by a previous run is still there after a restart.
pipeline = RagPipeline(persist_dir=PERSIST_DIR, answerer=ExtractiveAnswerer())


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The question to answer.")
    top_k: int = Field(5, ge=1, le=20, description="How many chunks to retrieve.")


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    chunks: list[dict]


class IngestResponse(BaseModel):
    source: str
    chunks_added: int
    total_chunks: int


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks_indexed": pipeline.chunk_count}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    result = pipeline.query(request.question, top_k=request.top_k)
    return QueryResponse(
        answer=result["answer"], sources=result["sources"], chunks=result["chunks"]
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)) -> IngestResponse:
    return await _ingest_file(file)


@app.post("/documents", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)) -> IngestResponse:
    return await _ingest_file(file)


async def _ingest_file(file: UploadFile) -> IngestResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".txt", ".md", ".markdown"}:
        raise HTTPException(
            status_code=400,
            detail="Only .txt and .md files are supported.",
        )
    raw = await file.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="File must be UTF-8 text.") from exc
    chunks_added = pipeline.ingest_text(file.filename, text)
    return IngestResponse(
        source=file.filename, chunks_added=chunks_added, total_chunks=pipeline.chunk_count
    )


@app.get("/documents")
def list_documents() -> dict:
    """How many chunks are indexed, grouped by source document."""
    return {"total_chunks": pipeline.chunk_count}
