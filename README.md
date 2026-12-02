# RAG Document Assistant

A small, dependency-light retrieval-augmented generation (RAG) chatbot:
ask questions about your documents and get answers grounded in the text,
with sources cited. No API keys required — embeddings run locally through
ChromaDB's built-in Hugging Face model, and the default answerer is a
local extractive generator, so the whole demo works offline after the
first model download (~90 MB).

Built as a portfolio project for an AI/ML Engineer role — Python, LLMs,
RAG, vector databases (ChromaDB), Hugging Face, FastAPI, Docker, and
model evaluation.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        D[Documents<br/>data/*.md] --> C[Chunking<br/>800 chars, 150 overlap]
        C --> E[Embeddings<br/>all-MiniLM-L6-v2, 384-d<br/>Hugging Face via ONNX]
        E --> V[(ChromaDB<br/>vector store)]
    end
    subgraph Query
        Q[Question] --> R[Retriever<br/>top-k cosine search]
        V --> R
        R --> A[Answer generator<br/>extractive, local]
        A --> Ans[Answer + sources]
    end
    API[FastAPI<br/>/health /query /ingest /documents] --> Q
    API --> D
```

**Pipeline:** documents are split into overlapping chunks → each chunk is
embedded with the sentence-transformer `all-MiniLM-L6-v2` (served by
ChromaDB through ONNX Runtime, no PyTorch needed) → chunks are stored in a
persistent ChromaDB collection → a query retrieves the top-k most similar
chunks → the answer generator composes an answer from that context and
names the source documents.

**Answer generation** is behind a provider-agnostic `LLMProvider`
interface (`rag_assistant/llm.py`). The default is `ExtractiveAnswerer`:
it scores every sentence in the retrieved context against the question
and returns the most relevant ones — no model download, no API key.
`HuggingFaceAnswerer` is a drop-in provider for a real local generative
model (e.g. `google/flan-t5-small`, ~300 MB) when `transformers` + `torch`
are installed: pass it to `RagPipeline(answerer=...)`.

## Project layout

```
rag-document-assistant/
├── rag_assistant/
│   ├── __init__.py       # public API
│   ├── app.py            # FastAPI service: /health, /query, /ingest, /documents
│   ├── chunking.py       # document loading + paragraph-aware overlapping chunking
│   ├── llm.py            # LLMProvider interface, extractive + Hugging Face answerers
│   ├── rag.py            # RagPipeline: ingest → retrieve → answer
│   └── vector_store.py   # ChromaDB wrapper (embeddings, search, persistence)
├── data/                 # bundled sample documents (RAG, vector DBs, eval, FastAPI)
├── eval/evaluate.py      # retrieval evaluation: hit rate + MRR
├── tests/test_rag.py     # pytest suite (16 tests)
├── Dockerfile
├── .github/workflows/ci.yml
├── requirements.txt
└── requirements-dev.txt
```

## Setup

```bash
git clone https://github.com/hannan2233/rag-document-assistant.git
cd rag-document-assistant

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt   # runtime + pytest/httpx
```

On first run, ChromaDB downloads the `all-MiniLM-L6-v2` embedding model
(~90 MB, cached afterwards by Hugging Face Hub). No API keys are needed
at any point.

## Usage

### Run the API

```bash
uvicorn rag_assistant.app:app --reload
```

The bundled sample documents are indexed automatically on first startup
(11 chunks from 4 documents). Interactive docs at
http://127.0.0.1:8000/docs.

```bash
# Health check
curl http://127.0.0.1:8000/health
# {"status":"ok","chunks_indexed":11}

# Ask a question
curl -X POST http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question": "What is mean reciprocal rank?"}'

# Upload a document to index (.txt / .md)
curl -X POST http://127.0.0.1:8000/ingest \
  -F 'file=@notes.md;type=text/markdown'
```

### Use the pipeline in Python

```python
from rag_assistant.rag import RagPipeline

pipeline = RagPipeline(persist_dir=".chroma")
pipeline.ingest_directory("data")

result = pipeline.query("What is retrieval-augmented generation?")
print(result["answer"])   # answer grounded in the retrieved chunks
print(result["sources"])  # e.g. ['rag-overview.md']
```

### Run the evaluation

```bash
python -m eval.evaluate
```

## Example queries and responses

Real outputs from the bundled sample documents (default extractive
answerer, top-k = 5):

**Q: What is retrieval-augmented generation?**

> Retrieval-Augmented Generation, or RAG, is a technique that improves
> large language model (LLM) responses by grounding them in external
> documents. Instead of relying only on what the model memorised during
> training, a RAG system first retrieves the most relevant passages from a
> knowledge base and then gives those passages to the model alongside the
> question. The main costs are retrieval quality — a bad retrieval step
> means the model never sees the right passage — and latency, since every
> query needs a vector search before generation starts.
> (Source: rag-overview.md)

**Q: What is cosine similarity used for in vector search?**

> Texts with similar meaning end up close together in vector space, so
> similarity search becomes a nearest-neighbour problem. Cosine similarity
> compares the angle between two vectors and ignores their magnitude, which
> works well for text because document length should not change meaning.
> The most common similarity measures are cosine similarity and Euclidean
> distance. (Source: vector-databases.md)

**Q: What is mean reciprocal rank?**

> Mean Reciprocal Rank, or MRR, is the average of one divided by the rank
> of the first relevant chunk. If the first relevant chunk is at rank 1,
> that question scores 1.0; at rank 2 it scores 0.5; at rank 3 it scores
> 0.33; and if no relevant chunk appears in the top-k, it scores 0.
> (Source: evaluating-rag.md)

**Q: How do you run a FastAPI app locally with Uvicorn?**

> To run a FastAPI app locally, use Uvicorn, an ASGI server, with a command
> like: `uvicorn rag_assistant.app:app --reload`. FastAPI also generates
> interactive API documentation automatically. (Source: fastapi-guide.md)

## Evaluation results

`eval/evaluate.py` measures retrieval quality on 10 questions, each paired
with the document that contains its answer. Metrics:

- **Hit rate (recall@5):** fraction of questions with at least one
  relevant chunk in the top 5 retrieved.
- **MRR (mean reciprocal rank):** average of 1 / rank of the first
  relevant chunk (1.0 = the right passage was ranked first every time).

Measured on this machine by actually running the script
(`python -m eval.evaluate`, 2026-12-02):

| Metric | Value |
|---|---|
| Questions | 10 |
| Top-k | 5 |
| Hit rate (recall@5) | **1.000** |
| MRR | **1.000** |

Every one of the 10 questions had its expected document's chunk ranked
first. This is a small, friendly eval set (the questions were written
against the bundled docs), so treat it as a regression check for the
retrieval pipeline rather than a claim about general-domain accuracy.

## Tests

```bash
python -m pytest -q
# 16 passed
```

The suite covers chunking (size limits, invalid args, source tracking),
ingestion and retrieval (including empty queries and directory ingest),
the extractive answerer, and every API endpoint (health, query, ingest,
validation errors). Vector-store tests use a throwaway ChromaDB directory
per test, so they never touch the real index.

## Docker

```bash
docker build -t rag-document-assistant .
docker run -p 8000:8000 rag-document-assistant
```

## CI

`.github/workflows/ci.yml` runs on every push / PR to `main`: installs
dependencies, runs the full pytest suite, then runs the retrieval
evaluation.

## License

MIT — see [LICENSE](LICENSE).
