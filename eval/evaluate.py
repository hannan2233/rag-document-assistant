"""Evaluate retrieval quality of the RAG pipeline on the bundled sample docs.

Each question is paired with the document that contains its answer. For
every question we retrieve the top-k chunks and check whether any chunk
comes from the expected document, and at which rank the first one appears.

Metrics
-------
- Hit rate (recall@k): fraction of questions with at least one relevant
  chunk in the top-k.
- MRR (mean reciprocal rank): average of 1 / rank of the first relevant
  chunk (0 when no relevant chunk is retrieved).

Usage::

    python -m eval.evaluate [--top-k 5] [--persist-dir .chroma-eval]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python -m eval.evaluate` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag_assistant.rag import RagPipeline  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# (question, expected source document, distinctive phrase the answer needs)
EVAL_SET: list[tuple[str, str, str]] = [
    (
        "What is retrieval-augmented generation?",
        "rag-overview.md",
        "grounding them in external documents",
    ),
    (
        "What are the four stages of a RAG pipeline?",
        "rag-overview.md",
        "documents are ingested and split into chunks",
    ),
    (
        "Why is RAG better than fine-tuning for keeping answers up to date?",
        "rag-overview.md",
        "new documents can be added to the vector store without retraining",
    ),
    (
        "What is cosine similarity used for in vector search?",
        "vector-databases.md",
        "compares the angle between two vectors",
    ),
    (
        "What embedding model does ChromaDB use by default?",
        "vector-databases.md",
        "all-MiniLM-L6-v2",
    ),
    (
        "When should you choose FAISS over ChromaDB?",
        "vector-databases.md",
        "maximum search speed over very large collections",
    ),
    (
        "What is mean reciprocal rank?",
        "evaluating-rag.md",
        "average of one divided by the rank of the first relevant chunk",
    ),
    (
        "What is hit rate in RAG evaluation?",
        "evaluating-rag.md",
        "at least one of the top-k retrieved chunks contains the answer",
    ),
    (
        "How do you run a FastAPI app locally with Uvicorn?",
        "fastapi-guide.md",
        "uvicorn rag_assistant.app:app --reload",
    ),
    (
        "What does FastAPI use Pydantic for?",
        "fastapi-guide.md",
        "validates incoming JSON automatically",
    ),
]


def evaluate(pipeline: RagPipeline, top_k: int = 5) -> dict:
    """Run the eval set through ``pipeline`` and return metric values."""
    hits = 0
    reciprocal_ranks: list[float] = []
    rows: list[dict] = []

    for question, expected_source, _ in EVAL_SET:
        chunks = pipeline.retrieve(question, top_k=top_k)
        rank = next(
            (i + 1 for i, c in enumerate(chunks) if c["source"] == expected_source),
            None,
        )
        if rank is not None:
            hits += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)
        rows.append(
            {
                "question": question,
                "expected": expected_source,
                "first_relevant_rank": rank,
                "top_sources": [c["source"] for c in chunks],
            }
        )

    n = len(EVAL_SET)
    return {
        "n_questions": n,
        "top_k": top_k,
        "hit_rate": hits / n,
        "mrr": sum(reciprocal_ranks) / n,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval quality.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--persist-dir", default=".chroma-eval")
    args = parser.parse_args()

    pipeline = RagPipeline(persist_dir=args.persist_dir)
    if pipeline.chunk_count == 0:
        summary = pipeline.ingest_directory(DATA_DIR)
        print(f"Ingested {summary['documents']} documents, {summary['chunks']} chunks.\n")

    results = evaluate(pipeline, top_k=args.top_k)
    for row in results["rows"]:
        rank = row["first_relevant_rank"]
        mark = "HIT " if rank else "MISS"
        print(f"[{mark}] rank={rank}  {row['question']}")
        print(f"       expected: {row['expected']} | retrieved: {row['top_sources']}")

    print(f"\nQuestions: {results['n_questions']}  |  top-k: {results['top_k']}")
    print(f"Hit rate (recall@{results['top_k']}): {results['hit_rate']:.3f}")
    print(f"MRR: {results['mrr']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
