FROM python:3.12-slim

WORKDIR /app

# Build tools for compiling ChromaDB's native dependencies.
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY rag_assistant/ rag_assistant/
COPY data/ data/

# Persisted vector index and model cache live in the container volume.
ENV CHROMA_PERSIST_DIR=/app/.chroma
EXPOSE 8000

CMD ["uvicorn", "rag_assistant.app:app", "--host", "0.0.0.0", "--port", "8000"]
