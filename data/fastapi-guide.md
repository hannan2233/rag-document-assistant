# Building APIs with FastAPI

FastAPI is a modern Python web framework for building APIs. It is built on
Starlette for the web layer and Pydantic for data validation, and it is one
of the fastest Python frameworks available thanks to its async support.

A FastAPI application is declared with a single class, and routes are plain
Python functions decorated with the HTTP method and path, for example
@app.get("/health") or @app.post("/query"). Request bodies are declared as
Pydantic models, so FastAPI validates incoming JSON automatically and
returns a clear 422 error when a field is missing or has the wrong type.
Response models do the same for outgoing data.

FastAPI also generates interactive API documentation automatically. Visiting
/docs in the browser opens a Swagger UI where every endpoint can be tried
out, and /openapi.json exposes the machine-readable OpenAPI schema. This
makes FastAPI a popular choice for ML services: a model or a RAG pipeline
can be wrapped in a typed, documented HTTP API in a few dozen lines of code.

To run a FastAPI app locally, use Uvicorn, an ASGI server, with a command
like: uvicorn rag_assistant.app:app --reload. The --reload flag restarts the
server whenever source files change, which is handy during development.
