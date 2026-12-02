# Vector Databases and Embeddings

A vector database stores embeddings: dense numeric vectors that represent
the meaning of a piece of text. Texts with similar meaning end up close
together in vector space, so similarity search becomes a nearest-neighbour
problem. The most common similarity measures are cosine similarity and
Euclidean distance. Cosine similarity compares the angle between two
vectors and ignores their magnitude, which works well for text because
document length should not change meaning.

ChromaDB is an open-source embedding database designed for AI applications.
It is lightweight, runs in-process or as a server, persists collections to
disk, and ships with a default embedding function based on the Hugging Face
sentence-transformer all-MiniLM-L6-v2, which produces 384-dimensional
vectors. ChromaDB is a good default for small projects and prototypes.

FAISS, short for Facebook AI Similarity Search, is a library for efficient
similarity search and clustering of dense vectors. It is written in C++ with
Python bindings and is extremely fast at scale, supporting approximate
nearest-neighbour indexes such as IVF and HNSW that trade a little recall
for much faster search over millions of vectors. FAISS does not provide
embeddings itself and does not persist metadata by default; you pair it with
your own embedding model and a separate store for the original text.

Choosing between them is a trade-off. ChromaDB is easier to set up, stores
documents and metadata alongside vectors, and is enough for most small to
medium collections. FAISS is the better choice when you need maximum search
speed over very large collections or fine control over the index structure.
