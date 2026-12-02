# Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation, or RAG, is a technique that improves large
language model (LLM) responses by grounding them in external documents.
Instead of relying only on what the model memorised during training, a RAG
system first retrieves the most relevant passages from a knowledge base and
then gives those passages to the model alongside the question.

A typical RAG pipeline has four stages. First, documents are ingested and
split into chunks, usually a few hundred characters long with some overlap
so that context survives the split. Second, each chunk is converted into a
dense vector embedding by an embedding model such as a sentence transformer.
Third, the embeddings are stored in a vector database, for example ChromaDB
or FAISS, which can find the nearest neighbours of a query vector quickly.
Fourth, at query time the question is embedded the same way, the top-k most
similar chunks are retrieved, and the language model generates an answer
conditioned on that retrieved context.

RAG has two main advantages over fine-tuning. It keeps answers up to date:
new documents can be added to the vector store without retraining anything.
And it reduces hallucinations, because the model can quote or paraphrase
passages that actually exist in the knowledge base, and the system can cite
its sources. The main costs are retrieval quality — a bad retrieval step
means the model never sees the right passage — and latency, since every
query needs a vector search before generation starts.
