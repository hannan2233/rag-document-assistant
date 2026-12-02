# Evaluating a RAG System

You cannot improve a RAG system without measuring it, and the cheapest
measurement is retrieval quality: does the retriever return the passage
that contains the answer?

Two standard metrics are used here. Hit rate, also called recall at k, is
the fraction of questions for which at least one of the top-k retrieved
chunks contains the answer. A hit rate of 1.0 means every question had a
relevant chunk in the results. Mean Reciprocal Rank, or MRR, is the average
of one divided by the rank of the first relevant chunk. If the first relevant
chunk is at rank 1, that question scores 1.0; at rank 2 it scores 0.5; at
rank 3 it scores 0.33; and if no relevant chunk appears in the top-k, it
scores 0. MRR rewards systems that put the right passage first, not just
somewhere in the list.

A practical evaluation set is a small list of questions, each paired with
the document that contains its answer. For each question, run retrieval,
check which retrieved chunks come from the expected document, and compute
hit rate and MRR over the whole set. This is a proxy for full answer
correctness, but it is fast, deterministic, and catches regressions in
chunking, embedding, or the vector store before they reach users.

End-to-end answer quality is harder to measure automatically. Common
approaches include having a human judge a sample of answers, or using a
strong LLM as a judge to score faithfulness to the retrieved context.
Either way, start with retrieval metrics: if retrieval is broken, no
generator can save the answer.
