"""Answer generation behind a provider-agnostic interface.

The default provider, :class:`ExtractiveAnswerer`, needs no model download
and no API key: it scores every sentence in the retrieved context against
the question and returns the most relevant ones as the answer, citing the
source document(s). That keeps the demo runnable anywhere, offline.

:class:`HuggingFaceAnswerer` is a drop-in provider for a real local
generative model (e.g. ``google/flan-t5-small``, ~300 MB). It requires the
optional ``transformers`` package plus ``torch``; if they are not installed
it raises a clear error at construction time instead of failing silently.
Swap providers by passing a different ``LLMProvider`` to :class:`RagPipeline`.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

# Small English stop-word list, so sentence scoring measures content words.
STOP_WORDS = frozenset(
    """
    a an the and or but if then else when at by for with about against
    between into through during before after above below to from up down
    in out on off over under again further once here there all any both
    each few more most other some such no nor not only own same so than
    too very can will just should now is am are was were be been being
    have has had having do does did doing would could shall may might
    i you he she it we they me him her us them my your his its our their
    this that these those what which who whom how why where when is it
    of as
    """.split()
)


def _stem(word: str) -> str:
    """Crude 5-letter prefix stem: "retrieval" and "retrieves" both map
    to "retri", so morphological variants count as the same content word."""
    return word[:5] if len(word) >= 5 else word


def _content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {_stem(w) for w in words if w not in STOP_WORDS}


class LLMProvider(ABC):
    """Interface every answer generator must implement."""

    @abstractmethod
    def generate(self, question: str, context_chunks: list[dict]) -> str:
        """Produce an answer to ``question`` grounded in ``context_chunks``."""


class ExtractiveAnswerer(LLMProvider):
    """Key-free local answerer: returns the most relevant retrieved sentences.

    Each sentence in the retrieved context is scored by the overlap of its
    content words with the question (plus a small bonus for sentences from
    the top-ranked chunk). The best sentences are returned in retrieval
    order, with the source document named.
    """

    def __init__(self, max_sentences: int = 3) -> None:
        self.max_sentences = max_sentences

    def generate(self, question: str, context_chunks: list[dict]) -> str:
        if not context_chunks:
            return "I couldn't find anything in the documents about that."

        question_words = _content_words(question)
        scored: list[tuple[float, int, str, str]] = []
        for rank, chunk in enumerate(context_chunks):
            # Headings are structure, not answers — drop them before scoring.
            text = "\n".join(
                line for line in chunk["text"].splitlines() if not line.lstrip().startswith("#")
            )
            sentences = re.split(r"(?<=[.!?])\s+", text.strip())
            for position, sentence in enumerate(sentences):
                sentence = sentence.strip()
                if not sentence or not sentence[0].isupper():
                    # Skip empty strings and mid-sentence fragments left
                    # behind by chunk overlap (they start lowercase).
                    continue
                overlap = len(_content_words(sentence) & question_words)
                # Rank bonus: a sentence from the best chunk counts double.
                score = overlap * (2.0 if rank == 0 else 1.0) - position * 0.05
                scored.append((score, rank, sentence, chunk["source"]))

        best = [s for s in scored if s[0] > 0]
        if not best:
            # No sentence shares a content word with the question: fall back
            # to the first sentence of the top chunk rather than saying
            # nothing, and let the caller see the (low) relevance.
            top = context_chunks[0]
            first = re.split(r"(?<=[.!?])\s+", top["text"].strip())[0]
            return f"{first} (Source: {top['source']})"

        best.sort(key=lambda item: (-item[0], item[1]))
        seen: set[str] = set()
        picked: list[str] = []
        for _, _, sentence, _ in best:
            lowered = sentence.lower()
            # Skip exact duplicates and overlap fragments: a sentence that
            # is contained in (or contains) an already-picked sentence
            # adds no information.
            if lowered in seen or any(
                lowered in other or other in lowered for other in seen
            ):
                continue
            seen.add(lowered)
            picked.append(sentence)
            if len(picked) == self.max_sentences:
                break
        sources = sorted({chunk["source"] for chunk in context_chunks[:2]})
        return f"{' '.join(picked)} (Source: {', '.join(sources)})"


class HuggingFaceAnswerer(LLMProvider):
    """Generative answers from a local Hugging Face model (optional).

    Example::

        answerer = HuggingFaceAnswerer("google/flan-t5-small")

    Requires ``transformers`` and ``torch`` — install them with
    ``pip install transformers torch``. The model downloads once (~300 MB
    for flan-t5-small) and is cached by Hugging Face Hub afterwards.
    """

    def __init__(self, model_name: str = "google/flan-t5-small", max_new_tokens: int = 128) -> None:
        try:
            from transformers import pipeline
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "HuggingFaceAnswerer needs the optional 'transformers' and "
                "'torch' packages: pip install transformers torch"
            ) from exc
        self._generator = pipeline(
            "text2text-generation", model=model_name, max_new_tokens=max_new_tokens
        )

    def generate(self, question: str, context_chunks: list[dict]) -> str:
        context = "\n".join(chunk["text"] for chunk in context_chunks)
        prompt = (
            "Answer the question using only the context below. "
            "If the answer is not in the context, say you don't know.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )
        result = self._generator(prompt)
        return result[0]["generated_text"].strip()
