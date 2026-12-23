"""
rag/embeddings.py — Text Embedding Generation
=============================================
This module converts text into numerical vectors (embeddings).

What are embeddings?
- An embedding is a list of numbers (a vector) that represents the MEANING of text.
- Example: "What is photosynthesis?" might become [0.12, -0.34, 0.89, ...] (384 numbers).
- Texts with SIMILAR meanings have embeddings that are mathematically CLOSE to each other.
- This is what makes semantic search possible — we find the most relevant chunks
  by finding the embeddings closest to the question's embedding.

Primary model: 'sentence-transformers/all-MiniLM-L6-v2'
- Free, runs locally (no internet needed after the first download).
- Fast: can embed hundreds of sentences per second on CPU.
- 384-dimensional vectors — small enough to be efficient.

Fallback: local hashing embeddings
- On some machines Torch / Transformers cannot be loaded (for example, strict
  application-control policies). In that case we use a small dependency-free
  embedding that still produces real vectors and real similarity search.
  It is lexical (word based) instead of neural, so quality is lower, but the
  complete RAG pipeline keeps working. Set EMBEDDING_BACKEND=hashing to force it.
"""

import hashlib
import math
import re
from functools import lru_cache

from app.core.config import settings

EMBEDDING_DIMENSION = 384


class LocalHashingEmbeddings:
    """
    A tiny deterministic embedding implementation used as a fallback.

    The "hashing trick" maps every word to one of 384 dimensions using SHA-256.
    Repeated words get a slightly larger weight (sub-linear term frequency),
    and the final vector is normalised so cosine similarity can be used.

    Two texts that share words will have vectors pointing in similar directions.
    """

    def __init__(self, dimension: int = EMBEDDING_DIMENSION):
        self.dimension = dimension

    def _embed_one(self, text: str) -> list:
        vector = [0.0] * self.dimension
        words = re.findall(r"\w+", text.lower())

        counts = {}
        for word in words:
            counts[word] = counts.get(word, 0) + 1

        for word, count in counts.items():
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            direction = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += direction * (1.0 + math.log(count))

        # Normalise to length 1 (like the Sentence Transformer model does).
        norm = math.sqrt(sum(value * value for value in vector))
        if norm > 0:
            vector = [value / norm for value in vector]
        return vector

    def embed_documents(self, texts: list) -> list:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list:
        return self._embed_one(text)


class SentenceTransformerEmbeddings:
    """Thin wrapper around HuggingFace's SentenceTransformer model."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        print(f"Loading embedding model: {model_name}")
        print("This may take a moment the first time (model is being downloaded)...")
        self.model = SentenceTransformer(model_name, device="cpu")
        print("Embedding model loaded successfully!")

    def embed_documents(self, texts: list) -> list:
        vectors = self.model.encode(
            texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> list:
        return self.embed_documents([text])[0]


@lru_cache(maxsize=1)
def get_embedding_model():
    """
    Returns the embedding model (cached, so it is loaded only once).

    The object has two methods:
      - embed_documents(list[str]) -> list[list[float]]
      - embed_query(str)           -> list[float]
    """
    backend = settings.EMBEDDING_BACKEND.strip().lower()

    if backend == "hashing":
        return LocalHashingEmbeddings()

    if backend == "sentence-transformers":
        return SentenceTransformerEmbeddings(settings.EMBEDDING_MODEL)

    # "auto": prefer Sentence Transformers, fall back if it cannot be loaded.
    try:
        return SentenceTransformerEmbeddings(settings.EMBEDDING_MODEL)
    except Exception as error:
        print(
            "Sentence Transformers could not be loaded "
            f"({type(error).__name__}: {error}). "
            "Using the built-in local embedding backend instead."
        )
        return LocalHashingEmbeddings()


def clear_embedding_cache() -> None:
    """Useful in tests when the backend setting is changed at runtime."""
    get_embedding_model.cache_clear()


def embed_text(text: str) -> list:
    """Convert a single text string (usually a question) into a vector."""
    return get_embedding_model().embed_query(text)


def embed_texts(texts: list) -> list:
    """Convert a list of text strings (document chunks) into vectors."""
    return get_embedding_model().embed_documents(texts)
