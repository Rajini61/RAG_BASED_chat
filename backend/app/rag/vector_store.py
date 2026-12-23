"""
rag/vector_store.py — FAISS Vector Database Operations
======================================================
This module manages the FAISS vector store (vector database).

What is a vector store?
- A vector store is a specialized database designed to store and search EMBEDDINGS.
- Instead of SQL queries, we query it with a question embedding to find similar chunks.

What is FAISS?
- FAISS (Facebook AI Similarity Search) is an open-source library by Meta.
- It performs extremely fast similarity search even with millions of vectors.
- It runs entirely locally — no cloud, no API, no cost.

How similarity search works:
1. Each document chunk is stored as a vector (list of 384 numbers).
2. The user's question is also converted to a vector.
3. We use an *inner product* index on normalised vectors, which is cosine similarity.
4. The K chunks with the HIGHEST score are the most relevant.

Storage strategy:
- Each document gets its OWN index in a separate folder:
      vector_stores/user_{user_id}/doc_{document_id}/
- Two files are written:
      index.faiss   — the FAISS index (or vectors.npy with the numpy fallback)
      metadata.json — the original text and source info for each vector
- Keeping one index per document makes deletion and user isolation simple.

Why not LangChain's FAISS wrapper?
- Calling FAISS directly is less magic and works with current LangChain
  versions, which moved/removed several older import paths. It also lets us
  keep a small numpy fallback for restricted machines.
"""

import json
import os
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np

from app.core.config import settings
from app.rag.embeddings import embed_text, embed_texts

INDEX_FILENAME = "index.faiss"
VECTORS_FILENAME = "vectors.npy"
METADATA_FILENAME = "metadata.json"


def get_vector_store_path(user_id: int, document_id: int) -> str:
    """
    Returns the directory path where FAISS data for this document is stored.

    Example:
        get_vector_store_path(1, 5) → "vector_stores/user_1/doc_5"
    """
    base_dir = Path(settings.VECTOR_STORE_DIR)
    return str(base_dir / f"user_{user_id}" / f"doc_{document_id}")


def _as_float32_matrix(vectors: list) -> np.ndarray:
    """Convert a list of vectors into a normalised float32 numpy matrix."""
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)

    # Normalise every row so inner product == cosine similarity.
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def create_vector_store(
    chunks: List[Dict[str, Any]],
    user_id: int,
    document_id: int
) -> str:
    """
    Creates a vector index from document chunks and saves it to disk.

    Args:
        chunks: List of chunk dicts with 'text', 'page', 'chunk_index',
                'document_id' and 'document_name'.
        user_id: ID of the document owner (used in the folder path).
        document_id: ID of the document being indexed.

    Returns:
        The path where the index was saved.
    """
    texts = [chunk["text"] for chunk in chunks]
    matrix = _as_float32_matrix(embed_texts(texts))

    store_path = get_vector_store_path(user_id, document_id)
    Path(store_path).mkdir(parents=True, exist_ok=True)

    backend = "numpy"
    try:
        import faiss

        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        faiss.write_index(index, str(Path(store_path) / INDEX_FILENAME))
        backend = "faiss"
        print(f"Created FAISS index for document {document_id} ({len(chunks)} chunks)")
    except Exception as error:
        # FAISS is unavailable (rare). A numpy array plus a dot product gives
        # the same cosine search for small collections, so RAG still works.
        np.save(str(Path(store_path) / VECTORS_FILENAME), matrix)
        print(
            f"FAISS unavailable ({type(error).__name__}: {error}). "
            "Using the numpy vector store fallback."
        )

    metadata = {
        "backend": backend,
        "dimension": int(matrix.shape[1]),
        "user_id": user_id,
        "document_id": document_id,
        "chunks": chunks,
    }
    with open(Path(store_path) / METADATA_FILENAME, "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False)

    print(f"Vector store saved to: {store_path}")
    return store_path


def load_vector_store(store_path: str) -> Dict[str, Any]:
    """
    Loads a vector index and its metadata from disk.

    Returns a dict with:
      - 'backend': 'faiss' or 'numpy'
      - 'index' or 'vectors': the searchable data
      - 'metadata': the stored metadata dict

    Raises:
        FileNotFoundError: if no index exists at this path.
        ValueError: if the saved file does not match the current embedding model.
    """
    metadata_path = Path(store_path) / METADATA_FILENAME
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Vector store not found at: {store_path}. Please re-process the document."
        )

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    backend = metadata.get("backend", "numpy")
    vectors_path = Path(store_path) / VECTORS_FILENAME
    index_path = Path(store_path) / INDEX_FILENAME

    if backend == "faiss" and index_path.exists():
        try:
            import faiss

            return {
                "backend": "faiss",
                "index": faiss.read_index(str(index_path)),
                "metadata": metadata,
            }
        except Exception:
            # If FAISS cannot be loaded now, try the saved numpy vectors.
            backend = "numpy"

    if not vectors_path.exists():
        raise FileNotFoundError(
            f"Vector data is missing from {store_path}. Please re-process the document."
        )

    return {
        "backend": "numpy",
        "vectors": np.load(str(vectors_path)),
        "metadata": metadata,
    }


def search_vector_store(
    store_path: str,
    query: str,
    top_k: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Performs a similarity search in a vector index.

    Returns a list of dicts (highest similarity first) containing:
      - 'text', 'page', 'chunk_index', 'document_id', 'document_name', 'score'
    The score is cosine similarity: HIGHER is better (range roughly -1 to 1).
    """
    if top_k is None:
        top_k = settings.RETRIEVAL_TOP_K

    store = load_vector_store(store_path)
    metadata = store["metadata"]
    chunks = metadata.get("chunks", [])
    if not chunks:
        return []

    query_vector = _as_float32_matrix([embed_text(query)])

    expected_dim = int(metadata.get("dimension", query_vector.shape[1]))
    if query_vector.shape[1] != expected_dim:
        raise ValueError(
            "The embedding model changed since this document was indexed. "
            "Please delete and re-upload the document."
        )

    count = min(top_k, len(chunks))

    if store["backend"] == "faiss":
        scores, indices = store["index"].search(query_vector, count)
        score_list = scores[0].tolist()
        index_list = indices[0].tolist()
    else:
        similarities = store["vectors"] @ query_vector[0]
        index_list = np.argsort(-similarities)[:count].tolist()
        score_list = [float(similarities[i]) for i in index_list]

    retrieved_chunks = []
    for score, index in zip(score_list, index_list):
        if index < 0 or index >= len(chunks):
            continue
        chunk = chunks[index]
        retrieved_chunks.append({
            "text": chunk.get("text", ""),
            "page": chunk.get("page", 1),
            "chunk_index": chunk.get("chunk_index", 0),
            "document_id": chunk.get("document_id"),
            "document_name": chunk.get("document_name", ""),
            "score": float(score),
        })

    # Highest cosine similarity first.
    retrieved_chunks.sort(key=lambda item: item["score"], reverse=True)
    return retrieved_chunks


def delete_vector_store(store_path: str) -> None:
    """Deletes a vector index from disk (used when a document is deleted)."""
    if os.path.exists(store_path):
        shutil.rmtree(store_path, ignore_errors=True)
        print(f"Deleted vector store: {store_path}")
