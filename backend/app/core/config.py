"""
config.py — Application Configuration
======================================
This file reads environment variables from the .env file using pydantic-settings.

Why do we use environment variables?
- To keep sensitive information (like API keys and passwords) OUT of the source code.
- If you commit your code to GitHub, your .env file is excluded, keeping secrets safe.
- Different environments (development, production) can have different settings.

How it works:
- The 'Settings' class defines what configuration values the app expects.
- pydantic-settings automatically reads those values from the .env file.
- The 'get_settings()' function provides a cached copy of settings across the app.
"""

from pydantic_settings import BaseSettings
from pydantic import field_validator
from functools import lru_cache
from typing import List
import os


class Settings(BaseSettings):
    # ── App Info ──────────────────────────────────────────────────────────────
    APP_NAME: str = "RAG-Based AI Document Chatbot"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # ── Security / JWT ────────────────────────────────────────────────────────
    # SECRET_KEY is used to sign JWT tokens. Must be a long random string.
    # Generate one with: python -c "import secrets; print(secrets.token_hex(32))"
    SECRET_KEY: str = "change-this-to-a-very-long-random-secret-key-in-production"
    ALGORITHM: str = "HS256"                # Algorithm used to sign JWT tokens
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60   # Token expires after 60 minutes

    # ── Database ──────────────────────────────────────────────────────────────
    # SQLite database file will be created at this path
    DATABASE_URL: str = "sqlite:///./rag_chatbot.db"

    # ── File Upload Settings ───────────────────────────────────────────────────
    UPLOAD_DIR: str = "uploads"             # Folder where uploaded files are saved
    MAX_FILE_SIZE_MB: int = 50              # Maximum upload size in Megabytes
    ALLOWED_EXTENSIONS: List[str] = ["pdf", "docx", "txt"]

    # ── FAISS Vector Store ────────────────────────────────────────────────────
    VECTOR_STORE_DIR: str = "vector_stores" # Folder where FAISS indexes are saved

    # ── RAG / Chunking Settings ───────────────────────────────────────────────
    # CHUNK_SIZE: How many characters per text chunk.
    # We use 1000 characters because:
    #   - Too small (< 500) = chunks lose context, answers miss important details.
    #   - Too large (> 2000) = too much noise, retrieval becomes imprecise.
    # 1000 characters is a good balance for most document types.
    CHUNK_SIZE: int = 1000

    # CHUNK_OVERLAP: How many characters adjacent chunks share.
    # We use 200 because:
    #   - Overlap ensures important sentences at chunk boundaries are not cut off.
    #   - 200 characters (~2-3 sentences) prevents context loss between chunks.
    CHUNK_OVERLAP: int = 200

    # Number of top document chunks to retrieve for each question
    RETRIEVAL_TOP_K: int = 4

    # ── Embedding Model ────────────────────────────────────────────────────────
    # This is a free, locally-running model from HuggingFace.
    # 'all-MiniLM-L6-v2' is fast, lightweight, and produces 384-dimensional vectors.
    # It runs on CPU (no GPU needed) and is perfect for beginners.
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    # EMBEDDING_BACKEND controls how text is converted into vectors:
    #   "auto"                -> use Sentence Transformers if it can be loaded,
    #                            otherwise use the built-in local fallback.
    #   "sentence-transformers" -> always use Sentence Transformers (fails loudly).
    #   "hashing"             -> always use the dependency-free local fallback.
    # The fallback still performs real vector search; it is just lexical instead
    # of neural. It is useful on machines where Torch/Transformers cannot load.
    EMBEDDING_BACKEND: str = "auto"

    # Minimum cosine similarity (0-1) for a chunk to be treated as relevant.
    # If no retrieved chunk reaches this score, the bot says the answer was not
    # found in the documents instead of asking the LLM to guess.
    MIN_RELEVANCE_SCORE: float = 0.15

    # ── LLM Provider — Groq API ────────────────────────────────────────────────
    # Groq provides a free tier with generous rate limits.
    # Sign up at: https://console.groq.com (free, no credit card needed)
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama3-8b-8192"     # Free Llama 3 model on Groq

    # ── CORS — Cross-Origin Resource Sharing ──────────────────────────────────
    # This allows the React frontend (running on port 3000) to call our API (port 8000).
    # Without CORS, the browser blocks cross-origin requests.
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": True,
        "extra": "ignore",
    }


@lru_cache()
def get_settings() -> Settings:
    """
    Returns a cached Settings instance.
    
    @lru_cache means this function runs only ONCE and caches the result.
    Every time we call get_settings() across the app, it returns the same object.
    This is efficient — we don't re-read the .env file on every request.
    """
    return Settings()


# A convenient module-level shortcut so other files can do:
#   from app.core.config import settings
settings = get_settings()
