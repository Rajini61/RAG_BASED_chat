"""
main.py — FastAPI Application Entry Point
==========================================
This is the MAIN file that starts the backend server.

What happens when you run 'uvicorn app.main:app':
1. Python imports this file.
2. The FastAPI 'app' object is created.
3. All database tables are created (if they don't exist yet).
4. All API routes (auth, documents, chat, dashboard) are registered.
5. CORS middleware is added so the React frontend can call our API.
6. Uvicorn starts the HTTP server on port 8000.

You can then access:
- API: http://localhost:8000
- Interactive API docs (Swagger UI): http://localhost:8000/docs
- Alternative API docs (ReDoc): http://localhost:8000/redoc
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os

from app.core.config import settings
from app.db.database import engine, Base

# ─── Import All Database Models ────────────────────────────────────────────────
# We MUST import all models before calling Base.metadata.create_all()
# so SQLAlchemy knows about all the tables it needs to create.
from app.db import models  # noqa: F401

# ─── Import API Routers ────────────────────────────────────────────────────────
from app.api import auth, documents, chat, dashboard

# ─── Create Database Tables ───────────────────────────────────────────────────
# This line creates all tables defined by our models IF they don't exist yet.
# It's safe to run every time — it doesn't drop or modify existing tables.
# (For schema changes in production, use Alembic migrations instead.)
Base.metadata.create_all(bind=engine)


def _run_sqlite_migrations() -> None:
    """Apply small, safe schema updates for existing SQLite databases."""
    if not settings.DATABASE_URL.startswith("sqlite"):
        return
    with engine.begin() as conn:
        rows = conn.exec_driver_sql("PRAGMA table_info(conversations)").fetchall()
        columns = {row[1] for row in rows}
        if "chat_mode" not in columns:
            conn.exec_driver_sql(
                "ALTER TABLE conversations ADD COLUMN chat_mode VARCHAR(20) DEFAULT 'document'"
            )
            conn.exec_driver_sql(
                "UPDATE conversations SET chat_mode = 'document' WHERE chat_mode IS NULL OR chat_mode = ''"
            )


_run_sqlite_migrations()

# ─── Create Required Directories ──────────────────────────────────────────────
# Make sure uploads/ and vector_stores/ exist on startup
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.VECTOR_STORE_DIR, exist_ok=True)

# ─── Create FastAPI Application ───────────────────────────────────────────────
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="""
    ## RAG-Based AI Document Chatbot API
    
    Upload PDF, DOCX, or TXT documents and ask questions about their contents.
    
    ### Features
    - 🔐 **JWT Authentication** — Secure user registration and login
    - 📄 **Document Upload** — PDF, DOCX, and TXT file processing
    - 🔍 **Semantic Search** — FAISS vector similarity search  
    - 🤖 **RAG Q&A** — Answers grounded in your documents (Groq LLM)
    - 📊 **Source References** — See exactly which page each answer came from
    - 💬 **Chat History** — Full conversation management
    
    ### Quick Start
    1. Register at `/auth/register`
    2. Login at `/auth/login` to get your token
    3. Upload documents at `/documents/upload`
    4. Ask questions at `/chat/ask`
    """,
    docs_url="/docs",        # Swagger UI URL
    redoc_url="/redoc",      # ReDoc URL
)

# ─── CORS Middleware ──────────────────────────────────────────────────────────
# CORS (Cross-Origin Resource Sharing) allows the React frontend (port 3000)
# to make API calls to our FastAPI backend (port 8000).
# Without this middleware, the browser would BLOCK these requests for security reasons.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,   # Allowed frontend origins
    allow_credentials=True,                  # Allow cookies and Authorization headers
    allow_methods=["*"],                     # Allow all HTTP methods (GET, POST, DELETE, etc.)
    allow_headers=["*"],                     # Allow all headers (including Authorization)
)

# ─── Register API Routes ──────────────────────────────────────────────────────
# Each router handles a group of related endpoints.
# The router's own prefix is applied (e.g., auth.router.prefix = "/auth")
app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(dashboard.router)


# ─── Root Endpoint ────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def root():
    """
    Root endpoint — health check.
    
    Returns basic info about the API.
    Use GET / to verify the backend is running.
    """
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "running",
        "docs": "http://localhost:8000/docs",
        "message": "RAG-Based AI Document Chatbot API is running!"
    }


@app.get("/health", tags=["Health"])
def health_check():
    """
    Health check endpoint.
    Returns 200 OK if the server is running properly.
    """
    return {"status": "healthy", "version": settings.APP_VERSION}
