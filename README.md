# RAG-Based AI Document Chatbot

A full-stack document question-answering app. Upload PDF, DOCX, or TXT files, ask questions in plain English, and get answers grounded in your own documents with page-level source references.

The project has two parts:

- **Backend:** FastAPI + SQLAlchemy + SQLite + FAISS + a Groq LLM
- **Frontend:** React (Create React App) + React Router + Axios

---

## Table of contents

1. [What it does](#what-it-does)
2. [Features](#features)
3. [Architecture](#architecture)
4. [RAG workflow](#rag-workflow)
5. [Tech stack](#tech-stack)
6. [Windows setup](#windows-setup)
7. [Running the app](#running-the-app)
8. [API reference](#api-reference)
9. [Tests](#tests)
10. [Configuration](#configuration)
11. [Troubleshooting](#troubleshooting)
12. [Security notes](#security-notes)
13. [Future improvements](#future-improvements)

---

## What it does

1. You register an account and sign in.
2. You upload a `.pdf`, `.docx`, or `.txt` file.
3. The backend extracts text, splits it into overlapping chunks, creates embeddings, and saves a vector index.
4. You ask a question.
5. The app retrieves the most relevant chunks, sends them as context to an LLM, and returns an answer plus the exact source snippets used.

If the uploaded documents do not contain the answer, the assistant says so instead of inventing one. Low-relevance matches are filtered out before the LLM is called.

---

## Features

- JWT-based registration and login (bcrypt password hashing)
- Per-user document storage and strict user isolation
- PDF, DOCX, and TXT text extraction with page numbers
- Overlapping chunking for better retrieval
- Sentence Transformers embeddings with a deterministic local fallback
- FAISS vector search with a NumPy fallback for restricted environments
- Grounded answers with document name, page number, snippet, and relevance score
- Conversations and messages saved to SQLite
- Dashboard statistics backed by real database queries
- Clean white/light-blue React UI with responsive layout
- Automated backend and frontend tests

---

## Architecture

```text
RAG-Based AI Document Chatbot/
├── backend/
│   ├── app/
│   │   ├── api/                 # FastAPI route handlers
│   │   │   ├── auth.py
│   │   │   ├── documents.py
│   │   │   ├── chat.py
│   │   │   └── dashboard.py
│   │   ├── core/                # Config and security helpers
│   │   ├── db/                  # SQLAlchemy engine, session, models
│   │   ├── rag/                 # Extraction, chunking, embeddings, FAISS, pipeline
│   │   ├── schemas/             # Pydantic request/response shapes
│   │   ├── services/            # Business logic
│   │   └── main.py              # App entry point
│   ├── tests/                   # pytest suite
│   ├── uploads/                 # Uploaded files (created at runtime)
│   ├── vector_stores/           # Per-document FAISS indexes (created at runtime)
│   └── .env                     # Your local secrets (not committed)
└── frontend/
    └── src/
        ├── components/          # Layout shell
        ├── context/             # AuthContext
        ├── pages/               # Login, Register, Dashboard, Documents, Chat, History, Profile
        ├── services/api.js      # All HTTP calls and JWT interceptor
        ├── styles/              # Design system and page styles
        └── utils/               # Formatting helpers
```

### Data model

| Table | Purpose |
| --- | --- |
| `users` | Account details and bcrypt password hash |
| `documents` | Uploaded file metadata, processing status, vector store path |
| `conversations` | Chat threads owned by a user |
| `chat_messages` | Questions, answers, sources, and token usage |

Every document and conversation query is filtered by the authenticated user's ID.

---

## RAG workflow

```text
Upload file
   ↓
Validate extension and size
   ↓
Extract text (PDF / DOCX / TXT) with page numbers
   ↓
Split into overlapping chunks
   ↓
Embed chunks → build per-document FAISS index
   ↓
User asks a question
   ↓
Embed question → similarity search → keep relevant chunks
   ↓
Build prompt from retrieved context only
   ↓
Groq LLM generates answer
   ↓
Return answer + source references
   ↓
Save the exchange to chat history
```

The prompt explicitly instructs the model to use **only** the supplied context and to say it could not find sufficient information otherwise. If no chunk reaches `MIN_RELEVANCE_SCORE`, the LLM is not called at all.

---

## Tech stack

| Layer | Technology |
| --- | --- |
| API | FastAPI, Uvicorn, Pydantic v2 |
| Database | SQLAlchemy 2.x, SQLite |
| Auth | JWT (`python-jose`), bcrypt |
| Documents | `pypdf`, `python-docx` |
| Embeddings | `sentence-transformers` (fallback: local hashing vectors) |
| Vector search | `faiss-cpu` (fallback: NumPy cosine similarity) |
| LLM | Groq API (`llama3-8b-8192`) |
| Frontend | React 19, React Router 7, Axios, Create React App |
| Tests | pytest / FastAPI TestClient, React Testing Library |

---

## Windows setup

### 1. Prerequisites

- Python 3.10+ (3.11 recommended)
- Node.js 18+ and npm
- A free Groq API key from <https://console.groq.com> (optional for local testing, required for real answers)

### 2. Backend

Open **PowerShell** in the project root:

```powershell
cd backend

python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

Copy-Item .env.example .env
```

> If script activation is blocked, run:
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

Edit `backend\.env` and set at least:

```env
SECRET_KEY=replace-with-your-own-long-random-string
GROQ_API_KEY=your-real-groq-key-here
```

Generate a secret key with:

```powershell
python -c "import secrets; print(secrets.token_hex(32))"
```

### 3. Frontend

Open a second PowerShell window:

```powershell
cd frontend
npm install
```

Optionally create `frontend\.env` if your backend is not on `http://localhost:8000`:

```env
REACT_APP_API_URL=http://localhost:8000
```

---

## Running the app

### Terminal 1 — Backend

```powershell
cd backend
.\venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Verify:

- API health: <http://127.0.0.1:8000/health>
- Swagger docs: <http://127.0.0.1:8000/docs>
- ReDoc: <http://127.0.0.1:8000/redoc>

### Terminal 2 — Frontend

```powershell
cd frontend
npm start
```

Open <http://localhost:3000>.

Register a new account, upload a document, wait until its status says **Ready**, and then start chatting.

### Production frontend build (optional)

```powershell
cd frontend
npm run build
```

The optimized files are written to `frontend\build`.

---

## API reference

All protected endpoints require an `Authorization: Bearer <access_token>` header.

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/auth/register` | Create a user account |
| `POST` | `/auth/login` | Get a JWT access token |
| `GET` | `/auth/me` | Get the current user |
| `POST` | `/documents/upload` | Upload and index a document |
| `GET` | `/documents/` | List the current user's documents |
| `GET` | `/documents/{id}` | Get one document's status |
| `DELETE` | `/documents/{id}` | Delete a document and its index |
| `POST` | `/chat/ask` | Ask a question (RAG answer + sources) |
| `GET` | `/chat/history` | List conversations |
| `GET` | `/chat/history/{id}` | Get one conversation with all messages |
| `GET` | `/dashboard/stats` | Get dashboard statistics |
| `GET` | `/health` | Health check |

Example login request:

```json
{
  "username": "demo",
  "password": "password123"
}
```

Example chat request:

```json
{
  "question": "What was the revenue in 2023?",
  "conversation_id": null,
  "document_ids": null
}
```

`document_ids: null` searches all processed documents. Pass an array of IDs to narrow the search.

---

## Tests

### Backend

```powershell
cd backend
pytest tests/ -v
```

The suite uses temporary SQLite databases and folders; it never touches your real uploads or vector stores. The external LLM call is mocked, so it runs offline.

### Frontend

```powershell
cd frontend
$env:CI='true'; npm test -- --watchAll=false
```

### Build check

```powershell
cd frontend
npm run build
```

---

## Configuration

Key settings in `backend\.env`:

| Variable | Default | Meaning |
| --- | --- | --- |
| `SECRET_KEY` | dev value | JWT signing key — **change this** |
| `GROQ_API_KEY` | empty | Required for real LLM answers |
| `GROQ_MODEL` | `llama3-8b-8192` | Groq model name |
| `EMBEDDING_BACKEND` | `auto` | `auto`, `hashing`, or `sentence-transformers` |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local embedding model |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `RETRIEVAL_TOP_K` | `4` | Chunks retrieved per document |
| `MIN_RELEVANCE_SCORE` | `0.15` | Minimum cosine similarity to answer |
| `MAX_FILE_SIZE_MB` | `50` | Upload limit |
| `CORS_ORIGINS` | localhost:3000 | Allowed browser origins |

### Embedding modes

- **`auto`** (recommended): uses Sentence Transformers when it loads successfully; otherwise uses the built-in hashing vectorizer.
- **`hashing`**: always uses the dependency-free local vectorizer. Smaller and faster, but less semantically precise.
- **`sentence-transformers`**: requires the model to be available; fails loudly if it cannot load.

If the model cannot be downloaded, `auto` still gives you a working app with real vector retrieval.

---

## Troubleshooting

### `GROQ_API_KEY not configured`

The app deliberately does not fabricate answers. Retrieval and sources still work, but the answer area explains that the API key is missing. Add your key to `backend\.env` and restart the backend.

### `FAISS unavailable ... using the numpy vector store fallback`

This is not fatal. On some Windows machines the compiled FAISS DLL cannot load. The app automatically uses NumPy cosine similarity and still searches real embeddings.

### `DLL load failed while importing _pydantic_core` / `_collections_cy`

This can happen when Windows Smart App Control blocks unsigned compiled modules in a local virtual environment. Options:

1. Use a Python installation whose compiled modules are trusted/signed.
2. Disable Smart App Control for the folder (if your organization permits it).
3. Reinstall the affected wheels from a trusted source.

The application code itself does not require any special runtime flag.

### Frontend shows network errors

- Confirm the backend is running on port 8000.
- Check `REACT_APP_API_URL` in `frontend\.env`.
- Confirm `CORS_ORIGINS` in `backend\.env` contains `http://localhost:3000`.

### Port already in use

```powershell
netstat -ano | findstr :8000
taskkill /PID <PID> /F
```

### React Router test error: `Cannot find module 'react-router/dom'`

This project includes a Jest `moduleNameMapper` for Create React App's older resolver, so this should not occur. If you reset `package.json`, restore the `jest.moduleNameMapper` entry.

---

## Security notes

- Passwords are hashed with bcrypt; plaintext passwords are never stored.
- JWTs sign user IDs with `SECRET_KEY`. Use a long random value in production.
- API keys live only in `backend\.env`; no key is ever shipped to the browser.
- The Axios interceptor removes invalid tokens and redirects to `/login` on HTTP 401.
- User isolation is enforced server-side on every document and conversation query.

For a public deployment, also add HTTPS, rate limiting, secure cookie handling, and a production-grade database.

---

## Future improvements

- Streaming LLM responses in the chat UI
- Document previews and per-page snippet highlighting
- Re-ranking retrieved chunks for better precision
- Password reset and email verification
- PostgreSQL/pgvector for larger deployments
- Exporting conversations to PDF/Markdown
- Automated screenshot capture for documentation

---

## License / notes

This project is provided as a learning and starter implementation. No answers are hardcoded: every grounded answer is generated from document content retrieved at query time.
