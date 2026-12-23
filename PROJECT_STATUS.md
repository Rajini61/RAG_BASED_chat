# Project Completion Checklist

_Last updated after backend/frontend implementation and verification._

## Summary

The RAG-Based AI Document Chatbot is functionally complete. Backend tests, frontend tests, the production frontend build, and a live HTTP smoke test all pass. The only unverifiable item is a real Groq answer because `backend/.env` has no `GROQ_API_KEY`; the app reports this clearly and never fabricates an answer.

## Backend

### Implemented / fixed
- [x] FastAPI app with auth, documents, chat, and dashboard routers
- [x] SQLite models and per-user isolation on every document/conversation query
- [x] JWT auth with direct bcrypt hashing (`passlib` removed from the code path)
- [x] Email/password validation without the missing `email-validator` package
- [x] PDF / DOCX / TXT extraction with page metadata
- [x] Overlapping chunking
- [x] Sentence Transformers embeddings with a deterministic local hashing fallback
- [x] Direct FAISS vector store with metadata persistence and NumPy fallback
- [x] Cosine similarity scoring with correct sort direction
- [x] Low-relevance guard that prevents LLM calls for unrelated questions
- [x] Source references (document, page, snippet, relevance score)
- [x] Chat history and dashboard statistics from real DB queries
- [x] Improved Groq error handling for missing keys, auth errors, and rate limits
- [x] `backend/.env.example` with all current settings
- [x] Tests for auth, extraction, chunking, embeddings, vector store, RAG, isolation, and full API flow

### Verification
- [x] `pytest tests/ -v` — **25 passed**
- [x] Live server health check: `GET /health` → healthy
- [x] Live upload → extract → chunk → embed → index → retrieve flow works
- [x] Unrelated question returns “could not find…” with zero sources and no LLM call
- [x] Dashboard counts (documents, conversations, questions) come from the DB
- [x] User isolation verified in tests

## Frontend

### Implemented
- [x] Entry point loads the real `App.jsx`
- [x] `axios` and `react-router-dom` added and installed from local npm cache
- [x] `Layout` with responsive sidebar/top bar and sign-out
- [x] Login and registration pages wired to real API calls
- [x] Dashboard with live statistics, recent documents/conversations, and quick actions
- [x] Documents page with upload, progress, status polling, filtering, search, and delete
- [x] Chat page with document scoping, source cards, conversation continuation, and new chat
- [x] Chat history page with searchable saved conversations
- [x] Profile page backed by `/auth/me`
- [x] Shared API error helper and formatting utilities
- [x] White/light-blue responsive page CSS
- [x] Replacement App test for unauthenticated redirect
- [x] Jest `moduleNameMapper` + TextEncoder polyfill for React Router 7 under CRA/Jest

### Verification
- [x] `npm run build` — **compiled successfully**
- [x] `npm test -- --watchAll=false` — **1 test passed**

## Environment notes

- The project virtual environment has unsigned compiled modules that Windows Smart App Control blocks (for example `_pydantic_core` and `_collections_cy`). Tests and the local smoke test were therefore run with the signed Anaconda Python runtime while reusing installed packages from the project venv. Normal users on machines without that policy can use the standard `backend\venv\Scripts\python.exe` workflow in the README.
- A stale LangChain pytest plugin also fails on a blocked `xxhash` binary; test runs use `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.
- FAISS compiled binaries are unavailable here, so the NumPy fallback is used. This is covered by tests and the live smoke test.
- `GROQ_API_KEY` is empty, so real LLM generation was not exercised. Mocked LLM tests verify prompt construction and grounded answers.

## Documentation

- [x] Root `README.md` with setup, architecture, RAG workflow, API reference, testing, configuration, troubleshooting, and Windows commands
- [x] `backend/.env.example` and root `.env.example`
- [x] `backend/requirements.txt` and `frontend/package.json` updated
- [x] Final Windows startup commands included in README and final chat response

## Remaining / optional future work

- [ ] Add a real `GROQ_API_KEY` and exercise live generation
- [ ] Add screenshots/GIFs to the README
- [ ] Add streaming responses, re-ranking, password reset, and pgvector deployment option
