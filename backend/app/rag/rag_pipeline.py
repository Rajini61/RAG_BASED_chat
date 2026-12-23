
"""
rag/rag_pipeline.py - Core RAG pipeline and LLM helpers.
"""

import json
from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import Document
from app.rag.document_processor import extract_text
from app.rag.vector_store import create_vector_store, search_vector_store
from app.services.document_service import update_document_processing_status


# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------

def chunk_pages(
    pages: List[Dict[str, Any]],
    document_id: int,
    document_name: str
) -> List[Dict[str, Any]]:
    """Split extracted page texts into overlapping chunks."""
    chunk_size = settings.CHUNK_SIZE
    chunk_overlap = settings.CHUNK_OVERLAP
    chunks = []
    global_chunk_index = 0

    for page_data in pages:
        page_num = page_data["page"]
        text = page_data["text"]
        if not text.strip():
            continue

        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page_num,
                    "chunk_index": global_chunk_index,
                    "document_id": document_id,
                    "document_name": document_name,
                })
                global_chunk_index += 1

            if end >= len(text):
                break
            start = end - chunk_overlap

    return chunks


# ---------------------------------------------------------------------------
# Document processing
# ---------------------------------------------------------------------------

def process_document(db: Session, document: Document) -> bool:
    """Extract, chunk, embed, and index a document."""
    try:
        print(f"\n{'='*50}")
        print(f"Processing document: {document.filename}")
        print(f"{'='*50}")

        print("Step 1: Extracting text...")
        pages = extract_text(document.file_path, document.file_type)
        page_count = max(p["page"] for p in pages) if pages else 0
        print(f"  Extracted text from {page_count} pages")

        print("Step 2: Chunking text...")
        chunks = chunk_pages(pages, document.id, document.filename)
        chunk_count = len(chunks)
        print(f"  Created {chunk_count} chunks")

        if chunk_count == 0:
            print("  ERROR: No chunks created - document may be empty")
            return False

        print("Step 3 & 4: Generating embeddings and building FAISS index...")
        vector_store_path = create_vector_store(
            chunks=chunks,
            user_id=document.owner_id,
            document_id=document.id
        )

        print("Step 5: Updating database record...")
        update_document_processing_status(
            db=db,
            document_id=document.id,
            is_processed=True,
            page_count=page_count,
            chunk_count=chunk_count,
            vector_store_path=vector_store_path
        )

        print(f"Document processing complete! Chunks: {chunk_count}")
        return True

    except Exception as e:
        print(f"ERROR processing document {document.filename}: {str(e)}")
        update_document_processing_status(db=db, document_id=document.id, is_processed=False)
        return False


# ---------------------------------------------------------------------------
# Retrieval helpers
# ---------------------------------------------------------------------------

def _format_history(chat_history: List[Dict[str, str]], limit: int = 6) -> str:
    """Format recent conversation messages for prompts."""
    recent = chat_history[-limit:]
    lines = []
    for msg in recent:
        q = (msg.get("question") or "").strip()
        a = (msg.get("answer") or "").strip()
        if q:
            lines.append(f"User: {q}")
        if a:
            # Keep history compact to avoid blowing up the prompt.
            if len(a) > 500:
                a = a[:500].rsplit(" ", 1)[0] + "..."
            lines.append(f"Assistant: {a}")
    return "\n".join(lines).strip()


def rewrite_followup_question(question: str, chat_history: List[Dict[str, str]]) -> str:
    """
    Rewrite a follow-up question into a standalone question using recent history.

    When no LLM key is configured, we use a lightweight heuristic: if there is
    history and the question looks like a follow-up (short / pronoun-heavy), we
    append the previous user question as context for retrieval.
    """
    question = (question or "").strip()
    if not chat_history:
        return question

    if settings.GROQ_API_KEY:
        history_text = _format_history(chat_history, limit=6)
        prompt = f"""Rewrite the user's latest question into a standalone question using the conversation history.
Keep the meaning the same. If the question is already standalone, return it unchanged.
Return ONLY the rewritten question.

Conversation history:
{history_text}

Latest question: {question}

Standalone question:"""
        rewritten, _ = call_llm(
            prompt,
            system_prompt="You rewrite follow-up questions into standalone questions.",
            max_tokens=120,
            temperature=0.0,
        )
        # If the LLM call returned an error message, fall back to original.
        if rewritten and not rewritten.startswith(("??", "?", "?")):
            return rewritten.strip().strip('"')

    # Heuristic fallback (no LLM key / LLM failure)
    lower = question.lower()
    followup_markers = ("it", "its", "they", "them", "their", "this", "that", "those", "these", "he", "she", "him", "her")
    looks_followup = len(question.split()) <= 12 or any(f" {m} " in f" {lower} " for m in followup_markers)
    if looks_followup:
        last_q = ""
        for msg in reversed(chat_history):
            if (msg.get("question") or "").strip():
                last_q = msg["question"].strip()
                break
        if last_q:
            return f"{question} (context: previous question was: {last_q})"
    return question


# ---------------------------------------------------------------------------
# RAG Q&A
# ---------------------------------------------------------------------------

def answer_question(
    question: str,
    documents: List[Document],
    db: Session,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Answer a question using uploaded documents, with optional conversation history."""
    chat_history = chat_history or []

    # Use a history-aware query for retrieval when the user asks a follow-up.
    retrieval_question = rewrite_followup_question(question, chat_history)

    all_retrieved_chunks = []
    for document in documents:
        if not document.is_processed or not document.vector_store_path:
            print(f"Skipping unprocessed document: {document.filename}")
            continue
        try:
            chunks = search_vector_store(
                store_path=document.vector_store_path,
                query=retrieval_question,
                top_k=settings.RETRIEVAL_TOP_K
            )
            all_retrieved_chunks.extend(chunks)
        except FileNotFoundError as e:
            print(f"Vector store not found for document {document.filename}: {e}")
            continue
        except Exception as e:
            print(f"Error searching document {document.filename}: {e}")
            continue

    all_retrieved_chunks.sort(key=lambda x: x["score"], reverse=True)
    top_chunks = all_retrieved_chunks[:settings.RETRIEVAL_TOP_K * 2]
    top_chunks = [c for c in top_chunks if c.get("score", 0) >= settings.MIN_RELEVANCE_SCORE]

    if not top_chunks:
        return {
            "answer": (
                "I could not find relevant information in the uploaded documents to answer your question. "
                "Try rephrasing the question or uploading a document that contains this information."
            ),
            "sources": [],
            "tokens_used": 0
        }

    context = build_context(top_chunks)
    prompt = build_rag_prompt(question, context, chat_history=chat_history)

    if settings.GROQ_API_KEY:
        answer, tokens_used = call_llm(prompt)
    else:
        answer = build_extractive_answer(question, top_chunks)
        tokens_used = 0

    sources = format_sources(top_chunks, documents)
    return {"answer": answer, "sources": sources, "tokens_used": tokens_used}


def build_context(chunks: List[Dict[str, Any]]) -> str:
    """Build the context string from retrieved chunks."""
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        parts.append(
            f"[Source {i}: {chunk['document_name']}, Page {chunk['page']}]\n{chunk['text']}\n"
        )
    return "\n---\n".join(parts)


def build_rag_prompt(question: str, context: str, chat_history: Optional[List[Dict[str, str]]] = None) -> str:
    """Build the final prompt sent to the LLM."""
    history_text = _format_history(chat_history or [], limit=6)
    history_block = ""
    if history_text:
        history_block = f"""
--- CONVERSATION HISTORY (for understanding follow-up questions) ---
{history_text}
--- END OF CONVERSATION HISTORY ---
"""

    prompt = f"""You are an intelligent document assistant. Answer the user's question using ONLY the provided document context.
If the conversation history is present, use it to understand follow-up questions (for example pronouns like "it" or "its").
{history_block}
IMPORTANT RULES:
1. Use ONLY the information from the provided context to answer.
2. If the context does not contain enough information, say clearly: "I could not find sufficient information in the uploaded documents to answer this question."
3. Do not make up information or use knowledge outside the provided context.
4. When relevant, mention which document and page number the information comes from.
5. Be concise, clear, and helpful.

--- DOCUMENT CONTEXT ---
{context}
--- END OF CONTEXT ---

User Question: {question}

Answer:"""
    return prompt


def build_extractive_answer(question: str, chunks: List[Dict[str, Any]]) -> str:
    """Grounded fallback answer when no LLM key is configured."""
    top = chunks[:2]
    parts = []
    for chunk in top:
        text = " ".join(str(chunk.get("text", "")).split()).strip()
        if not text:
            continue
        if len(text) > 1200:
            text = text[:1200].rsplit(" ", 1)[0] + "..."
        parts.append(text)
    return "\n\n".join(parts).strip()


# ---------------------------------------------------------------------------
# General AI chat (no document retrieval)
# ---------------------------------------------------------------------------

def answer_general_question(
    question: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Answer a general question using the LLM only (no RAG)."""
    chat_history = chat_history or []
    history_text = _format_history(chat_history, limit=8)

    if not settings.GROQ_API_KEY:
        return {
            "answer": "GROQ_API_KEY is not configured. Add your Groq API key in backend/.env and restart the backend to use General AI Chat.",
            "sources": [],
            "tokens_used": 0,
        }

    prompt = f"""You are a helpful AI assistant. Answer the user's question clearly and accurately.
Use the conversation history to understand follow-up questions.

Conversation history:
{history_text if history_text else '(no previous messages)'}

User question: {question}

Answer:"""
    answer, tokens_used = call_llm(
        prompt,
        system_prompt="You are a helpful, clear, and accurate AI assistant.",
        max_tokens=1024,
        temperature=0.4,
    )
    return {"answer": answer, "sources": [], "tokens_used": tokens_used}


# ---------------------------------------------------------------------------
# Document summarization
# ---------------------------------------------------------------------------

def summarize_document(document: Document) -> Dict[str, Any]:
    """Generate a summary from an uploaded document's actual content."""
    pages = extract_text(document.file_path, document.file_type)
    chunks = chunk_pages(pages, document.id, document.original_filename or document.filename)
    if not chunks:
        return {"summary": "This document has no readable text to summarize.", "chunks_used": 0}

    # Limit work for very large documents.
    selected = chunks[:12]
    combined = "\n\n".join(c["text"] for c in selected)
    if len(combined) > 12000:
        combined = combined[:12000]

    if not settings.GROQ_API_KEY:
        # Extractive fallback: first meaningful lines.
        plain = " ".join(combined.split())
        summary = plain[:1200].rsplit(" ", 1)[0] + ("..." if len(plain) > 1200 else "")
        return {
            "summary": summary,
            "chunks_used": len(selected),
            "note": "GROQ_API_KEY is not configured, so this is an extractive summary. Add a Groq key for a synthesized summary.",
        }

    prompt = f"""Summarize the following document content clearly and accurately.
Include the main topic, key points, and important details.
Do not invent information that is not present.

Document: {document.original_filename or document.filename}

Content:
{combined}

Summary:"""
    summary, tokens_used = call_llm(
        prompt,
        system_prompt="You summarize documents accurately and clearly.",
        max_tokens=700,
        temperature=0.2,
    )
    return {"summary": summary, "chunks_used": len(selected), "tokens_used": tokens_used}


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def call_llm(
    prompt: str,
    system_prompt: str = "You are a helpful document assistant that answers questions based on provided document context.",
    max_tokens: int = 1024,
    temperature: float = 0.1,
) -> tuple[str, int]:
    """Call the Groq LLM API. Returns (answer_text, tokens_used)."""
    if not settings.GROQ_API_KEY:
        return (
            "GROQ_API_KEY is not configured. Add your Groq API key in backend/.env and restart the backend.",
            0,
        )

    try:
        from groq import Groq

        client = Groq(api_key=settings.GROQ_API_KEY)
        response = client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        answer = response.choices[0].message.content
        tokens_used = response.usage.total_tokens if response.usage else 0
        return answer, tokens_used
    except Exception as e:
        error_msg = str(e)
        if "api_key" in error_msg.lower() or "authentication" in error_msg.lower():
            return ("Invalid Groq API key. Please check GROQ_API_KEY in backend/.env.", 0)
        if "rate_limit" in error_msg.lower():
            return ("Groq API rate limit reached. Please wait a moment and try again.", 0)
        return (f"An error occurred while generating the answer: {error_msg}", 0)


# ---------------------------------------------------------------------------
# Source formatting
# ---------------------------------------------------------------------------

def format_sources(chunks: List[Dict[str, Any]], documents: List[Document]) -> List[Dict[str, Any]]:
    """Format retrieved chunks as deduplicated source references."""
    seen = set()
    sources = []
    doc_lookup = {doc.id: doc for doc in documents}

    for chunk in chunks[:8]:
        doc_id = chunk.get("document_id")
        page = chunk.get("page", 1)
        key = (doc_id, page)
        if key in seen:
            continue
        seen.add(key)

        snippet = chunk["text"][:300] + "..." if len(chunk["text"]) > 300 else chunk["text"]
        sources.append({
            "document_name": chunk.get("document_name", "Unknown"),
            "document_id": doc_id,
            "page_number": page,
            "snippet": snippet,
            "relevance_score": round(max(0.0, min(1.0, chunk.get("score", 0))), 4),
        })
        if len(sources) >= 5:
            break
    return sources
