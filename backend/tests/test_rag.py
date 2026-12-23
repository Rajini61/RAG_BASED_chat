"""
tests/test_rag.py — RAG Pipeline Tests
======================================
Tests for text cleaning/extraction, chunking, embeddings, FAISS storage and
prompt construction. No model download and no LLM API key are required.
"""

import os

import pytest
from fastapi import HTTPException

from app.core.config import settings
from app.rag.document_processor import (
    clean_text,
    extract_text,
    extract_text_from_docx,
    extract_text_from_pdf,
    extract_text_from_txt,
)
from app.rag.rag_pipeline import build_context, build_rag_prompt, chunk_pages
from app.rag.vector_store import create_vector_store, search_vector_store


# ─── Text cleaning ────────────────────────────────────────────────────────────

def test_clean_text():
    assert clean_text("Hello    World   this   is   test") == "Hello World this is test"
    assert "\n\n\n" not in clean_text("One\n\n\n\nTwo")
    assert clean_text("   Hello World   ") == "Hello World"
    assert clean_text("") == ""


# ─── Text extraction ──────────────────────────────────────────────────────────

def test_extract_text_from_txt(test_directory):
    path = os.path.join(test_directory, "sample.txt")
    with open(path, "w", encoding="utf-8") as file:
        file.write("Photosynthesis converts sunlight into energy.\nPlants use chlorophyll.")

    pages = extract_text_from_txt(path)
    assert len(pages) >= 1
    assert pages[0]["page"] == 1
    assert "Photosynthesis" in pages[0]["text"]


def test_empty_txt_raises(test_directory):
    path = os.path.join(test_directory, "empty.txt")
    with open(path, "w", encoding="utf-8") as file:
        file.write("   ")
    with pytest.raises(HTTPException) as error:
        extract_text_from_txt(path)
    assert error.value.status_code == 422


def test_extract_text_from_docx(test_directory):
    from docx import Document as DocxDocument

    path = os.path.join(test_directory, "sample.docx")
    document = DocxDocument()
    document.add_paragraph("Machine learning is a subset of artificial intelligence.")
    document.add_paragraph("It learns patterns from data.")
    document.save(path)

    pages = extract_text_from_docx(path)
    assert pages and "Machine learning" in pages[0]["text"]


def test_extract_text_from_pdf(test_directory):
    """Build a tiny one-page text PDF by hand (no extra PDF library needed)."""
    path = os.path.join(test_directory, "sample.pdf")
    stream = b"BT /F1 14 Tf 72 700 Td (Revenue increased by twenty percent.) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, content in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n".encode() + content + b"\nendobj\n"
    xref_position = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n".encode()
    pdf += b"0000000000 65535 f \n"
    for offset in offsets:
        pdf += f"{offset:010d} 00000 n \n".encode()
    pdf += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_position}\n%%EOF"
    ).encode()
    with open(path, "wb") as file:
        file.write(pdf)

    pages = extract_text_from_pdf(path)
    assert pages and "Revenue" in pages[0]["text"]
    assert extract_text(path, "pdf")[0]["page"] == 1


# ─── Chunking ─────────────────────────────────────────────────────────────────

def test_chunk_pages_basic():
    chunks = chunk_pages([{"page": 1, "text": "A" * 2500}], 1, "test.txt")
    assert len(chunks) > 1
    assert all(len(chunk["text"]) <= settings.CHUNK_SIZE for chunk in chunks)
    assert chunks[0]["page"] == 1
    assert chunks[0]["document_name"] == "test.txt"
    assert chunks[1]["chunk_index"] == 1


def test_chunk_pages_metadata_and_empty():
    pages = [
        {"page": 1, "text": "First page content. " * 10},
        {"page": 2, "text": "Second page content. " * 10},
    ]
    chunks = chunk_pages(pages, 42, "report.pdf")
    assert all(chunk["document_id"] == 42 for chunk in chunks)
    assert {chunk["page"] for chunk in chunks} == {1, 2}
    assert chunk_pages([{"page": 1, "text": ""}], 1, "empty.txt") == []


def test_chunk_overlap():
    """Consecutive chunks must share text so boundary sentences are not lost."""
    text = "word " * 400  # 2000 characters
    chunks = chunk_pages([{"page": 1, "text": text}], 1, "overlap.txt")
    assert len(chunks) > 1
    first_words = set(chunks[0]["text"].split())
    second_words = set(chunks[1]["text"].split())
    assert first_words & second_words


# ─── Embeddings & vector search ───────────────────────────────────────────────

def test_embeddings_are_normalised_and_reproducible():
    from app.rag.embeddings import embed_text, embed_texts

    vector = embed_text("What is the revenue?")
    assert len(vector) == 384
    assert vector == embed_text("What is the revenue?")
    magnitude = sum(value * value for value in vector) ** 0.5
    assert abs(magnitude - 1.0) < 0.001

    vectors = embed_texts(["hello world", "goodbye world"])
    assert len(vectors) == 2


def test_vector_store_roundtrip():
    chunks = [
        {
            "text": "Total revenue for 2023 was 45 million dollars.",
            "page": 3,
            "chunk_index": 0,
            "document_id": 7,
            "document_name": "report.pdf",
        },
        {
            "text": "The office is closed on public holidays.",
            "page": 4,
            "chunk_index": 1,
            "document_id": 7,
            "document_name": "report.pdf",
        },
    ]
    path = create_vector_store(chunks, user_id=1, document_id=7)

    results = search_vector_store(path, "What was the revenue in 2023?", top_k=2)
    assert len(results) == 2
    assert results[0]["text"] == chunks[0]["text"]
    assert results[0]["page"] == 3
    assert results[0]["score"] >= results[1]["score"]
    assert 0.0 <= results[0]["score"] <= 1.0


# ─── Prompt construction ──────────────────────────────────────────────────────

def test_build_context_and_prompt():
    chunks = [{
        "text": "Machine learning is a subset of AI.",
        "document_name": "ml_intro.pdf",
        "page": 5,
        "chunk_index": 0,
        "document_id": 1,
        "score": 0.8,
    }]
    context = build_context(chunks)
    assert "ml_intro.pdf" in context and "Page 5" in context

    prompt = build_rag_prompt("What is machine learning?", context)
    assert "What is machine learning?" in prompt
    assert context in prompt
    assert "Use ONLY the information" in prompt
