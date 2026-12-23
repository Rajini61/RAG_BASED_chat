"""
rag/document_processor.py — Text Extraction from Documents
===========================================================
This module extracts text content from uploaded files.

What is text extraction?
- PDFs, DOCX files, and TXT files store content differently.
- We need to read each format and get the raw text out of it.
- We also track the PAGE NUMBER of each extracted piece — this is what
  allows us to tell users "This answer came from page 5 of your document."

Libraries used:
- pypdf: Reads PDF files and extracts text page by page.
- python-docx: Reads DOCX files and extracts paragraphs.
- Python built-in open(): Reads plain text files.
"""

import os
from pathlib import Path
from typing import List, Dict, Any

from fastapi import HTTPException, status


def extract_text_from_pdf(file_path: str) -> List[Dict[str, Any]]:
    """
    Extracts text from a PDF file, page by page.
    
    Returns a list of dictionaries, one per page:
    [
        {"page": 1, "text": "Content of page 1..."},
        {"page": 2, "text": "Content of page 2..."},
        ...
    ]
    
    Why page-by-page?
    - Tracking page numbers lets us tell the user "This answer is from page 5."
    - This is crucial for transparency and verifiability.
    
    Args:
        file_path: Absolute path to the PDF file on disk.
    
    Returns:
        List of dicts with 'page' (int, 1-indexed) and 'text' (str).
    
    Raises:
        HTTPException 422 if the PDF cannot be read or is empty.
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="PDF reading library (pypdf) is not installed."
        )

    try:
        reader = PdfReader(file_path)
        pages = []

        for page_num, page in enumerate(reader.pages, start=1):
            # Extract text from each page
            text = page.extract_text()

            if text:
                # Clean the extracted text:
                # - Strip leading/trailing whitespace
                # - Collapse multiple blank lines into one
                cleaned_text = clean_text(text)
                if cleaned_text:  # Only add non-empty pages
                    pages.append({
                        "page": page_num,
                        "text": cleaned_text
                    })

        if not pages:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    "Could not extract any text from this PDF. "
                    "The PDF might be scanned (image-based) rather than text-based. "
                    "Please upload a text-based PDF."
                )
            )

        return pages

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to read PDF file: {str(e)}"
        )


def extract_text_from_docx(file_path: str) -> List[Dict[str, Any]]:
    """
    Extracts text from a DOCX (Microsoft Word) file.
    
    DOCX files don't have traditional 'pages' — they have paragraphs.
    We group every 10 paragraphs together as a "virtual page" so that
    we can still provide approximate source locations to the user.
    
    Returns a list of dicts with 'page' and 'text' keys (same format as PDF).
    
    Args:
        file_path: Absolute path to the DOCX file on disk.
    
    Returns:
        List of dicts with 'page' and 'text'.
    
    Raises:
        HTTPException 422 if the DOCX cannot be read or is empty.
    """
    try:
        from docx import Document as DocxDocument
    except ImportError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="DOCX reading library (python-docx) is not installed."
        )

    try:
        doc = DocxDocument(file_path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]

        if not paragraphs:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="The Word document appears to be empty. No text was found."
            )

        # Group paragraphs into "virtual pages" of 10 paragraphs each
        PARAGRAPHS_PER_PAGE = 10
        pages = []
        for i in range(0, len(paragraphs), PARAGRAPHS_PER_PAGE):
            page_num = (i // PARAGRAPHS_PER_PAGE) + 1
            page_text = "\n".join(paragraphs[i:i + PARAGRAPHS_PER_PAGE])
            cleaned = clean_text(page_text)
            if cleaned:
                pages.append({
                    "page": page_num,
                    "text": cleaned
                })

        if not pages:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="The Word document appears to contain only whitespace."
            )

        return pages

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to read DOCX file: {str(e)}"
        )


def extract_text_from_txt(file_path: str) -> List[Dict[str, Any]]:
    """
    Reads a plain text file.
    
    Text files are simple — we read the whole file, then split it into
    "virtual pages" of approximately 3000 characters each.
    
    Args:
        file_path: Absolute path to the TXT file on disk.
    
    Returns:
        List of dicts with 'page' and 'text'.
    
    Raises:
        HTTPException 422 if the file is empty or cannot be read.
    """
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            full_text = f.read()

        full_text = full_text.strip()
        if not full_text:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="The text file is empty. Please upload a file with content."
            )

        # Split into virtual pages of 3000 characters
        CHARS_PER_PAGE = 3000
        pages = []
        for i in range(0, len(full_text), CHARS_PER_PAGE):
            page_num = (i // CHARS_PER_PAGE) + 1
            page_text = full_text[i:i + CHARS_PER_PAGE]
            cleaned = clean_text(page_text)
            if cleaned:
                pages.append({
                    "page": page_num,
                    "text": cleaned
                })

        return pages

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to read text file: {str(e)}"
        )


def extract_text(file_path: str, file_type: str) -> List[Dict[str, Any]]:
    """
    Master function — routes to the correct extraction function based on file type.
    
    This is the main entry point called by the RAG pipeline.
    
    Args:
        file_path: Path to the file on disk.
        file_type: File extension ('pdf', 'docx', or 'txt').
    
    Returns:
        List of dicts with 'page' and 'text' keys.
    
    Raises:
        HTTPException 400 for unsupported file types.
        HTTPException 422 if text extraction fails.
    """
    if not os.path.exists(file_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"File not found at path: {file_path}"
        )

    file_type = file_type.lower().lstrip(".")

    if file_type == "pdf":
        return extract_text_from_pdf(file_path)
    elif file_type == "docx":
        return extract_text_from_docx(file_path)
    elif file_type == "txt":
        return extract_text_from_txt(file_path)
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: '{file_type}'. Supported: pdf, docx, txt."
        )


def clean_text(text: str) -> str:
    """
    Cleans raw extracted text.
    
    What we clean:
    - Multiple consecutive newlines → single newline
    - Multiple consecutive spaces → single space
    - Leading/trailing whitespace
    
    Why clean text?
    - Raw extracted text from PDFs often has extra whitespace, broken lines, etc.
    - Cleaner text produces better chunks and better embeddings.
    
    Args:
        text: Raw extracted text string.
    
    Returns:
        Cleaned text string.
    """
    import re

    if not text:
        return ""

    # Replace multiple whitespace characters with a single space
    text = re.sub(r"[ \t]+", " ", text)

    # Replace 3+ consecutive newlines with 2 newlines (preserves paragraph structure)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip leading and trailing whitespace
    text = text.strip()

    return text
