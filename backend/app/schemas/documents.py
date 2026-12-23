"""
schemas/documents.py — Pydantic Schemas for Documents
=======================================================
Defines the shapes of data for document upload, retrieval, and deletion.
"""

from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime


class DocumentResponse(BaseModel):
    """
    Document metadata returned to the client.
    This is returned when listing or retrieving documents.
    """
    id: int
    filename: str
    original_filename: str
    file_type: str
    file_size: int
    page_count: Optional[int] = None
    chunk_count: Optional[int] = None
    is_processed: bool
    owner_id: int
    created_at: datetime

    model_config = {"from_attributes": True}


class DocumentListResponse(BaseModel):
    """List of documents with count."""
    documents: List[DocumentResponse]
    total: int


class DocumentUploadResponse(BaseModel):
    """Returned immediately after a file is uploaded (before processing)."""
    message: str
    document: DocumentResponse


class DocumentDeleteResponse(BaseModel):
    """Returned when a document is deleted."""
    message: str
    document_id: int
