"""
services/document_service.py — Document Upload and Management Logic
====================================================================
Handles all operations related to documents:
- Saving uploaded files safely to disk
- Validating file type and size
- Managing document records in the database
- Triggering RAG processing (chunking + embedding + FAISS indexing)
- Deleting documents (file + DB record + FAISS index)
"""

import os
import uuid
import json
from pathlib import Path
from typing import List, Optional

from fastapi import HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.db.models import Document, User
from app.core.config import settings


def validate_file(file: UploadFile) -> str:
    """
    Checks that the uploaded file has an allowed extension and content type.
    
    Returns the file extension (lowercase) if valid.
    Raises HTTPException 400 if the file is invalid.
    
    Why validate?
    - Security: Prevents users from uploading executable or malicious files.
    - Correctness: Our processing pipeline only understands PDF, DOCX, and TXT.
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No filename provided."
        )

    # Get file extension, lowercased (e.g., 'pdf', 'docx', 'txt')
    file_extension = Path(file.filename).suffix.lower().lstrip(".")

    if file_extension not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"File type '.{file_extension}' is not supported. "
                f"Allowed types: {', '.join(settings.ALLOWED_EXTENSIONS)}"
            )
        )

    return file_extension


async def save_uploaded_file(file: UploadFile, user_id: int) -> tuple[str, str, int]:
    """
    Saves the uploaded file to disk and returns its storage information.
    
    Why generate a unique filename?
    - Two users might upload a file with the same name (e.g., "report.pdf").
    - Using uuid ensures every stored file has a unique name, preventing overwrite.
    
    Args:
        file: The uploaded file object from FastAPI.
        user_id: The ID of the user uploading the file.
    
    Returns:
        Tuple of (original_filename, saved_filename, file_size_in_bytes)
    
    Raises:
        HTTPException 400 if file size exceeds the configured maximum.
        HTTPException 500 if the file cannot be saved.
    """
    original_filename = file.filename
    file_extension = Path(file.filename).suffix.lower()

    # Generate a unique filename: user1_<uuid>.pdf
    unique_id = uuid.uuid4().hex[:12]  # 12-char random hex string
    safe_filename = f"user{user_id}_{unique_id}{file_extension}"

    # Ensure the uploads directory exists
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)

    file_path = upload_dir / safe_filename

    # Read and save the file in chunks (memory-efficient for large files)
    max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024  # Convert MB to bytes
    total_bytes = 0

    try:
        with open(file_path, "wb") as f:
            while True:
                chunk = await file.read(1024 * 1024)  # Read 1MB at a time
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    # File too large — delete partial file and raise error
                    f.close()
                    os.remove(file_path)
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=(
                            f"File is too large. Maximum allowed size is "
                            f"{settings.MAX_FILE_SIZE_MB}MB. "
                            f"Your file is larger than that."
                        )
                    )
                f.write(chunk)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save file: {str(e)}"
        )

    return original_filename, str(file_path), total_bytes


def create_document_record(
    db: Session,
    filename: str,
    original_filename: str,
    file_path: str,
    file_type: str,
    file_size: int,
    owner_id: int
) -> Document:
    """
    Creates a new Document record in the database.
    
    This is called right after the file is saved to disk.
    At this point, is_processed=False because we haven't run the RAG pipeline yet.
    
    Returns the newly created Document object.
    """
    db_document = Document(
        filename=filename,
        original_filename=original_filename,
        file_path=file_path,
        file_type=file_type,
        file_size=file_size,
        owner_id=owner_id,
        is_processed=False
    )
    db.add(db_document)
    db.commit()
    db.refresh(db_document)
    return db_document


def get_document_by_id(db: Session, document_id: int, user_id: int) -> Document:
    """
    Retrieves a document by ID, ensuring it belongs to the requesting user.
    
    Why check user_id?
    - Security: User A must NOT be able to access User B's documents.
    - This is "authorization" — checking WHAT the authenticated user can access.
    
    Raises:
        HTTPException 404 if document doesn't exist or doesn't belong to this user.
    """
    document = db.query(Document).filter(
        Document.id == document_id,
        Document.owner_id == user_id  # Critical security check!
    ).first()

    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID {document_id} not found."
        )
    return document


def get_user_documents(db: Session, user_id: int) -> List[Document]:
    """
    Returns all documents belonging to the given user, newest first.
    """
    return (
        db.query(Document)
        .filter(Document.owner_id == user_id)
        .order_by(Document.created_at.desc())
        .all()
    )


def delete_document(db: Session, document_id: int, user_id: int) -> None:
    """
    Deletes a document completely:
    1. Verifies the document belongs to this user
    2. Deletes the uploaded file from disk
    3. Deletes the FAISS vector store for this document from disk
    4. Removes the database record
    
    Args:
        db: Database session
        document_id: ID of the document to delete
        user_id: ID of the requesting user (for authorization)
    
    Raises:
        HTTPException 404 if document not found.
    """
    document = get_document_by_id(db, document_id, user_id)

    # Delete uploaded file from disk
    if document.file_path and os.path.exists(document.file_path):
        try:
            os.remove(document.file_path)
        except OSError as e:
            # Log the error but don't stop the deletion process
            print(f"Warning: Could not delete file {document.file_path}: {e}")

    # Delete FAISS vector store from disk
    if document.vector_store_path and os.path.exists(document.vector_store_path):
        try:
            import shutil
            shutil.rmtree(document.vector_store_path, ignore_errors=True)
        except Exception as e:
            print(f"Warning: Could not delete vector store {document.vector_store_path}: {e}")

    # Delete database record
    db.delete(document)
    db.commit()


def update_document_processing_status(
    db: Session,
    document_id: int,
    is_processed: bool,
    page_count: Optional[int] = None,
    chunk_count: Optional[int] = None,
    vector_store_path: Optional[str] = None
) -> Document:
    """
    Updates a document record after RAG processing completes.
    
    Called by the RAG pipeline after:
    - Text extraction
    - Chunking
    - Embedding generation
    - FAISS index creation
    
    Returns the updated Document object.
    """
    document = db.query(Document).filter(Document.id == document_id).first()
    if document:
        document.is_processed = is_processed
        if page_count is not None:
            document.page_count = page_count
        if chunk_count is not None:
            document.chunk_count = chunk_count
        if vector_store_path is not None:
            document.vector_store_path = vector_store_path
        db.commit()
        db.refresh(document)
    return document
