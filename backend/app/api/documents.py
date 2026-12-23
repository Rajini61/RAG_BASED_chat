"""
api/documents.py — Document Management Route Handlers
======================================================
Endpoints for uploading, listing, retrieving, and deleting documents.

Routes:
  POST   /documents/upload        — Upload a new document
  GET    /documents/              — List all user's documents
  GET    /documents/{id}          — Get single document details
  DELETE /documents/{id}          — Delete a document
"""

import threading
from typing import List

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, status, BackgroundTasks
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import User, Document
from app.schemas.documents import (
    DocumentResponse,
    DocumentListResponse,
    DocumentUploadResponse,
    DocumentDeleteResponse
)
from app.services.auth_service import get_current_user
from app.services.document_service import (
    validate_file,
    save_uploaded_file,
    create_document_record,
    get_document_by_id,
    get_user_documents,
    delete_document
)
from app.rag.rag_pipeline import process_document, summarize_document

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post("/upload", response_model=DocumentUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Upload a new document and trigger RAG processing in the background.
    
    What happens:
    1. File is validated (type + size check).
    2. File is saved to the 'uploads/' directory.
    3. A Document database record is created with is_processed=False.
    4. RAG processing starts IN THE BACKGROUND (doesn't block the response).
    5. The API immediately returns the document record.
    6. The frontend can poll GET /documents/{id} to check when processing completes.
    
    Why background processing?
    - RAG processing (embedding generation) can take 10-60 seconds for large documents.
    - Making the user wait this long for a response is bad UX.
    - Background tasks run after the response is sent, not before.
    
    Request:
        Multipart form data with 'file' field containing the document.
    
    Response (201 Created):
        {
            "message": "Document uploaded successfully!...",
            "document": {
                "id": 1,
                "filename": "report.pdf",
                "is_processed": false,
                ...
            }
        }
    
    Errors:
        400 Bad Request — invalid file type or file too large
        401 Unauthorized — not logged in
    """
    # Step 1: Validate file type
    file_extension = validate_file(file)

    # Step 2: Save file to disk
    original_filename, file_path, file_size = await save_uploaded_file(file, current_user.id)

    # Step 3: Create database record
    document = create_document_record(
        db=db,
        filename=original_filename,
        original_filename=original_filename,
        file_path=file_path,
        file_type=file_extension,
        file_size=file_size,
        owner_id=current_user.id
    )

    # Step 4: Schedule RAG processing as a background task
    # BackgroundTasks runs process_document AFTER this response is sent
    background_tasks.add_task(process_document_background, document.id)

    return DocumentUploadResponse(
        message=(
            f"'{original_filename}' uploaded successfully! "
            "Processing has started in the background. "
            "The document will be ready for chatting in a moment."
        ),
        document=DocumentResponse.model_validate(document)
    )


def process_document_background(document_id: int):
    """
    Runs RAG processing in the background after document upload.
    
    Why is this a separate function?
    - BackgroundTasks needs a function that creates its OWN database session.
    - We can't reuse the request's db session because it may be closed by then.
    
    This function:
    1. Creates a fresh database session
    2. Loads the document
    3. Runs the full RAG pipeline (extract → chunk → embed → index)
    4. Updates the document's is_processed status
    """
    from app.db.database import SessionLocal

    db = SessionLocal()
    try:
        document = db.query(Document).filter(Document.id == document_id).first()
        if document:
            process_document(db, document)
    except Exception as e:
        print(f"Background processing error for document {document_id}: {e}")
    finally:
        db.close()


@router.get("/", response_model=DocumentListResponse)
def list_documents(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Returns all documents belonging to the current user.
    
    Response:
        {
            "documents": [ {...}, {...} ],
            "total": 3
        }
    
    Security:
        Only the authenticated user's own documents are returned.
        A user can NEVER see another user's documents.
    """
    documents = get_user_documents(db, current_user.id)
    return DocumentListResponse(
        documents=[DocumentResponse.model_validate(doc) for doc in documents],
        total=len(documents)
    )


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Returns details of a single document.
    
    Use this to poll processing status after upload:
        - If is_processed=false → processing is still running
        - If is_processed=true → document is ready for chatting
    
    Path parameter:
        document_id: The ID of the document to retrieve.
    
    Errors:
        404 Not Found — document doesn't exist or belongs to another user
    """
    document = get_document_by_id(db, document_id, current_user.id)
    return DocumentResponse.model_validate(document)


@router.delete("/{document_id}", response_model=DocumentDeleteResponse)
def remove_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Deletes a document permanently.
    
    This deletes:
    1. The uploaded file from disk
    2. The FAISS vector store from disk
    3. The database record
    
    Path parameter:
        document_id: The ID of the document to delete.
    
    Response:
        {
            "message": "Document deleted successfully.",
            "document_id": 5
        }
    
    Errors:
        404 Not Found — document doesn't exist or belongs to another user
    """
    delete_document(db, document_id, current_user.id)
    return DocumentDeleteResponse(
        message="Document deleted successfully.",
        document_id=document_id
    )


@router.post("/{document_id}/summary")
def summarize_document_endpoint(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Generate a summary for an uploaded document."""
    document = get_document_by_id(db, document_id, current_user.id)
    if not document.is_processed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This document is still being processed. Please wait until it is ready."
        )
    result = summarize_document(document)
    return {
        "document_id": document.id,
        "document_name": document.original_filename or document.filename,
        "summary": result.get("summary", ""),
        "chunks_used": result.get("chunks_used", 0),
        "tokens_used": result.get("tokens_used", 0),
        "note": result.get("note"),
    }
