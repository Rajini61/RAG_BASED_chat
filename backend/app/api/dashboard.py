"""
api/dashboard.py — Dashboard Statistics Route Handler
=======================================================
Provides summary statistics for the user's dashboard.

Routes:
  GET /dashboard/stats  — Get dashboard statistics
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import User, Document, Conversation, ChatMessage
from app.services.auth_service import get_current_user

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


@router.get("/stats")
def get_dashboard_stats(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Returns summary statistics for the current user's dashboard.
    
    Response:
        {
            "total_documents": 5,
            "processed_documents": 4,
            "total_conversations": 12,
            "total_questions": 47,
            "recent_documents": [
                {"id": 5, "filename": "report.pdf", "created_at": "...", "is_processed": true}
            ],
            "recent_conversations": [
                {"id": 12, "title": "Questions about report...", "updated_at": "..."}
            ]
        }
    """
    user_id = current_user.id

    # Count total documents
    total_documents = db.query(Document).filter(Document.owner_id == user_id).count()
    processed_documents = db.query(Document).filter(
        Document.owner_id == user_id,
        Document.is_processed == True
    ).count()

    # Count total conversations
    total_conversations = db.query(Conversation).filter(
        Conversation.user_id == user_id
    ).count()

    # Count total questions asked (each ChatMessage = one question)
    total_questions = (
        db.query(ChatMessage)
        .join(Conversation)
        .filter(Conversation.user_id == user_id)
        .count()
    )

    # Get 5 most recent documents
    recent_documents = (
        db.query(Document)
        .filter(Document.owner_id == user_id)
        .order_by(Document.created_at.desc())
        .limit(5)
        .all()
    )

    # Get 5 most recent conversations
    recent_conversations = (
        db.query(Conversation)
        .filter(Conversation.user_id == user_id)
        .order_by(Conversation.updated_at.desc())
        .limit(5)
        .all()
    )

    return {
        "total_documents": total_documents,
        "processed_documents": processed_documents,
        "total_conversations": total_conversations,
        "total_questions": total_questions,
        "recent_documents": [
            {
                "id": doc.id,
                "filename": doc.filename,
                "file_type": doc.file_type,
                "is_processed": doc.is_processed,
                "created_at": doc.created_at.isoformat() if doc.created_at else None
            }
            for doc in recent_documents
        ],
        "recent_conversations": [
            {
                "id": conv.id,
                "title": conv.title,
                "updated_at": conv.updated_at.isoformat() if conv.updated_at else None
            }
            for conv in recent_conversations
        ]
    }
