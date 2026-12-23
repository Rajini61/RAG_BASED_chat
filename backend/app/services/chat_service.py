
"""
services/chat_service.py - Chat business logic.
"""

import json
from datetime import datetime
from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
from fastapi import HTTPException, status

from app.db.models import Conversation, ChatMessage, Document, User
from app.rag.rag_pipeline import answer_question, answer_general_question
from app.services.document_service import get_user_documents


def get_or_create_conversation(
    db: Session,
    user_id: int,
    conversation_id: Optional[int],
    first_question: str,
    chat_mode: str = "document",
) -> Conversation:
    """Return an existing user-owned conversation or create a new one."""
    if conversation_id:
        conversation = db.query(Conversation).filter(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id
        ).first()
        if not conversation:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation {conversation_id} not found."
            )
        # Don't allow mixing modes in one conversation.
        if conversation.chat_mode != chat_mode:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"This conversation is a '{conversation.chat_mode}' chat. Start a new {chat_mode} chat instead."
            )
        return conversation

    title = first_question[:60] + "..." if len(first_question) > 60 else first_question
    conversation = Conversation(title=title, user_id=user_id, chat_mode=chat_mode)
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return conversation


def _get_recent_messages(db: Session, conversation_id: int, limit: int = 6) -> List[Dict[str, str]]:
    """Return recent messages for conversational context (oldest->newest)."""
    messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.conversation_id == conversation_id)
        .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
        .limit(limit)
        .all()
    )
    messages.reverse()
    return [{"question": m.question, "answer": m.answer} for m in messages]


def save_chat_message(
    db: Session,
    conversation_id: int,
    question: str,
    answer: str,
    sources: List[Dict[str, Any]],
    document_ids: List[int],
    tokens_used: int
) -> ChatMessage:
    message = ChatMessage(
        conversation_id=conversation_id,
        question=question,
        answer=answer,
        source_documents=json.dumps(sources),
        document_ids_used=json.dumps(document_ids),
        tokens_used=tokens_used
    )
    db.add(message)
    db.commit()
    db.refresh(message)
    return message


def process_chat_request(
    db: Session,
    user: User,
    question: str,
    conversation_id: Optional[int],
    document_ids: Optional[List[int]]
) -> Dict[str, Any]:
    """Document-based RAG chat with conversation history."""
    if document_ids:
        documents = db.query(Document).filter(
            Document.id.in_(document_ids),
            Document.owner_id == user.id,
            Document.is_processed == True
        ).all()
        if not documents:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="None of the selected documents are ready. Please wait for processing to finish."
            )
    else:
        documents = db.query(Document).filter(
            Document.owner_id == user.id,
            Document.is_processed == True
        ).all()
        if not documents:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="You have no processed documents to search. Upload a document first, or use General AI Chat."
            )

    conversation = get_or_create_conversation(
        db=db,
        user_id=user.id,
        conversation_id=conversation_id,
        first_question=question,
        chat_mode="document",
    )

    history = _get_recent_messages(db, conversation.id, limit=6)
    rag_result = answer_question(question=question, documents=documents, db=db, chat_history=history)

    answer = rag_result["answer"]
    sources = rag_result["sources"]
    tokens_used = rag_result.get("tokens_used", 0)
    doc_ids_used = [doc.id for doc in documents]

    message = save_chat_message(
        db=db,
        conversation_id=conversation.id,
        question=question,
        answer=answer,
        sources=sources,
        document_ids=doc_ids_used,
        tokens_used=tokens_used,
    )

    conversation.updated_at = datetime.utcnow()
    db.commit()

    return {
        "answer": answer,
        "sources": sources,
        "conversation_id": conversation.id,
        "message_id": message.id,
        "tokens_used": tokens_used,
        "chat_mode": "document",
    }


def process_general_chat_request(
    db: Session,
    user: User,
    question: str,
    conversation_id: Optional[int],
) -> Dict[str, Any]:
    """General AI chat (no document retrieval), with conversation history."""
    conversation = get_or_create_conversation(
        db=db,
        user_id=user.id,
        conversation_id=conversation_id,
        first_question=question,
        chat_mode="general",
    )

    history = _get_recent_messages(db, conversation.id, limit=8)
    result = answer_general_question(question=question, chat_history=history)

    answer = result["answer"]
    tokens_used = result.get("tokens_used", 0)

    message = save_chat_message(
        db=db,
        conversation_id=conversation.id,
        question=question,
        answer=answer,
        sources=[],
        document_ids=[],
        tokens_used=tokens_used,
    )

    conversation.updated_at = datetime.utcnow()
    db.commit()

    return {
        "answer": answer,
        "sources": [],
        "conversation_id": conversation.id,
        "message_id": message.id,
        "tokens_used": tokens_used,
        "chat_mode": "general",
    }


def get_user_conversations(db: Session, user_id: int) -> List[Conversation]:
    return (
        db.query(Conversation)
        .filter(Conversation.user_id == user_id)
        .order_by(Conversation.updated_at.desc())
        .all()
    )


def get_conversation_with_messages(db: Session, conversation_id: int, user_id: int) -> Conversation:
    conversation = db.query(Conversation).filter(
        Conversation.id == conversation_id,
        Conversation.user_id == user_id
    ).first()
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation {conversation_id} not found."
        )
    return conversation


def rename_conversation(db: Session, conversation_id: int, user_id: int, title: str) -> Conversation:
    conversation = get_conversation_with_messages(db, conversation_id, user_id)
    conversation.title = title.strip()
    conversation.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(conversation)
    return conversation


def delete_conversation(db: Session, conversation_id: int, user_id: int) -> None:
    conversation = get_conversation_with_messages(db, conversation_id, user_id)
    db.delete(conversation)
    db.commit()


def parse_chat_message_sources(message: ChatMessage) -> List[Dict[str, Any]]:
    if not message.source_documents:
        return []
    try:
        return json.loads(message.source_documents)
    except (json.JSONDecodeError, TypeError):
        return []
