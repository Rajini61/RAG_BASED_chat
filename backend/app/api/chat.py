
"""
api/chat.py - Chat route handlers.
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import User
from app.schemas.chat import (
    ChatRequest,
    GeneralChatRequest,
    ChatResponse,
    ConversationResponse,
    ConversationListResponse,
    ChatMessageResponse,
    SourceDocument,
    RenameConversationRequest,
    MessageResponse,
)
from app.services.auth_service import get_current_user
from app.services.chat_service import (
    process_chat_request,
    process_general_chat_request,
    get_user_conversations,
    get_conversation_with_messages,
    parse_chat_message_sources,
    rename_conversation,
    delete_conversation,
)

router = APIRouter(prefix="/chat", tags=["Chat"])


def _message_to_response(msg) -> ChatMessageResponse:
    sources = [SourceDocument(**src) for src in parse_chat_message_sources(msg)]
    return ChatMessageResponse(
        id=msg.id,
        question=msg.question,
        answer=msg.answer,
        sources=sources,
        created_at=msg.created_at,
    )


@router.post("/ask", response_model=ChatResponse)
def ask_question(
    request: ChatRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Document-based RAG Q&A (supports follow-up questions via conversation history)."""
    result = process_chat_request(
        db=db,
        user=current_user,
        question=request.question,
        conversation_id=request.conversation_id,
        document_ids=request.document_ids
    )
    return ChatResponse(
        answer=result["answer"],
        sources=[SourceDocument(**src) for src in result["sources"]],
        conversation_id=result["conversation_id"],
        message_id=result["message_id"],
        tokens_used=result.get("tokens_used", 0),
        chat_mode=result.get("chat_mode", "document"),
    )


@router.post("/general", response_model=ChatResponse)
def ask_general_question(
    request: GeneralChatRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """General AI chat (no document retrieval)."""
    result = process_general_chat_request(
        db=db,
        user=current_user,
        question=request.question,
        conversation_id=request.conversation_id,
    )
    return ChatResponse(
        answer=result["answer"],
        sources=[],
        conversation_id=result["conversation_id"],
        message_id=result["message_id"],
        tokens_used=result.get("tokens_used", 0),
        chat_mode="general",
    )


@router.get("/history", response_model=ConversationListResponse)
def get_chat_history(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """List all conversations for the current user."""
    conversations = get_user_conversations(db, current_user.id)
    items = [
        ConversationResponse(
            id=conv.id,
            title=conv.title,
            chat_mode=getattr(conv, "chat_mode", "document") or "document",
            created_at=conv.created_at,
            updated_at=conv.updated_at,
            messages=[],
        )
        for conv in conversations
    ]
    return ConversationListResponse(conversations=items, total=len(items))


@router.get("/history/{conversation_id}", response_model=ConversationResponse)
def get_conversation(
    conversation_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Get a conversation with all messages."""
    conversation = get_conversation_with_messages(db, conversation_id, current_user.id)
    return ConversationResponse(
        id=conversation.id,
        title=conversation.title,
        chat_mode=getattr(conversation, "chat_mode", "document") or "document",
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
        messages=[_message_to_response(msg) for msg in conversation.messages],
    )


@router.patch("/history/{conversation_id}", response_model=ConversationResponse)
def rename_chat_conversation(
    conversation_id: int,
    request: RenameConversationRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Rename a conversation."""
    conversation = rename_conversation(db, conversation_id, current_user.id, request.title)
    return ConversationResponse(
        id=conversation.id,
        title=conversation.title,
        chat_mode=getattr(conversation, "chat_mode", "document") or "document",
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
        messages=[_message_to_response(msg) for msg in conversation.messages],
    )


@router.delete("/history/{conversation_id}", response_model=MessageResponse)
def delete_chat_conversation(
    conversation_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Delete a conversation and its messages."""
    delete_conversation(db, conversation_id, current_user.id)
    return MessageResponse(message="Conversation deleted successfully.")
