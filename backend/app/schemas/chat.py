"""
schemas/chat.py - Pydantic Schemas for Chat
"""

from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


class SourceDocument(BaseModel):
    """A single source reference returned with a document-based answer."""
    document_name: str
    document_id: int
    page_number: Optional[int] = None
    snippet: str
    relevance_score: Optional[float] = None


class ChatRequest(BaseModel):
    """Request body for POST /chat/ask (document-based RAG chat)."""
    question: str = Field(..., min_length=1)
    conversation_id: Optional[int] = None
    document_ids: Optional[List[int]] = None


class GeneralChatRequest(BaseModel):
    """Request body for POST /chat/general (general AI chat, no document retrieval)."""
    question: str = Field(..., min_length=1)
    conversation_id: Optional[int] = None


class ChatResponse(BaseModel):
    """Response for both document and general chat."""
    answer: str
    sources: List[SourceDocument] = []
    conversation_id: int
    message_id: int
    tokens_used: Optional[int] = 0
    chat_mode: str = "document"


class ChatMessageResponse(BaseModel):
    """A single chat message record."""
    id: int
    question: str
    answer: str
    sources: List[SourceDocument] = []
    created_at: datetime

    model_config = {"from_attributes": True}


class ConversationResponse(BaseModel):
    """A conversation with its messages."""
    id: int
    title: Optional[str]
    chat_mode: str = "document"
    created_at: datetime
    updated_at: datetime
    messages: List[ChatMessageResponse] = []

    model_config = {"from_attributes": True}


class ConversationListResponse(BaseModel):
    """List of conversations."""
    conversations: List[ConversationResponse]
    total: int


class RenameConversationRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)


class MessageResponse(BaseModel):
    message: str
    success: bool = True
