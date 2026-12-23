"""
models.py — Database Table Definitions
========================================
This file defines our database tables as Python classes.

SQLAlchemy ORM:
- Each Python class below represents ONE table in the SQLite database.
- Each class attribute (marked with Column) represents ONE column in that table.
- Relationships (like user.documents) allow you to traverse between related tables.

Tables we're creating:
1. users       — Stores registered user accounts
2. documents   — Stores uploaded document metadata
3. conversations — Groups chat messages into sessions
4. chat_messages — Individual question-answer pairs

IMPORTANT: These are just the DEFINITIONS (the blueprint).
The actual tables are created in main.py by calling Base.metadata.create_all(engine).
"""

from datetime import datetime
from sqlalchemy import (
    Column, Integer, String, Boolean, DateTime,
    ForeignKey, Text, BigInteger
)
from sqlalchemy.orm import relationship
from app.db.database import Base


class User(Base):
    """
    Represents a registered user of the application.
    
    Table name: 'users'
    One user can have MANY documents and MANY conversations.
    """
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    # index=True makes database lookups by 'id' faster

    username = Column(String(50), unique=True, index=True, nullable=False)
    # unique=True means no two users can have the same username
    # nullable=False means this field MUST have a value

    email = Column(String(100), unique=True, index=True, nullable=False)

    hashed_password = Column(String(255), nullable=False)
    # We NEVER store plain-text passwords — only the bcrypt hash

    full_name = Column(String(100), nullable=True)

    is_active = Column(Boolean, default=True)
    # Allows us to deactivate accounts without deleting them

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # ── Relationships ────────────────────────────────────────────────────────
    # 'back_populates' creates a two-way link:
    #   user.documents → list of Document objects belonging to this user
    #   document.owner → the User object who owns this document
    documents = relationship("Document", back_populates="owner", cascade="all, delete-orphan")
    conversations = relationship("Conversation", back_populates="user", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<User id={self.id} username={self.username}>"


class Document(Base):
    """
    Stores metadata about uploaded documents.
    
    Table name: 'documents'
    Note: We only store METADATA here (filename, size, path).
    The actual file is saved to disk in the 'uploads/' folder.
    The embeddings (vectors) are stored in the FAISS index on disk.
    """
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)

    filename = Column(String(255), nullable=False)
    # Original filename as uploaded by the user (e.g., "my_report.pdf")

    original_filename = Column(String(255), nullable=False)
    # Cleaned/safe filename stored on disk (e.g., "user1_my_report.pdf")

    file_path = Column(String(500), nullable=False)
    # Full path to the file on disk (e.g., "uploads/user1_my_report.pdf")

    file_type = Column(String(10), nullable=False)
    # File extension: "pdf", "docx", or "txt"

    file_size = Column(BigInteger, nullable=False)
    # File size in bytes

    page_count = Column(Integer, nullable=True)
    # Number of pages (for PDFs) or approximate chunks (for other types)

    chunk_count = Column(Integer, nullable=True)
    # How many text chunks were created from this document

    is_processed = Column(Boolean, default=False)
    # Has the document been chunked, embedded, and stored in FAISS?

    vector_store_path = Column(String(500), nullable=True)
    # Path to the FAISS index file for this document

    owner_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    # ForeignKey links this document to a specific user
    # If the user is deleted, cascade="all, delete-orphan" deletes their documents too

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # ── Relationships ────────────────────────────────────────────────────────
    owner = relationship("User", back_populates="documents")
    # Allows: document.owner → User object

    def __repr__(self):
        return f"<Document id={self.id} filename={self.filename}>"


class Conversation(Base):
    """
    Groups a series of chat messages into a named conversation session.

    Table name: 'conversations'
    One user can have many conversations.
    """
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, index=True)

    title = Column(String(255), nullable=True)
    # Optional title; auto-generate from first question if not provided.

    # "document" = RAG chat over uploaded documents, "general" = direct LLM chat.
    chat_mode = Column(String(20), nullable=False, default="document")

    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    user = relationship("User", back_populates="conversations")
    messages = relationship("ChatMessage", back_populates="conversation", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Conversation id={self.id} title={self.title}>"


class ChatMessage(Base):
    """
    Stores an individual question-answer exchange in a conversation.
    
    Table name: 'chat_messages'
    Each row is one Q&A pair — the user's question and the AI's answer.
    
    source_documents stores JSON — a list of source references:
    [
        {"document_name": "report.pdf", "page": 3, "snippet": "...relevant text..."},
        ...
    ]
    """
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, index=True)

    conversation_id = Column(Integer, ForeignKey("conversations.id"), nullable=False)

    question = Column(Text, nullable=False)
    # The user's question (Text allows long strings, unlike String which has limits)

    answer = Column(Text, nullable=False)
    # The AI-generated answer

    source_documents = Column(Text, nullable=True)
    # JSON string containing source references
    # Example: '[{"document_name": "report.pdf", "page": 2, "snippet": "..."}]'

    document_ids_used = Column(Text, nullable=True)
    # JSON list of document IDs that were searched for this question
    # Example: '[1, 3, 5]'

    tokens_used = Column(Integer, nullable=True)
    # Approximate token count for the LLM call (useful for monitoring usage)

    created_at = Column(DateTime, default=datetime.utcnow)

    # ── Relationships ────────────────────────────────────────────────────────
    conversation = relationship("Conversation", back_populates="messages")

    def __repr__(self):
        return f"<ChatMessage id={self.id} question={self.question[:50]}>"
